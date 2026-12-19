import csv
import datetime
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
CKPT_DIR = BASE / "checkpoints" / "reranker_deberta_v3_date"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "microsoft/deberta-v3-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP_K_RERANK = 50
MAX_LEN = 384

EPOCHS = 2
NUM_HARD_NEGS = 4
BATCH_QUERIES = 8
GRAD_ACCUM = 2
LR = 2.5e-5
INF_BATCH = 96


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def truncate_words(text, max_words):
    if not text:
        return ""
    return " ".join(str(text).split()[:max_words])


def extract_review_ym(r):
    if not isinstance(r, dict):
        return ""
    for key in ("timestamp", "date", "review_time", "reviewTime", "unixReviewTime", "time", "created_at"):
        val = r.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, (int, float)) or (isinstance(val, str) and val.strip().isdigit()):
            ts = float(val)
            if ts > 1e14:
                ts /= 1e6
            elif ts > 1e11:
                ts /= 1000.0
            if 6e8 <= ts <= 2.5e9:
                dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
                return f"{dt.year:04d}-{dt.month:02d}"
        s = str(val).strip()
        m = re.search(r"((?:19|20)\d{2})[-/.\s](\d{1,2})", s)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            if 1 <= mo <= 12:
                return f"{y:04d}-{mo:02d}"
        m2 = re.search(r"(\d{1,2})\s+\d{1,2},\s*((?:19|20)\d{2})", s)
        if m2:
            mo, y = int(m2.group(1)), int(m2.group(2))
            if 1 <= mo <= 12:
                return f"{y:04d}-{mo:02d}"
        m3 = re.search(r"((?:19|20)\d{2})", s)
        if m3:
            return m3.group(1)
    return ""


def format_item(item):
    parts = [f"Title: {truncate_words(item.get('title', ''), 45)}"]
    if item.get("store"):
        parts.append(f"Store: {truncate_words(item['store'], 15)}")
    if item.get("features"):
        parts.append(f"Features: {truncate_words(item['features'], 65)}")
    if item.get("description"):
        parts.append(f"Description: {truncate_words(item['description'], 35)}")
    return " | ".join(parts)


def pack_reviews_with_date_rating(reviews, total_budget=185):
    words_list = []
    prefixes = []
    for r in reviews:
        if isinstance(r, dict):
            txt = str(r.get("text", "") or "")
            ym = extract_review_ym(r)
            rating = r.get("rating")
            tag_parts = []
            if ym:
                tag_parts.append(f"[{ym}]")
            if rating is not None:
                tag_parts.append(f"({int(round(float(rating)))}/5)")
            pref = (" ".join(tag_parts) + " ") if tag_parts else ""
        else:
            txt = str(r or "")
            pref = ""
        words_list.append(txt.split())
        prefixes.append(pref)

    n = len(words_list)
    if n == 0:
        return ""
    order = sorted(range(n), key=lambda i: len(words_list[i]))
    rem_budget = total_budget
    caps = [0] * n
    for pos, idx in enumerate(order):
        rem_cnt = n - pos
        cap = rem_budget // rem_cnt
        wlen = len(words_list[idx])
        if wlen <= cap:
            caps[idx] = wlen
            rem_budget -= wlen
        else:
            for rem_idx in order[pos:]:
                caps[rem_idx] = cap
            break
    chunks = [
        prefixes[i] + " ".join(words_list[i][: caps[i]])
        for i in range(n)
        if caps[i] > 0
    ]
    return " | ".join(chunks)


class ListwisePairDataset(Dataset):
    def __init__(self, q_texts, pos_ids, hard_negs, item_texts, num_negs=NUM_HARD_NEGS):
        self.q_texts = q_texts
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.item_texts = item_texts
        self.num_negs = num_negs

    def __len__(self):
        return len(self.q_texts)

    def __getitem__(self, idx):
        pool = self.hard_negs[idx]
        n1 = int(pool[random.randint(0, 9)])
        n2 = int(pool[random.randint(0, 19)])
        if n2 == n1:
            n2 = int(pool[(random.randint(0, 19) + 1) % 20])
        rest = [int(x) for x in pool[10:48] if int(x) not in (n1, n2)]
        extra = random.sample(rest, self.num_negs - 2)
        cands = [int(self.pos_ids[idx]), n1, n2] + extra
        q = self.q_texts[idx]
        return [q] * len(cands), [self.item_texts[c] for c in cands]


class PairCollator:
    def __init__(self, tokenizer, max_len=MAX_LEN):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        bsz = len(batch)
        k_cands = len(batch[0][0])
        qs = [q for row in batch for q in row[0]]
        ds = [d for row in batch for d in row[1]]
        enc = self.tokenizer(
            qs, ds, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        return enc, bsz, k_cands


@torch.inference_mode()
def score_top_k(model, tokenizer, queries_txt, items_txt, cand_indices, desc="Scoring"):
    model.eval()
    n_q, k = cand_indices.shape
    q_flat = np.repeat(np.arange(n_q, dtype=np.int32), k)
    d_flat = cand_indices.reshape(-1).astype(np.int32)

    q_lens = np.array([len(t) for t in queries_txt], dtype=np.int32)
    d_lens = np.array([len(t) for t in items_txt], dtype=np.int32)
    order = np.argsort(q_lens[q_flat] + d_lens[d_flat], kind="mergesort")

    sorted_scores = np.empty(n_q * k, dtype=np.float32)
    for pos in tqdm(range(0, n_q * k, INF_BATCH), desc=desc):
        sl = order[pos : pos + INF_BATCH]
        qs = [queries_txt[q_flat[i]] for i in sl]
        ds = [items_txt[d_flat[i]] for i in sl]
        enc = tokenizer(
            qs, ds, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        sorted_scores[pos : pos + len(sl)] = logits.float().cpu().numpy()

    scores = np.empty_like(sorted_scores)
    scores[order] = sorted_scores
    return scores.reshape(n_q, k)


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def eval_recall(cand_indices, scores, targets, ks=(1, 5, 10, 20, 50)):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_indices, order, axis=1)
    res = {}
    for k in ks:
        kk = min(k, ranked.shape[1])
        res[k] = float(np.any(ranked[:, :kk] == targets[:, None], axis=1).mean())
    return res, ranked


def align_scores(target_idx, src_idx, src_scores):
    src_z = zscore_rows(src_scores)
    n_q, k = target_idx.shape
    out = np.full((n_q, k), -1.0, dtype=np.float32)
    for i in range(n_q):
        mp = dict(zip(src_idx[i].tolist(), src_z[i].tolist()))
        vals = []
        for j, d in enumerate(target_idx[i].tolist()):
            if d in mp:
                out[i, j] = mp[d]
                vals.append(mp[d])
        if vals:
            fill = float(np.percentile(vals, 15))
            for j, d in enumerate(target_idx[i].tolist()):
                if d not in mp:
                    out[i, j] = fill
    return out


def write_submission(path, queries, top10_idx, catalog_ids):
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, 11)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(queries, top10_idx):
            row = {"query_id": inst["query_id"]}
            for rank, idx in enumerate(preds, start=1):
                row[f"item_id_{rank}"] = catalog_ids[idx]
            writer.writerow(row)
    print(f"Saved: {path}")


def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    print("Sample review[0] keys:", list(train_gold[0]["reviews"][0].keys()) if isinstance(train_gold[0]["reviews"][0], dict) else "str")
    print("Sample formatted query:", pack_reviews_with_date_rating(train_gold[0]["reviews"])[:260])

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}
    item_texts = [format_item(x) for x in catalog]

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    train_instances = [train_gold[i] for i in indices[2000:]]

    train_pos_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    train_q_txt = [pack_reviews_with_date_rating(x["reviews"]) for x in train_instances]
    val_q_txt = [pack_reviews_with_date_rating(x["reviews"]) for x in val_instances]
    test_q_txt = [pack_reviews_with_date_rating(x["reviews"]) for x in test_queries]

    v5_val = np.load(CACHE_DIR / "val_cand100_v5.npz")
    v5_test = np.load(CACHE_DIR / "test_cand100_v5.npz")
    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v5.npy")

    val_topK = v5_val["indices"][:, :TOP_K_RERANK]
    val_v5_sc = v5_val["scores"][:, :TOP_K_RERANK]
    test_topK = v5_test["indices"][:, :TOP_K_RERANK]
    test_v5_sc = v5_test["scores"][:, :TOP_K_RERANK]

    base_res, _ = eval_recall(val_topK, val_v5_sc, val_targets)
    print(
        f"[v5 Stage-1 Top-{TOP_K_RERANK} Pool] "
        f"R@1={base_res[1]:.4f} | R@10={base_res[10]:.4f} | R@50={base_res[50]:.4f}"
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(DEVICE)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        model.gradient_checkpointing_enable()

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        ListwisePairDataset(train_q_txt, train_pos_ids, hard_negs, item_texts),
        batch_size=BATCH_QUERIES,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        generator=g,
        collate_fn=PairCollator(tokenizer, MAX_LEN),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    best_r10 = -1.0
    best_val_scores = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for step, (enc, bsz, k_cands) in enumerate(
            tqdm(train_loader, desc=f"DeBERTa-v3 E{epoch}/{EPOCHS}"), start=1
        ):
            enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
            labels = torch.zeros(bsz, dtype=torch.long, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.squeeze(-1).float().view(bsz, k_cands)
                loss = F.cross_entropy(logits, labels)

            total_loss += loss.item()
            (loss / GRAD_ACCUM).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        torch.cuda.empty_cache()
        val_sc = score_top_k(model, tokenizer, val_q_txt, item_texts, val_topK, desc=f"Val DeBERTa E{epoch}")
        res, _ = eval_recall(val_topK, val_sc, val_targets)
        print(
            f"[DeBERTa-v3 Date E{epoch}] loss={total_loss/len(train_loader):.4f} | "
            f"R@1={res[1]:.4f} | R@5={res[5]:.4f} | R@10={res[10]:.4f} | R@20={res[20]:.4f}"
        )
        if res[10] > best_r10:
            best_r10 = res[10]
            best_val_scores = val_sc.copy()
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best checkpoint (Val R@10={best_r10:.4f})")

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    val_deb_z = zscore_rows(best_val_scores)
    val_v5_z = zscore_rows(val_v5_sc)

    qr_val = np.load(CACHE_DIR / "val_rerank_qwen3_top30.npz")
    qr_test = np.load(CACHE_DIR / "test_rerank_qwen3_top30.npz")
    val_qr_z = align_scores(val_topK, qr_val["indices"], qr_val["qwen3_rerank_scores"])

    el_v5_val_path = CACHE_DIR / "val_rerank_electra_v5_top50.npz"
    if el_v5_val_path.exists():
        el_val = np.load(el_v5_val_path)
        el_test = np.load(CACHE_DIR / "test_rerank_electra_v5_top50.npz")
        print("Using full v5 Top-50 ELECTRA scores for fusion!")
    else:
        el_val = np.load(CACHE_DIR / "val_rerank_electra_top40.npz")
        el_test = np.load(CACHE_DIR / "test_rerank_electra_top40.npz")
        print("Using legacy Top-40 ELECTRA scores for fusion.")
    val_el_z = align_scores(val_topK, el_val["indices"], el_val["electra_scores"])

    val_tax_z = zscore_rows(np.load(CACHE_DIR / "val_labelgcn_v5.npz")["tax_cos_all"][:, :TOP_K_RERANK])
    test_tax_z = zscore_rows(np.load(CACHE_DIR / "test_labelgcn_v5.npz")["tax_cos_all"][:, :TOP_K_RERANK])

    best_cfg = (1.0, 0.5, 0.5, 0.3, 0.08)
    best_ens = -1.0
    print("\n[Val Fusion Grid: v5 Stage-1 + DeBERTa-v3(Date) + Qwen3-Reranker + ELECTRA + LabelGCN]")
    for w_deb in [0.4, 0.7, 1.0, 1.3]:
        for w_qr in [0.4, 0.7, 1.0]:
            for w_el in [0.2, 0.5, 0.8]:
                for w_tx in [0.0, 0.08, 0.15]:
                    sc = val_v5_z + w_deb * val_deb_z + w_qr * val_qr_z + w_el * val_el_z + w_tx * val_tax_z
                    res, _ = eval_recall(val_topK, sc, val_targets, ks=(1, 5, 10))
                    if res[10] > best_ens:
                        best_ens = res[10]
                        best_cfg = (1.0, w_deb, w_qr, w_el, w_tx)
                        print(
                            f"  * w_deb={w_deb:.2f}, w_qr={w_qr:.2f}, w_el={w_el:.2f}, w_tax={w_tx:.2f} -> "
                            f"R@1={res[1]:.4f} | R@5={res[5]:.4f} | R@10={res[10]:.4f}"
                        )

    _, w_deb_b, w_qr_b, w_el_b, w_tx_b = best_cfg
    val_fused = val_v5_z + w_deb_b * val_deb_z + w_qr_b * val_qr_z + w_el_b * val_el_z + w_tx_b * val_tax_z
    np.savez_compressed(
        CACHE_DIR / "val_rerank_deberta_v5_top50.npz",
        indices=val_topK.astype(np.int32),
        deberta_scores=best_val_scores.astype(np.float32),
        fused_scores=val_fused.astype(np.float32),
    )
    print(f"Saved Val DeBERTa cache (Best Val R@10={best_ens:.4f}). Starting Test Top-{TOP_K_RERANK} inference...")

    best_model = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR).to(DEVICE)
    test_scores = score_top_k(best_model, tokenizer, test_q_txt, item_texts, test_topK, desc="Test DeBERTa-v3 Top-50")

    test_deb_z = zscore_rows(test_scores)
    test_v5_z = zscore_rows(test_v5_sc)
    test_qr_z = align_scores(test_topK, qr_test["indices"], qr_test["qwen3_rerank_scores"])
    test_el_z = align_scores(test_topK, el_test["indices"], el_test["electra_scores"])
    test_fused = test_v5_z + w_deb_b * test_deb_z + w_qr_b * test_qr_z + w_el_b * test_el_z + w_tx_b * test_tax_z

    np.savez_compressed(
        CACHE_DIR / "test_rerank_deberta_v5_top50.npz",
        indices=test_topK.astype(np.int32),
        deberta_scores=test_scores.astype(np.float32),
        fused_scores=test_fused.astype(np.float32),
    )

    pure_top10 = np.take_along_axis(test_topK, np.argsort(-test_scores, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "reranker_deberta_v3_date_pure.csv", test_queries, pure_top10, catalog_ids)

    fused_top10 = np.take_along_axis(test_topK, np.argsort(-test_fused, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "ensemble_v6_deberta_qwen3_electra.csv", test_queries, fused_top10, catalog_ids)
    print("ALL DONE! Ready for Saturday Temporal/Meta Multi-GBDT LTR + 1:1 Global Matching.")


if __name__ == "__main__":
    main()
