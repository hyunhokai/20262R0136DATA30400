import csv
import json
import os
import random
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
CKPT_DIR = BASE / "checkpoints" / "reranker_electra_base"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "cross-encoder/ms-marco-electra-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP_K_RERANK = 40
EPOCHS = 2
BATCH_QUERIES = 6
GRAD_ACCUM = 3
NUM_HARD_NEGS = 5
LR = 2.5e-5
MAX_LEN = 448
INFER_BATCH_SIZE = 256


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def truncate_words(text, max_words):
    if not text:
        return ""
    return " ".join(str(text).split()[:max_words])


def format_item(item):
    parts = [f"Title: {truncate_words(item.get('title', ''), 45)}"]
    if item.get("store"):
        parts.append(f"Store: {truncate_words(item['store'], 15)}")
    if item.get("features"):
        parts.append(f"Features: {truncate_words(item['features'], 80)}")
    if item.get("description"):
        parts.append(f"Description: {truncate_words(item['description'], 45)}")
    return " | ".join(parts)


def pack_reviews(reviews, total_budget=250):
    words_list = []
    for r in reviews:
        txt = r.get("text", "") if isinstance(r, dict) else str(r)
        words_list.append(txt.split())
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
    chunks = [" ".join(words_list[i][: caps[i]]) for i in range(n) if caps[i] > 0]
    return " | ".join(chunks)


def format_query(instance):
    return pack_reviews(instance["reviews"], total_budget=250)


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def align_minilm_to_v3(v3_idx, mr_idx, mr_scores):
    mr_z = zscore_rows(mr_scores)
    n_q, k = v3_idx.shape
    out = np.full((n_q, k), -1.0, dtype=np.float32)
    present = np.zeros((n_q, k), dtype=np.float32)
    for i in range(n_q):
        mp = dict(zip(mr_idx[i].tolist(), mr_z[i].tolist()))
        row_vals = []
        for j, d in enumerate(v3_idx[i].tolist()):
            if d in mp:
                out[i, j] = mp[d]
                present[i, j] = 1.0
                row_vals.append(mp[d])
        if row_vals:
            fill = float(np.percentile(row_vals, 15))
            for j, d in enumerate(v3_idx[i].tolist()):
                if d not in mp:
                    out[i, j] = fill
    return out, present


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


class ListwiseTrainDataset(Dataset):
    def __init__(self, queries, pos_ids, hard_negs, item_texts):
        self.queries = queries
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.item_texts = item_texts

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        pool = self.hard_negs[idx]
        p1 = random.sample(pool[:10].tolist(), 2)
        p2 = random.sample(pool[10:25].tolist(), 2)
        p3 = random.sample(pool[25:50].tolist(), 1)
        neg_ids = p1 + p2 + p3
        pos_id = int(self.pos_ids[idx])
        cand_texts = [self.item_texts[pos_id]] + [self.item_texts[n] for n in neg_ids]
        return self.queries[idx], cand_texts


class TrainCollator:
    def __init__(self, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        flat_queries = []
        flat_items = []
        for q_txt, cand_txts in batch:
            for d_txt in cand_txts:
                flat_queries.append(q_txt)
                flat_items.append(d_txt)
        enc = self.tokenizer(
            flat_queries,
            flat_items,
            padding=True,
            truncation="longest_first",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return enc, len(batch), len(batch[0][1])


class PairInferDataset(Dataset):
    def __init__(self, q_texts, item_texts, q_idx_arr, d_idx_arr):
        self.q_texts = q_texts
        self.item_texts = item_texts
        self.q_idx_arr = q_idx_arr
        self.d_idx_arr = d_idx_arr

    def __len__(self):
        return len(self.q_idx_arr)

    def __getitem__(self, idx):
        return self.q_texts[self.q_idx_arr[idx]], self.item_texts[self.d_idx_arr[idx]]


class InferCollator:
    def __init__(self, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        queries, items = zip(*batch)
        return self.tokenizer(
            list(queries),
            list(items),
            padding=True,
            truncation="longest_first",
            max_length=self.max_len,
            return_tensors="pt",
        )


@torch.inference_mode()
def score_candidates(model, tokenizer, q_texts, item_texts, cand_indices, batch_size=256, desc="Scoring"):
    model.eval()
    n_q, k = cand_indices.shape
    q_idx_flat = np.repeat(np.arange(n_q, dtype=np.int32), k)
    d_idx_flat = cand_indices.reshape(-1).astype(np.int32)

    q_lens = np.array([len(t) for t in q_texts], dtype=np.int32)
    d_lens = np.array([len(t) for t in item_texts], dtype=np.int32)
    pair_lens = q_lens[q_idx_flat] + d_lens[d_idx_flat]
    order = np.argsort(pair_lens, kind="mergesort")

    ds = PairInferDataset(q_texts, item_texts, q_idx_flat[order], d_idx_flat[order])
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=InferCollator(tokenizer, MAX_LEN),
    )

    sorted_scores = np.empty(n_q * k, dtype=np.float32)
    pos = 0
    for enc in tqdm(loader, desc=desc):
        enc = {key: val.to(DEVICE, non_blocking=True) for key, val in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        bsz = logits.size(0)
        sorted_scores[pos : pos + bsz] = logits.float().cpu().numpy()
        pos += bsz

    scores = np.empty_like(sorted_scores)
    scores[order] = sorted_scores
    return scores.reshape(n_q, k)


def eval_recall(cand_indices, scores, targets, ks=(10, 20, 40)):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_indices, order, axis=1)
    res = {}
    for k in ks:
        kk = min(k, ranked.shape[1])
        res[k] = float(np.any(ranked[:, :kk] == targets[:, None], axis=1).mean())
    return res, ranked


def load_cross_encoder(name_or_path):
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            name_or_path, num_labels=1, attn_implementation="sdpa"
        ).to(DEVICE)
    except Exception:
        return AutoModelForSequenceClassification.from_pretrained(
            name_or_path, num_labels=1
        ).to(DEVICE)


def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}
    item_texts = [format_item(x) for x in catalog]

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    train_instances = [train_gold[i] for i in indices[2000:]]

    train_q = [format_query(x) for x in train_instances]
    train_pos_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    val_q = [format_query(x) for x in val_instances]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)
    test_q = [format_query(x) for x in test_queries]

    v3_val = np.load(CACHE_DIR / "val_cand100_v3.npz")
    v3_test = np.load(CACHE_DIR / "test_cand100_v3.npz")
    mr_val = np.load(CACHE_DIR / "val_rerank_minilm.npz")
    mr_test = np.load(CACHE_DIR / "test_rerank_minilm.npz")
    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v3.npy")

    v_idx100 = v3_val["indices"]
    v_c = zscore_rows(v3_val["contriever_adj"])
    v_dr = zscore_rows(v3_val["dragon_adj"])
    v_bm = zscore_rows(v3_val["bm25_total"])
    v_mr, v_mr_pres = align_minilm_to_v3(v_idx100, mr_val["indices"], mr_val["rerank_scores"])

    best_base_r10 = -1.0
    best_base_cfg = (0.20, 0.10, 0.40)
    for w_dr in [0.10, 0.15, 0.20, 0.25, 0.30]:
        for w_bm in [0.05, 0.10, 0.15]:
            for w_mr in [0.20, 0.35, 0.50]:
                sc = (1.0 - w_dr) * v_c + w_dr * v_dr + w_bm * v_bm + w_mr * v_mr
                res, _ = eval_recall(v_idx100, sc, val_targets, ks=(10, 40, 100))
                if res[10] > best_base_r10:
                    best_base_r10 = res[10]
                    best_base_cfg = (w_dr, w_bm, w_mr)

    w_dr_b, w_bm_b, w_mr_b = best_base_cfg
    v_base_sc = (1.0 - w_dr_b) * v_c + w_dr_b * v_dr + w_bm_b * v_bm + w_mr_b * v_mr
    base_res, _ = eval_recall(v_idx100, v_base_sc, val_targets, ks=(10, 25, 40, 50, 100))
    print(
        f"[Pre-Stage v3+MiniLM Opt] cfg=(w_dr={w_dr_b}, w_bm={w_bm_b}, w_mr={w_mr_b}) -> "
        f"R@10={base_res[10]:.4f} | R@25={base_res[25]:.4f} | R@40={base_res[40]:.4f} | "
        f"R@50={base_res[50]:.4f} | R@100={base_res[100]:.4f}"
    )

    t_idx100 = v3_test["indices"]
    t_c = zscore_rows(v3_test["contriever_adj"])
    t_dr = zscore_rows(v3_test["dragon_adj"])
    t_bm = zscore_rows(v3_test["bm25_total"])
    t_mr, t_mr_pres = align_minilm_to_v3(t_idx100, mr_test["indices"], mr_test["rerank_scores"])
    t_base_sc = (1.0 - w_dr_b) * t_c + w_dr_b * t_dr + w_bm_b * t_bm + w_mr_b * t_mr

    t_order100 = np.argsort(-t_base_sc, axis=1)
    t_top10_base = np.take_along_axis(t_idx100, t_order100[:, :10], axis=1)
    write_submission(SUB_DIR / "ensemble_v3_minilm.csv", test_queries, t_top10_base, catalog_ids)

    v_order100 = np.argsort(-v_base_sc, axis=1)[:, :TOP_K_RERANK]
    val_topK = np.take_along_axis(v_idx100, v_order100, axis=1)
    val_base_topK = np.take_along_axis(v_base_sc, v_order100, axis=1)

    t_orderK = t_order100[:, :TOP_K_RERANK]
    test_topK = np.take_along_axis(t_idx100, t_orderK, axis=1)
    test_base_topK = np.take_along_axis(t_base_sc, t_orderK, axis=1)

    np.savez_compressed(
        CACHE_DIR / "val_top40_pool.npz",
        indices=val_topK.astype(np.int32),
        pos_in_v3=v_order100.astype(np.int32),
        base_scores=val_base_topK.astype(np.float32),
        minilm_z=np.take_along_axis(v_mr, v_order100, axis=1).astype(np.float32),
        minilm_present=np.take_along_axis(v_mr_pres, v_order100, axis=1).astype(np.float32),
    )
    np.savez_compressed(
        CACHE_DIR / "test_top40_pool.npz",
        indices=test_topK.astype(np.int32),
        pos_in_v3=t_orderK.astype(np.int32),
        base_scores=test_base_topK.astype(np.float32),
        minilm_z=np.take_along_axis(t_mr, t_orderK, axis=1).astype(np.float32),
        minilm_present=np.take_along_axis(t_mr_pres, t_orderK, axis=1).astype(np.float32),
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_cross_encoder(MODEL_NAME)

    zs_scores = score_candidates(
        model, tokenizer, val_q, item_texts, val_topK, batch_size=INFER_BATCH_SIZE, desc="Zero-shot ELECTRA Val"
    )
    zs_res, _ = eval_recall(val_topK, zs_scores, val_targets, ks=(10, 20, 40))
    print(f"[Zero-shot ELECTRA-base VAL (query, item)] R@10={zs_res[10]:.4f} | R@20={zs_res[20]:.4f} | R@40={zs_res[40]:.4f}")

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        ListwiseTrainDataset(train_q, train_pos_ids, hard_negs, item_texts),
        batch_size=BATCH_QUERIES,
        shuffle=True,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
        generator=g,
        collate_fn=TrainCollator(tokenizer, MAX_LEN),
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
        for step, (enc, bsz, k_cands) in enumerate(tqdm(train_loader, desc=f"ELECTRA E{epoch}/{EPOCHS}"), start=1):
            enc = {key: val.to(DEVICE, non_blocking=True) for key, val in enc.items()}
            labels = torch.zeros(bsz, dtype=torch.long, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.view(bsz, k_cands)
                loss = F.cross_entropy(logits, labels)

            total_loss += loss.item()
            (loss / GRAD_ACCUM).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        torch.cuda.empty_cache()
        val_scores = score_candidates(
            model, tokenizer, val_q, item_texts, val_topK, batch_size=INFER_BATCH_SIZE, desc=f"Val E{epoch}"
        )
        res, _ = eval_recall(val_topK, val_scores, val_targets, ks=(10, 20, 40))
        print(
            f"[Epoch {epoch}] loss={total_loss/len(train_loader):.4f} | "
            f"R@10={res[10]:.4f} | R@20={res[20]:.4f} | R@40={res[40]:.4f}"
        )

        if res[10] > best_r10:
            best_r10 = res[10]
            best_val_scores = val_scores.copy()
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    val_el_z = zscore_rows(best_val_scores)
    val_base_z = zscore_rows(val_base_topK)

    best_w = 0.0
    best_fused_r10 = -1.0
    print("\n[Val ELECTRA + v3_MiniLM Fusion Grid]")
    for w_base in [0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00, 1.25, 1.50]:
        fused = val_el_z + w_base * val_base_z
        res, _ = eval_recall(val_topK, fused, val_targets, ks=(10, 20, 40))
        print(f"  w_base={w_base:.2f} -> R@10={res[10]:.4f} | R@20={res[20]:.4f} | R@40={res[40]:.4f}")
        if res[10] > best_fused_r10:
            best_fused_r10 = res[10]
            best_w = w_base

    print(f"Best ELECTRA Linear Fusion: w_base={best_w} (Val R@10={best_fused_r10:.4f})")

    np.savez_compressed(
        CACHE_DIR / "val_rerank_electra_top40.npz",
        indices=val_topK.astype(np.int32),
        electra_scores=best_val_scores.astype(np.float32),
        fused_scores=(val_el_z + best_w * val_base_z).astype(np.float32),
    )

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    best_model = load_cross_encoder(CKPT_DIR)
    test_scores = score_candidates(
        best_model, tokenizer, test_q, item_texts, test_topK, batch_size=INFER_BATCH_SIZE, desc="Test ELECTRA Top-40"
    )
    test_fused = zscore_rows(test_scores) + best_w * zscore_rows(test_base_topK)

    np.savez_compressed(
        CACHE_DIR / "test_rerank_electra_top40.npz",
        indices=test_topK.astype(np.int32),
        electra_scores=test_scores.astype(np.float32),
        fused_scores=test_fused.astype(np.float32),
    )

    pure_top10 = np.take_along_axis(test_topK, np.argsort(-test_scores, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "reranker_electra_pure.csv", test_queries, pure_top10, catalog_ids)

    fused_top10 = np.take_along_axis(test_topK, np.argsort(-test_fused, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "reranker_electra_fused.csv", test_queries, fused_top10, catalog_ids)


if __name__ == "__main__":
    main()
