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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
CKPT_DIR = BASE / "checkpoints" / "reranker_minilm_l12"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-12-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 3
BATCH_QUERIES = 8
GRAD_ACCUM = 2
NUM_HARD_NEGS = 7
LR = 2e-5
MAX_LEN = 384
INFER_BATCH_SIZE = 512


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def truncate_words(text, max_words):
    if not text:
        return ""
    return " ".join(str(text).split()[:max_words])


def format_item(item):
    parts = [f"Title: {truncate_words(item.get('title', ''), 40)}"]
    if item.get("store"):
        parts.append(f"Store: {truncate_words(item['store'], 15)}")
    if item.get("features"):
        parts.append(f"Features: {truncate_words(item['features'], 60)}")
    if item.get("description"):
        parts.append(f"Description: {truncate_words(item['description'], 30)}")
    return " | ".join(parts)


def format_query(instance, words_per_review=38):
    chunks = []
    for r in instance["reviews"]:
        txt = r.get("text", "") if isinstance(r, dict) else str(r)
        words = txt.split()[:words_per_review]
        if words:
            chunks.append(" ".join(words))
    return " | ".join(chunks)


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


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
        p1 = random.sample(pool[:10].tolist(), 3)
        p2 = random.sample(pool[10:25].tolist(), 2)
        p3 = random.sample(pool[25:40].tolist(), 2)
        neg_ids = p1 + p2 + p3
        pos_id = int(self.pos_ids[idx])
        cand_texts = [self.item_texts[pos_id]] + [self.item_texts[n] for n in neg_ids]
        return self.queries[idx], cand_texts


class TrainCollator:
    def __init__(self, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        flat_items = []
        flat_queries = []
        for q_txt, cand_txts in batch:
            for d_txt in cand_txts:
                flat_items.append(d_txt)
                flat_queries.append(q_txt)
        enc = self.tokenizer(
            flat_items,
            flat_queries,
            padding=True,
            truncation=True,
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
        return self.item_texts[self.d_idx_arr[idx]], self.q_texts[self.q_idx_arr[idx]]


class InferCollator:
    def __init__(self, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        items, queries = zip(*batch)
        return self.tokenizer(
            list(items),
            list(queries),
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )


@torch.inference_mode()
def score_candidates(model, tokenizer, q_texts, item_texts, cand_indices, batch_size=512, desc="Scoring"):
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


def eval_recall(cand_indices, scores, targets):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_indices, order, axis=1)
    res = {}
    for k in [10, 25, 50, 100]:
        res[k] = float(np.any(ranked[:, :k] == targets[:, None], axis=1).mean())
    return res, ranked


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

    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v2.npy")
    val_cache = np.load(CACHE_DIR / "val_cand100.npz")
    test_cache = np.load(CACHE_DIR / "test_cand100.npz")

    val_cands = val_cache["indices"]
    val_hyb = val_cache["hybrid_scores"]
    val_bm25 = val_cache["bm25_scores"]

    test_cands = test_cache["indices"]
    test_hyb = test_cache["hybrid_scores"]
    test_bm25 = test_cache["bm25_scores"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(DEVICE)

    zs_scores = score_candidates(
        model, tokenizer, val_q, item_texts, val_cands, batch_size=INFER_BATCH_SIZE, desc="Zero-shot Val"
    )
    zs_res, _ = eval_recall(val_cands, zs_scores, val_targets)
    print(
        f"[Zero-shot MiniLM-L12 VAL] R@10={zs_res[10]:.4f} | "
        f"R@25={zs_res[25]:.4f} | R@50={zs_res[50]:.4f} | R@100={zs_res[100]:.4f}"
    )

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
        for step, (enc, bsz, k_cands) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"), start=1):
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
            model, tokenizer, val_q, item_texts, val_cands, batch_size=INFER_BATCH_SIZE, desc=f"Val E{epoch}"
        )
        res, _ = eval_recall(val_cands, val_scores, val_targets)
        print(
            f"[Epoch {epoch}] loss={total_loss/len(train_loader):.4f} | "
            f"R@10={res[10]:.4f} | R@25={res[25]:.4f} | R@50={res[50]:.4f} | R@100={res[100]:.4f}"
        )

        if res[10] > best_r10:
            best_r10 = res[10]
            best_val_scores = val_scores.copy()
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    val_ce_z = zscore_rows(best_val_scores)
    val_hyb_z = zscore_rows(val_hyb)
    val_bm25_z = zscore_rows(val_bm25)

    best_cfg = (0.0, 0.0)
    best_fused_r10 = -1.0
    print("\n[Val Cross-Encoder + Hybrid Fusion Grid]")
    for w_h in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
        for w_b in [0.0, 0.05, 0.10]:
            fused = val_ce_z + w_h * val_hyb_z + w_b * val_bm25_z
            res, _ = eval_recall(val_cands, fused, val_targets)
            print(f"  w_hyb={w_h:.2f}, w_bm25={w_b:.2f} -> R@10={res[10]:.4f} | R@25={res[25]:.4f} | R@50={res[50]:.4f}")
            if res[10] > best_fused_r10:
                best_fused_r10 = res[10]
                best_cfg = (w_h, w_b)

    w_h_best, w_b_best = best_cfg
    print(f"Best Fusion config: w_hyb={w_h_best}, w_bm25={w_b_best} (Val R@10={best_fused_r10:.4f})")

    val_fused = val_ce_z + w_h_best * val_hyb_z + w_b_best * val_bm25_z
    np.savez_compressed(
        CACHE_DIR / "val_rerank_minilm.npz",
        indices=val_cands,
        rerank_scores=best_val_scores.astype(np.float32),
        fused_scores=val_fused.astype(np.float32),
    )

    best_model = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR).to(DEVICE)
    test_scores = score_candidates(
        best_model, tokenizer, test_q, item_texts, test_cands, batch_size=INFER_BATCH_SIZE, desc="Test Top-100"
    )
    test_fused = zscore_rows(test_scores) + w_h_best * zscore_rows(test_hyb) + w_b_best * zscore_rows(test_bm25)

    np.savez_compressed(
        CACHE_DIR / "test_rerank_minilm.npz",
        indices=test_cands,
        rerank_scores=test_scores.astype(np.float32),
        fused_scores=test_fused.astype(np.float32),
    )

    pure_order = np.argsort(-test_scores, axis=1)[:, :10]
    pure_top10 = np.take_along_axis(test_cands, pure_order, axis=1)
    write_submission(SUB_DIR / "reranker_minilm_pure.csv", test_queries, pure_top10, catalog_ids)

    fused_order = np.argsort(-test_fused, axis=1)[:, :10]
    fused_top10 = np.take_along_axis(test_cands, fused_order, axis=1)
    write_submission(SUB_DIR / "reranker_minilm_fused.csv", test_queries, fused_top10, catalog_ids)


if __name__ == "__main__":
    main()
