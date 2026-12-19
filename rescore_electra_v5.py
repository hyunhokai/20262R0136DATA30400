import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
CKPT_ROOT = BASE / "checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP_K = 50
MAX_LEN = 448
BATCH_SIZE = 128


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def truncate_words(text, max_words):
    if not text:
        return ""
    return " ".join(str(text).split()[:max_words])


def format_item(item):
    parts = [f"Title: {truncate_words(item.get('title', ''), 50)}"]
    if item.get("store"):
        parts.append(f"Store: {truncate_words(item['store'], 15)}")
    if item.get("features"):
        parts.append(f"Features: {truncate_words(item['features'], 80)}")
    if item.get("description"):
        parts.append(f"Description: {truncate_words(item['description'], 40)}")
    return " | ".join(parts)


def pack_reviews(reviews, total_budget=210):
    words_list = []
    for r in reviews:
        txt = str(r.get("text", "") if isinstance(r, dict) else r or "")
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
    return " | ".join(" ".join(words_list[i][: caps[i]]) for i in range(n) if caps[i] > 0)


def find_electra_ckpt():
    if not CKPT_ROOT.exists():
        return None
    for p in sorted(CKPT_ROOT.iterdir()):
        if p.is_dir() and "electra" in p.name.lower() and (p / "config.json").exists():
            return p
    return None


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
    for pos in tqdm(range(0, n_q * k, BATCH_SIZE), desc=desc):
        sl = order[pos : pos + BATCH_SIZE]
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


def main():
    ckpt = find_electra_ckpt()
    if ckpt is None:
        print("[Skip] No saved ELECTRA checkpoint found under checkpoints/. Continuing to DeBERTa.")
        return
    print(f"Found saved ELECTRA checkpoint: {ckpt}")

    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}
    item_texts = [format_item(x) for x in catalog]

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    val_q_txt = [pack_reviews(x["reviews"]) for x in val_instances]
    test_q_txt = [pack_reviews(x["reviews"]) for x in test_queries]

    v5_val = np.load(CACHE_DIR / "val_cand100_v5.npz")
    v5_test = np.load(CACHE_DIR / "test_cand100_v5.npz")
    val_topK = v5_val["indices"][:, :TOP_K]
    test_topK = v5_test["indices"][:, :TOP_K]

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(DEVICE)

    val_scores = score_top_k(model, tokenizer, val_q_txt, item_texts, val_topK, desc="ELECTRA Val v5 Top-50")
    order = np.argsort(-val_scores, axis=1)
    ranked = np.take_along_axis(val_topK, order, axis=1)
    r1 = float((ranked[:, 0] == val_targets).mean())
    r10 = float(np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean())
    r20 = float(np.any(ranked[:, :20] == val_targets[:, None], axis=1).mean())
    print(f"[ELECTRA Rescored on v5 Top-50 VAL] R@1={r1:.4f} | R@10={r10:.4f} | R@20={r20:.4f}")

    np.savez_compressed(
        CACHE_DIR / "val_rerank_electra_v5_top50.npz",
        indices=val_topK.astype(np.int32),
        electra_scores=val_scores.astype(np.float32),
    )

    test_scores = score_top_k(model, tokenizer, test_q_txt, item_texts, test_topK, desc="ELECTRA Test v5 Top-50")
    np.savez_compressed(
        CACHE_DIR / "test_rerank_electra_v5_top50.npz",
        indices=test_topK.astype(np.int32),
        electra_scores=test_scores.astype(np.float32),
    )
    print("Saved ELECTRA v5 Top-50 cache cleanly!")


if __name__ == "__main__":
    main()
