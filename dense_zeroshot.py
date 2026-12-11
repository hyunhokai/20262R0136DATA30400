import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
SUB_DIR = BASE / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"

MODEL_NAME = "facebook/contriever-msmarco"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def format_item(item):
    parts = [f"Title: {item.get('title', '')}"]
    if item.get("store"):
        parts.append(f"Store: {item['store']}")
    if item.get("features"):
        parts.append(f"Features: {item['features']}")
    if item.get("description"):
        parts.append(f"Description: {item['description']}")
    return " | ".join(parts)


def format_query(instance, words_per_review=75):
    chunks = []
    for r in instance["reviews"]:
        txt = r.get("text", "") if isinstance(r, dict) else str(r)
        words = txt.split()[:words_per_review]
        if words:
            chunks.append(" ".join(words))
    return " | ".join(chunks)


def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).type_as(last_hidden)
    return (last_hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_len, batch_size=256):
    model.eval()
    embs = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc).last_hidden_state
            vec = mean_pool(out, enc["attention_mask"])
            vec = F.normalize(vec, p=2, dim=-1)
        embs.append(vec.float().cpu())
    return torch.cat(embs, dim=0)


@torch.no_grad()
def search_topk(q_emb, doc_emb, top_k=100, batch_size=512):
    doc_gpu = doc_emb.to(DEVICE)
    results = []
    for i in range(0, q_emb.size(0), batch_size):
        q = q_emb[i : i + batch_size].to(DEVICE)
        scores = torch.matmul(q, doc_gpu.T)
        idx = torch.topk(scores, k=top_k, dim=1).indices.cpu().numpy()
        results.append(idx)
    return np.concatenate(results, axis=0)


def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)

    item_texts = [format_item(x) for x in catalog]
    val_texts = [format_query(x) for x in val_instances]
    test_texts = [format_query(x) for x in test_queries]

    doc_emb = encode_texts(model, tokenizer, item_texts, max_len=256, batch_size=256)
    val_emb = encode_texts(model, tokenizer, val_texts, max_len=320, batch_size=256)

    val_top100 = search_topk(val_emb, doc_emb, top_k=100)
    for k in [10, 50, 100]:
        r = np.any(val_top100[:, :k] == val_targets[:, None], axis=1).mean()
        print(f"[Zero-shot Dense VAL] R@{k:3d}: {r:.4f}")

    test_emb = encode_texts(model, tokenizer, test_texts, max_len=320, batch_size=256)
    test_top10 = search_topk(test_emb, doc_emb, top_k=10)

    out_path = SUB_DIR / "dense_zeroshot.csv"
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, 11)]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(test_queries, test_top10):
            row = {"query_id": inst["query_id"]}
            for rank, idx in enumerate(preds, start=1):
                row[f"item_id_{rank}"] = catalog_ids[idx]
            writer.writerow(row)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
