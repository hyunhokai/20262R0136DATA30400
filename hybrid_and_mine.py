import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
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
CACHE_DIR = BASE / "cache"
CKPT_DIR = BASE / "checkpoints" / "biencoder_v1"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"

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
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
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
            vec = F.normalize(mean_pool(out, enc["attention_mask"]), p=2, dim=-1)
        embs.append(vec.float().cpu())
    return torch.cat(embs, dim=0)


def build_bm25_field(texts, ngram_range=(1, 2), min_df=1, max_features=None, k1=1.5, b=0.75):
    vec = CountVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
    )
    X = vec.fit_transform(texts).astype(np.float32).tocsr()
    n_docs = X.shape[0]
    doc_lens = np.asarray(X.sum(axis=1)).ravel()
    avgdl = float(doc_lens.mean()) if doc_lens.mean() > 0 else 1.0
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    rows = np.repeat(np.arange(n_docs), np.diff(X.indptr))
    norm = k1 * (1.0 - b + b * (doc_lens[rows] / avgdl))
    X.data = (X.data * (k1 + 1.0)) / (X.data + norm)
    X.data *= idf[X.indices]
    return vec, X.T.tocsc()


def encode_bm25_queries(instances, vec, k3=1.2):
    flat_reviews = [
        r["text"] if isinstance(r, dict) else str(r)
        for inst in instances
        for r in inst["reviews"]
    ]
    X_rev = vec.transform(flat_reviews).astype(np.float32).tocsr()
    X_rev.data = (X_rev.data * (k3 + 1.0)) / (X_rev.data + k3)
    n_q = len(instances)
    row_idx = np.repeat(np.arange(n_q), 5)
    col_idx = np.arange(n_q * 5)
    agg = sp.csr_matrix(
        (np.ones(n_q * 5, dtype=np.float32), (row_idx, col_idx)),
        shape=(n_q, n_q * 5),
    )
    return (agg @ X_rev).tocsr()


@torch.no_grad()
def compute_doc_hubness(q_emb, doc_emb, ratio=0.005, batch_size=2048):
    n_q = q_emb.size(0)
    n_d = doc_emb.size(0)
    k = max(5, int(n_q * ratio))
    q_gpu = q_emb.to(DEVICE)
    hub = np.empty(n_d, dtype=np.float32)
    for start in range(0, n_d, batch_size):
        end = min(start + batch_size, n_d)
        d = doc_emb[start:end].to(DEVICE)
        sims = torch.matmul(q_gpu, d.T)
        top_vals = torch.topk(sims, k=min(k, n_q), dim=0).values
        hub[start:end] = top_vals.mean(dim=0).cpu().numpy()
    return hub


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    print("Catalog keys:", list(catalog[0].keys()))
    print("Train keys:", list(train_gold[0].keys()))

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    train_instances = [train_gold[i] for i in indices[2000:]]

    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)
    train_targets = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)

    titles = [x.get("title", "") for x in catalog]
    stores = [x.get("store", "") for x in catalog]
    bodies = [f"{x.get('features', '')} {x.get('description', '')}".strip() for x in catalog]

    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)

    Qt_val = encode_bm25_queries(val_instances, vec_t)
    Qs_val = encode_bm25_queries(val_instances, vec_s)
    Qb_val = encode_bm25_queries(val_instances, vec_b)

    tokenizer = AutoTokenizer.from_pretrained(CKPT_DIR)
    model = AutoModel.from_pretrained(CKPT_DIR).to(DEVICE)

    item_texts = [format_item(x) for x in catalog]
    val_texts = [format_query(x) for x in val_instances]
    train_texts = [format_query(x) for x in train_instances]
    test_texts = [format_query(x) for x in test_queries]

    doc_emb = encode_texts(model, tokenizer, item_texts, max_len=256)
    val_emb = encode_texts(model, tokenizer, val_texts, max_len=320)
    train_emb = encode_texts(model, tokenizer, train_texts, max_len=320)
    test_emb = encode_texts(model, tokenizer, test_texts, max_len=320)

    val_hub = compute_doc_hubness(val_emb, doc_emb)
    test_hub = compute_doc_hubness(test_emb, doc_emb)

    dense_val_list = []
    bm25_val_list = []
    doc_gpu = doc_emb.to(DEVICE)
    batch_size = 400
    for start in range(0, len(val_instances), batch_size):
        end = min(start + batch_size, len(val_instances))
        q = val_emb[start:end].to(DEVICE)
        d_sc = torch.matmul(q, doc_gpu.T).cpu().numpy()
        b_sc = (
            2.0 * (Qt_val[start:end] @ Xt).toarray()
            + 1.5 * (Qs_val[start:end] @ Xs).toarray()
            + 1.0 * (Qb_val[start:end] @ Xb).toarray()
        )
        dense_val_list.append(d_sc)
        bm25_val_list.append(b_sc)

    dense_val = np.concatenate(dense_val_list, axis=0)
    bm25_val = np.concatenate(bm25_val_list, axis=0)
    bm25_val_z = zscore_rows(bm25_val)

    best_cfg = (0.0, 0.0)
    best_r10 = -1.0
    print("\n[Val Hybrid + Hubness Grid]")
    for beta in [0.0, 0.3, 0.5, 0.7]:
        adj_dense = zscore_rows(dense_val - beta * val_hub[None, :])
        for alpha in [0.0, 0.15, 0.25, 0.35, 0.45]:
            comb = adj_dense + alpha * bm25_val_z
            top100 = np.argpartition(-comb, kth=99, axis=1)[:, :100]
            row_ar = np.arange(len(val_instances))[:, None]
            order = np.argsort(-comb[row_ar, top100], axis=1)
            ranked = top100[row_ar, order]

            r10 = np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean()
            r50 = np.any(ranked[:, :50] == val_targets[:, None], axis=1).mean()
            r100 = np.any(ranked == val_targets[:, None], axis=1).mean()
            print(f"  beta={beta:.1f}, alpha={alpha:.2f} -> R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
            if r10 > best_r10:
                best_r10 = r10
                best_cfg = (beta, alpha)

    best_beta, best_alpha = best_cfg
    print(f"Best Hybrid v1 config: beta={best_beta}, alpha={best_alpha} (Val R@10={best_r10:.4f})")

    del dense_val, bm25_val, bm25_val_z

    Qt_test = encode_bm25_queries(test_queries, vec_t)
    Qs_test = encode_bm25_queries(test_queries, vec_s)
    Qb_test = encode_bm25_queries(test_queries, vec_b)

    test_top10 = np.empty((len(test_queries), 10), dtype=np.int32)
    for start in tqdm(range(0, len(test_queries), batch_size), desc="Test Hybrid"):
        end = min(start + batch_size, len(test_queries))
        q = test_emb[start:end].to(DEVICE)
        d_sc = torch.matmul(q, doc_gpu.T).cpu().numpy()
        b_sc = (
            2.0 * (Qt_test[start:end] @ Xt).toarray()
            + 1.5 * (Qs_test[start:end] @ Xs).toarray()
            + 1.0 * (Qb_test[start:end] @ Xb).toarray()
        )
        comb = zscore_rows(d_sc - best_beta * test_hub[None, :]) + best_alpha * zscore_rows(b_sc)
        part = np.argpartition(-comb, kth=9, axis=1)[:, :10]
        row_ar = np.arange(end - start)[:, None]
        order = np.argsort(-comb[row_ar, part], axis=1)
        test_top10[start:end] = part[row_ar, order]

    out_path = SUB_DIR / "hybrid_v1.csv"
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

    Qt_tr = encode_bm25_queries(train_instances, vec_t)
    Qs_tr = encode_bm25_queries(train_instances, vec_s)
    Qb_tr = encode_bm25_queries(train_instances, vec_b)

    n_negs = 32
    hard_negs = np.empty((len(train_instances), n_negs), dtype=np.int32)
    for start in tqdm(range(0, len(train_instances), batch_size), desc="Mining Hard Negs"):
        end = min(start + batch_size, len(train_instances))
        q = train_emb[start:end].to(DEVICE)
        d_sc = torch.matmul(q, doc_gpu.T).cpu().numpy()
        b_sc = (
            2.0 * (Qt_tr[start:end] @ Xt).toarray()
            + 1.5 * (Qs_tr[start:end] @ Xs).toarray()
            + 1.0 * (Qb_tr[start:end] @ Xb).toarray()
        )
        d_top = np.argpartition(-d_sc, kth=39, axis=1)[:, :40]
        row_ar = np.arange(end - start)[:, None]
        d_top = d_top[row_ar, np.argsort(-d_sc[row_ar, d_top], axis=1)]

        b_top = np.argpartition(-b_sc, kth=24, axis=1)[:, :25]
        b_top = b_top[row_ar, np.argsort(-b_sc[row_ar, b_top], axis=1)]

        for i in range(end - start):
            tgt = int(train_targets[start + i])
            seen = {tgt}
            picked = []
            for idx in d_top[i]:
                idx = int(idx)
                if idx not in seen:
                    seen.add(idx)
                    picked.append(idx)
                    if len(picked) >= 22:
                        break
            for idx in b_top[i]:
                idx = int(idx)
                if idx not in seen:
                    seen.add(idx)
                    picked.append(idx)
                    if len(picked) >= n_negs:
                        break
            if len(picked) < n_negs:
                for idx in d_top[i]:
                    idx = int(idx)
                    if idx not in seen:
                        seen.add(idx)
                        picked.append(idx)
                        if len(picked) >= n_negs:
                            break
            hard_negs[start + i] = picked[:n_negs]

    np.save(CACHE_DIR / "train_hard_negs_v1.npy", hard_negs)
    print(f"Saved hard negatives: {hard_negs.shape} -> {CACHE_DIR / 'train_hard_negs_v1.npy'}")


if __name__ == "__main__":
    main()
