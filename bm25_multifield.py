import csv
import json
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = Path("data")
SUBMISSION_PATH = Path("submissions/bm25_multifield.csv")
TOP_K = 10
BATCH_SIZE = 400


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def encode_queries_per_review(instances, vec, k3=1.2):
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


def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [item["item_id"] for item in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}

    titles = [item.get("title", "") for item in catalog]
    stores = [item.get("store", "") for item in catalog]
    bodies = [
        f"{item.get('features', '')} {item.get('description', '')}".strip()
        for item in catalog
    ]

    print("Building multi-field BM25 indices (title / store / body)...")
    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)
    print(f"Vocab sizes -> title: {len(vec_t.vocabulary_):,}, store: {len(vec_s.vocabulary_):,}, body: {len(vec_b.vocabulary_):,}")

    # Same 2,000 validation split as baseline_bm25.py
    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    val_targets = np.array([id2idx[inst["item_id"]] for inst in val_instances])

    Qt_val = encode_queries_per_review(val_instances, vec_t)
    Qs_val = encode_queries_per_review(val_instances, vec_s)
    Qb_val = encode_queries_per_review(val_instances, vec_b)

    weight_candidates = [
        (1.0, 1.0, 1.0),
        (1.5, 1.0, 1.0),
        (2.0, 1.0, 1.0),
        (2.0, 1.5, 1.0),
        (2.5, 1.5, 1.0),
        (3.0, 1.5, 1.0),
    ]
    hits_10 = {w: 0 for w in weight_candidates}
    hits_50 = {w: 0 for w in weight_candidates}
    hits_100 = {w: 0 for w in weight_candidates}

    for start in tqdm(range(0, len(val_instances), BATCH_SIZE), desc="Val Tuning"):
        end = min(start + BATCH_SIZE, len(val_instances))
        st = (Qt_val[start:end] @ Xt).toarray()
        ss = (Qs_val[start:end] @ Xs).toarray()
        sb = (Qb_val[start:end] @ Xb).toarray()
        targets = val_targets[start:end]

        for w in weight_candidates:
            wt, ws, wb = w
            scores = wt * st + ws * ss + wb * sb
            top100 = np.argpartition(-scores, kth=99, axis=1)[:, :100]
            row_ar = np.arange(end - start)[:, None]
            order = np.argsort(-scores[row_ar, top100], axis=1)
            ranked = top100[row_ar, order]

            hits_10[w] += int(np.any(ranked[:, :10] == targets[:, None], axis=1).sum())
            hits_50[w] += int(np.any(ranked[:, :50] == targets[:, None], axis=1).sum())
            hits_100[w] += int(np.any(ranked == targets[:, None], axis=1).sum())

    print("\n[Validation Results by (w_title, w_store, w_body)]")
    best_w = max(weight_candidates, key=lambda w: hits_10[w])
    for w in weight_candidates:
        mark = " <-- BEST" if w == best_w else ""
        print(
            f"  w={w}: R@10={hits_10[w]/2000:.4f} | "
            f"R@50={hits_50[w]/2000:.4f} | R@100={hits_100[w]/2000:.4f}{mark}"
        )

    # Predict test queries with best weights
    wt, ws, wb = best_w
    Qt_test = encode_queries_per_review(test_queries, vec_t)
    Qs_test = encode_queries_per_review(test_queries, vec_s)
    Qb_test = encode_queries_per_review(test_queries, vec_b)

    test_top10 = np.empty((len(test_queries), TOP_K), dtype=np.int32)
    for start in tqdm(range(0, len(test_queries), BATCH_SIZE), desc="Test Predicting"):
        end = min(start + BATCH_SIZE, len(test_queries))
        scores = (
            wt * (Qt_test[start:end] @ Xt).toarray()
            + ws * (Qs_test[start:end] @ Xs).toarray()
            + wb * (Qb_test[start:end] @ Xb).toarray()
        )
        part = np.argpartition(-scores, kth=TOP_K - 1, axis=1)[:, :TOP_K]
        row_ar = np.arange(end - start)[:, None]
        order = np.argsort(-scores[row_ar, part], axis=1)
        test_top10[start:end] = part[row_ar, order]

    SUBMISSION_PATH.parent.mkdir(exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with SUBMISSION_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(test_queries, test_top10):
            row = {"query_id": inst["query_id"]}
            for rank, idx in enumerate(preds, start=1):
                row[f"item_id_{rank}"] = catalog_ids[idx]
            writer.writerow(row)

    print(f"\nSaved submission to {SUBMISSION_PATH} using weights={best_w}")


if __name__ == "__main__":
    main()
