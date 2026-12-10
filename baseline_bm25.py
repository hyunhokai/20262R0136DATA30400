import csv
import json
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

# === 1. Reproducibility ===
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submissions")
SUBMISSION_DIR.mkdir(exist_ok=True)
SUBMISSION_PATH = SUBMISSION_DIR / "bm25_baseline.csv"

TOP_K = 10
K1, B, K3 = 1.5, 0.75, 1.5
BATCH_SIZE = 500


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_item_text(item):
    # title과 store는 핵심 키워드가 많아 가중치(반복)를 살짝 줄 수도 있지만,
    # 첫 순수 베이스라인에서는 필드 그대로 깔끔하게 합침
    parts = [
        item.get("title", ""),
        item.get("store", ""),
        item.get("features", ""),
        item.get("description", ""),
    ]
    return " ".join(p for p in parts if p)


def build_query_text(instance):
    # reviews는 dict 리스트이므로 반드시 r["text"]만 추출
    texts = []
    for r in instance["reviews"]:
        if isinstance(r, dict):
            texts.append(r.get("text", ""))
        else:
            texts.append(str(r))
    return " ".join(texts)


def build_bm25_matrix(doc_texts):
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        min_df=2,
    )
    X_doc = vectorizer.fit_transform(doc_texts).astype(np.float32).tocsr()

    n_docs = X_doc.shape[0]
    doc_lens = np.asarray(X_doc.sum(axis=1)).ravel()
    avgdl = float(doc_lens.mean())

    # Okapi BM25 IDF & TF saturation
    df = np.bincount(X_doc.indices, minlength=X_doc.shape[1]).astype(np.float32)
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

    rows = np.repeat(np.arange(n_docs), np.diff(X_doc.indptr))
    norm = K1 * (1.0 - B + B * (doc_lens[rows] / avgdl))
    X_doc.data = (X_doc.data * (K1 + 1.0)) / (X_doc.data + norm)
    X_doc.data *= idf[X_doc.indices]
    return vectorizer, X_doc


def retrieve_topk(query_texts, vectorizer, X_doc_bm25, top_k=100):
    X_q = vectorizer.transform(query_texts).astype(np.float32).tocsr()
    # 긴 리뷰(5개 합산)에서 특정 단어 반복 폭주 방지 (BM25 k3 saturation)
    X_q.data = (X_q.data * (K3 + 1.0)) / (X_q.data + K3)

    n_queries = X_q.shape[0]
    top_indices = np.empty((n_queries, top_k), dtype=np.int32)
    X_doc_T = X_doc_bm25.T.tocsc()

    for start in tqdm(range(0, n_queries, BATCH_SIZE), desc="BM25 Retrieving"):
        end = min(start + BATCH_SIZE, n_queries)
        scores = (X_q[start:end] @ X_doc_T).toarray()
        part = np.argpartition(-scores, kth=top_k - 1, axis=1)[:, :top_k]
        row_arange = np.arange(end - start)[:, None]
        part_scores = scores[row_arange, part]
        order = np.argsort(-part_scores, axis=1)
        top_indices[start:end] = part[row_arange, order]

    return top_indices


def main():
    print("1. Loading datasets...")
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [item["item_id"] for item in catalog]
    catalog_id_set = set(catalog_ids)
    doc_texts = [build_item_text(item) for item in catalog]

    print("2. Building BM25 index over 50,000 catalog items...")
    vectorizer, X_doc_bm25 = build_bm25_matrix(doc_texts)
    print(f"   BM25 matrix shape: {X_doc_bm25.shape}, nnz={X_doc_bm25.nnz:,}")

    # === 3. Fixed 90/10 Train/Val Split (모든 후속 모델과 동일 기준 사용) ===
    indices = list(range(len(train_gold)))
    rng = random.Random(SEED)
    rng.shuffle(indices)
    val_indices = indices[:2000]
    val_instances = [train_gold[i] for i in val_indices]

    print("3. Evaluating on 2,000 validation queries (against all 50,000 items)...")
    val_texts = [build_query_text(inst) for inst in val_instances]
    val_top100 = retrieve_topk(val_texts, vectorizer, X_doc_bm25, top_k=100)

    for k in [10, 50, 100]:
        hits = 0
        for inst, preds in zip(val_instances, val_top100):
            pred_ids = {catalog_ids[idx] for idx in preds[:k]}
            if inst["item_id"] in pred_ids:
                hits += 1
        print(f"   [VAL] Recall@{k:3d}: {hits / len(val_instances):.4f} ({hits}/{len(val_instances)})")

    # === 4. Predict on 19,858 test queries & Save Kaggle CSV ===
    print("4. Predicting on 19,858 test queries...")
    test_texts = [build_query_text(inst) for inst in test_queries]
    test_top10 = retrieve_topk(test_texts, vectorizer, X_doc_bm25, top_k=TOP_K)

    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with SUBMISSION_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(test_queries, test_top10):
            row = {"query_id": inst["query_id"]}
            for rank, idx in enumerate(preds, start=1):
                row[f"item_id_{rank}"] = catalog_ids[idx]
            writer.writerow(row)

    # === 5. Sanity check (same assertions as dummy_baseline.ipynb) ===
    with SUBMISSION_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == fieldnames
    assert len(rows) == len(test_queries)
    assert [r["query_id"] for r in rows] == [inst["query_id"] for inst in test_queries]
    for r in rows:
        pids = [r[f"item_id_{rank}"] for rank in range(1, TOP_K + 1)]
        assert len(set(pids)) == TOP_K
        assert all(pid in catalog_id_set for pid in pids)

    print(f"\nDone! Valid submission saved to: {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
