import csv, json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent
DATA_DIR, SUB_DIR = BASE / "data", BASE / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

TOK_RE = re.compile(r"[a-z0-9]+")
STOP = {
    "the","and","for","with","that","this","from","have","was","were","are","but",
    "not","you","your","they","them","very","just","like","one","two","get","got",
    "would","could","will","can","all","out","about","more","some","than","when",
    "what","which","there","their","its","it","is","in","on","to","of","a","an","be","as","at","by",
}

def tokenize(text):
    return [t for t in TOK_RE.findall(str(text or "").lower()) if len(t) >= 2 and t not in STOP]

def main():
    catalog = json.load((DATA_DIR / "catalog.json").open(encoding="utf-8"))
    train_gold = json.load((DATA_DIR / "train_gold.json").open(encoding="utf-8"))
    test_queries = json.load((DATA_DIR / "test_queries.json").open(encoding="utf-8"))
    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}
    n_docs = len(catalog)

    postings = defaultdict(list)
    doc_lens = np.zeros(n_docs, dtype=np.float32)
    for d_idx, item in enumerate(catalog):
        toks = (
            tokenize(item.get("title", "")) * 3
            + tokenize(item.get("store", "")) * 2
            + tokenize(item.get("features", ""))
            + tokenize(item.get("description", ""))[:120]
        )
        doc_lens[d_idx] = len(toks)
        for term, tf in Counter(toks).items():
            postings[term].append((d_idx, tf))

    avgdl, k1, b = float(doc_lens.mean()) + 1e-6, 1.5, 0.75
    idf = {t: math.log((n_docs - len(p) + 0.5) / (len(p) + 0.5) + 1.0) for t, p in postings.items()}
    postings_np = {
        t: (np.array([x[0] for x in p], dtype=np.int32), np.array([x[1] for x in p], dtype=np.float32))
        for t, p in postings.items()
    }

    def search_top10(instances):
        out = np.empty((len(instances), 10), dtype=np.int32)
        for i, inst in enumerate(instances):
            q_toks = [t for r in inst["reviews"] for t in tokenize(r.get("text", "") if isinstance(r, dict) else r)]
            scores = np.zeros(n_docs, dtype=np.float32)
            for term, qf in Counter(q_toks).items():
                if term not in postings_np:
                    continue
                d_ids, tfs = postings_np[term]
                denom = tfs + k1 * (1.0 - b + b * (doc_lens[d_ids] / avgdl))
                scores[d_ids] += idf[term] * (1.0 + math.log(qf)) * (tfs * (k1 + 1.0) / denom)
            top10 = np.argpartition(-scores, 10)[:10]
            out[i] = top10[np.argsort(-scores[top10])]
        return out

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_inst = [train_gold[i] for i in indices[:2000]]
    val_tgt = np.array([id2idx[x["item_id"]] for x in val_inst], dtype=np.int32)
    print(f"[Pure Multi-Field BM25] Val R@10 = {float(np.any(search_top10(val_inst) == val_tgt[:, None], axis=1).mean()):.4f}")

    test_top10 = search_top10(test_queries)
    with (SUB_DIR / "bm25_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        w.writeheader()
        for inst, preds in zip(test_queries, test_top10):
            row = {"query_id": inst["query_id"]}
            for r, idx in enumerate(preds, start=1):
                row[f"item_id_{r}"] = catalog_ids[int(idx)]
            w.writerow(row)

if __name__ == "__main__":
    main()
