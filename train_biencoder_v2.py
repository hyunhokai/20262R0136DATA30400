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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
SUB_DIR = BASE / "submissions"
CACHE_DIR = BASE / "cache"
INIT_CKPT = BASE / "checkpoints" / "biencoder_v1"
SAVE_CKPT = BASE / "checkpoints" / "biencoder_v2"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SAVE_CKPT.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 4
BATCH_SIZE = 32
NUM_HARD_NEGS = 3
LR = 1.5e-5
TEMP = 0.05
Q_MAX_LEN = 384
D_MAX_LEN = 256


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


def format_query(instance, words_per_review=80):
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


class HardNegDataset(Dataset):
    def __init__(self, queries, pos_ids, hard_negs, item_texts, num_negs=3):
        self.queries = queries
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.item_texts = item_texts
        self.num_negs = num_negs

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        pool = self.hard_negs[idx]
        top_pick = [int(pool[random.randint(0, 7)])]
        rest = [int(x) for x in pool[8:] if int(x) != top_pick[0]]
        extra = random.sample(rest, self.num_negs - 1)
        neg_ids = top_pick + extra
        pos_id = int(self.pos_ids[idx])
        return (
            self.queries[idx],
            self.item_texts[pos_id],
            pos_id,
            [self.item_texts[n] for n in neg_ids],
            neg_ids,
        )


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
        hub[start:end] = torch.topk(sims, k=min(k, n_q), dim=0).values.mean(dim=0).cpu().numpy()
    return hub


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


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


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

    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v1.npy")

    tokenizer = AutoTokenizer.from_pretrained(INIT_CKPT)
    model = AutoModel.from_pretrained(INIT_CKPT).to(DEVICE)

    def collate_fn(batch):
        qs, pos_txts, pos_ids, neg_txts_list, neg_ids_list = zip(*batch)
        flat_negs = [t for sub in neg_txts_list for t in sub]
        flat_neg_ids = [nid for sub in neg_ids_list for nid in sub]
        all_docs = list(pos_txts) + flat_negs
        all_doc_ids = torch.tensor(list(pos_ids) + flat_neg_ids, dtype=torch.long)
        pos_id_t = torch.tensor(list(pos_ids), dtype=torch.long)

        q_enc = tokenizer(
            list(qs), padding=True, truncation=True, max_length=Q_MAX_LEN, return_tensors="pt"
        )
        d_enc = tokenizer(
            all_docs, padding=True, truncation=True, max_length=D_MAX_LEN, return_tensors="pt"
        )
        return q_enc, d_enc, pos_id_t, all_doc_ids

    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(
        HardNegDataset(train_q, train_pos_ids, hard_negs, item_texts, num_negs=NUM_HARD_NEGS),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
        generator=g,
        num_workers=2,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    best_r10 = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for q_enc, d_enc, pos_ids, all_doc_ids in tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            pos_ids = pos_ids.to(DEVICE, non_blocking=True)
            all_doc_ids = all_doc_ids.to(DEVICE, non_blocking=True)

            bsz = pos_ids.size(0)
            ar = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vec = F.normalize(mean_pool(model(**q_enc).last_hidden_state, q_enc["attention_mask"]), p=2, dim=-1)
                d_vec = F.normalize(mean_pool(model(**d_enc).last_hidden_state, d_enc["attention_mask"]), p=2, dim=-1)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                same_item = pos_ids.unsqueeze(1) == all_doc_ids.unsqueeze(0)
                same_item[ar, ar] = False
                logits = logits.masked_fill(same_item, -1e4)
                loss_q2d = F.cross_entropy(logits, ar)
                loss_d2q = F.cross_entropy(logits[:, :bsz].T, ar)
                loss = 0.8 * loss_q2d + 0.2 * loss_d2q

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_texts(model, tokenizer, item_texts, D_MAX_LEN)
        val_emb = encode_texts(model, tokenizer, val_q, Q_MAX_LEN)
        val_top100 = search_topk(val_emb, doc_emb, top_k=100)

        r10 = np.any(val_top100[:, :10] == val_targets[:, None], axis=1).mean()
        r50 = np.any(val_top100[:, :50] == val_targets[:, None], axis=1).mean()
        r100 = np.any(val_top100 == val_targets[:, None], axis=1).mean()
        print(
            f"[Epoch {epoch}] loss={total_loss/len(loader):.4f} | "
            f"R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )

        if r10 > best_r10:
            best_r10 = r10
            model.save_pretrained(SAVE_CKPT)
            tokenizer.save_pretrained(SAVE_CKPT)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    best_model = AutoModel.from_pretrained(SAVE_CKPT).to(DEVICE)
    doc_emb = encode_texts(best_model, tokenizer, item_texts, D_MAX_LEN)
    val_emb = encode_texts(best_model, tokenizer, val_q, Q_MAX_LEN)
    train_emb = encode_texts(best_model, tokenizer, train_q, Q_MAX_LEN)
    test_q = [format_query(x) for x in test_queries]
    test_emb = encode_texts(best_model, tokenizer, test_q, Q_MAX_LEN)

    test_top10_dense = search_topk(test_emb, doc_emb, top_k=10)
    write_submission(SUB_DIR / "biencoder_v2.csv", test_queries, test_top10_dense, catalog_ids)

    titles = [x.get("title", "") for x in catalog]
    stores = [x.get("store", "") for x in catalog]
    bodies = [f"{x.get('features', '')} {x.get('description', '')}".strip() for x in catalog]
    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)

    val_hub = compute_doc_hubness(val_emb, doc_emb)
    test_hub = compute_doc_hubness(test_emb, doc_emb)
    train_hub = compute_doc_hubness(train_emb, doc_emb)

    Qt_val = encode_bm25_queries(val_instances, vec_t)
    Qs_val = encode_bm25_queries(val_instances, vec_s)
    Qb_val = encode_bm25_queries(val_instances, vec_b)

    doc_gpu = doc_emb.to(DEVICE)
    dense_val_list, bm25_val_list = [], []
    bs = 400
    for start in range(0, len(val_instances), bs):
        end = min(start + bs, len(val_instances))
        q = val_emb[start:end].to(DEVICE)
        dense_val_list.append(torch.matmul(q, doc_gpu.T).cpu().numpy())
        bm25_val_list.append(
            2.0 * (Qt_val[start:end] @ Xt).toarray()
            + 1.5 * (Qs_val[start:end] @ Xs).toarray()
            + 1.0 * (Qb_val[start:end] @ Xb).toarray()
        )
    dense_val = np.concatenate(dense_val_list, axis=0)
    bm25_val = np.concatenate(bm25_val_list, axis=0)
    bm25_val_z = zscore_rows(bm25_val)

    best_cfg = (0.0, 0.0)
    best_hyb_r10 = -1.0
    print("\n[Val Bi-Encoder v2 + BM25 + Hubness Grid]")
    for beta in [0.0, 0.3, 0.5, 0.7]:
        adj_d = zscore_rows(dense_val - beta * val_hub[None, :])
        for alpha in [0.0, 0.10, 0.20, 0.30]:
            comb = adj_d + alpha * bm25_val_z
            top100 = np.argpartition(-comb, kth=99, axis=1)[:, :100]
            row_ar = np.arange(len(val_instances))[:, None]
            ranked = top100[row_ar, np.argsort(-comb[row_ar, top100], axis=1)]
            r10 = np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean()
            r50 = np.any(ranked[:, :50] == val_targets[:, None], axis=1).mean()
            r100 = np.any(ranked == val_targets[:, None], axis=1).mean()
            print(f"  beta={beta:.1f}, alpha={alpha:.2f} -> R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
            if r10 > best_hyb_r10:
                best_hyb_r10 = r10
                best_cfg = (beta, alpha)

    best_beta, best_alpha = best_cfg
    print(f"Best Hybrid v2 config: beta={best_beta}, alpha={best_alpha} (Val R@10={best_hyb_r10:.4f})")

    val_comb = zscore_rows(dense_val - best_beta * val_hub[None, :]) + best_alpha * bm25_val_z
    val_top100 = np.argpartition(-val_comb, kth=99, axis=1)[:, :100]
    row_ar = np.arange(len(val_instances))[:, None]
    val_top100 = val_top100[row_ar, np.argsort(-val_comb[row_ar, val_top100], axis=1)]
    np.savez_compressed(
        CACHE_DIR / "val_cand100.npz",
        indices=val_top100.astype(np.int32),
        dense_scores=dense_val[row_ar, val_top100].astype(np.float32),
        bm25_scores=bm25_val[row_ar, val_top100].astype(np.float32),
        hybrid_scores=val_comb[row_ar, val_top100].astype(np.float32),
    )
    del dense_val, bm25_val, bm25_val_z, val_comb

    Qt_test = encode_bm25_queries(test_queries, vec_t)
    Qs_test = encode_bm25_queries(test_queries, vec_s)
    Qb_test = encode_bm25_queries(test_queries, vec_b)

    test_top100 = np.empty((len(test_queries), 100), dtype=np.int32)
    test_d100 = np.empty((len(test_queries), 100), dtype=np.float32)
    test_b100 = np.empty((len(test_queries), 100), dtype=np.float32)
    test_h100 = np.empty((len(test_queries), 100), dtype=np.float32)
    for start in tqdm(range(0, len(test_queries), bs), desc="Test Hybrid v2"):
        end = min(start + bs, len(test_queries))
        q = test_emb[start:end].to(DEVICE)
        d_sc = torch.matmul(q, doc_gpu.T).cpu().numpy()
        b_sc = (
            2.0 * (Qt_test[start:end] @ Xt).toarray()
            + 1.5 * (Qs_test[start:end] @ Xs).toarray()
            + 1.0 * (Qb_test[start:end] @ Xb).toarray()
        )
        comb = zscore_rows(d_sc - best_beta * test_hub[None, :]) + best_alpha * zscore_rows(b_sc)
        part = np.argpartition(-comb, kth=99, axis=1)[:, :100]
        rar = np.arange(end - start)[:, None]
        part = part[rar, np.argsort(-comb[rar, part], axis=1)]
        test_top100[start:end] = part
        test_d100[start:end] = d_sc[rar, part]
        test_b100[start:end] = b_sc[rar, part]
        test_h100[start:end] = comb[rar, part]

    write_submission(SUB_DIR / "hybrid_v2.csv", test_queries, test_top100[:, :10], catalog_ids)
    np.savez_compressed(
        CACHE_DIR / "test_cand100.npz",
        indices=test_top100,
        dense_scores=test_d100,
        bm25_scores=test_b100,
        hybrid_scores=test_h100,
    )

    Qt_tr = encode_bm25_queries(train_instances, vec_t)
    Qs_tr = encode_bm25_queries(train_instances, vec_s)
    Qb_tr = encode_bm25_queries(train_instances, vec_b)

    tr_negs = np.empty((len(train_instances), 40), dtype=np.int32)
    for start in tqdm(range(0, len(train_instances), bs), desc="Caching Train Cand40"):
        end = min(start + bs, len(train_instances))
        q = train_emb[start:end].to(DEVICE)
        d_sc = torch.matmul(q, doc_gpu.T).cpu().numpy()
        b_sc = (
            2.0 * (Qt_tr[start:end] @ Xt).toarray()
            + 1.5 * (Qs_tr[start:end] @ Xs).toarray()
            + 1.0 * (Qb_tr[start:end] @ Xb).toarray()
        )
        comb = zscore_rows(d_sc - best_beta * train_hub[None, :]) + best_alpha * zscore_rows(b_sc)
        part = np.argpartition(-comb, kth=44, axis=1)[:, :45]
        rar = np.arange(end - start)[:, None]
        part = part[rar, np.argsort(-comb[rar, part], axis=1)]
        for i in range(end - start):
            tgt = int(train_pos_ids[start + i])
            negs = [int(x) for x in part[i] if int(x) != tgt][:40]
            tr_negs[start + i] = negs

    np.save(CACHE_DIR / "train_hard_negs_v2.npy", tr_negs)
    print(f"Cached candidates for reranker in {CACHE_DIR}")


if __name__ == "__main__":
    main()
