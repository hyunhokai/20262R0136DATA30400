import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
W_ATTN = 0.55
LSE_GAMMA = 5.0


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


def encode_bm25_queries(instances, vec, k3=1.2):
    flat_reviews = []
    row_idx = []
    for qi, inst in enumerate(instances):
        for r in inst["reviews"]:
            flat_reviews.append(r["text"] if isinstance(r, dict) else str(r))
            row_idx.append(qi)
    X_rev = vec.transform(flat_reviews).astype(np.float32).tocsr()
    X_rev.data = (X_rev.data * (k3 + 1.0)) / (X_rev.data + k3)
    n_q = len(instances)
    n_r = len(flat_reviews)
    agg = sp.csr_matrix(
        (np.ones(n_r, dtype=np.float32), (np.asarray(row_idx, dtype=np.int32), np.arange(n_r, dtype=np.int32))),
        shape=(n_q, n_r),
    )
    return (agg @ X_rev).tocsr()


def zscore_torch(x):
    mu = x.mean(dim=1, keepdim=True)
    sd = x.std(dim=1, keepdim=True) + 1e-6
    return (x - mu) / sd


def zscore_np(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


@torch.inference_mode()
def compute_mr_scores_chunk(q_chunk, rev_chunk, val_chunk, doc_gpu):
    q_g = q_chunk.to(DEVICE, dtype=torch.float32, non_blocking=True)
    r_g = rev_chunk.to(DEVICE, dtype=torch.float32, non_blocking=True)
    v_g = val_chunk.to(DEVICE, dtype=torch.float32, non_blocking=True)
    bsz, n_rev, dim = r_g.shape
    s_attn = torch.matmul(q_g, doc_gpu.T)
    s_rev = torch.matmul(r_g.reshape(bsz * n_rev, dim), doc_gpu.T).view(bsz, n_rev, -1)
    s_rev = s_rev.masked_fill((v_g <= 0.0).unsqueeze(-1), -1e4)
    cnt = v_g.sum(dim=1, keepdim=True).clamp(min=1.0)
    s_lse = (torch.logsumexp(s_rev * LSE_GAMMA, dim=1) - torch.log(cnt)) / LSE_GAMMA
    return W_ATTN * s_attn + (1.0 - W_ATTN) * s_lse


@torch.inference_mode()
def capped_sinkhorn_chunked(S_mat, tau, col_cap=1.0, n_iters=20, r_chunk=1024, c_chunk=2048):
    n_q, n_d = S_mat.shape
    inv_tau = 1.0 / tau
    log_cap = float(np.log(col_cap))
    u = torch.zeros(n_q, device=S_mat.device, dtype=torch.float32)
    v = torch.zeros(n_d, device=S_mat.device, dtype=torch.float32)
    for _ in range(n_iters):
        for r0 in range(0, n_q, r_chunk):
            r1 = min(r0 + r_chunk, n_q)
            blk = S_mat[r0:r1].float() * inv_tau + v.unsqueeze(0)
            u[r0:r1] = -torch.logsumexp(blk, dim=1)
        for c0 in range(0, n_d, c_chunk):
            c1 = min(c0 + c_chunk, n_d)
            blk = S_mat[:, c0:c1].float() * inv_tau + u.unsqueeze(1)
            col_lse = torch.logsumexp(blk, dim=0)
            v[c0:c1] = -torch.clamp(col_lse - log_cap, min=0.0)
    return u, v


@torch.inference_mode()
def dual_softmax_col_bias(S_mat, tau, c_chunk=2048):
    n_d = S_mat.shape[1]
    inv_tau = 1.0 / tau
    col_lse = torch.empty(n_d, device=S_mat.device, dtype=torch.float32)
    for c0 in range(0, n_d, c_chunk):
        c1 = min(c0 + c_chunk, n_d)
        col_lse[c0:c1] = torch.logsumexp(S_mat[:, c0:c1].float() * inv_tau, dim=0)
    return -col_lse


@torch.inference_mode()
def topk_hub_bias(S_mat, ratio=0.005, c_chunk=2048):
    n_q, n_d = S_mat.shape
    k = max(5, int(n_q * ratio))
    hub = torch.empty(n_d, device=S_mat.device, dtype=torch.float32)
    for c0 in range(0, n_d, c_chunk):
        c1 = min(c0 + c_chunk, n_d)
        hub[c0:c1] = torch.topk(S_mat[:, c0:c1].float(), k=k, dim=0).values.mean(dim=0)
    return hub


@torch.inference_mode()
def extract_topk_with_col_bias(S_mat, col_bias, scale=1.0, top_k=100, row_slice=None, bs=512):
    start_all, end_all = (0, S_mat.shape[0]) if row_slice is None else row_slice
    n_rows = end_all - start_all
    idx_out = np.empty((n_rows, top_k), dtype=np.int32)
    sc_out = np.empty((n_rows, top_k), dtype=np.float32)
    for off in range(0, n_rows, bs):
        r0 = start_all + off
        r1 = min(start_all + off + bs, end_all)
        blk = S_mat[r0:r1].float() * scale + col_bias.unsqueeze(0)
        vals, idx = torch.topk(blk, k=top_k, dim=1)
        idx_out[off : off + (r1 - r0)] = idx.cpu().numpy()
        sc_out[off : off + (r1 - r0)] = vals.cpu().numpy()
    return idx_out, sc_out


def eval_recall_np(top100, targets):
    r1 = float((top100[:, 0] == targets).mean())
    r5 = float(np.any(top100[:, :5] == targets[:, None], axis=1).mean())
    r10 = float(np.any(top100[:, :10] == targets[:, None], axis=1).mean())
    r25 = float(np.any(top100[:, :25] == targets[:, None], axis=1).mean())
    r50 = float(np.any(top100[:, :50] == targets[:, None], axis=1).mean())
    r100 = float(np.any(top100 == targets[:, None], axis=1).mean())
    return r1, r5, r10, r25, r50, r100


def align_scores(target_idx, src_idx, src_scores):
    src_z = zscore_np(src_scores)
    n_q, k = target_idx.shape
    out = np.full((n_q, k), -1.0, dtype=np.float32)
    matched = 0
    for i in range(n_q):
        mp = dict(zip(src_idx[i].tolist(), src_z[i].tolist()))
        vals = []
        for j, d in enumerate(target_idx[i].tolist()):
            if d in mp:
                out[i, j] = mp[d]
                vals.append(mp[d])
                matched += 1
        if vals:
            fill = float(np.percentile(vals, 15))
            for j, d in enumerate(target_idx[i].tolist()):
                if d not in mp:
                    out[i, j] = fill
    return out, matched / float(n_q * k)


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

    print("=" * 70)
    print("[PART 1] DATA & STRUCTURAL DIAGNOSIS")
    print("=" * 70)
    print(f"Counts -> catalog: {len(catalog)}, train_gold: {len(train_gold)}, test_queries: {len(test_queries)}")
    all_cat_keys = sorted({k for item in catalog for k in item.keys()})
    print("catalog.json ALL keys:", all_cat_keys)
    for k in all_cat_keys:
        non_empty = sum(1 for item in catalog if item.get(k) not in (None, "", [], {}))
        sample_v = str(catalog[0].get(k))[:120]
        print(f"  - {k:18s}: non-empty={non_empty:5d}/{len(catalog)} | sample={sample_v}")

    print("train_gold[0] keys:", list(train_gold[0].keys()))
    print("test_queries[0] keys:", list(test_queries[0].keys()))

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}
    train_gold_set = {id2idx[x["item_id"]] for x in train_gold}

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    train_18k_set = {id2idx[train_gold[i]["item_id"]] for i in indices[2000:]}
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    all_instances = val_instances + test_queries
    n_val = len(val_instances)
    n_test = len(test_queries)
    n_all = len(all_instances)
    n_docs = len(catalog)

    print("\nBuilding Multi-field BM25...")
    titles = [x.get("title", "") for x in catalog]
    stores = [x.get("store", "") for x in catalog]
    bodies = [f"{x.get('features', '')} {x.get('description', '')}".strip() for x in catalog]
    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)

    Qt_all = encode_bm25_queries(all_instances, vec_t)
    Qs_all = encode_bm25_queries(all_instances, vec_s)
    Qb_all = encode_bm25_queries(all_instances, vec_b)

    mr = np.load(CACHE_DIR / "multirev_roberta_embs.npz")
    ct = np.load(CACHE_DIR / "contriever_v2_embs.npz")

    mr_doc_gpu = torch.from_numpy(mr["doc_emb"]).to(DEVICE, dtype=torch.float32)
    c_doc_gpu = torch.from_numpy(ct["doc_emb"]).to(DEVICE, dtype=torch.float32)

    mr_q_all = torch.from_numpy(np.concatenate([mr["val_q_emb"], mr["test_q_emb"]], axis=0))
    mr_r_all = torch.from_numpy(np.concatenate([mr["val_rev_emb"], mr["test_rev_emb"]], axis=0))
    mr_v_all = torch.from_numpy(np.concatenate([mr["val_valid"], mr["test_valid"]], axis=0))
    c_q_all = torch.from_numpy(np.concatenate([ct["val_q_emb"], ct["test_q_emb"]], axis=0))

    print(f"\nAllocating full ({n_all} x {n_docs}) combined similarity matrix in GPU VRAM (fp16)...")
    S_all = torch.empty((n_all, n_docs), dtype=torch.float16, device=DEVICE)

    bm_top1_all = np.empty(n_all, dtype=np.int32)
    c_top1_all = np.empty(n_all, dtype=np.int32)
    mr_top1_all = np.empty(n_all, dtype=np.int32)

    W_MR, W_C, W_BM = 0.35, 0.65, 0.08
    bs = 256
    for start in tqdm(range(0, n_all, bs), desc="Building S_all (MR + Contriever + BM25)"):
        end = min(start + bs, n_all)
        mr_sc = compute_mr_scores_chunk(mr_q_all[start:end], mr_r_all[start:end], mr_v_all[start:end], mr_doc_gpu)
        c_sc = torch.matmul(c_q_all[start:end].to(DEVICE, dtype=torch.float32), c_doc_gpu.T)
        bm_np = (
            2.0 * (Qt_all[start:end] @ Xt).toarray()
            + 1.5 * (Qs_all[start:end] @ Xs).toarray()
            + 1.0 * (Qb_all[start:end] @ Xb).toarray()
        )
        bm_sc = torch.from_numpy(bm_np).to(DEVICE, dtype=torch.float32)

        bm_top1_all[start:end] = bm_sc.argmax(dim=1).cpu().numpy()
        c_top1_all[start:end] = c_sc.argmax(dim=1).cpu().numpy()
        mr_top1_all[start:end] = mr_sc.argmax(dim=1).cpu().numpy()

        comb = W_MR * zscore_torch(mr_sc) + W_C * zscore_torch(c_sc) + W_BM * zscore_torch(bm_sc)
        S_all[start:end] = comb.half()

    del mr_doc_gpu, c_doc_gpu, mr_q_all, mr_r_all, mr_v_all, c_q_all
    torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("[UNBIASED TRAIN/TEST DISJOINTNESS CHECK]")
    print("(Baseline uniform expectation: 18k/50k = 36.0% for Val, 20k/50k = 40.0% for Test)")
    print("=" * 70)
    for name, arr in [("BM25 (Zero-shot, Unbiased)", bm_top1_all), ("Contriever v2", c_top1_all), ("Multi-Review RoBERTa", mr_top1_all)]:
        val_in_tr18 = np.mean([x in train_18k_set for x in arr[:n_val]]) * 100
        test_in_tr20 = np.mean([x in train_gold_set for x in arr[n_val:]]) * 100
        test_uniq = len(set(arr[n_val:].tolist()))
        print(f"  {name:28s} | Val Top-1 in Train18k: {val_in_tr18:5.1f}% | Test Top-1 in Train20k: {test_in_tr20:5.1f}% | Test Unique Top-1: {test_uniq}/{n_test}")

    print("\n" + "=" * 70)
    print("[PART 2] GLOBAL 1:1 MATCHING ON FULL (21,858 x 50,000) TRANSDUCTIVE MATRIX")
    print("=" * 70)
    zero_bias = torch.zeros(n_docs, device=DEVICE, dtype=torch.float32)
    raw_idx, _ = extract_topk_with_col_bias(S_all, zero_bias, scale=1.0, top_k=100, row_slice=(0, n_val))
    r1, r5, r10, r25, r50, r100 = eval_recall_np(raw_idx, val_targets)
    print(f"  [0] Raw Combined (No Post)            -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")

    hub = topk_hub_bias(S_all, ratio=0.005)
    for beta in [0.5, 0.7, 0.9]:
        h_idx, _ = extract_topk_with_col_bias(S_all, -beta * hub, scale=1.0, top_k=100, row_slice=(0, n_val))
        r1, r5, r10, r25, r50, r100 = eval_recall_np(h_idx, val_targets)
        print(f"  [1] Top-k Hubness (beta={beta:.1f})          -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")

    best_cfg = ("hub", 0.7, 1.0)
    best_r10 = -1.0
    best_val_bias = -0.7 * hub
    best_val_scale = 1.0

    for tau in [0.25, 0.35, 0.50, 0.70]:
        col_b = dual_softmax_col_bias(S_all, tau=tau)
        d_idx, _ = extract_topk_with_col_bias(S_all, col_b, scale=1.0 / tau, top_k=100, row_slice=(0, n_val))
        r1, r5, r10, r25, r50, r100 = eval_recall_np(d_idx, val_targets)
        print(f"  [2] Dual-Softmax (tau={tau:.2f})           -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
        if r10 > best_r10:
            best_r10 = r10
            best_cfg = ("dsl", tau, 1.0)
            best_val_bias = col_b.clone()
            best_val_scale = 1.0 / tau

    for cap in [1.0, 1.5]:
        for tau in [0.25, 0.35, 0.50, 0.70]:
            _, v_bias = capped_sinkhorn_chunked(S_all, tau=tau, col_cap=cap, n_iters=20)
            s_idx, _ = extract_topk_with_col_bias(S_all, v_bias, scale=1.0 / tau, top_k=100, row_slice=(0, n_val))
            r1, r5, r10, r25, r50, r100 = eval_recall_np(s_idx, val_targets)
            print(f"  [3] Capped Sinkhorn (cap={cap:.1f}, tau={tau:.2f}) -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
            if r10 > best_r10:
                best_r10 = r10
                best_cfg = ("sinkhorn", tau, cap)
                best_val_bias = v_bias.clone()
                best_val_scale = 1.0 / tau

    print(f"\n>>> Best Global Matching Method: {best_cfg} -> Val R@10={best_r10:.4f}")

    val_top100, val_sc100 = extract_topk_with_col_bias(
        S_all, best_val_bias, scale=best_val_scale, top_k=100, row_slice=(0, n_val)
    )

    S_test = S_all[n_val:]
    m_type, m_tau, m_cap = best_cfg
    if m_type == "sinkhorn":
        _, test_bias = capped_sinkhorn_chunked(S_test, tau=m_tau, col_cap=m_cap, n_iters=20)
        test_scale = 1.0 / m_tau
    elif m_type == "dsl":
        test_bias = dual_softmax_col_bias(S_test, tau=m_tau)
        test_scale = 1.0 / m_tau
    else:
        test_bias = -m_tau * topk_hub_bias(S_test, ratio=0.005)
        test_scale = 1.0

    test_top100, test_sc100 = extract_topk_with_col_bias(
        S_test, test_bias, scale=test_scale, top_k=100, row_slice=None
    )
    print(f"Test Unique Top-1 after Global Matching: {len(set(test_top100[:, 0].tolist()))}/{n_test}")

    write_submission(SUB_DIR / "stage1_sinkhorn_v4.csv", test_queries, test_top100[:, :10], catalog_ids)
    np.savez_compressed(CACHE_DIR / "val_cand100_v4_sinkhorn.npz", indices=val_top100, scores=val_sc100)
    np.savez_compressed(CACHE_DIR / "test_cand100_v4_sinkhorn.npz", indices=test_top100, scores=test_sc100)

    print("\n" + "=" * 70)
    print("[PART 3] IMMEDIATE BLEND: v4 GLOBAL MATCHING + CACHED ELECTRA & MINILM")
    print("=" * 70)
    el_val = np.load(CACHE_DIR / "val_rerank_electra_top40.npz")
    el_test = np.load(CACHE_DIR / "test_rerank_electra_top40.npz")
    mr_val = np.load(CACHE_DIR / "val_rerank_minilm.npz")
    mr_test = np.load(CACHE_DIR / "test_rerank_minilm.npz")

    v_s1_z = zscore_np(val_sc100)
    v_el_z, v_el_ov = align_scores(val_top100, el_val["indices"], el_val["electra_scores"])
    v_ml_z, v_ml_ov = align_scores(val_top100, mr_val["indices"], mr_val["rerank_scores"])
    print(f"Val overlap -> ELECTRA(top40): {v_el_ov*100:.1f}%, MiniLM(top100): {v_ml_ov*100:.1f}%")

    best_blend = (-1.0, (0.0, 0.0))
    for w_el in [0.0, 0.15, 0.25, 0.35, 0.50]:
        for w_ml in [0.0, 0.10, 0.20, 0.30]:
            sc = v_s1_z + w_el * v_el_z + w_ml * v_ml_z
            ranked = np.take_along_axis(val_top100, np.argsort(-sc, axis=1), axis=1)
            r1, r5, r10, r25, r50, r100 = eval_recall_np(ranked, val_targets)
            if r10 > best_blend[0]:
                best_blend = (r10, (w_el, w_ml))
                print(f"  * w_el={w_el:.2f}, w_ml={w_ml:.2f} -> R@1={r1:.4f} | R@5={r5:.4f} | R@10={r10:.4f}")

    w_el_b, w_ml_b = best_blend[1]
    print(f"Best Immediate Blend: w_el={w_el_b}, w_ml={w_ml_b} -> Val R@10={best_blend[0]:.4f}")

    t_s1_z = zscore_np(test_sc100)
    t_el_z, t_el_ov = align_scores(test_top100, el_test["indices"], el_test["electra_scores"])
    t_ml_z, t_ml_ov = align_scores(test_top100, mr_test["indices"], mr_test["rerank_scores"])
    print(f"Test overlap -> ELECTRA(top40): {t_el_ov*100:.1f}%, MiniLM(top100): {t_ml_ov*100:.1f}%")

    t_sc = t_s1_z + w_el_b * t_el_z + w_ml_b * t_ml_z
    t_top10 = np.take_along_axis(test_top100, np.argsort(-t_sc, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "sinkhorn_v4_electra_minilm.csv", test_queries, t_top10, catalog_ids)


if __name__ == "__main__":
    main()
