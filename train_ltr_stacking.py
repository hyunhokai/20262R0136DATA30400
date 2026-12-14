import csv
import json
import random
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
SPEC_RE = re.compile(r"[a-z]*\d+[a-z0-9]*")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "was", "were",
    "are", "but", "not", "you", "your", "they", "them", "very", "just", "like",
    "good", "great", "nice", "love", "really", "would", "could", "will", "had",
    "has", "its", "all", "one", "out", "use", "get", "can", "more", "than",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def tokenize_set(text):
    return {t for t in TOKEN_RE.findall(str(text).lower()) if t not in STOPWORDS}


def spec_set(text):
    return set(SPEC_RE.findall(str(text).lower()))


def bigram_set(text):
    toks = [t for t in TOKEN_RE.findall(str(text).lower()) if t not in STOPWORDS]
    if len(toks) < 2:
        return set()
    return {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def rank_pct_rows(x):
    order = np.argsort(-x, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    rows = np.arange(x.shape[0])[:, None]
    ranks[rows, order] = np.arange(x.shape[1], dtype=np.float32)
    return ranks / max(1, x.shape[1] - 1)


def gap_to_top1(x):
    return x - x.max(axis=1, keepdims=True)


def gap_to_top2(x):
    top2 = np.partition(x, -2, axis=1)[:, -2:-1]
    return x - top2


def precompute_catalog_meta(catalog):
    meta = []
    for item in catalog:
        title = str(item.get("title", "") or "")
        store = str(item.get("store", "") or "").strip().lower()
        feats = str(item.get("features", "") or "")
        desc = str(item.get("description", "") or "")
        t_toks = tokenize_set(title)
        f_toks = tokenize_set(feats)
        d_toks = tokenize_set(desc)
        all_specs = spec_set(title + " " + feats)
        t_bigrams = bigram_set(title)
        meta.append({
            "store": store,
            "t_toks": t_toks,
            "f_toks": f_toks,
            "d_toks": d_toks,
            "specs": all_specs,
            "t_bigrams": t_bigrams,
            "title_len": len(title.split()),
            "feat_len": len(feats.split()),
            "desc_len": len(desc.split()),
            "has_store": 1.0 if len(store) >= 2 else 0.0,
        })
    return meta


def build_features(instances, catalog_meta, v3_npz, pool_npz, electra_npz):
    pos_in_v3 = pool_npz["pos_in_v3"]
    cand_idx = pool_npz["indices"]
    n_q, k = cand_idx.shape

    def take_v3(key):
        return np.take_along_axis(v3_npz[key], pos_in_v3, axis=1).astype(np.float32)

    el_raw = electra_npz["electra_scores"].astype(np.float32)
    mr_z = pool_npz["minilm_z"].astype(np.float32)
    mr_pres = pool_npz["minilm_present"].astype(np.float32)
    base_sc = pool_npz["base_scores"].astype(np.float32)

    c_raw = take_v3("contriever_raw")
    c_adj = take_v3("contriever_adj")
    dr_raw = take_v3("dragon_raw")
    dr_adj = take_v3("dragon_adj")
    bt = take_v3("bm25_title")
    bs = take_v3("bm25_store")
    bb = take_v3("bm25_body")
    bm = take_v3("bm25_total")

    c_hub = c_raw - c_adj
    dr_hub = dr_raw - dr_adj

    el_z = zscore_rows(el_raw)
    c_adj_z = zscore_rows(c_adj)
    dr_adj_z = zscore_rows(dr_adj)
    bm_z = zscore_rows(bm)
    base_z = zscore_rows(base_sc)

    n_items = len(catalog_meta)
    item_cnt = np.bincount(cand_idx.reshape(-1), minlength=n_items).astype(np.float32)
    item_el_sum = np.bincount(
        cand_idx.reshape(-1), weights=el_raw.reshape(-1), minlength=n_items
    ).astype(np.float32)
    item_el_mean = item_el_sum / np.maximum(item_cnt, 1.0)

    cand_rate = item_cnt[cand_idx] / float(n_q)
    el_hub_adj = el_raw - 0.5 * item_el_mean[cand_idx]
    el_hub_adj_z = zscore_rows(el_hub_adj)

    el_rk = rank_pct_rows(el_raw)
    c_rk = rank_pct_rows(c_adj)
    dr_rk = rank_pct_rows(dr_adj)
    bm_rk = rank_pct_rows(bm)
    mr_rk = rank_pct_rows(mr_z)
    base_rk = rank_pct_rows(base_sc)

    rrf_sum = (
        1.0 / (5.0 + el_rk * k)
        + 1.0 / (5.0 + c_rk * k)
        + 0.5 / (5.0 + dr_rk * k)
        + 0.5 / (5.0 + mr_rk * k)
        + 0.5 / (5.0 + bm_rk * k)
    ).astype(np.float32)

    stack_z = np.stack([el_z, c_adj_z, dr_adj_z, mr_z], axis=-1)
    model_mean_z = stack_z.mean(axis=-1)
    model_std_z = stack_z.std(axis=-1)

    lex_feats = np.zeros((n_q, k, 13), dtype=np.float32)
    for i, inst in enumerate(instances):
        rev_texts = [r.get("text", "") if isinstance(r, dict) else str(r) for r in inst["reviews"]]
        rev_lowers = [t.lower() for t in rev_texts]
        full_q = " ".join(rev_texts)
        q_toks = tokenize_set(full_q)
        q_specs = spec_set(full_q)
        q_bigrams = bigram_set(full_q)
        q_len = float(len(full_q.split()))
        ratings = [float(r["rating"]) for r in inst["reviews"] if isinstance(r, dict) and r.get("rating") is not None]
        mean_rating = float(np.mean(ratings)) if ratings else 4.0

        for j in range(k):
            m = catalog_meta[int(cand_idx[i, j])]
            store = m["store"]
            store_hits = 0.0
            if len(store) >= 3:
                store_hits = float(sum(1 for rl in rev_lowers if store in rl))
            t_inter = len(q_toks & m["t_toks"])
            f_inter = len(q_toks & m["f_toks"])
            d_inter = len(q_toks & m["d_toks"])
            sp_inter = len(q_specs & m["specs"])
            bg_inter = len(q_bigrams & m["t_bigrams"])

            t_rec = t_inter / max(1, len(m["t_toks"]))
            t_jac = t_inter / max(1, len(q_toks | m["t_toks"]))
            f_rec = f_inter / max(1, len(m["f_toks"]))
            d_rec = d_inter / max(1, len(m["d_toks"]))
            sp_rec = sp_inter / max(1, len(m["specs"]))

            lex_feats[i, j] = [
                store_hits,
                1.0 if store_hits > 0 else 0.0,
                t_rec,
                t_jac,
                f_rec,
                d_rec,
                float(sp_inter),
                sp_rec,
                float(bg_inter),
                float(m["title_len"]),
                float(m["feat_len"]),
                q_len,
                mean_rating,
            ]

    feat_list = [
        el_raw, el_z, el_hub_adj, el_hub_adj_z, gap_to_top1(el_raw), gap_to_top2(el_raw), el_rk,
        c_raw, c_adj, c_adj_z, c_hub, gap_to_top1(c_adj), c_rk,
        dr_raw, dr_adj, dr_adj_z, dr_hub, gap_to_top1(dr_adj), dr_rk,
        mr_z, mr_pres, mr_rk,
        bt, bs, bb, bm, bm_z, bm_rk,
        base_sc, base_z, base_rk,
        cand_rate, rrf_sum,
        el_z * c_adj_z, np.abs(el_z - c_adj_z), model_mean_z, model_std_z,
    ]
    feat_names = [
        "el_raw", "el_z", "el_hub_adj", "el_hub_adj_z", "el_gap1", "el_gap2", "el_rk",
        "c_raw", "c_adj", "c_adj_z", "c_hub", "c_gap1", "c_rk",
        "dr_raw", "dr_adj", "dr_adj_z", "dr_hub", "dr_gap1", "dr_rk",
        "mr_z", "mr_pres", "mr_rk",
        "bm_title", "bm_store", "bm_body", "bm_total", "bm_z", "bm_rk",
        "base_sc", "base_z", "base_rk",
        "cand_rate", "rrf_sum",
        "el_x_c", "el_diff_c", "model_mean_z", "model_std_z",
        "store_hits", "store_hit_bin", "title_rec", "title_jac", "feat_rec", "desc_rec",
        "spec_inter", "spec_rec", "title_bigram_inter", "title_len", "feat_len", "q_len", "mean_rating",
    ]
    X_core = np.stack(feat_list, axis=-1)
    X = np.concatenate([X_core, lex_feats], axis=-1)
    return X.reshape(n_q * k, -1), feat_names


def eval_r10(cand_idx, scores_2d, targets):
    order = np.argsort(-scores_2d, axis=1)
    ranked = np.take_along_axis(cand_idx, order, axis=1)
    r1 = float((ranked[:, 0] == targets).mean())
    r5 = float(np.any(ranked[:, :5] == targets[:, None], axis=1).mean())
    r10 = float(np.any(ranked[:, :10] == targets[:, None], axis=1).mean())
    return r1, r5, r10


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

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    v3_val = np.load(CACHE_DIR / "val_cand100_v3.npz")
    v3_test = np.load(CACHE_DIR / "test_cand100_v3.npz")
    pool_val = np.load(CACHE_DIR / "val_top40_pool.npz")
    pool_test = np.load(CACHE_DIR / "test_top40_pool.npz")
    el_val = np.load(CACHE_DIR / "val_rerank_electra_top40.npz")
    el_test = np.load(CACHE_DIR / "test_rerank_electra_top40.npz")

    catalog_meta = precompute_catalog_meta(catalog)
    X_val, feat_names = build_features(val_instances, catalog_meta, v3_val, pool_val, el_val)
    X_test, _ = build_features(test_queries, catalog_meta, v3_test, pool_test, el_test)

    val_cands = pool_val["indices"]
    test_cands = pool_test["indices"]
    n_val, k = val_cands.shape
    n_test = test_cands.shape[0]
    y_val = (val_cands == val_targets[:, None]).astype(np.int32).reshape(-1)
    print(f"LTR feature matrix: Val={X_val.shape}, Test={X_test.shape}, Positives in Val Top-{k}={y_val.sum()}/{n_val}")

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((n_val, k), dtype=np.float32)
    test_preds = np.zeros((n_test, k), dtype=np.float32)
    importances = np.zeros(len(feat_names), dtype=np.float64)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": SEED,
        "verbose": -1,
        "n_jobs": -1,
    }

    for fold, (tr_q, va_q) in enumerate(kf.split(np.arange(n_val)), start=1):
        tr_mask = np.repeat(np.isin(np.arange(n_val), tr_q), k)
        va_mask = np.repeat(np.isin(np.arange(n_val), va_q), k)

        dtrain = lgb.Dataset(X_val[tr_mask], label=y_val[tr_mask], group=[k] * len(tr_q), feature_name=feat_names)
        dvalid = lgb.Dataset(X_val[va_mask], label=y_val[va_mask], group=[k] * len(va_q), reference=dtrain)

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=800,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_preds[va_q] = booster.predict(X_val[va_mask]).reshape(len(va_q), k)
        test_preds += booster.predict(X_test).reshape(n_test, k) / 5.0
        importances += booster.feature_importance(importance_type="gain") / 5.0
        r1, r5, r10 = eval_r10(val_cands[va_q], oof_preds[va_q], val_targets[va_q])
        print(f"  [Fold {fold}] best_iter={booster.best_iteration} | R@1={r1:.4f} | R@5={r5:.4f} | R@10={r10:.4f}")

    oof_r1, oof_r5, oof_r10 = eval_r10(val_cands, oof_preds, val_targets)
    print(f"\n[LightGBM LambdaRank 5-Fold OOF] R@1={oof_r1:.4f} | R@5={oof_r5:.4f} | R@10={oof_r10:.4f}")

    lin_val = el_val["fused_scores"]
    lin_test = el_test["fused_scores"]
    lin_r1, lin_r5, lin_r10 = eval_r10(val_cands, lin_val, val_targets)
    print(f"[Linear ELECTRA+v3+MiniLM Val]   R@1={lin_r1:.4f} | R@5={lin_r5:.4f} | R@10={lin_r10:.4f}")

    oof_z = zscore_rows(oof_preds)
    lin_z = zscore_rows(lin_val)
    best_w_lin = 0.0
    best_blend_r10 = -1.0
    for w_lin in [0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0]:
        sc = oof_z + w_lin * lin_z
        r1, r5, r10 = eval_r10(val_cands, sc, val_targets)
        print(f"  Blend (LGBM + {w_lin:.2f}*Linear) -> R@1={r1:.4f} | R@5={r5:.4f} | R@10={r10:.4f}")
        if r10 > best_blend_r10:
            best_blend_r10 = r10
            best_w_lin = w_lin

    print(f"\nBest Final LTR Blend: w_lin={best_w_lin} (OOF Val R@10={best_blend_r10:.4f})")

    print("\n[Top-15 Feature Importances (Gain)]")
    top_f = np.argsort(-importances)[:15]
    for rank, fi in enumerate(top_f, start=1):
        print(f"  {rank:2d}. {feat_names[fi]:20s} : {importances[fi]:.1f}")

    lgbm_top10 = np.take_along_axis(test_cands, np.argsort(-test_preds, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "ltr_lgbm_pure.csv", test_queries, lgbm_top10, catalog_ids)

    final_sc = zscore_rows(test_preds) + best_w_lin * zscore_rows(lin_test)
    final_top10 = np.take_along_axis(test_cands, np.argsort(-final_sc, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "ltr_lgbm_final.csv", test_queries, final_top10, catalog_ids)


if __name__ == "__main__":
    main()
