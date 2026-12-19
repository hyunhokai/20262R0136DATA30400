import csv
import datetime
import json
import os
import random
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
FIG_DIR = BASE / "report_figures"
SUB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 50
HTML_RE = re.compile(r"<[^>]+>|https?://\S+|\[\[VIDEOID:[^\]]+\]\]")
TOK_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MODEL_CODE_RE = re.compile(r"\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z0-9-]{3,16}\b")
YEAR_RE = re.compile(r"\b(199[5-9]|20[0-2]\d)\b")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "was", "were",
    "are", "but", "not", "you", "your", "they", "them", "very", "just", "like",
    "great", "good", "love", "nice", "really", "well", "use", "used", "using",
    "one", "two", "get", "got", "would", "could", "will", "can", "all", "out",
    "about", "more", "some", "than", "when", "what", "which", "there", "their",
    "product", "item", "amazon", "bought", "buy", "price", "quality", "work",
    "works", "worked", "perfect", "best", "little", "much", "also", "only",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(s):
    if not s:
        return ""
    s = HTML_RE.sub(" ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def parse_review_year(r):
    if not isinstance(r, dict):
        return np.nan
    for key in ("timestamp", "date", "review_time", "reviewTime", "unixReviewTime", "time", "created_at"):
        val = r.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, (int, float)) or (isinstance(val, str) and val.strip().isdigit()):
            ts = float(val)
            if ts > 1e14:
                ts /= 1e6
            elif ts > 1e11:
                ts /= 1000.0
            if 6e8 <= ts <= 2.5e9:
                dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
                return dt.year + (dt.timetuple().tm_yday - 1) / 365.25
        s = str(val).strip()
        m = re.search(r"((?:19|20)\d{2})[-/.\s](\d{1,2})", s)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            if 1 <= mo <= 12:
                return y + (mo - 0.5) / 12.0
        m2 = re.search(r"((?:19|20)\d{2})", s)
        if m2:
            return float(m2.group(1)) + 0.5
    return np.nan


def extract_review_meta_matrix(reviews, fixed_n=5):
    rows = []
    for r in reviews:
        if isinstance(r, dict):
            yr = parse_review_year(r)
            hv = float(r.get("helpful_vote", 0) or 0)
            rt = float(r.get("rating", 4.0) if r.get("rating") is not None else 4.0)
            vp = 1.0 if r.get("verified_purchase") in (True, 1, "True", "true", "1") else 0.0
            txt = str(r.get("text", "") or "")
        else:
            yr, hv, rt, vp, txt = np.nan, 0.0, 4.0, 1.0, str(r or "")
        rows.append([
            yr if np.isfinite(yr) else 2019.0,
            np.log1p(max(0.0, hv)),
            rt,
            vp,
            np.log1p(len(txt.split())),
        ])
    if not rows:
        rows = [[2019.0, 0.0, 4.0, 1.0, 2.5]]
    while len(rows) < fixed_n:
        rows.append(rows[len(rows) % len(rows)])
    return np.array(rows[:fixed_n], dtype=np.float32)


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return ((x - mu) / sd).astype(np.float32)


def rank_pct_rows(x):
    n_q, k = x.shape
    order = np.argsort(-x, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    row_idx = np.arange(n_q)[:, None]
    ranks[row_idx, order] = np.arange(k, dtype=np.float32)[None, :] / max(k - 1, 1)
    return ranks


def gap_from_max_rows(x):
    return (x - x.max(axis=1, keepdims=True)).astype(np.float32)


def gap_from_second_rows(x):
    part = np.partition(x, -2, axis=1)
    top1 = part[:, -1:]
    top2 = part[:, -2:-1]
    ref = np.where(x >= top1 - 1e-9, top2, top1)
    return (x - ref).astype(np.float32)


def eval_recall(cand_indices, scores, targets, ks=(1, 5, 10, 20)):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_indices, order, axis=1)
    res = {}
    for k in ks:
        kk = min(k, ranked.shape[1])
        res[k] = float(np.any(ranked[:, :kk] == targets[:, None], axis=1).mean())
    return res, ranked


def align_scores_with_mask(target_idx, src_idx, src_scores):
    src_z = zscore_rows(src_scores)
    n_q, k = target_idx.shape
    out_raw = np.full((n_q, k), np.nan, dtype=np.float32)
    out_z = np.full((n_q, k), -1.2, dtype=np.float32)
    present = np.zeros((n_q, k), dtype=np.float32)
    for i in range(n_q):
        mp_r = dict(zip(src_idx[i].tolist(), src_scores[i].tolist()))
        mp_z = dict(zip(src_idx[i].tolist(), src_z[i].tolist()))
        vals_r, vals_z = [], []
        for j, d in enumerate(target_idx[i].tolist()):
            if d in mp_z:
                out_raw[i, j] = mp_r[d]
                out_z[i, j] = mp_z[d]
                present[i, j] = 1.0
                vals_r.append(mp_r[d])
                vals_z.append(mp_z[d])
        fill_r = float(np.percentile(vals_r, 15)) if vals_r else 0.0
        fill_z = float(np.percentile(vals_z, 15)) if vals_z else -1.2
        for j in range(k):
            if present[i, j] == 0.0:
                out_raw[i, j] = fill_r
                out_z[i, j] = fill_z
    return out_raw, out_z, present


def compute_dense_cand_scores(q_emb, doc_emb, cand_idx):
    q_n = q_emb.astype(np.float32)
    d_n = doc_emb.astype(np.float32)
    q_n = q_n / (np.linalg.norm(q_n, axis=1, keepdims=True) + 1e-8)
    d_n = d_n / (np.linalg.norm(d_n, axis=1, keepdims=True) + 1e-8)
    n_q, k = cand_idx.shape
    out = np.empty((n_q, k), dtype=np.float32)
    for s in range(0, n_q, 2000):
        e = min(s + 2000, n_q)
        out[s:e] = np.einsum("bd,bkd->bk", q_n[s:e], d_n[cand_idx[s:e]])
    return out


def build_item_era_predictions(catalog, train_gold, id2idx, q3_doc, ct_doc, mr_doc):
    t0 = time.time()
    n_items = len(catalog)
    item_texts_clean = [
        clean_text(
            f"{x.get('title', '')} {x.get('store', '')} {x.get('features', '')} {x.get('description', '')}"
        )
        for x in catalog
    ]

    def l2n(a):
        a = a.astype(np.float32)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)

    X_emb = np.concatenate([l2n(q3_doc), l2n(ct_doc), l2n(mr_doc)], axis=1)
    vec = TfidfVectorizer(max_features=45000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    X_tfidf = vec.fit_transform(item_texts_clean)

    gold_item_ids = np.array([id2idx[x["item_id"]] for x in train_gold], dtype=np.int32)
    gold_med_yr = np.array(
        [float(np.median(extract_review_meta_matrix(x["reviews"])[:, 0])) for x in train_gold],
        dtype=np.float32,
    )

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_pos = np.array(indices[:2000], dtype=np.int32)
    tr_pos = np.array(indices[2000:], dtype=np.int32)

    def fit_cross_era(fit_pos_arr):
        fit_items = gold_item_ids[fit_pos_arr]
        fit_y = gold_med_yr[fit_pos_arr]
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        pred_all_emb = np.zeros(n_items, dtype=np.float64)
        pred_all_tf = np.zeros(n_items, dtype=np.float64)
        oof_emb = np.zeros(len(fit_items), dtype=np.float64)
        oof_tf = np.zeros(len(fit_items), dtype=np.float64)

        for tr_i, va_i in kf.split(fit_items):
            m_emb = Ridge(alpha=20.0)
            m_emb.fit(X_emb[fit_items[tr_i]], fit_y[tr_i])
            oof_emb[va_i] = m_emb.predict(X_emb[fit_items[va_i]])
            pred_all_emb += m_emb.predict(X_emb) / 5.0

            m_tf = Ridge(alpha=5.0)
            m_tf.fit(X_tfidf[fit_items[tr_i]], fit_y[tr_i])
            oof_tf[va_i] = m_tf.predict(X_tfidf[fit_items[va_i]])
            pred_all_tf += m_tf.predict(X_tfidf) / 5.0

        oof_blend = 0.65 * oof_emb + 0.35 * oof_tf
        pred_all = (0.65 * pred_all_emb + 0.35 * pred_all_tf).astype(np.float32)
        pred_all[fit_items] = oof_blend.astype(np.float32)
        mae = float(np.mean(np.abs(oof_blend - fit_y)))
        return np.clip(pred_all, 2005.0, 2024.5), mae

    era_val_model, mae_tr = fit_cross_era(tr_pos)
    val_mae = float(np.mean(np.abs(era_val_model[gold_item_ids[val_pos]] - gold_med_yr[val_pos])))
    const_mae = float(np.mean(np.abs(np.median(gold_med_yr[tr_pos]) - gold_med_yr[val_pos])))
    print(
        f"[Item Era 5-Fold Ridge] Train OOF MAE={mae_tr:.3f} yr | "
        f"Val Unseen MAE={val_mae:.3f} yr (vs const {const_mae:.3f} yr) [{time.time()-t0:.1f}s]"
    )

    era_test_model, mae_full = fit_cross_era(np.arange(len(train_gold), dtype=np.int32))
    print(f"[Item Era Full 20k OOF] MAE={mae_full:.3f} yr")
    return era_val_model, era_test_model, item_texts_clean


def compute_lexical_and_temporal_features(
    queries, cand_idx, item_era, item_explicit_max_yr,
    word_vec, X_item_word, char_vec, X_item_char,
    item_title_toks, item_store_strs, item_feat_toks, item_codes, item_log_len
):
    n_q, k = cand_idx.shape
    q_texts_clean = [
        clean_text(" ".join(str(r.get("text", "") if isinstance(r, dict) else r or "") for r in inst["reviews"]))
        for inst in queries
    ]
    X_q_word = word_vec.transform(q_texts_clean)
    X_q_char = char_vec.transform(q_texts_clean)

    tfidf_w = np.empty((n_q, k), dtype=np.float32)
    tfidf_c = np.empty((n_q, k), dtype=np.float32)
    title_jacc = np.empty((n_q, k), dtype=np.float32)
    title_rec = np.empty((n_q, k), dtype=np.float32)
    feat_rec = np.empty((n_q, k), dtype=np.float32)
    store_hit = np.empty((n_q, k), dtype=np.float32)
    code_hit = np.empty((n_q, k), dtype=np.float32)
    it_len = np.empty((n_q, k), dtype=np.float32)

    era_abs = np.empty((n_q, k), dtype=np.float32)
    era_signed = np.empty((n_q, k), dtype=np.float32)
    era_after_min = np.empty((n_q, k), dtype=np.float32)
    era_before_max = np.empty((n_q, k), dtype=np.float32)
    era_val = np.empty((n_q, k), dtype=np.float32)
    q_span_arr = np.empty((n_q, k), dtype=np.float32)
    time_travel = np.empty((n_q, k), dtype=np.float32)

    for i, inst in enumerate(queries):
        c = cand_idx[i]
        tfidf_w[i] = np.asarray(X_item_word[c].dot(X_q_word[i].T).toarray()).ravel()
        tfidf_c[i] = np.asarray(X_item_char[c].dot(X_q_char[i].T).toarray()).ravel()

        q_str = q_texts_clean[i]
        q_toks = {t for t in TOK_RE.findall(q_str) if len(t) >= 2 and t not in STOPWORDS}
        q_codes = set(MODEL_CODE_RE.findall(q_str))

        yrs = extract_review_meta_matrix(inst["reviews"])[:, 0]
        q_med = float(np.median(yrs))
        q_min = float(np.min(yrs))
        q_max = float(np.max(yrs))

        c_eras = item_era[c]
        era_abs[i] = np.abs(q_med - c_eras)
        era_signed[i] = q_med - c_eras
        era_after_min[i] = c_eras - q_min
        era_before_max[i] = q_max - c_eras
        era_val[i] = c_eras
        q_span_arr[i] = q_max - q_min
        c_exp = item_explicit_max_yr[c]
        time_travel[i] = np.where(c_exp > 0, np.maximum(0.0, c_exp - q_min), 0.0)
        it_len[i] = item_log_len[c]

        for j, d in enumerate(c.tolist()):
            tt = item_title_toks[d]
            if tt and q_toks:
                inter = len(tt & q_toks)
                title_jacc[i, j] = inter / (len(tt | q_toks) + 1e-6)
                title_rec[i, j] = inter / (len(tt) + 1e-6)
            else:
                title_jacc[i, j] = 0.0
                title_rec[i, j] = 0.0

            ft = item_feat_toks[d]
            feat_rec[i, j] = (len(ft & q_toks) / (len(ft) + 1e-6)) if (ft and q_toks) else 0.0

            st = item_store_strs[d]
            store_hit[i, j] = 1.0 if (st and len(st) >= 3 and st in q_str) else 0.0

            ic = item_codes[d]
            code_hit[i, j] = float(len(ic & q_codes)) if (ic and q_codes) else 0.0

    return {
        "tfidf_w": tfidf_w,
        "tfidf_c": tfidf_c,
        "title_jacc": title_jacc,
        "title_rec": title_rec,
        "feat_rec": feat_rec,
        "store_hit": store_hit,
        "code_hit": code_hit,
        "it_len": it_len,
        "era_abs": era_abs,
        "era_signed": era_signed,
        "era_after_min": era_after_min,
        "era_before_max": era_before_max,
        "era_val": era_val,
        "q_span": q_span_arr,
        "time_travel": time_travel,
    }


def build_feature_matrix(
    v5_sc, q3_sc, ct_sc, mr_sc,
    deb_sc, el_sc, qr_raw, qr_z, qr_has,
    ml_z, ml_has, tax_dict, lex_temp_dict
):
    feats = {}

    def add_rank_block(prefix, raw):
        z = zscore_rows(raw)
        feats[f"{prefix}_raw"] = raw
        feats[f"{prefix}_z"] = z
        feats[f"{prefix}_rank"] = rank_pct_rows(raw)
        feats[f"{prefix}_gap1"] = gap_from_max_rows(z)
        feats[f"{prefix}_gap2"] = gap_from_second_rows(z)

    add_rank_block("v5", v5_sc)
    add_rank_block("q3_bi", q3_sc)
    add_rank_block("ct_bi", ct_sc)
    add_rank_block("mr_bi", mr_sc)
    add_rank_block("deb_ce", deb_sc)
    add_rank_block("el_ce", el_sc)

    feats["qr_ce_raw"] = qr_raw
    feats["qr_ce_z"] = qr_z
    feats["qr_ce_has"] = qr_has
    feats["qr_ce_gap1"] = gap_from_max_rows(qr_z)

    if ml_z is not None:
        feats["ml_ce_z"] = ml_z
        feats["ml_ce_has"] = ml_has

    ce_mean = (feats["deb_ce_z"] + feats["el_ce_z"] + qr_z) / 3.0
    ce_std = np.std(np.stack([feats["deb_ce_z"], feats["el_ce_z"], qr_z], axis=0), axis=0)
    bi_mean = (feats["q3_bi_z"] + feats["ct_bi_z"] + feats["mr_bi_z"]) / 3.0
    feats["ce_mean_z"] = ce_mean
    feats["ce_std_z"] = ce_std
    feats["bi_mean_z"] = bi_mean
    feats["ce_minus_bi"] = ce_mean - bi_mean
    feats["ce_times_v5"] = ce_mean * feats["v5_z"]

    for k_name in ("tax_cos_all", "tax_cos_l1", "tax_cos_l2", "tax_cos_l3", "tax_dot", "tax_l1_match", "tax_l2_match"):
        feats[k_name] = tax_dict[k_name][:, :TOP_K].astype(np.float32)
    feats["tax_cos_all_z"] = zscore_rows(feats["tax_cos_all"])

    for k_name, arr in lex_temp_dict.items():
        feats[k_name] = arr.astype(np.float32)
    feats["tfidf_w_z"] = zscore_rows(lex_temp_dict["tfidf_w"])
    feats["tfidf_c_z"] = zscore_rows(lex_temp_dict["tfidf_c"])
    feats["era_abs_z"] = zscore_rows(-lex_temp_dict["era_abs"])
    feats["era_abs_rank"] = rank_pct_rows(-lex_temp_dict["era_abs"])

    feat_names = list(feats.keys())
    X = np.stack([feats[fn].reshape(-1) for fn in feat_names], axis=1).astype(np.float32)
    return X, feat_names


def batch_pair_meta_features(Q_arr, D_arr, chunk=50000):
    n = Q_arr.shape[0]
    out = np.empty((n, 29), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Q, D = Q_arr[s:e], D_arr[s:e]

        qy, dy = Q[:, :, 0], D[:, :, 0]
        qh, dh = Q[:, :, 1], D[:, :, 1]
        qr, dr = Q[:, :, 2], D[:, :, 2]
        qv, dv = Q[:, :, 3], D[:, :, 3]
        ql, dl = Q[:, :, 4], D[:, :, 4]

        ydiff = np.abs(qy[:, :, None] - dy[:, None, :])
        yr_med_diff = np.abs(np.median(qy, axis=1) - np.median(dy, axis=1))
        yr_mean_diff = np.abs(qy.mean(axis=1) - dy.mean(axis=1))
        yr_pair_mean = ydiff.mean(axis=(1, 2))
        yr_pair_min = ydiff.min(axis=(1, 2))
        yr_pair_max = ydiff.max(axis=(1, 2))
        yr_pair_med = np.median(ydiff.reshape(e - s, -1), axis=1)
        yr_interval_gap = np.maximum(
            0.0, np.maximum(qy.min(axis=1), dy.min(axis=1)) - np.minimum(qy.max(axis=1), dy.max(axis=1))
        )
        yr_std_diff = np.abs(qy.std(axis=1) - dy.std(axis=1))
        k_mat = np.exp(-0.5 * (ydiff / 0.75) ** 2)
        yr_kde = 0.5 * (
            np.log(k_mat.mean(axis=2) + 1e-6).mean(axis=1)
            + np.log(k_mat.mean(axis=1) + 1e-6).mean(axis=1)
        )

        hdiff = np.abs(qh[:, :, None] - dh[:, None, :])
        help_mean_diff = np.abs(qh.mean(axis=1) - dh.mean(axis=1))
        help_med_diff = np.abs(np.median(qh, axis=1) - np.median(dh, axis=1))
        help_pair_mean = hdiff.mean(axis=(1, 2))
        help_max_diff = np.abs(qh.max(axis=1) - dh.max(axis=1))
        help_nz_diff = np.abs((qh > 0).mean(axis=1) - (dh > 0).mean(axis=1))

        rdiff = np.abs(qr[:, :, None] - dr[:, None, :])
        rat_mean_diff = np.abs(qr.mean(axis=1) - dr.mean(axis=1))
        rat_pair_mean = rdiff.mean(axis=(1, 2))
        rat_std_diff = np.abs(qr.std(axis=1) - dr.std(axis=1))
        rat_5_diff = np.abs((qr >= 4.5).mean(axis=1) - (dr >= 4.5).mean(axis=1))

        ver_mean_diff = np.abs(qv.mean(axis=1) - dv.mean(axis=1))

        ldiff = np.abs(ql[:, :, None] - dl[:, None, :])
        len_mean_diff = np.abs(ql.mean(axis=1) - dl.mean(axis=1))
        len_med_diff = np.abs(np.median(ql, axis=1) - np.median(dl, axis=1))
        len_pair_mean = ldiff.mean(axis=(1, 2))

        q_yr_span = qy.max(axis=1) - qy.min(axis=1)
        d_yr_span = dy.max(axis=1) - dy.min(axis=1)
        yr_span_diff = np.abs(q_yr_span - d_yr_span)

        out[s:e] = np.stack([
            yr_med_diff, yr_mean_diff, yr_pair_mean, yr_pair_min, yr_pair_max, yr_pair_med,
            yr_interval_gap, yr_std_diff, yr_kde,
            help_mean_diff, help_med_diff, help_pair_mean, help_max_diff, help_nz_diff,
            rat_mean_diff, rat_pair_mean, rat_std_diff, rat_5_diff,
            ver_mean_diff,
            len_mean_diff, len_med_diff, len_pair_mean,
            q_yr_span, d_yr_span, yr_span_diff,
            qh.mean(axis=1), dh.mean(axis=1), qr.mean(axis=1), dr.mean(axis=1),
        ], axis=1)
    return out


def train_and_calibrate_seen_meta_model(
    train_instances, val_instances, test_queries, id2idx, hard_negs,
    val_top50, val_base_scores, val_targets, test_top50
):
    t0 = time.time()
    tr_item_to_mat = {
        id2idx[x["item_id"]]: extract_review_meta_matrix(x["reviews"], 5)
        for x in train_instances
    }
    tr_item_set = set(tr_item_to_mat.keys())
    rng = np.random.default_rng(SEED)

    Q_list, D_list, y_list = [], [], []
    tr_doc_ids = [id2idx[x["item_id"]] for x in train_instances]
    for i, pos_id in enumerate(tr_doc_ids):
        m_full = tr_item_to_mat[pos_id]
        seen_negs = [int(d) for d in hard_negs[i] if int(d) in tr_item_set and int(d) != pos_id]
        if len(seen_negs) < 3:
            continue
        for _ in range(2):
            perm = rng.permutation(5)
            q_sub = m_full[perm[:3]]
            d_pos = m_full[perm[3:5]]
            Q_list.append(q_sub)
            D_list.append(d_pos)
            y_list.append(1)

            chosen = rng.choice(seen_negs[:25], size=min(3, len(seen_negs[:25])), replace=False)
            for neg_id in chosen:
                nm = tr_item_to_mat[int(neg_id)]
                Q_list.append(q_sub)
                D_list.append(nm[rng.permutation(5)[:2]])
                y_list.append(0)

    X_meta = batch_pair_meta_features(np.stack(Q_list, axis=0), np.stack(D_list, axis=0))
    y_meta = np.array(y_list, dtype=np.int32)
    print(f"[MetaCompat Train] Built {len(y_meta):,} pairs (pos={y_meta.sum():,}, neg={(y_meta==0).sum():,})")

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    meta_models = []
    oof_p = np.zeros(len(y_meta), dtype=np.float32)
    for fold_i, (tr_i, va_i) in enumerate(kf.split(X_meta)):
        clf = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.04, num_leaves=31, max_depth=6,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=SEED + fold_i, n_jobs=-1, verbose=-1,
        )
        clf.fit(
            X_meta[tr_i], y_meta[tr_i],
            eval_set=[(X_meta[va_i], y_meta[va_i])],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        oof_p[va_i] = clf.predict_proba(X_meta[va_i])[:, 1]
        meta_models.append(clf)

    auc_val = float(roc_auc_score(y_meta, oof_p))
    print(f"[MetaCompat Model] 5-Fold OOF AUC = {auc_val:.4f} [{time.time()-t0:.1f}s]")

    def predict_logits(X_arr):
        p = np.mean([m.predict_proba(X_arr)[:, 1] for m in meta_models], axis=0)
        return logit(np.clip(p, 1e-5, 1.0 - 1e-5)).astype(np.float32)

    val_rng = np.random.default_rng(SEED + 77)
    n_val = len(val_instances)
    is_seen_val_q = np.zeros(n_val, dtype=bool)
    is_seen_val_q[val_rng.choice(n_val, size=int(0.40 * n_val), replace=False)] = True

    val_mem_bank = {
        item_id: m_full[val_rng.permutation(5)[:2]]
        for item_id, m_full in tr_item_to_mat.items()
    }
    val_q_mats = []
    for i, inst in enumerate(val_instances):
        m_full = extract_review_meta_matrix(inst["reviews"], 5)
        perm = val_rng.permutation(5)
        val_q_mats.append(m_full[perm[:3]])
        if is_seen_val_q[i]:
            val_mem_bank[int(val_targets[i])] = m_full[perm[3:5]]

    vQ, vD, vPos = [], [], []
    for i in range(n_val):
        qm = val_q_mats[i]
        for j, d in enumerate(val_top50[i].tolist()):
            if d in val_mem_bank:
                vQ.append(qm)
                vD.append(val_mem_bank[d])
                vPos.append((i, j))

    val_meta_logits = np.full((n_val, TOP_K), np.nan, dtype=np.float32)
    if vQ:
        Xv = batch_pair_meta_features(np.stack(vQ, axis=0), np.stack(vD, axis=0))
        preds = predict_logits(Xv)
        for (i, j), v in zip(vPos, preds):
            val_meta_logits[i, j] = v

    val_seen_mask = ~np.isnan(val_meta_logits)
    val_seen_vals = val_meta_logits[val_seen_mask]
    val_base_z = zscore_rows(val_base_scores)
    base_res, _ = eval_recall(val_top50, val_base_z, val_targets)

    best_r10, best_alpha, best_qb = -1.0, 0.5, 0.72
    for qb in [0.55, 0.65, 0.72, 0.78, 0.84]:
        b_val = float(np.quantile(val_seen_vals, qb))
        for alpha in [0.25, 0.40, 0.55, 0.75, 1.00, 1.25]:
            adj = np.where(val_seen_mask, alpha * (val_meta_logits - b_val), 0.0)
            res, _ = eval_recall(val_top50, val_base_z + adj, val_targets, ks=(1, 10))
            if res[10] > best_r10:
                best_r10, best_alpha, best_qb = res[10], alpha, qb

    b_val_best = float(np.quantile(val_seen_vals, best_qb))
    val_compat_scores = val_base_z + np.where(val_seen_mask, best_alpha * (val_meta_logits - b_val_best), 0.0)
    sim_res, _ = eval_recall(val_top50, val_compat_scores, val_targets)
    r10_s_b = eval_recall(val_top50[is_seen_val_q], val_base_z[is_seen_val_q], val_targets[is_seen_val_q], (10,))[0][10]
    r10_s_a = eval_recall(val_top50[is_seen_val_q], val_compat_scores[is_seen_val_q], val_targets[is_seen_val_q], (10,))[0][10]
    r10_u_b = eval_recall(val_top50[~is_seen_val_q], val_base_z[~is_seen_val_q], val_targets[~is_seen_val_q], (10,))[0][10]
    r10_u_a = eval_recall(val_top50[~is_seen_val_q], val_compat_scores[~is_seen_val_q], val_targets[~is_seen_val_q], (10,))[0][10]
    print(
        f"[Val 40/60 Sim + MetaCompat (alpha={best_alpha:.2f}, q_b={best_qb:.2f})] "
        f"R@1={sim_res[1]:.4f} | R@10={sim_res[10]:.4f} "
        f"(Seen: {r10_s_b:.4f}->{r10_s_a:.4f} | Unseen: {r10_u_b:.4f}->{r10_u_a:.4f})"
    )

    t1 = time.time()
    full_mem_bank = {
        id2idx[x["item_id"]]: extract_review_meta_matrix(x["reviews"], 5)
        for x in (train_instances + val_instances)
    }
    n_test = len(test_queries)
    test_q_mats = np.stack([extract_review_meta_matrix(x["reviews"], 5) for x in test_queries], axis=0)

    mem_id_list = sorted(full_mem_bank.keys())
    mem_id_to_row = {pid: r_i for r_i, pid in enumerate(mem_id_list)}
    mem_mats = np.stack([full_mem_bank[pid] for pid in mem_id_list], axis=0)

    t_qi, t_di, t_pos_j = [], [], []
    for i in range(n_test):
        for j, d in enumerate(test_top50[i].tolist()):
            r_idx = mem_id_to_row.get(d)
            if r_idx is not None:
                t_qi.append(i)
                t_di.append(r_idx)
                t_pos_j.append(j)

    t_qi_arr = np.array(t_qi, dtype=np.int32)
    t_di_arr = np.array(t_di, dtype=np.int32)
    t_pj_arr = np.array(t_pos_j, dtype=np.int32)

    test_meta_logits = np.full((n_test, TOP_K), np.nan, dtype=np.float32)
    if len(t_qi_arr) > 0:
        preds_all = np.empty(len(t_qi_arr), dtype=np.float32)
        for s in range(0, len(t_qi_arr), 100000):
            e = min(s + 100000, len(t_qi_arr))
            Xc = batch_pair_meta_features(test_q_mats[t_qi_arr[s:e]], mem_mats[t_di_arr[s:e]])
            preds_all[s:e] = predict_logits(Xc)
        test_meta_logits[t_qi_arr, t_pj_arr] = preds_all

    test_seen_mask = ~np.isnan(test_meta_logits)
    b_test = float(np.quantile(test_meta_logits[test_seen_mask], best_qb))
    print(
        f"[Test MetaCompat] Scored {len(t_qi_arr):,} seen pairs ({test_seen_mask.mean()*100:.1f}% of Top-50) "
        f"| b_val={b_val_best:.3f}, b_test={b_test:.3f} [{time.time()-t1:.1f}s]"
    )

    return (
        val_compat_scores,
        test_meta_logits,
        test_seen_mask,
        best_alpha,
        b_test,
        {
            "oof_auc": auc_val,
            "sim_r10_before": base_res[10],
            "sim_r10_after": sim_res[10],
            "seen_before": r10_s_b,
            "seen_after": r10_s_a,
            "unseen_before": r10_u_b,
            "unseen_after": r10_u_a,
            "alpha": best_alpha,
            "q_b": best_qb,
        },
    )


def sum_product_bp_matching(cand_idx, scores, n_items=50000, tau=0.85, n_iters=25, damping=0.5):
    n_q, k = cand_idx.shape
    s_shift = (scores.astype(np.float64) - scores.max(axis=1, keepdims=True)) / max(tau, 1e-4)
    s_shift = np.clip(s_shift, -40.0, 0.0)
    W = np.exp(s_shift)

    flat_items = cand_idx.reshape(-1)
    mu = np.ones((n_q, k), dtype=np.float64)
    for _ in range(n_iters):
        prod = W * mu
        row_sum = prod.sum(axis=1, keepdims=True)
        m = np.minimum(W / np.maximum(row_sum - prod, 1e-12), 1e6)

        col_sum = np.zeros(n_items, dtype=np.float64)
        np.add.at(col_sum, flat_items, m.reshape(-1))
        other_m = np.maximum(col_sum[cand_idx] - m, 0.0)
        mu = damping * mu + (1.0 - damping) * (1.0 / (1.0 + other_m))

    belief = W * mu
    belief = belief / np.maximum(belief.sum(axis=1, keepdims=True), 1e-12)
    return np.log(np.maximum(belief, 1e-15)).astype(np.float32)


def write_and_verify_submission(path, queries, top10_idx, catalog_ids):
    catalog_set = set(catalog_ids)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, 11)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(queries, top10_idx):
            ids = [catalog_ids[int(idx)] for idx in preds]
            assert len(ids) == 10 and len(set(ids)) == 10, f"Invalid row for {inst['query_id']}"
            assert all(x in catalog_set for x in ids), f"Unknown ID for {inst['query_id']}"
            row = {"query_id": inst["query_id"]}
            for rank, pid in enumerate(ids, start=1):
                row[f"item_id_{rank}"] = pid
            writer.writerow(row)
    uniq_top1 = len(set(top10_idx[:, 0].tolist()))
    print(f"Verified & Saved: {path} (rows={len(queries):,}, unique_top1={uniq_top1:,}/{len(queries):,})")


def save_report_figures(feat_names, feat_imp, summary_metrics, val_instances, val_top50, final_val_scores, val_targets):
    idx = np.argsort(feat_imp)[::-1][:18]
    plt.figure(figsize=(9, 6))
    plt.barh([feat_names[i] for i in idx][::-1], feat_imp[idx][::-1], color="#2B5B84")
    plt.xlabel("LightGBM Gain Importance (5-Fold Avg)")
    plt.title("Top 18 Feature Importances in Multi-Stage LTR Meta-Stacker")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_feature_importance.png", dpi=200)
    plt.close()

    stages = [
        ("v5 Stage-1\n(4 Retrievers)", summary_metrics["v5_stage1_r10"]),
        ("+ 3 Cross-Enc\nLinear Blend", summary_metrics["linear_v6_r10"]),
        ("+ Temporal/Era\nMulti-GBDT LTR", summary_metrics["ltr_v7_oof_r10"]),
        ("+ Seen-Item\nMeta Compat", summary_metrics["meta_sim_r10"]),
        ("+ 1:1 Global\nBP Matching", summary_metrics["bp_sim_r10"]),
    ]
    labels = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(labels, vals, color=["#6C7A89", "#4B8BBE", "#306998", "#1F7A8C", "#D95F02"], width=0.58)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.ylim(min(vals) - 0.04, min(1.0, max(vals) + 0.045))
    plt.ylabel("Validation Recall@10")
    plt.title("Progressive Validation Recall@10 Gains Across Pipeline Stages")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_stage_progression.png", dpi=200)
    plt.close()

    order = np.argsort(-final_val_scores, axis=1)
    ranked = np.take_along_axis(val_top50, order, axis=1)
    hits = np.any(ranked[:, :10] == val_targets[:, None], axis=1)
    cat_hits, cat_tot = Counter(), Counter()
    for i, inst in enumerate(val_instances):
        l1 = str(inst.get("category_path", "Unknown")).split(">")[0].strip()
        cat_tot[l1] += 1
        if hits[i]:
            cat_hits[l1] += 1

    cats = sorted(cat_tot.keys(), key=lambda c: cat_hits[c] / max(cat_tot[c], 1))
    rates = [cat_hits[c] / cat_tot[c] for c in cats]
    plt.figure(figsize=(9, 5.2))
    plt.barh([f"{c} (n={cat_tot[c]})" for c in cats], rates, color="#3B7A57")
    for idx_c, r in enumerate(rates):
        plt.text(r + 0.005, idx_c, f"{r:.3f}", va="center", fontsize=8.5)
    plt.xlim(0, 1.05)
    plt.xlabel("Recall@10")
    plt.title("Error Analysis: Final Recall@10 Breakdown by L1 Product Category")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_category_error_analysis.png", dpi=200)
    plt.close()
    print(f"Saved 3 report figures to {FIG_DIR}")


def main():
    t_start = time.time()
    print(f"Libraries -> LightGBM: True | CatBoost: {HAS_CATBOOST} | XGBoost: {HAS_XGB}")

    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    catalog_ids = [x["item_id"] for x in catalog]
    id2idx = {pid: i for i, pid in enumerate(catalog_ids)}

    indices = list(range(len(train_gold)))
    random.Random(SEED).shuffle(indices)
    val_instances = [train_gold[i] for i in indices[:2000]]
    train_instances = [train_gold[i] for i in indices[2000:]]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    v5_val = np.load(CACHE_DIR / "val_cand100_v5.npz")
    v5_test = np.load(CACHE_DIR / "test_cand100_v5.npz")
    val_top50 = v5_val["indices"][:, :TOP_K].astype(np.int32)
    val_v5_sc = v5_val["scores"][:, :TOP_K].astype(np.float32)
    test_top50 = v5_test["indices"][:, :TOP_K].astype(np.int32)
    test_v5_sc = v5_test["scores"][:, :TOP_K].astype(np.float32)
    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v5.npy")

    q3 = np.load(CACHE_DIR / "qwen3_06b_embs.npz")
    ct = np.load(CACHE_DIR / "contriever_v2_embs.npz")
    mr = np.load(CACHE_DIR / "multirev_roberta_embs.npz")

    val_q3_sc = compute_dense_cand_scores(q3["val_q_emb"], q3["doc_emb"], val_top50)
    test_q3_sc = compute_dense_cand_scores(q3["test_q_emb"], q3["doc_emb"], test_top50)
    val_ct_sc = compute_dense_cand_scores(ct["val_q_emb"], ct["doc_emb"], val_top50)
    test_ct_sc = compute_dense_cand_scores(ct["test_q_emb"], ct["doc_emb"], test_top50)
    val_mr_sc = compute_dense_cand_scores(mr["val_q_emb"], mr["doc_emb"], val_top50)
    test_mr_sc = compute_dense_cand_scores(mr["test_q_emb"], mr["doc_emb"], test_top50)

    deb_val = np.load(CACHE_DIR / "val_rerank_deberta_v5_top50.npz")
    deb_test = np.load(CACHE_DIR / "test_rerank_deberta_v5_top50.npz")
    assert np.array_equal(val_top50, deb_val["indices"]), "DeBERTa val indices mismatch"
    assert np.array_equal(test_top50, deb_test["indices"]), "DeBERTa test indices mismatch"
    val_deb_sc = deb_val["deberta_scores"].astype(np.float32)
    test_deb_sc = deb_test["deberta_scores"].astype(np.float32)

    el_val = np.load(CACHE_DIR / "val_rerank_electra_v5_top50.npz")
    el_test = np.load(CACHE_DIR / "test_rerank_electra_v5_top50.npz")
    assert np.array_equal(val_top50, el_val["indices"]), "ELECTRA val indices mismatch"
    assert np.array_equal(test_top50, el_test["indices"]), "ELECTRA test indices mismatch"
    val_el_sc = el_val["electra_scores"].astype(np.float32)
    test_el_sc = el_test["electra_scores"].astype(np.float32)

    qr_val = np.load(CACHE_DIR / "val_rerank_qwen3_top30.npz")
    qr_test = np.load(CACHE_DIR / "test_rerank_qwen3_top30.npz")
    val_qr_raw, val_qr_z, val_qr_has = align_scores_with_mask(val_top50, qr_val["indices"], qr_val["qwen3_rerank_scores"])
    test_qr_raw, test_qr_z, test_qr_has = align_scores_with_mask(test_top50, qr_test["indices"], qr_test["qwen3_rerank_scores"])

    val_ml_z = test_ml_z = val_ml_has = test_ml_has = None
    ml_val_candidates = sorted(CACHE_DIR.glob("val_rerank_minilm*.npz"))
    if ml_val_candidates:
        ml_vp = ml_val_candidates[-1]
        ml_tp = CACHE_DIR / ml_vp.name.replace("val_", "test_", 1)
        if ml_tp.exists():
            mv, mt = np.load(ml_vp), np.load(ml_tp)
            sk = [k for k in mv.files if "score" in k][0]
            _, val_ml_z, val_ml_has = align_scores_with_mask(val_top50, mv["indices"], mv[sk])
            _, test_ml_z, test_ml_has = align_scores_with_mask(test_top50, mt["indices"], mt[sk])
            print(f"Loaded optional MiniLM cache: {ml_vp.name}")

    val_tax = np.load(CACHE_DIR / "val_labelgcn_v5.npz")
    test_tax = np.load(CACHE_DIR / "test_labelgcn_v5.npz")

    v5_res, _ = eval_recall(val_top50, val_v5_sc, val_targets)
    v6_res, _ = eval_recall(val_top50, deb_val["fused_scores"], val_targets)
    print(f"[Baseline v5 Stage-1]    Val R@1={v5_res[1]:.4f} | R@10={v5_res[10]:.4f}")
    print(f"[Baseline v6 Linear]     Val R@1={v6_res[1]:.4f} | R@10={v6_res[10]:.4f}")

    era_val_items, era_test_items, item_texts_clean = build_item_era_predictions(
        catalog, train_gold, id2idx, q3["doc_emb"], ct["doc_emb"], mr["doc_emb"]
    )

    t_lex = time.time()
    item_title_toks = [
        {t for t in TOK_RE.findall(clean_text(x.get("title", ""))) if len(t) >= 2 and t not in STOPWORDS}
        for x in catalog
    ]
    item_feat_toks = [
        {t for t in TOK_RE.findall(clean_text(f"{x.get('features', '')} {x.get('description', '')}")) if len(t) >= 2 and t not in STOPWORDS}
        for x in catalog
    ]
    item_store_strs = [clean_text(x.get("store", "")) for x in catalog]
    item_codes = [set(MODEL_CODE_RE.findall(t)) for t in item_texts_clean]
    item_log_len = np.array([np.log1p(len(t.split())) for t in item_texts_clean], dtype=np.float32)
    item_explicit_max_yr = np.array(
        [max((int(y) for y in YEAR_RE.findall(t)), default=0) for t in item_texts_clean],
        dtype=np.float32,
    )

    word_vec = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_item_word = word_vec.fit_transform(item_texts_clean)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000, min_df=3, sublinear_tf=True)
    X_item_char = char_vec.fit_transform(item_texts_clean)

    val_lex_temp = compute_lexical_and_temporal_features(
        val_instances, val_top50, era_val_items, item_explicit_max_yr,
        word_vec, X_item_word, char_vec, X_item_char,
        item_title_toks, item_store_strs, item_feat_toks, item_codes, item_log_len,
    )
    test_lex_temp = compute_lexical_and_temporal_features(
        test_queries, test_top50, era_test_items, item_explicit_max_yr,
        word_vec, X_item_word, char_vec, X_item_char,
        item_title_toks, item_store_strs, item_feat_toks, item_codes, item_log_len,
    )
    print(f"Built Lexical + Temporal/Era features in {time.time()-t_lex:.1f}s")

    X_val, feat_names = build_feature_matrix(
        val_v5_sc, val_q3_sc, val_ct_sc, val_mr_sc,
        val_deb_sc, val_el_sc, val_qr_raw, val_qr_z, val_qr_has,
        val_ml_z, val_ml_has, val_tax, val_lex_temp,
    )
    X_test, _ = build_feature_matrix(
        test_v5_sc, test_q3_sc, test_ct_sc, test_mr_sc,
        test_deb_sc, test_el_sc, test_qr_raw, test_qr_z, test_qr_has,
        test_ml_z, test_ml_has, test_tax, test_lex_temp,
    )
    y_val = (val_top50 == val_targets[:, None]).astype(np.int32).reshape(-1)
    print(f"Meta-LTR Matrix: X_val={X_val.shape}, X_test={X_test.shape}, n_features={len(feat_names)}")

    n_val, n_test = len(val_instances), len(test_queries)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    oof_lgb_rank = np.zeros((n_val, TOP_K), dtype=np.float32)
    test_lgb_rank = np.zeros((n_test, TOP_K), dtype=np.float32)
    oof_lgb_bin = np.zeros((n_val, TOP_K), dtype=np.float32)
    test_lgb_bin = np.zeros((n_test, TOP_K), dtype=np.float32)
    oof_cat = np.zeros((n_val, TOP_K), dtype=np.float32)
    test_cat = np.zeros((n_test, TOP_K), dtype=np.float32)
    oof_xgb = np.zeros((n_val, TOP_K), dtype=np.float32)
    test_xgb = np.zeros((n_test, TOP_K), dtype=np.float32)
    oof_lr = np.zeros((n_val, TOP_K), dtype=np.float32)
    test_lr = np.zeros((n_test, TOP_K), dtype=np.float32)
    feat_imp_accum = np.zeros(len(feat_names), dtype=np.float64)

    cat_ok = HAS_CATBOOST
    xgb_ok = HAS_XGB

    for fold, (q_tr, q_va) in enumerate(kf.split(np.arange(n_val)), start=1):
        tr_idx = (q_tr[:, None] * TOP_K + np.arange(TOP_K)[None, :]).reshape(-1)
        va_idx = (q_va[:, None] * TOP_K + np.arange(TOP_K)[None, :]).reshape(-1)

        X_tr_f, y_tr_f = X_val[tr_idx], y_val[tr_idx]
        X_va_f, y_va_f = X_val[va_idx], y_val[va_idx]
        g_tr, g_va = [TOP_K] * len(q_tr), [TOP_K] * len(q_va)

        m_rank = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
            n_estimators=1000, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=2.0, reg_lambda=15.0, random_state=SEED + fold, n_jobs=-1, verbose=-1,
        )
        m_rank.fit(
            X_tr_f, y_tr_f, group=g_tr,
            eval_set=[(X_va_f, y_va_f)], eval_group=[g_va],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_rank[q_va] = m_rank.predict(X_va_f).reshape(-1, TOP_K)
        test_lgb_rank += m_rank.predict(X_test).reshape(-1, TOP_K) / 5.0
        feat_imp_accum += m_rank.booster_.feature_importance(importance_type="gain") / 5.0

        m_bin = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=2.0, reg_lambda=15.0, random_state=SEED + 100 + fold, n_jobs=-1, verbose=-1,
        )
        m_bin.fit(
            X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_bin[q_va] = logit(np.clip(m_bin.predict_proba(X_va_f)[:, 1], 1e-6, 1 - 1e-6)).reshape(-1, TOP_K)
        test_lgb_bin += logit(np.clip(m_bin.predict_proba(X_test)[:, 1], 1e-6, 1 - 1e-6)).reshape(-1, TOP_K) / 5.0

        if cat_ok:
            try:
                m_cb = CatBoostClassifier(
                    iterations=1200, learning_rate=0.035, depth=5, l2_leaf_reg=12.0,
                    random_seed=SEED + fold, verbose=False,
                )
                m_cb.fit(X_tr_f, y_tr_f, eval_set=(X_va_f, y_va_f), early_stopping_rounds=60, verbose=False)
                oof_cat[q_va] = m_cb.predict(X_va_f, prediction_type="RawFormulaVal").reshape(-1, TOP_K)
                test_cat += m_cb.predict(X_test, prediction_type="RawFormulaVal").reshape(-1, TOP_K) / 5.0
            except Exception as exc:
                print(f"[CatBoost Fallback] {exc}")
                cat_ok = False

        if xgb_ok:
            try:
                m_xg = xgb.XGBRanker(
                    objective="rank:ndcg", eval_metric="ndcg@10",
                    n_estimators=900, learning_rate=0.03, max_depth=4, min_child_weight=25,
                    subsample=0.8, colsample_bytree=0.65, reg_alpha=2.0, reg_lambda=15.0,
                    tree_method="hist", random_state=SEED + fold, n_jobs=-1, early_stopping_rounds=50,
                )
                m_xg.fit(
                    X_tr_f, y_tr_f, group=g_tr,
                    eval_set=[(X_va_f, y_va_f)], eval_group=[g_va], verbose=False,
                )
                oof_xgb[q_va] = m_xg.predict(X_va_f).reshape(-1, TOP_K)
                test_xgb += m_xg.predict(X_test).reshape(-1, TOP_K) / 5.0
            except Exception as exc:
                print(f"[XGBoost Fallback] {exc}")
                xgb_ok = False

        mu_f = X_tr_f.mean(axis=0, keepdims=True)
        sd_f = X_tr_f.std(axis=0, keepdims=True) + 1e-6
        m_lr = LogisticRegression(C=0.05, max_iter=300)
        m_lr.fit((X_tr_f - mu_f) / sd_f, y_tr_f)
        oof_lr[q_va] = m_lr.decision_function((X_va_f - mu_f) / sd_f).reshape(-1, TOP_K)
        test_lr += m_lr.decision_function((X_test - mu_f) / sd_f).reshape(-1, TOP_K) / 5.0

    models_oof = {"LGBM-Rank": zscore_rows(oof_lgb_rank), "LGBM-Bin": zscore_rows(oof_lgb_bin), "Linear-LR": zscore_rows(oof_lr)}
    models_test = {"LGBM-Rank": zscore_rows(test_lgb_rank), "LGBM-Bin": zscore_rows(test_lgb_bin), "Linear-LR": zscore_rows(test_lr)}
    if cat_ok:
        models_oof["CatBoost"] = zscore_rows(oof_cat)
        models_test["CatBoost"] = zscore_rows(test_cat)
    if xgb_ok:
        models_oof["XGB-Rank"] = zscore_rows(oof_xgb)
        models_test["XGB-Rank"] = zscore_rows(test_xgb)

    print("\n[Stage 2A: 5-Fold Leak-Free OOF Multi-GBDT LTR Results (w/ Item Era & LabelGCN)]")
    for name, sc in models_oof.items():
        r, _ = eval_recall(val_top50, sc, val_targets)
        print(f"  {name:12s} -> R@1={r[1]:.4f} | R@5={r[5]:.4f} | R@10={r[10]:.4f}")

    if cat_ok and xgb_ok:
        w_map = {"LGBM-Rank": 0.25, "LGBM-Bin": 0.25, "CatBoost": 0.25, "XGB-Rank": 0.15, "Linear-LR": 0.10}
    elif cat_ok:
        w_map = {"LGBM-Rank": 0.30, "LGBM-Bin": 0.30, "CatBoost": 0.30, "Linear-LR": 0.10}
    elif xgb_ok:
        w_map = {"LGBM-Rank": 0.30, "LGBM-Bin": 0.30, "XGB-Rank": 0.25, "Linear-LR": 0.15}
    else:
        w_map = {"LGBM-Rank": 0.45, "LGBM-Bin": 0.40, "Linear-LR": 0.15}

    val_ltr_ens = sum(w * models_oof[k] for k, w in w_map.items())
    test_ltr_ens = sum(w * models_test[k] for k, w in w_map.items())
    ltr_res, _ = eval_recall(val_top50, val_ltr_ens, val_targets)
    print(f"  >> Multi-GBDT Ensemble OOF -> R@1={ltr_res[1]:.4f} | R@5={ltr_res[5]:.4f} | R@10={ltr_res[10]:.4f}")

    top10_ltr = np.take_along_axis(test_top50, np.argsort(-test_ltr_ens, axis=1)[:, :10], axis=1)
    write_and_verify_submission(SUB_DIR / "ltr_v7_temporal_stack.csv", test_queries, top10_ltr, catalog_ids)

    print("\n[Stage 2B: Seen-Item Review Metadata Compatibility Model]")
    val_compat_scores, test_meta_logits, test_seen_mask, best_alpha, b_test, meta_stats = train_and_calibrate_seen_meta_model(
        train_instances, val_instances, test_queries, id2idx, hard_negs,
        val_top50, val_ltr_ens, val_targets, test_top50,
    )

    test_base_z = zscore_rows(test_ltr_ens)
    test_compat_s10 = test_base_z + np.where(test_seen_mask, best_alpha * (test_meta_logits - b_test), 0.0)
    test_compat_s145 = test_base_z + np.where(test_seen_mask, (best_alpha * 1.45) * (test_meta_logits - b_test), 0.0)

    top10_compat = np.take_along_axis(test_top50, np.argsort(-test_compat_s145, axis=1)[:, :10], axis=1)
    write_and_verify_submission(SUB_DIR / "ltr_v7_meta_compat.csv", test_queries, top10_compat, catalog_ids)

    print("\n[Stage 3: Sum-Product Belief Propagation (1:1 Global Bipartite Matching)]")
    best_tau, best_bp_r10, best_val_bp = 0.85, -1.0, val_compat_scores
    for tau in [0.55, 0.70, 0.85, 1.00, 1.25]:
        bp_sc = sum_product_bp_matching(val_top50, val_compat_scores, n_items=len(catalog), tau=tau, n_iters=25)
        r, _ = eval_recall(val_top50, bp_sc, val_targets)
        print(f"  Val BP tau={tau:.2f} -> R@1={r[1]:.4f} | R@5={r[5]:.4f} | R@10={r[10]:.4f}")
        if r[10] > best_bp_r10:
            best_bp_r10, best_tau, best_val_bp = r[10], tau, bp_sc

    test_bp_s10 = sum_product_bp_matching(test_top50, test_compat_s10, n_items=len(catalog), tau=best_tau, n_iters=30)
    test_bp_s145 = sum_product_bp_matching(test_top50, test_compat_s145, n_items=len(catalog), tau=max(best_tau, 0.85), n_iters=30)

    top10_bp_s10 = np.take_along_axis(test_top50, np.argsort(-test_bp_s10, axis=1)[:, :10], axis=1)
    write_and_verify_submission(SUB_DIR / "final_v7_bp_s10.csv", test_queries, top10_bp_s10, catalog_ids)

    top10_bp_s145 = np.take_along_axis(test_top50, np.argsort(-test_bp_s145, axis=1)[:, :10], axis=1)
    write_and_verify_submission(SUB_DIR / "2025320592_final.csv", test_queries, top10_bp_s145, catalog_ids)

    np.savez_compressed(
        CACHE_DIR / "final_v7_outputs.npz",
        val_top50=val_top50,
        val_ltr_ens=val_ltr_ens,
        val_compat_scores=val_compat_scores,
        val_bp_scores=best_val_bp,
        test_top50=test_top50,
        test_bp_s145=test_bp_s145,
    )

    top_feats = [(feat_names[i], float(feat_imp_accum[i])) for i in np.argsort(feat_imp_accum)[::-1][:15]]
    summary = {
        "v5_stage1_r10": v5_res[10],
        "linear_v6_r10": v6_res[10],
        "ltr_v7_oof_r10": ltr_res[10],
        "ltr_v7_oof_r1": ltr_res[1],
        "meta_sim_r10": meta_stats["sim_r10_after"],
        "bp_sim_r10": best_bp_r10,
        "best_tau": best_tau,
        "meta_stats": meta_stats,
        "top_features": top_feats,
    }
    with (BASE / "report_summary_v7.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_report_figures(feat_names, feat_imp_accum, summary, val_instances, val_top50, best_val_bp, val_targets)
    print(f"\nALL DONE in {(time.time()-t_start)/60:.1f} min! Top 5 features: {[x[0] for x in top_feats[:5]]}")


if __name__ == "__main__":
    main()
