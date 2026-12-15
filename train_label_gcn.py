import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_path_prefixes(category_path):
    parts = [p.strip() for p in str(category_path or "").split(">") if p.strip()]
    if not parts:
        return ["UNK"]
    return [" > ".join(parts[:i]) for i in range(1, len(parts) + 1)]


def build_taxonomy_graph(train_instances, min_count=5):
    counts = Counter()
    for inst in train_instances:
        for node in parse_path_prefixes(inst.get("category_path", "")):
            counts[node] += 1

    nodes = sorted(
        node for node, cnt in counts.items()
        if (node.count(" > ") <= 1) or (cnt >= min_count)
    )
    node2idx = {n: i for i, n in enumerate(nodes)}
    n_labels = len(nodes)
    depths = np.array([n.count(" > ") + 1 for n in nodes], dtype=np.int32)

    A = np.eye(n_labels, dtype=np.float32)
    n_edges = 0
    for node, idx in node2idx.items():
        if " > " in node:
            parent = node.rsplit(" > ", 1)[0]
            if parent in node2idx:
                p_idx = node2idx[parent]
                A[idx, p_idx] = 1.0
                A[p_idx, idx] = 1.0
                n_edges += 1

    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5)
    A_hat = (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]
    return nodes, node2idx, depths, torch.from_numpy(A_hat), n_edges


def encode_multihot(instances, node2idx):
    Y = np.zeros((len(instances), len(node2idx)), dtype=np.float32)
    for i, inst in enumerate(instances):
        for node in parse_path_prefixes(inst.get("category_path", "")):
            if node in node2idx:
                Y[i, node2idx[node]] = 1.0
    return Y


class LabelGCN(nn.Module):
    """Multi-layer Graph Convolutional Network over the product taxonomy label space (P5b-B)."""

    def __init__(self, emb_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.empty(emb_dim, emb_dim)) for _ in range(num_layers)]
        )
        for W in self.weights:
            nn.init.xavier_uniform_(W)
        self.num_layers = num_layers
        self.dropout = dropout

    def forward(self, H, A_hat):
        for i, W in enumerate(self.weights):
            H = torch.matmul(A_hat, H)
            H = torch.matmul(H, W)
            if i < self.num_layers - 1:
                H = F.relu(H)
                H = F.dropout(H, p=self.dropout, training=self.training)
        return H


class GCNEnhancedClassifier(nn.Module):
    """Projects item/query embeddings into GCN-refined taxonomy label embedding space (P5b-B)."""

    def __init__(self, input_dim, label_init_emb, A_hat, num_layers=2, dropout=0.3):
        super().__init__()
        emb_dim = label_init_emb.size(1)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.gcn = LabelGCN(emb_dim=emb_dim, num_layers=num_layers, dropout=dropout)
        self.label_init_emb = nn.Parameter(label_init_emb.clone())
        self.bias = nn.Parameter(torch.zeros(label_init_emb.size(0)))
        self.register_buffer("A_hat", A_hat)
        self.dropout = dropout

    def forward(self, x):
        label_emb = self.gcn(self.label_init_emb, self.A_hat)
        x_proj = F.dropout(self.proj(x), p=self.dropout, training=self.training)
        return torch.matmul(x_proj, label_emb.T) + self.bias


class MLPBaselineClassifier(nn.Module):
    """Non-graph MLP baseline for P5b-B ablation comparison."""

    def __init__(self, input_dim, hidden_dim, num_labels, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, x):
        return self.net(x)


def domain_align(doc_arr, q_arr):
    d = doc_arr.astype(np.float32)
    q = q_arr.astype(np.float32)
    d_mu, d_sd = d.mean(axis=0, keepdims=True), d.std(axis=0, keepdims=True) + 1e-6
    q_mu, q_sd = q.mean(axis=0, keepdims=True), q.std(axis=0, keepdims=True) + 1e-6
    d_z = (d - d_mu) / d_sd
    q_z = (q - q_mu) / q_sd
    d_n = d_z / (np.linalg.norm(d_z, axis=1, keepdims=True) + 1e-6)
    q_n = q_z / (np.linalg.norm(q_z, axis=1, keepdims=True) + 1e-6)
    return d_n, q_n


def train_classifier(model, X_tr, Y_tr, X_va_doc, X_va_q, Y_va, epochs=25, bs=256, lr=1e-3, name="Model"):
    model = model.to(DEVICE)
    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    loader = DataLoader(ds, batch_size=bs, shuffle=True)

    pos_cnt = Y_tr.sum(axis=0)
    neg_cnt = len(Y_tr) - pos_cnt
    pos_w = np.clip(np.sqrt(neg_cnt / np.maximum(pos_cnt, 1.0)), 1.0, 6.0).astype(np.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_w).to(DEVICE))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1 = -1.0
    best_state = None

    X_va_d_t = torch.from_numpy(X_va_doc).to(DEVICE)
    X_va_q_t = torch.from_numpy(X_va_q).to(DEVICE)

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.inference_mode():
                pd = torch.sigmoid(model(X_va_d_t)).cpu().numpy()
                pq = torch.sigmoid(model(X_va_q_t)).cpu().numpy()
            f1_d_mi = f1_score(Y_va, (pd > 0.5).astype(np.int32), average="micro", zero_division=0)
            f1_d_ma = f1_score(Y_va, (pd > 0.5).astype(np.int32), average="macro", zero_division=0)
            f1_q_mi = f1_score(Y_va, (pq > 0.5).astype(np.int32), average="micro", zero_division=0)
            if f1_d_mi > best_f1:
                best_f1 = f1_d_mi
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ep == epochs:
                print(
                    f"  [{name:22s}] Val Item Micro-F1={f1_d_mi:.4f} | Macro-F1={f1_d_ma:.4f} | "
                    f"Val Query Cross-Modal Micro-F1={f1_q_mi:.4f}"
                )

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return model


@torch.inference_mode()
def predict_probs(model, X_arr, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X_arr), bs):
        xb = torch.from_numpy(X_arr[i : i + bs]).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def compute_taxonomy_match_features(q_probs, doc_probs, cand_idx, depths):
    n_q, k = cand_idx.shape
    l1_mask = depths == 1
    l2_mask = depths == 2
    l3_mask = depths >= 3

    def norm_rows(m):
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-6)

    q_all_n, d_all_n = norm_rows(q_probs), norm_rows(doc_probs)
    q_l1_n, d_l1_n = norm_rows(q_probs[:, l1_mask]), norm_rows(doc_probs[:, l1_mask])
    q_l2_n, d_l2_n = norm_rows(q_probs[:, l2_mask]), norm_rows(doc_probs[:, l2_mask])
    has_l3 = l3_mask.sum() > 0
    if has_l3:
        q_l3_n, d_l3_n = norm_rows(q_probs[:, l3_mask]), norm_rows(doc_probs[:, l3_mask])

    q_l1_top = q_probs[:, l1_mask].argmax(axis=1)
    d_l1_top = doc_probs[:, l1_mask].argmax(axis=1)
    q_l2_top = q_probs[:, l2_mask].argmax(axis=1)
    d_l2_top = doc_probs[:, l2_mask].argmax(axis=1)

    cos_all = np.empty((n_q, k), dtype=np.float32)
    cos_l1 = np.empty((n_q, k), dtype=np.float32)
    cos_l2 = np.empty((n_q, k), dtype=np.float32)
    cos_l3 = np.zeros((n_q, k), dtype=np.float32)
    dot_prob = np.empty((n_q, k), dtype=np.float32)
    l1_match = np.empty((n_q, k), dtype=np.float32)
    l2_match = np.empty((n_q, k), dtype=np.float32)

    for i in range(n_q):
        c = cand_idx[i]
        cos_all[i] = d_all_n[c] @ q_all_n[i]
        cos_l1[i] = d_l1_n[c] @ q_l1_n[i]
        cos_l2[i] = d_l2_n[c] @ q_l2_n[i]
        if has_l3:
            cos_l3[i] = d_l3_n[c] @ q_l3_n[i]
        dot_prob[i] = doc_probs[c] @ q_probs[i]
        l1_match[i] = (d_l1_top[c] == q_l1_top[i]).astype(np.float32)
        l2_match[i] = (d_l2_top[c] == q_l2_top[i]).astype(np.float32)

    return {
        "tax_cos_all": cos_all,
        "tax_cos_l1": cos_l1,
        "tax_cos_l2": cos_l2,
        "tax_cos_l3": cos_l3,
        "tax_dot": dot_prob,
        "tax_l1_match": l1_match,
        "tax_l2_match": l2_match,
    }


def eval_recall(cand_idx, scores, targets):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_idx, order, axis=1)
    r1 = float((ranked[:, 0] == targets).mean())
    r5 = float(np.any(ranked[:, :5] == targets[:, None], axis=1).mean())
    r10 = float(np.any(ranked[:, :10] == targets[:, None], axis=1).mean())
    r30 = float(np.any(ranked[:, :30] == targets[:, None], axis=1).mean())
    return r1, r5, r10, r30, ranked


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
    train_instances = [train_gold[i] for i in indices[2000:]]

    tr_doc_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    va_doc_ids = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    nodes, node2idx, depths, A_hat, n_edges = build_taxonomy_graph(train_instances, min_count=5)
    print(
        f"Taxonomy Graph built: {len(nodes)} nodes "
        f"(L1={(depths==1).sum()}, L2={(depths==2).sum()}, L3+={(depths>=3).sum()}), "
        f"{n_edges} parent-child edges"
    )
    Y_tr = encode_multihot(train_instances, node2idx)
    Y_va = encode_multihot(val_instances, node2idx)

    q3 = np.load(CACHE_DIR / "qwen3_06b_embs.npz")
    ct = np.load(CACHE_DIR / "contriever_v2_embs.npz")
    mr = np.load(CACHE_DIR / "multirev_roberta_embs.npz")

    n_val = len(val_instances)
    q3_d, q3_q = domain_align(q3["doc_emb"], np.concatenate([q3["val_q_emb"], q3["test_q_emb"]], axis=0))
    ct_d, ct_q = domain_align(ct["doc_emb"], np.concatenate([ct["val_q_emb"], ct["test_q_emb"]], axis=0))
    mr_d, mr_q = domain_align(mr["doc_emb"], np.concatenate([mr["val_q_emb"], mr["test_q_emb"]], axis=0))

    X_doc_all = np.concatenate([q3_d, ct_d, mr_d], axis=1).astype(np.float32)
    X_q_all = np.concatenate([q3_q, ct_q, mr_q], axis=1).astype(np.float32)
    X_va_q = X_q_all[:n_val]
    X_te_q = X_q_all[n_val:]

    X_tr = X_doc_all[tr_doc_ids]
    X_va_doc = X_doc_all[va_doc_ids]
    in_dim = X_tr.shape[1]
    emb_dim = 256
    print(f"Fused embedding input dim: {in_dim} (Qwen3 1024 + Contriever 768 + MR-RoBERTa 768)")

    rng = np.random.default_rng(SEED)
    proj_init = rng.standard_normal((in_dim, emb_dim)).astype(np.float32) / np.sqrt(in_dim)
    centroids = (Y_tr.T @ X_tr) / np.maximum(Y_tr.sum(axis=0, keepdims=True).T, 1.0)
    label_init = centroids @ proj_init
    label_init = label_init / (np.linalg.norm(label_init, axis=1, keepdims=True) + 1e-6)
    label_init_t = torch.from_numpy(label_init.astype(np.float32))

    print("\n[P5b-B Ablation: MLP Baseline vs GCNEnhancedClassifier (LabelGCN)]")
    mlp = MLPBaselineClassifier(in_dim, emb_dim, len(nodes), dropout=0.3)
    train_classifier(mlp, X_tr, Y_tr, X_va_doc, X_va_q, Y_va, epochs=25, name="MLP Baseline")

    gcn_clf = GCNEnhancedClassifier(in_dim, label_init_t, A_hat, num_layers=2, dropout=0.3)
    gcn_clf = train_classifier(
        gcn_clf, X_tr, Y_tr, X_va_doc, X_va_q, Y_va, epochs=25, name="GCNEnhancedClassifier"
    )

    doc_probs = predict_probs(gcn_clf, X_doc_all)
    va_q_probs = predict_probs(gcn_clf, X_va_q)
    te_q_probs = predict_probs(gcn_clf, X_te_q)

    l1_mask = depths == 1
    l2_mask = depths == 2
    val_l1_acc = float((va_q_probs[:, l1_mask].argmax(axis=1) == Y_va[:, l1_mask].argmax(axis=1)).mean())
    val_l2_acc = float((va_q_probs[:, l2_mask].argmax(axis=1) == Y_va[:, l2_mask].argmax(axis=1)).mean())
    print(f"Val Query Cross-Modal Taxonomy Top-1 Acc -> L1: {val_l1_acc*100:.2f}% | L2: {val_l2_acc*100:.2f}%")

    v5_val = np.load(CACHE_DIR / "val_cand100_v5.npz")
    v5_test = np.load(CACHE_DIR / "test_cand100_v5.npz")

    val_tax = compute_taxonomy_match_features(va_q_probs, doc_probs, v5_val["indices"], depths)
    test_tax = compute_taxonomy_match_features(te_q_probs, doc_probs, v5_test["indices"], depths)

    np.savez_compressed(CACHE_DIR / "val_labelgcn_v5.npz", indices=v5_val["indices"], **val_tax)
    np.savez_compressed(CACHE_DIR / "test_labelgcn_v5.npz", indices=v5_test["indices"], **test_tax)
    print("Saved LabelGCN taxonomy match features for v5 candidates.")

    v5_z = zscore_rows(v5_val["scores"])
    tax_z = zscore_rows(val_tax["tax_cos_all"])

    print("\n[Stage-1 v5 + LabelGCN Taxonomy Agreement Grid]")
    best_w, best_r10 = 0.0, -1.0
    for w_tax in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        sc = v5_z + w_tax * tax_z
        r1, r5, r10, r30, _ = eval_recall(v5_val["indices"], sc, va_doc_ids)
        print(f"  w_tax={w_tax:.2f} -> R@1={r1:.4f} | R@5={r5:.4f} | R@10={r10:.4f} | R@30={r30:.4f}")
        if r10 > best_r10:
            best_r10 = r10
            best_w = w_tax

    t_sc = zscore_rows(v5_test["scores"]) + best_w * zscore_rows(test_tax["tax_cos_all"])
    t_top10 = np.take_along_axis(v5_test["indices"], np.argsort(-t_sc, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "stage1_v5_labelgcn.csv", test_queries, t_top10, catalog_ids)


if __name__ == "__main__":
    main()
