import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

BASE = Path("/home/ec2-user/SageMaker/project")
DATA_DIR = BASE / "data"
CACHE_DIR = BASE / "cache"
SUB_DIR = BASE / "submissions"
V2_CKPT = BASE / "checkpoints" / "biencoder_v2"
DRAGON_CKPT = BASE / "checkpoints" / "dragon_roberta"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DRAGON_CKPT.mkdir(parents=True, exist_ok=True)

Q_MODEL_NAME = "facebook/dragon-roberta-query-encoder"
D_MODEL_NAME = "facebook/dragon-roberta-context-encoder"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

P1_EPOCHS = 3
P1_BATCH = 64
P1_LR = 3e-5

P2_EPOCHS = 1
P2_BATCH = 32
P2_HARD_NEGS = 2
P2_LR = 1e-5

TEMP = 0.05
CAT_WEIGHT = 0.10
Q_MAX_LEN = 416
D_MAX_LEN = 288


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


def format_query_dragon(instance, words_per_review=85):
    chunks = []
    for r in instance["reviews"]:
        if isinstance(r, dict):
            txt = r.get("text", "")
            rating = r.get("rating")
            words = txt.split()[:words_per_review]
            if words:
                prefix = f"({int(round(rating))}/5) " if rating is not None else ""
                chunks.append(prefix + " ".join(words))
        else:
            words = str(r).split()[:words_per_review]
            if words:
                chunks.append(" ".join(words))
    return " | ".join(chunks)


def format_query_v2(instance, words_per_review=80):
    chunks = []
    for r in instance["reviews"]:
        txt = r.get("text", "") if isinstance(r, dict) else str(r)
        words = txt.split()[:words_per_review]
        if words:
            chunks.append(" ".join(words))
    return " | ".join(chunks)


def parse_categories(instances):
    l1_list, l2_list = [], []
    for x in instances:
        cp = str(x.get("category_path", "") or "")
        parts = [p.strip() for p in cp.split(">") if p.strip()]
        l1 = parts[0] if len(parts) >= 1 else "UNK"
        l2 = " > ".join(parts[:2]) if len(parts) >= 2 else l1
        l1_list.append(l1)
        l2_list.append(l2)
    l1_vocab = {c: i for i, c in enumerate(sorted(set(l1_list)))}
    l2_vocab = {c: i for i, c in enumerate(sorted(set(l2_list)))}
    y1 = np.array([l1_vocab[c] for c in l1_list], dtype=np.int64)
    y2 = np.array([l2_vocab[c] for c in l2_list], dtype=np.int64)
    return y1, y2, len(l1_vocab), len(l2_vocab)


def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).type_as(last_hidden)
    return (last_hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


class DualEncoder(nn.Module):
    def __init__(self, q_name, d_name, n_l1, n_l2):
        super().__init__()
        self.q_enc = AutoModel.from_pretrained(q_name)
        self.d_enc = AutoModel.from_pretrained(d_name)
        self.q_enc.gradient_checkpointing_enable()
        self.d_enc.gradient_checkpointing_enable()
        h = self.q_enc.config.hidden_size
        self.head_l1 = nn.Linear(h, n_l1)
        self.head_l2 = nn.Linear(h, n_l2)

    def encode_q(self, enc):
        raw = self.q_enc(**enc).last_hidden_state[:, 0, :]
        return raw, F.normalize(raw, p=2, dim=-1)

    def encode_d(self, enc):
        raw = self.d_enc(**enc).last_hidden_state[:, 0, :]
        return F.normalize(raw, p=2, dim=-1)


class Phase1Dataset(Dataset):
    def __init__(self, queries, items, y1, y2):
        self.queries = queries
        self.items = items
        self.y1 = y1
        self.y2 = y2

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        return self.queries[idx], self.items[idx], int(self.y1[idx]), int(self.y2[idx])


class Phase2Dataset(Dataset):
    def __init__(self, queries, pos_ids, hard_negs, item_texts, y1, y2, num_negs=2):
        self.queries = queries
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.item_texts = item_texts
        self.y1 = y1
        self.y2 = y2
        self.num_negs = num_negs

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        pool = self.hard_negs[idx]
        p1 = [int(pool[random.randint(0, 9)])]
        rest = [int(x) for x in pool[10:35] if int(x) != p1[0]]
        extra = random.sample(rest, self.num_negs - 1)
        neg_ids = p1 + extra
        pos_id = int(self.pos_ids[idx])
        return (
            self.queries[idx],
            self.item_texts[pos_id],
            pos_id,
            [self.item_texts[n] for n in neg_ids],
            neg_ids,
            int(self.y1[idx]),
            int(self.y2[idx]),
        )


@torch.inference_mode()
def encode_cls(encoder, tokenizer, texts, max_len, batch_size=256, desc="Encoding"):
    encoder.eval()
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vec = F.normalize(encoder(**enc).last_hidden_state[:, 0, :], p=2, dim=-1)
        embs.append(vec.float().cpu())
    return torch.cat(embs, dim=0)


@torch.inference_mode()
def encode_mean(encoder, tokenizer, texts, max_len, batch_size=256, desc="Encoding"):
    encoder.eval()
    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = encoder(**enc).last_hidden_state
            vec = F.normalize(mean_pool(out, enc["attention_mask"]), p=2, dim=-1)
        embs.append(vec.float().cpu())
    return torch.cat(embs, dim=0)


@torch.inference_mode()
def search_topk(q_emb, doc_emb, top_k=100, batch_size=512):
    doc_gpu = doc_emb.to(DEVICE)
    results = []
    for i in range(0, q_emb.size(0), batch_size):
        q = q_emb[i : i + batch_size].to(DEVICE)
        scores = torch.matmul(q, doc_gpu.T)
        idx = torch.topk(scores, k=top_k, dim=1).indices.cpu().numpy()
        results.append(idx)
    return np.concatenate(results, axis=0)


@torch.inference_mode()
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

    train_q = [format_query_dragon(x) for x in train_instances]
    train_pos_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    train_d = [item_texts[i] for i in train_pos_ids]
    val_q = [format_query_dragon(x) for x in val_instances]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)
    test_q = [format_query_dragon(x) for x in test_queries]

    y1, y2, n_l1, n_l2 = parse_categories(train_instances)
    print(f"Category heads: L1={n_l1}, L2={n_l2}")

    tokenizer = AutoTokenizer.from_pretrained(Q_MODEL_NAME)
    model = DualEncoder(Q_MODEL_NAME, D_MODEL_NAME, n_l1, n_l2).to(DEVICE)

    def collate_p1(batch):
        qs, ds, c1, c2 = zip(*batch)
        q_enc = tokenizer(list(qs), padding=True, truncation=True, max_length=Q_MAX_LEN, return_tensors="pt")
        d_enc = tokenizer(list(ds), padding=True, truncation=True, max_length=D_MAX_LEN, return_tensors="pt")
        return q_enc, d_enc, torch.tensor(c1, dtype=torch.long), torch.tensor(c2, dtype=torch.long)

    g1 = torch.Generator()
    g1.manual_seed(SEED)
    p1_loader = DataLoader(
        Phase1Dataset(train_q, train_d, y1, y2),
        batch_size=P1_BATCH,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_p1,
        generator=g1,
        num_workers=2,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=P1_LR, weight_decay=0.01)
    total_steps = len(p1_loader) * P1_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    best_r10 = -1.0
    q_save = DRAGON_CKPT / "query_encoder"
    d_save = DRAGON_CKPT / "context_encoder"

    for epoch in range(1, P1_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for q_enc, d_enc, c1, c2 in tqdm(p1_loader, desc=f"Phase1 E{epoch}/{P1_EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            c1 = c1.to(DEVICE, non_blocking=True)
            c2 = c2.to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_raw, q_vec = model.encode_q(q_enc)
                d_vec = model.encode_d(d_enc)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                labels = torch.arange(logits.size(0), device=DEVICE)
                loss_ret = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss_cat = 0.5 * (
                    F.cross_entropy(model.head_l1(q_raw), c1)
                    + F.cross_entropy(model.head_l2(q_raw), c2)
                )
                loss = loss_ret + CAT_WEIGHT * loss_cat

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_cls(model.d_enc, tokenizer, item_texts, D_MAX_LEN, desc="Val Docs")
        val_emb = encode_cls(model.q_enc, tokenizer, val_q, Q_MAX_LEN, desc="Val Queries")
        val_top100 = search_topk(val_emb, doc_emb, top_k=100)
        r10 = float(np.any(val_top100[:, :10] == val_targets[:, None], axis=1).mean())
        r50 = float(np.any(val_top100[:, :50] == val_targets[:, None], axis=1).mean())
        r100 = float(np.any(val_top100 == val_targets[:, None], axis=1).mean())
        print(
            f"[Phase1 E{epoch}] loss={total_loss/len(p1_loader):.4f} | "
            f"R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            model.q_enc.save_pretrained(q_save)
            model.d_enc.save_pretrained(d_save)
            tokenizer.save_pretrained(DRAGON_CKPT)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    del optimizer, scheduler
    torch.cuda.empty_cache()

    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v2.npy")

    def collate_p2(batch):
        qs, pos_txts, pos_ids, neg_txts_list, neg_ids_list, c1, c2 = zip(*batch)
        flat_negs = [t for sub in neg_txts_list for t in sub]
        flat_neg_ids = [nid for sub in neg_ids_list for nid in sub]
        all_docs = list(pos_txts) + flat_negs
        all_doc_ids = torch.tensor(list(pos_ids) + flat_neg_ids, dtype=torch.long)
        pos_id_t = torch.tensor(list(pos_ids), dtype=torch.long)
        q_enc = tokenizer(list(qs), padding=True, truncation=True, max_length=Q_MAX_LEN, return_tensors="pt")
        d_enc = tokenizer(all_docs, padding=True, truncation=True, max_length=D_MAX_LEN, return_tensors="pt")
        return (
            q_enc,
            d_enc,
            pos_id_t,
            all_doc_ids,
            torch.tensor(c1, dtype=torch.long),
            torch.tensor(c2, dtype=torch.long),
        )

    g2 = torch.Generator()
    g2.manual_seed(SEED + 1)
    p2_loader = DataLoader(
        Phase2Dataset(train_q, train_pos_ids, hard_negs, item_texts, y1, y2, num_negs=P2_HARD_NEGS),
        batch_size=P2_BATCH,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_p2,
        generator=g2,
        num_workers=2,
        pin_memory=True,
    )

    optimizer2 = torch.optim.AdamW(model.parameters(), lr=P2_LR, weight_decay=0.01)
    total_steps2 = len(p2_loader) * P2_EPOCHS
    scheduler2 = get_cosine_schedule_with_warmup(
        optimizer2, num_warmup_steps=int(total_steps2 * 0.1), num_training_steps=total_steps2
    )

    for epoch in range(1, P2_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for q_enc, d_enc, pos_ids, all_doc_ids, c1, c2 in tqdm(p2_loader, desc=f"Phase2 E{epoch}/{P2_EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            pos_ids = pos_ids.to(DEVICE, non_blocking=True)
            all_doc_ids = all_doc_ids.to(DEVICE, non_blocking=True)
            c1 = c1.to(DEVICE, non_blocking=True)
            c2 = c2.to(DEVICE, non_blocking=True)

            bsz = pos_ids.size(0)
            ar = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_raw, q_vec = model.encode_q(q_enc)
                d_vec = model.encode_d(d_enc)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                same_item = pos_ids.unsqueeze(1) == all_doc_ids.unsqueeze(0)
                same_item[ar, ar] = False
                logits = logits.masked_fill(same_item, -1e4)
                loss_ret = 0.8 * F.cross_entropy(logits, ar) + 0.2 * F.cross_entropy(logits[:, :bsz].T, ar)
                loss_cat = 0.5 * (
                    F.cross_entropy(model.head_l1(q_raw), c1)
                    + F.cross_entropy(model.head_l2(q_raw), c2)
                )
                loss = loss_ret + CAT_WEIGHT * loss_cat

            optimizer2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer2.step()
            scheduler2.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_cls(model.d_enc, tokenizer, item_texts, D_MAX_LEN, desc="Val Docs")
        val_emb = encode_cls(model.q_enc, tokenizer, val_q, Q_MAX_LEN, desc="Val Queries")
        val_top100 = search_topk(val_emb, doc_emb, top_k=100)
        r10 = float(np.any(val_top100[:, :10] == val_targets[:, None], axis=1).mean())
        r50 = float(np.any(val_top100[:, :50] == val_targets[:, None], axis=1).mean())
        r100 = float(np.any(val_top100 == val_targets[:, None], axis=1).mean())
        print(
            f"[Phase2 E{epoch}] loss={total_loss/len(p2_loader):.4f} | "
            f"R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            model.q_enc.save_pretrained(q_save)
            model.d_enc.save_pretrained(d_save)
            tokenizer.save_pretrained(DRAGON_CKPT)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    del model, optimizer2, scheduler2
    torch.cuda.empty_cache()

    best_q_enc = AutoModel.from_pretrained(q_save).to(DEVICE)
    best_d_enc = AutoModel.from_pretrained(d_save).to(DEVICE)
    dr_doc = encode_cls(best_d_enc, tokenizer, item_texts, D_MAX_LEN, desc="Dragon Docs")
    dr_val = encode_cls(best_q_enc, tokenizer, val_q, Q_MAX_LEN, desc="Dragon Val")
    dr_tr = encode_cls(best_q_enc, tokenizer, train_q, Q_MAX_LEN, desc="Dragon Train")
    dr_test = encode_cls(best_q_enc, tokenizer, test_q, Q_MAX_LEN, desc="Dragon Test")

    dr_test_top10 = search_topk(dr_test, dr_doc, top_k=10)
    write_submission(SUB_DIR / "dragon_roberta_pure.csv", test_queries, dr_test_top10, catalog_ids)

    del best_q_enc, best_d_enc
    torch.cuda.empty_cache()

    v2_tok = AutoTokenizer.from_pretrained(V2_CKPT)
    v2_model = AutoModel.from_pretrained(V2_CKPT).to(DEVICE)
    val_q_v2 = [format_query_v2(x) for x in val_instances]
    train_q_v2 = [format_query_v2(x) for x in train_instances]
    test_q_v2 = [format_query_v2(x) for x in test_queries]

    c_doc = encode_mean(v2_model, v2_tok, item_texts, 256, desc="Contriever Docs")
    c_val = encode_mean(v2_model, v2_tok, val_q_v2, 384, desc="Contriever Val")
    c_tr = encode_mean(v2_model, v2_tok, train_q_v2, 384, desc="Contriever Train")
    c_test = encode_mean(v2_model, v2_tok, test_q_v2, 384, desc="Contriever Test")

    del v2_model
    torch.cuda.empty_cache()

    titles = [x.get("title", "") for x in catalog]
    stores = [x.get("store", "") for x in catalog]
    bodies = [f"{x.get('features', '')} {x.get('description', '')}".strip() for x in catalog]
    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)

    dr_val_hub = compute_doc_hubness(dr_val, dr_doc)
    dr_test_hub = compute_doc_hubness(dr_test, dr_doc)
    dr_tr_hub = compute_doc_hubness(dr_tr, dr_doc)

    c_val_hub = compute_doc_hubness(c_val, c_doc)
    c_test_hub = compute_doc_hubness(c_test, c_doc)
    c_tr_hub = compute_doc_hubness(c_tr, c_doc)

    Qt_val = encode_bm25_queries(val_instances, vec_t)
    Qs_val = encode_bm25_queries(val_instances, vec_s)
    Qb_val = encode_bm25_queries(val_instances, vec_b)

    dr_doc_gpu = dr_doc.to(DEVICE)
    c_doc_gpu = c_doc.to(DEVICE)

    bs = 400
    dr_val_s, c_val_s, b_val_t, b_val_s, b_val_b = [], [], [], [], []
    for start in range(0, len(val_instances), bs):
        end = min(start + bs, len(val_instances))
        dr_val_s.append(torch.matmul(dr_val[start:end].to(DEVICE), dr_doc_gpu.T).cpu().numpy())
        c_val_s.append(torch.matmul(c_val[start:end].to(DEVICE), c_doc_gpu.T).cpu().numpy())
        b_val_t.append((Qt_val[start:end] @ Xt).toarray())
        b_val_s.append((Qs_val[start:end] @ Xs).toarray())
        b_val_b.append((Qb_val[start:end] @ Xb).toarray())

    dr_val_m = np.concatenate(dr_val_s, axis=0)
    c_val_m = np.concatenate(c_val_s, axis=0)
    bt_val_m = np.concatenate(b_val_t, axis=0)
    bs_val_m = np.concatenate(b_val_s, axis=0)
    bb_val_m = np.concatenate(b_val_b, axis=0)
    bm_val_m = 2.0 * bt_val_m + 1.5 * bs_val_m + 1.0 * bb_val_m
    bm_val_z = zscore_rows(bm_val_m)

    best_cfg = (0.7, 0.5, 0.10)
    best_ens_r10 = -1.0
    print("\n[Val Full 50k Dual-Retriever Ensemble Grid]")
    for beta in [0.5, 0.7]:
        dr_z = zscore_rows(dr_val_m - beta * dr_val_hub[None, :])
        c_z = zscore_rows(c_val_m - beta * c_val_hub[None, :])
        for w_dr in [0.4, 0.5, 0.6, 0.7, 1.0]:
            for alpha in [0.05, 0.10, 0.15]:
                comb = w_dr * dr_z + (1.0 - w_dr) * c_z + alpha * bm_val_z
                top100 = np.argpartition(-comb, kth=99, axis=1)[:, :100]
                rar = np.arange(len(val_instances))[:, None]
                ranked = top100[rar, np.argsort(-comb[rar, top100], axis=1)]
                r10 = float(np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean())
                r25 = float(np.any(ranked[:, :25] == val_targets[:, None], axis=1).mean())
                r50 = float(np.any(ranked[:, :50] == val_targets[:, None], axis=1).mean())
                r100 = float(np.any(ranked == val_targets[:, None], axis=1).mean())
                if alpha == 0.10 or r10 > best_ens_r10:
                    print(
                        f"  beta={beta:.1f}, w_dr={w_dr:.1f}, alpha={alpha:.2f} -> "
                        f"R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
                    )
                if r10 > best_ens_r10:
                    best_ens_r10 = r10
                    best_cfg = (beta, w_dr, alpha)

    b_best, w_best, a_best = best_cfg
    print(f"Best Ensemble config: beta={b_best}, w_dr={w_best}, alpha={a_best} (Val R@10={best_ens_r10:.4f})")

    val_dr_adj = dr_val_m - b_best * dr_val_hub[None, :]
    val_c_adj = c_val_m - b_best * c_val_hub[None, :]
    val_comb = w_best * zscore_rows(val_dr_adj) + (1.0 - w_best) * zscore_rows(val_c_adj) + a_best * bm_val_z
    val_top100 = np.argpartition(-val_comb, kth=99, axis=1)[:, :100]
    rar = np.arange(len(val_instances))[:, None]
    val_top100 = val_top100[rar, np.argsort(-val_comb[rar, val_top100], axis=1)]

    np.savez_compressed(
        CACHE_DIR / "val_cand100_v3.npz",
        indices=val_top100.astype(np.int32),
        dragon_raw=dr_val_m[rar, val_top100].astype(np.float32),
        dragon_adj=val_dr_adj[rar, val_top100].astype(np.float32),
        contriever_raw=c_val_m[rar, val_top100].astype(np.float32),
        contriever_adj=val_c_adj[rar, val_top100].astype(np.float32),
        bm25_title=bt_val_m[rar, val_top100].astype(np.float32),
        bm25_store=bs_val_m[rar, val_top100].astype(np.float32),
        bm25_body=bb_val_m[rar, val_top100].astype(np.float32),
        bm25_total=bm_val_m[rar, val_top100].astype(np.float32),
        ensemble_score=val_comb[rar, val_top100].astype(np.float32),
    )

    del dr_val_m, c_val_m, bt_val_m, bs_val_m, bb_val_m, bm_val_m, bm_val_z, val_comb, val_dr_adj, val_c_adj

    Qt_test = encode_bm25_queries(test_queries, vec_t)
    Qs_test = encode_bm25_queries(test_queries, vec_s)
    Qb_test = encode_bm25_queries(test_queries, vec_b)

    n_test = len(test_queries)
    t_idx = np.empty((n_test, 100), dtype=np.int32)
    t_dr_raw = np.empty((n_test, 100), dtype=np.float32)
    t_dr_adj = np.empty((n_test, 100), dtype=np.float32)
    t_c_raw = np.empty((n_test, 100), dtype=np.float32)
    t_c_adj = np.empty((n_test, 100), dtype=np.float32)
    t_bt = np.empty((n_test, 100), dtype=np.float32)
    t_bs = np.empty((n_test, 100), dtype=np.float32)
    t_bb = np.empty((n_test, 100), dtype=np.float32)
    t_bm = np.empty((n_test, 100), dtype=np.float32)
    t_ens = np.empty((n_test, 100), dtype=np.float32)

    for start in tqdm(range(0, n_test, bs), desc="Test Ensemble v3"):
        end = min(start + bs, n_test)
        dr_sc = torch.matmul(dr_test[start:end].to(DEVICE), dr_doc_gpu.T).cpu().numpy()
        c_sc = torch.matmul(c_test[start:end].to(DEVICE), c_doc_gpu.T).cpu().numpy()
        bt = (Qt_test[start:end] @ Xt).toarray()
        bs_s = (Qs_test[start:end] @ Xs).toarray()
        bb = (Qb_test[start:end] @ Xb).toarray()
        bm = 2.0 * bt + 1.5 * bs_s + 1.0 * bb

        dr_adj = dr_sc - b_best * dr_test_hub[None, :]
        c_adj = c_sc - b_best * c_test_hub[None, :]
        comb = w_best * zscore_rows(dr_adj) + (1.0 - w_best) * zscore_rows(c_adj) + a_best * zscore_rows(bm)

        part = np.argpartition(-comb, kth=99, axis=1)[:, :100]
        r_ar = np.arange(end - start)[:, None]
        part = part[r_ar, np.argsort(-comb[r_ar, part], axis=1)]

        t_idx[start:end] = part
        t_dr_raw[start:end] = dr_sc[r_ar, part]
        t_dr_adj[start:end] = dr_adj[r_ar, part]
        t_c_raw[start:end] = c_sc[r_ar, part]
        t_c_adj[start:end] = c_adj[r_ar, part]
        t_bt[start:end] = bt[r_ar, part]
        t_bs[start:end] = bs_s[r_ar, part]
        t_bb[start:end] = bb[r_ar, part]
        t_bm[start:end] = bm[r_ar, part]
        t_ens[start:end] = comb[r_ar, part]

    write_submission(SUB_DIR / "ensemble_dual_hybrid.csv", test_queries, t_idx[:, :10], catalog_ids)
    np.savez_compressed(
        CACHE_DIR / "test_cand100_v3.npz",
        indices=t_idx,
        dragon_raw=t_dr_raw,
        dragon_adj=t_dr_adj,
        contriever_raw=t_c_raw,
        contriever_adj=t_c_adj,
        bm25_title=t_bt,
        bm25_store=t_bs,
        bm25_body=t_bb,
        bm25_total=t_bm,
        ensemble_score=t_ens,
    )

    Qt_tr = encode_bm25_queries(train_instances, vec_t)
    Qs_tr = encode_bm25_queries(train_instances, vec_s)
    Qb_tr = encode_bm25_queries(train_instances, vec_b)

    tr_negs = np.empty((len(train_instances), 50), dtype=np.int32)
    for start in tqdm(range(0, len(train_instances), bs), desc="Caching Train Cand50 v3"):
        end = min(start + bs, len(train_instances))
        dr_sc = torch.matmul(dr_tr[start:end].to(DEVICE), dr_doc_gpu.T).cpu().numpy()
        c_sc = torch.matmul(c_tr[start:end].to(DEVICE), c_doc_gpu.T).cpu().numpy()
        bm = (
            2.0 * (Qt_tr[start:end] @ Xt).toarray()
            + 1.5 * (Qs_tr[start:end] @ Xs).toarray()
            + 1.0 * (Qb_tr[start:end] @ Xb).toarray()
        )
        comb = (
            w_best * zscore_rows(dr_sc - b_best * dr_tr_hub[None, :])
            + (1.0 - w_best) * zscore_rows(c_sc - b_best * c_tr_hub[None, :])
            + a_best * zscore_rows(bm)
        )
        part = np.argpartition(-comb, kth=54, axis=1)[:, :55]
        r_ar = np.arange(end - start)[:, None]
        part = part[r_ar, np.argsort(-comb[r_ar, part], axis=1)]
        for i in range(end - start):
            tgt = int(train_pos_ids[start + i])
            tr_negs[start + i] = [int(x) for x in part[i] if int(x) != tgt][:50]

    np.save(CACHE_DIR / "train_hard_negs_v3.npy", tr_negs)
    print(f"Saved v3 ensemble caches in {CACHE_DIR}")


if __name__ == "__main__":
    main()
