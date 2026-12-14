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
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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
MR_CKPT = BASE / "checkpoints" / "multirev_roberta"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MR_CKPT.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/msmarco-roberta-base-v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_REVS = 5
REV_MAX_LEN = 128
DOC_MAX_LEN = 256

P1_EPOCHS = 3
P1_BATCH = 48
P1_LR = 3e-5

P2_EPOCHS = 2
P2_BATCH = 32
P2_HARD_NEGS = 2
P2_LR = 1.2e-5

TEMP = 0.05
LSE_GAMMA = 5.0
W_ATTN_TRAIN = 0.55
CAT_WEIGHT = 0.10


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


def format_query_v2(instance, words_per_review=80):
    chunks = []
    for r in instance["reviews"]:
        txt = r.get("text", "") if isinstance(r, dict) else str(r)
        words = txt.split()[:words_per_review]
        if words:
            chunks.append(" ".join(words))
    return " | ".join(chunks)


def extract_multi_reviews(instance, max_revs=MAX_REVS):
    raw_revs = instance.get("reviews", [])
    texts = []
    metas = []
    valids = []
    for r in raw_revs[:max_revs]:
        if isinstance(r, dict):
            txt = str(r.get("text", "") or "").strip()
            rating = r.get("rating")
            helpful = r.get("helpful_vote", 0) or 0
            verified = 1.0 if r.get("verified_purchase") else 0.0
        else:
            txt = str(r or "").strip()
            rating = None
            helpful = 0
            verified = 0.0

        words = txt.split()
        is_valid = 1.0 if len(words) > 0 else 0.0
        r_norm = (float(rating) - 3.0) / 2.0 if rating is not None else 0.0
        log_w = float(np.log1p(len(words))) / 5.0
        log_h = float(np.log1p(max(0.0, float(helpful)))) / 3.0

        texts.append(" ".join(words[:110]) if is_valid > 0 else "empty")
        metas.append([r_norm, log_w, log_h, verified])
        valids.append(is_valid)

    while len(texts) < max_revs:
        texts.append("empty")
        metas.append([0.0, 0.0, 0.0, 0.0])
        valids.append(0.0)

    if sum(valids) == 0.0:
        valids[0] = 1.0

    return texts, np.asarray(metas, dtype=np.float32), np.asarray(valids, dtype=np.float32)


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


def load_backbone(name_or_path):
    try:
        return AutoModel.from_pretrained(name_or_path, attn_implementation="sdpa")
    except Exception:
        return AutoModel.from_pretrained(name_or_path)


class MultiReviewBiEncoder(nn.Module):
    def __init__(self, model_name, n_l1, n_l2):
        super().__init__()
        self.encoder = load_backbone(model_name)
        self.encoder.gradient_checkpointing_enable()
        h = self.encoder.config.hidden_size

        self.rev_gate = nn.Sequential(
            nn.Linear(h + 4, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.rev_gate[-1].weight)
        nn.init.zeros_(self.rev_gate[-1].bias)

        self.cat_norm = nn.LayerNorm(h)
        self.head_l1 = nn.Linear(h, n_l1)
        self.head_l2 = nn.Linear(h, n_l2)

    def encode_flat(self, enc):
        out = self.encoder(**enc).last_hidden_state
        pooled = mean_pool(out, enc["attention_mask"])
        return F.normalize(pooled, p=2, dim=-1)

    def encode_queries(self, rev_enc, metas, valids, bsz):
        rev_vecs = self.encode_flat(rev_enc).view(bsz, MAX_REVS, -1)
        gate_in = torch.cat([rev_vecs, metas.type_as(rev_vecs)], dim=-1)
        attn_logits = self.rev_gate(gate_in).squeeze(-1)
        attn_logits = attn_logits.masked_fill(valids <= 0.0, -1e4)
        attn_w = F.softmax(attn_logits, dim=-1)
        q_raw = (rev_vecs * attn_w.unsqueeze(-1)).sum(dim=1)
        q_vec = F.normalize(q_raw, p=2, dim=-1)
        return q_raw, q_vec, rev_vecs

    def score_matrix(self, q_vec, rev_vecs, valids, doc_vecs, w_attn=W_ATTN_TRAIN, gamma=LSE_GAMMA):
        s_attn = torch.matmul(q_vec, doc_vecs.T)
        s_rev = torch.einsum("bmd,nd->bmn", rev_vecs, doc_vecs)
        invalid = (valids <= 0.0).unsqueeze(-1)
        s_rev_masked = s_rev.masked_fill(invalid, -1e4)
        cnt = valids.sum(dim=1, keepdim=True).clamp(min=1.0)
        s_lse = (torch.logsumexp(s_rev_masked * gamma, dim=1) - torch.log(cnt)) / gamma
        return w_attn * s_attn + (1.0 - w_attn) * s_lse


class Phase1Dataset(Dataset):
    def __init__(self, rev_data, pos_ids, item_texts, y1, y2):
        self.rev_data = rev_data
        self.pos_ids = pos_ids
        self.item_texts = item_texts
        self.y1 = y1
        self.y2 = y2

    def __len__(self):
        return len(self.pos_ids)

    def __getitem__(self, idx):
        texts, metas, valids = self.rev_data[idx]
        pos_id = int(self.pos_ids[idx])
        return texts, metas, valids, self.item_texts[pos_id], int(self.y1[idx]), int(self.y2[idx])


class Phase2Dataset(Dataset):
    def __init__(self, rev_data, pos_ids, hard_negs, item_texts, y1, y2, num_negs=2):
        self.rev_data = rev_data
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.item_texts = item_texts
        self.y1 = y1
        self.y2 = y2
        self.num_negs = num_negs

    def __len__(self):
        return len(self.pos_ids)

    def __getitem__(self, idx):
        texts, metas, valids = self.rev_data[idx]
        pool = self.hard_negs[idx]
        p1 = [int(pool[random.randint(0, 9)])]
        rest = [int(x) for x in pool[10:40] if int(x) != p1[0]]
        extra = random.sample(rest, self.num_negs - 1)
        neg_ids = p1 + extra
        pos_id = int(self.pos_ids[idx])
        return (
            texts,
            metas,
            valids,
            self.item_texts[pos_id],
            pos_id,
            [self.item_texts[n] for n in neg_ids],
            neg_ids,
            int(self.y1[idx]),
            int(self.y2[idx]),
        )


@torch.inference_mode()
def encode_docs(encoder, tokenizer, texts, max_len=DOC_MAX_LEN, batch_size=256, desc="Encoding Docs"):
    encoder.eval()
    lens = np.array([len(t) for t in texts], dtype=np.int32)
    order = np.argsort(lens, kind="mergesort")
    sorted_texts = [texts[i] for i in order]

    embs = []
    for i in tqdm(range(0, len(sorted_texts), batch_size), desc=desc):
        batch = sorted_texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = encoder(**enc).last_hidden_state
            vec = F.normalize(mean_pool(out, enc["attention_mask"]), p=2, dim=-1)
        embs.append(vec.float().cpu())

    sorted_emb = torch.cat(embs, dim=0)
    out_emb = torch.empty_like(sorted_emb)
    out_emb[order] = sorted_emb
    return out_emb


@torch.inference_mode()
def encode_queries_multi(model, tokenizer, rev_data, batch_size=64, desc="Encoding Queries"):
    model.eval()
    n_q = len(rev_data)
    q_embs = []
    rev_embs = []
    valid_list = []

    for i in tqdm(range(0, n_q, batch_size), desc=desc):
        chunk = rev_data[i : i + batch_size]
        bsz = len(chunk)
        flat_texts = [t for item in chunk for t in item[0]]
        metas = torch.from_numpy(np.stack([item[1] for item in chunk], axis=0)).to(DEVICE)
        valids = torch.from_numpy(np.stack([item[2] for item in chunk], axis=0)).to(DEVICE)

        enc = tokenizer(
            flat_texts, padding=True, truncation=True, max_length=REV_MAX_LEN, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, q_vec, r_vec = model.encode_queries(enc, metas, valids, bsz)

        q_embs.append(q_vec.float().cpu())
        rev_embs.append(r_vec.float().cpu())
        valid_list.append(valids.float().cpu())

    return (
        torch.cat(q_embs, dim=0),
        torch.cat(rev_embs, dim=0),
        torch.cat(valid_list, dim=0),
    )


@torch.inference_mode()
def compute_multi_scores_chunk(q_chunk, rev_chunk, val_chunk, doc_gpu, w_attn=W_ATTN_TRAIN, gamma=LSE_GAMMA):
    q_g = q_chunk.to(DEVICE, non_blocking=True)
    r_g = rev_chunk.to(DEVICE, non_blocking=True)
    v_g = val_chunk.to(DEVICE, non_blocking=True)
    bsz, n_rev, dim = r_g.shape

    s_attn = torch.matmul(q_g, doc_gpu.T)
    s_rev = torch.matmul(r_g.reshape(bsz * n_rev, dim), doc_gpu.T).view(bsz, n_rev, -1)
    s_rev = s_rev.masked_fill((v_g <= 0.0).unsqueeze(-1), -1e4)
    cnt = v_g.sum(dim=1, keepdim=True).clamp(min=1.0)
    s_lse = (torch.logsumexp(s_rev * gamma, dim=1) - torch.log(cnt)) / gamma
    return s_attn, s_lse


@torch.inference_mode()
def eval_val_multi(q_emb, rev_emb, valids, doc_emb, targets, w_attn=W_ATTN_TRAIN, bs=128):
    doc_gpu = doc_emb.to(DEVICE)
    n_q = q_emb.size(0)
    top100_list = []
    for start in range(0, n_q, bs):
        end = min(start + bs, n_q)
        s_attn, s_lse = compute_multi_scores_chunk(
            q_emb[start:end], rev_emb[start:end], valids[start:end], doc_gpu, w_attn=w_attn
        )
        sc = w_attn * s_attn + (1.0 - w_attn) * s_lse
        idx = torch.topk(sc, k=100, dim=1).indices.cpu().numpy()
        top100_list.append(idx)
    top100 = np.concatenate(top100_list, axis=0)
    r10 = float(np.any(top100[:, :10] == targets[:, None], axis=1).mean())
    r50 = float(np.any(top100[:, :50] == targets[:, None], axis=1).mean())
    r100 = float(np.any(top100 == targets[:, None], axis=1).mean())
    return r10, r50, r100


@torch.inference_mode()
def compute_multi_hubness_streaming(q_emb, rev_emb, valids, doc_gpu, ratio=0.005, bs=256):
    n_q = q_emb.size(0)
    k = max(5, int(n_q * ratio))
    buf = None
    for start in tqdm(range(0, n_q, bs), desc="Multi-Review Hubness"):
        end = min(start + bs, n_q)
        sa, sl = compute_multi_scores_chunk(
            q_emb[start:end], rev_emb[start:end], valids[start:end], doc_gpu
        )
        sc = W_ATTN_TRAIN * sa + (1.0 - W_ATTN_TRAIN) * sl
        buf = sc if buf is None else torch.cat([buf, sc], dim=0)
        if buf.size(0) > k:
            buf = torch.topk(buf, k=k, dim=0).values
    return buf.mean(dim=0).float().cpu().numpy()


@torch.inference_mode()
def compute_doc_hubness_fast(q_emb, doc_emb, ratio=0.005, batch_size=2048):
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


def save_checkpoint(model, tokenizer, ckpt_dir):
    model.encoder.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    torch.save(
        {
            "rev_gate": model.rev_gate.state_dict(),
            "cat_norm": model.cat_norm.state_dict(),
            "head_l1": model.head_l1.state_dict(),
            "head_l2": model.head_l2.state_dict(),
        },
        ckpt_dir / "heads.pt",
    )


def load_checkpoint(model, ckpt_dir):
    model.encoder = load_backbone(ckpt_dir).to(DEVICE)
    state = torch.load(ckpt_dir / "heads.pt", map_location=DEVICE, weights_only=True)
    model.rev_gate.load_state_dict(state["rev_gate"])
    model.cat_norm.load_state_dict(state["cat_norm"])
    model.head_l1.load_state_dict(state["head_l1"])
    model.head_l2.load_state_dict(state["head_l2"])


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

    train_pos_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    train_rev = [extract_multi_reviews(x) for x in train_instances]
    val_rev = [extract_multi_reviews(x) for x in val_instances]
    test_rev = [extract_multi_reviews(x) for x in test_queries]

    y1, y2, n_l1, n_l2 = parse_categories(train_instances)
    print(f"Category heads: L1={n_l1}, L2={n_l2} | Model={MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = MultiReviewBiEncoder(MODEL_NAME, n_l1, n_l2).to(DEVICE)

    doc_emb_zs = encode_docs(model.encoder, tokenizer, item_texts, desc="ZS Docs")
    vq_zs, vr_zs, vv_zs = encode_queries_multi(model, tokenizer, val_rev, desc="ZS Val")
    zs10, zs50, zs100 = eval_val_multi(vq_zs, vr_zs, vv_zs, doc_emb_zs, val_targets)
    print(f"[Zero-shot Multi-Review RoBERTa VAL] R@10={zs10:.4f} | R@50={zs50:.4f} | R@100={zs100:.4f}")
    del doc_emb_zs, vq_zs, vr_zs, vv_zs
    torch.cuda.empty_cache()

    def collate_p1(batch):
        rev_lists, metas_l, valids_l, docs, c1, c2 = zip(*batch)
        flat_revs = [t for sub in rev_lists for t in sub]
        r_enc = tokenizer(flat_revs, padding=True, truncation=True, max_length=REV_MAX_LEN, return_tensors="pt")
        d_enc = tokenizer(list(docs), padding=True, truncation=True, max_length=DOC_MAX_LEN, return_tensors="pt")
        return (
            r_enc,
            torch.from_numpy(np.stack(metas_l, axis=0)),
            torch.from_numpy(np.stack(valids_l, axis=0)),
            d_enc,
            torch.tensor(c1, dtype=torch.long),
            torch.tensor(c2, dtype=torch.long),
        )

    g1 = torch.Generator()
    g1.manual_seed(SEED)
    p1_loader = DataLoader(
        Phase1Dataset(train_rev, train_pos_ids, item_texts, y1, y2),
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
    for epoch in range(1, P1_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for r_enc, metas, valids, d_enc, c1, c2 in tqdm(p1_loader, desc=f"Phase1 E{epoch}/{P1_EPOCHS}"):
            r_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in r_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            metas = metas.to(DEVICE, non_blocking=True)
            valids = valids.to(DEVICE, non_blocking=True)
            c1 = c1.to(DEVICE, non_blocking=True)
            c2 = c2.to(DEVICE, non_blocking=True)
            bsz = c1.size(0)
            labels = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_raw, q_vec, rev_vecs = model.encode_queries(r_enc, metas, valids, bsz)
                d_vec = model.encode_flat(d_enc)
                logits = model.score_matrix(q_vec, rev_vecs, valids, d_vec) / TEMP
                loss_ret = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                q_cat = model.cat_norm(q_raw)
                loss_cat = 0.5 * (
                    F.cross_entropy(model.head_l1(q_cat), c1)
                    + F.cross_entropy(model.head_l2(q_cat), c2)
                )
                loss = loss_ret + CAT_WEIGHT * loss_cat

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_docs(model.encoder, tokenizer, item_texts, desc=f"Val Docs P1E{epoch}")
        vq, vr, vv = encode_queries_multi(model, tokenizer, val_rev, desc=f"Val Q P1E{epoch}")
        r10, r50, r100 = eval_val_multi(vq, vr, vv, doc_emb, val_targets)
        print(
            f"[Phase1 E{epoch}] loss={total_loss/len(p1_loader):.4f} | "
            f"R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            save_checkpoint(model, tokenizer, MR_CKPT)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")
        del doc_emb, vq, vr, vv
        torch.cuda.empty_cache()

    del optimizer, scheduler
    torch.cuda.empty_cache()

    load_checkpoint(model, MR_CKPT)
    model.encoder.gradient_checkpointing_enable()
    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v3.npy")

    def collate_p2(batch):
        rev_lists, metas_l, valids_l, pos_txts, pos_ids, neg_txts_l, neg_ids_l, c1, c2 = zip(*batch)
        flat_revs = [t for sub in rev_lists for t in sub]
        flat_negs = [t for sub in neg_txts_l for t in sub]
        flat_neg_ids = [nid for sub in neg_ids_l for nid in sub]
        all_docs = list(pos_txts) + flat_negs
        r_enc = tokenizer(flat_revs, padding=True, truncation=True, max_length=REV_MAX_LEN, return_tensors="pt")
        d_enc = tokenizer(all_docs, padding=True, truncation=True, max_length=DOC_MAX_LEN, return_tensors="pt")
        return (
            r_enc,
            torch.from_numpy(np.stack(metas_l, axis=0)),
            torch.from_numpy(np.stack(valids_l, axis=0)),
            d_enc,
            torch.tensor(list(pos_ids), dtype=torch.long),
            torch.tensor(list(pos_ids) + flat_neg_ids, dtype=torch.long),
            torch.tensor(c1, dtype=torch.long),
            torch.tensor(c2, dtype=torch.long),
        )

    g2 = torch.Generator()
    g2.manual_seed(SEED + 1)
    p2_loader = DataLoader(
        Phase2Dataset(train_rev, train_pos_ids, hard_negs, item_texts, y1, y2, num_negs=P2_HARD_NEGS),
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
        for r_enc, metas, valids, d_enc, pos_ids, all_doc_ids, c1, c2 in tqdm(
            p2_loader, desc=f"Phase2 E{epoch}/{P2_EPOCHS}"
        ):
            r_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in r_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            metas = metas.to(DEVICE, non_blocking=True)
            valids = valids.to(DEVICE, non_blocking=True)
            pos_ids = pos_ids.to(DEVICE, non_blocking=True)
            all_doc_ids = all_doc_ids.to(DEVICE, non_blocking=True)
            c1 = c1.to(DEVICE, non_blocking=True)
            c2 = c2.to(DEVICE, non_blocking=True)
            bsz = pos_ids.size(0)
            ar = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_raw, q_vec, rev_vecs = model.encode_queries(r_enc, metas, valids, bsz)
                d_vec = model.encode_flat(d_enc)
                logits = model.score_matrix(q_vec, rev_vecs, valids, d_vec) / TEMP
                same_item = pos_ids.unsqueeze(1) == all_doc_ids.unsqueeze(0)
                same_item[ar, ar] = False
                logits = logits.masked_fill(same_item, -1e4)
                loss_ret = 0.8 * F.cross_entropy(logits, ar) + 0.2 * F.cross_entropy(logits[:, :bsz].T, ar)
                q_cat = model.cat_norm(q_raw)
                loss_cat = 0.5 * (
                    F.cross_entropy(model.head_l1(q_cat), c1)
                    + F.cross_entropy(model.head_l2(q_cat), c2)
                )
                loss = loss_ret + CAT_WEIGHT * loss_cat

            optimizer2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer2.step()
            scheduler2.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_docs(model.encoder, tokenizer, item_texts, desc=f"Val Docs P2E{epoch}")
        vq, vr, vv = encode_queries_multi(model, tokenizer, val_rev, desc=f"Val Q P2E{epoch}")
        r10, r50, r100 = eval_val_multi(vq, vr, vv, doc_emb, val_targets)
        print(
            f"[Phase2 E{epoch}] loss={total_loss/len(p2_loader):.4f} | "
            f"R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            save_checkpoint(model, tokenizer, MR_CKPT)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")
        del doc_emb, vq, vr, vv
        torch.cuda.empty_cache()

    del optimizer2, scheduler2
    torch.cuda.empty_cache()

    load_checkpoint(model, MR_CKPT)
    mr_doc = encode_docs(model.encoder, tokenizer, item_texts, desc="Final MR Docs")
    mr_vq, mr_vr, mr_vv = encode_queries_multi(model, tokenizer, val_rev, desc="Final MR Val")
    mr_tq, mr_tr, mr_tv = encode_queries_multi(model, tokenizer, test_rev, desc="Final MR Test")

    np.savez(
        CACHE_DIR / "multirev_roberta_embs.npz",
        doc_emb=mr_doc.numpy().astype(np.float16),
        val_q_emb=mr_vq.numpy().astype(np.float16),
        val_rev_emb=mr_vr.numpy().astype(np.float16),
        val_valid=mr_vv.numpy().astype(np.float16),
        test_q_emb=mr_tq.numpy().astype(np.float16),
        test_rev_emb=mr_tr.numpy().astype(np.float16),
        test_valid=mr_tv.numpy().astype(np.float16),
    )
    print(f"Saved fp16 embeddings: {CACHE_DIR / 'multirev_roberta_embs.npz'}")

    del model
    torch.cuda.empty_cache()

    v2_tok = AutoTokenizer.from_pretrained(V2_CKPT)
    v2_model = load_backbone(V2_CKPT).to(DEVICE)
    val_q_v2 = [format_query_v2(x) for x in val_instances]
    test_q_v2 = [format_query_v2(x) for x in test_queries]

    c_doc = encode_docs(v2_model, v2_tok, item_texts, max_len=256, desc="Contriever Docs")
    c_val = encode_docs(v2_model, v2_tok, val_q_v2, max_len=384, desc="Contriever Val")
    c_test = encode_docs(v2_model, v2_tok, test_q_v2, max_len=384, desc="Contriever Test")

    np.savez(
        CACHE_DIR / "contriever_v2_embs.npz",
        doc_emb=c_doc.numpy().astype(np.float16),
        val_q_emb=c_val.numpy().astype(np.float16),
        test_q_emb=c_test.numpy().astype(np.float16),
    )
    print(f"Saved fp16 embeddings: {CACHE_DIR / 'contriever_v2_embs.npz'}")

    del v2_model
    torch.cuda.empty_cache()

    titles = [x.get("title", "") for x in catalog]
    stores = [x.get("store", "") for x in catalog]
    bodies = [f"{x.get('features', '')} {x.get('description', '')}".strip() for x in catalog]
    vec_t, Xt = build_bm25_field(titles, ngram_range=(1, 2), min_df=1, b=0.75)
    vec_s, Xs = build_bm25_field(stores, ngram_range=(1, 2), min_df=1, b=0.50)
    vec_b, Xb = build_bm25_field(bodies, ngram_range=(1, 2), min_df=2, max_features=300_000, b=0.75)

    Qt_val = encode_bm25_queries(val_instances, vec_t)
    Qs_val = encode_bm25_queries(val_instances, vec_s)
    Qb_val = encode_bm25_queries(val_instances, vec_b)

    mr_doc_gpu = mr_doc.to(DEVICE)
    c_doc_gpu = c_doc.to(DEVICE)

    bs = 128
    val_sa_l, val_sl_l, val_c_l, val_bm_l = [], [], [], []
    for start in range(0, len(val_instances), bs):
        end = min(start + bs, len(val_instances))
        sa, sl = compute_multi_scores_chunk(
            mr_vq[start:end], mr_vr[start:end], mr_vv[start:end], mr_doc_gpu
        )
        val_sa_l.append(sa.cpu().numpy())
        val_sl_l.append(sl.cpu().numpy())
        val_c_l.append(torch.matmul(c_val[start:end].to(DEVICE), c_doc_gpu.T).cpu().numpy())
        bm = (
            2.0 * (Qt_val[start:end] @ Xt).toarray()
            + 1.5 * (Qs_val[start:end] @ Xs).toarray()
            + 1.0 * (Qb_val[start:end] @ Xb).toarray()
        )
        val_bm_l.append(bm)

    val_sa = np.concatenate(val_sa_l, axis=0)
    val_sl = np.concatenate(val_sl_l, axis=0)
    val_mr = W_ATTN_TRAIN * val_sa + (1.0 - W_ATTN_TRAIN) * val_sl
    val_c = np.concatenate(val_c_l, axis=0)
    val_bm = np.concatenate(val_bm_l, axis=0)

    mr_val_hub = compute_multi_hubness_streaming(mr_vq, mr_vr, mr_vv, mr_doc_gpu)
    c_val_hub = compute_doc_hubness_fast(c_val, c_doc)

    print("\n[Val Multi-Review RoBERTa Alone + Hubness]")
    for beta in [0.0, 0.5, 0.7]:
        sc = val_mr - beta * mr_val_hub[None, :]
        top100 = np.argpartition(-sc, kth=99, axis=1)[:, :100]
        rar = np.arange(len(val_instances))[:, None]
        ranked = top100[rar, np.argsort(-sc[rar, top100], axis=1)]
        r10 = float(np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean())
        r50 = float(np.any(ranked[:, :50] == val_targets[:, None], axis=1).mean())
        r100 = float(np.any(ranked == val_targets[:, None], axis=1).mean())
        print(f"  MR-RoBERTa beta={beta:.1f} -> R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")

    mr_z = zscore_rows(val_mr - 0.7 * mr_val_hub[None, :])
    c_z = zscore_rows(val_c - 0.7 * c_val_hub[None, :])
    bm_z = zscore_rows(val_bm)

    best_cfg = (0.5, 0.10)
    best_ens_r10 = -1.0
    print("\n[Val Full 50k Stage-1 Ensemble: Multi-Review RoBERTa + Contriever v2 + BM25]")
    for w_mr in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]:
        for alpha in [0.05, 0.10, 0.15]:
            comb = w_mr * mr_z + (1.0 - w_mr) * c_z + alpha * bm_z
            top100 = np.argpartition(-comb, kth=99, axis=1)[:, :100]
            rar = np.arange(len(val_instances))[:, None]
            ranked = top100[rar, np.argsort(-comb[rar, top100], axis=1)]
            r10 = float(np.any(ranked[:, :10] == val_targets[:, None], axis=1).mean())
            r25 = float(np.any(ranked[:, :25] == val_targets[:, None], axis=1).mean())
            r50 = float(np.any(ranked[:, :50] == val_targets[:, None], axis=1).mean())
            r100 = float(np.any(ranked == val_targets[:, None], axis=1).mean())
            if alpha == 0.10 or r10 > best_ens_r10:
                print(
                    f"  w_mr={w_mr:.2f}, alpha={alpha:.2f} -> "
                    f"R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
                )
            if r10 > best_ens_r10:
                best_ens_r10 = r10
                best_cfg = (w_mr, alpha)

    w_mr_b, alpha_b = best_cfg
    print(f"Best v4 Stage-1 Ensemble: w_mr={w_mr_b}, alpha={alpha_b} (Val R@10={best_ens_r10:.4f})")

    del val_sa, val_sl, val_mr, val_c, val_bm, mr_z, c_z, bm_z

    mr_test_hub = compute_multi_hubness_streaming(mr_tq, mr_tr, mr_tv, mr_doc_gpu)
    c_test_hub = compute_doc_hubness_fast(c_test, c_doc)

    Qt_test = encode_bm25_queries(test_queries, vec_t)
    Qs_test = encode_bm25_queries(test_queries, vec_s)
    Qb_test = encode_bm25_queries(test_queries, vec_b)

    n_test = len(test_queries)
    pure_top10 = np.empty((n_test, 10), dtype=np.int32)
    ens_top10 = np.empty((n_test, 10), dtype=np.int32)

    for start in tqdm(range(0, n_test, bs), desc="Test Scoring v4"):
        end = min(start + bs, n_test)
        sa, sl = compute_multi_scores_chunk(
            mr_tq[start:end], mr_tr[start:end], mr_tv[start:end], mr_doc_gpu
        )
        mr_sc = (W_ATTN_TRAIN * sa + (1.0 - W_ATTN_TRAIN) * sl).cpu().numpy()
        c_sc = torch.matmul(c_test[start:end].to(DEVICE), c_doc_gpu.T).cpu().numpy()
        bm_sc = (
            2.0 * (Qt_test[start:end] @ Xt).toarray()
            + 1.5 * (Qs_test[start:end] @ Xs).toarray()
            + 1.0 * (Qb_test[start:end] @ Xb).toarray()
        )

        mr_adj = mr_sc - 0.7 * mr_test_hub[None, :]
        c_adj = c_sc - 0.7 * c_test_hub[None, :]
        r_ar = np.arange(end - start)[:, None]

        p_part = np.argpartition(-mr_adj, kth=9, axis=1)[:, :10]
        pure_top10[start:end] = p_part[r_ar, np.argsort(-mr_adj[r_ar, p_part], axis=1)]

        comb = w_mr_b * zscore_rows(mr_adj) + (1.0 - w_mr_b) * zscore_rows(c_adj) + alpha_b * zscore_rows(bm_sc)
        e_part = np.argpartition(-comb, kth=9, axis=1)[:, :10]
        ens_top10[start:end] = e_part[r_ar, np.argsort(-comb[r_ar, e_part], axis=1)]

    write_submission(SUB_DIR / "multireview_roberta_hub.csv", test_queries, pure_top10, catalog_ids)
    write_submission(SUB_DIR / "ensemble_v4_multirev.csv", test_queries, ens_top10, catalog_ids)
    print("Done! Ready for Wednesday Sinkhorn-Knopp / Dual-Softmax global matching.")


if __name__ == "__main__":
    main()
