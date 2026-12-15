import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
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
CKPT_DIR = BASE / "checkpoints" / "qwen3_emb_06b_lora"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TASK_INSTRUCT = (
    "Given five customer reviews of a product, retrieve the exact matching product catalog listing."
)

Q_MAX_LEN = 512
D_MAX_LEN = 320

P1_EPOCHS = 2
P1_BATCH = 48
P1_LR = 1.5e-4

P2_EPOCHS = 2
P2_BATCH = 24
P2_HARD_NEGS = 3
P2_LR = 5e-5

TEMP = 0.05
W_ATTN_MR = 0.55
LSE_GAMMA_MR = 5.0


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


def pack_reviews_with_rating(reviews, total_budget=380):
    words_list = []
    prefixes = []
    for r in reviews:
        if isinstance(r, dict):
            txt = str(r.get("text", "") or "")
            rating = r.get("rating")
            pref = f"({int(round(float(rating)))}/5) " if rating is not None else ""
        else:
            txt = str(r or "")
            pref = ""
        words_list.append(txt.split())
        prefixes.append(pref)
    n = len(words_list)
    if n == 0:
        return ""
    order = sorted(range(n), key=lambda i: len(words_list[i]))
    rem_budget = total_budget
    caps = [0] * n
    for pos, idx in enumerate(order):
        rem_cnt = n - pos
        cap = rem_budget // rem_cnt
        wlen = len(words_list[idx])
        if wlen <= cap:
            caps[idx] = wlen
            rem_budget -= wlen
        else:
            for rem_idx in order[pos:]:
                caps[rem_idx] = cap
            break
    chunks = [
        prefixes[i] + " ".join(words_list[i][: caps[i]])
        for i in range(n)
        if caps[i] > 0
    ]
    return " | ".join(chunks)


def format_query(instance):
    packed = pack_reviews_with_rating(instance["reviews"], total_budget=380)
    return f"Instruct: {TASK_INSTRUCT}\nQuery: {packed}"


def tokenize_left_eos(tokenizer, texts, max_len):
    raw = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1,
        padding=False,
    )["input_ids"]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    seqs = [ids + [eos_id] for ids in raw]
    max_l = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        l = len(s)
        input_ids[i, max_l - l :] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, max_l - l :] = 1
    return {"input_ids": input_ids, "attention_mask": attn_mask}


def last_token_pool(last_hidden_states, attention_mask):
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    bsz = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(bsz, device=last_hidden_states.device), seq_lens]


def load_qwen_base(name_or_path):
    try:
        m = AutoModel.from_pretrained(
            name_or_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    except Exception:
        m = AutoModel.from_pretrained(name_or_path, torch_dtype=torch.bfloat16)
    m.config.use_cache = False
    return m


def encode_batch_train(model, enc):
    out = model(**enc).last_hidden_state
    vec = last_token_pool(out, enc["attention_mask"])
    return F.normalize(vec.float(), p=2, dim=-1)


@torch.inference_mode()
def encode_texts(model, tokenizer, texts, max_len, batch_size=96, desc="Encoding"):
    model.eval()
    lens = np.array([len(t) for t in texts], dtype=np.int32)
    order = np.argsort(lens, kind="mergesort")
    sorted_texts = [texts[i] for i in order]

    embs = []
    for i in tqdm(range(0, len(sorted_texts), batch_size), desc=desc):
        batch = sorted_texts[i : i + batch_size]
        enc = tokenize_left_eos(tokenizer, batch, max_len)
        enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc).last_hidden_state
            vec = last_token_pool(out, enc["attention_mask"])
            vec = F.normalize(vec.float(), p=2, dim=-1)
        embs.append(vec.cpu())

    sorted_emb = torch.cat(embs, dim=0)
    out_emb = torch.empty_like(sorted_emb)
    out_emb[order] = sorted_emb
    return out_emb


@torch.inference_mode()
def eval_val_dense(q_emb, doc_emb, targets, batch_size=512):
    doc_gpu = doc_emb.to(DEVICE)
    top100_list = []
    for i in range(0, q_emb.size(0), batch_size):
        q = q_emb[i : i + batch_size].to(DEVICE)
        sc = torch.matmul(q, doc_gpu.T)
        top100_list.append(torch.topk(sc, k=100, dim=1).indices.cpu().numpy())
    top100 = np.concatenate(top100_list, axis=0)
    r1 = float((top100[:, 0] == targets).mean())
    r10 = float(np.any(top100[:, :10] == targets[:, None], axis=1).mean())
    r50 = float(np.any(top100[:, :50] == targets[:, None], axis=1).mean())
    r100 = float(np.any(top100 == targets[:, None], axis=1).mean())
    return r1, r10, r50, r100


class Phase1Dataset(Dataset):
    def __init__(self, queries, items):
        self.queries = queries
        self.items = items

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        return self.queries[idx], self.items[idx]


class Phase2Dataset(Dataset):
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
        p1 = [int(pool[random.randint(0, 9)])]
        rest = [int(x) for x in pool[10:45] if int(x) != p1[0]]
        extra = random.sample(rest, self.num_negs - 1)
        neg_ids = p1 + extra
        pos_id = int(self.pos_ids[idx])
        return (
            self.queries[idx],
            self.item_texts[pos_id],
            pos_id,
            [self.item_texts[n] for n in neg_ids],
            neg_ids,
        )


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
    s_lse = (torch.logsumexp(s_rev * LSE_GAMMA_MR, dim=1) - torch.log(cnt)) / LSE_GAMMA_MR
    return W_ATTN_MR * s_attn + (1.0 - W_ATTN_MR) * s_lse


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
def extract_topk(S_mat, col_bias, top_k=100, row_slice=None, bs=512):
    start_all, end_all = (0, S_mat.shape[0]) if row_slice is None else row_slice
    n_rows = end_all - start_all
    idx_out = np.empty((n_rows, top_k), dtype=np.int32)
    sc_out = np.empty((n_rows, top_k), dtype=np.float32)
    for off in range(0, n_rows, bs):
        r0 = start_all + off
        r1 = min(start_all + off + bs, end_all)
        blk = S_mat[r0:r1].float() + col_bias.unsqueeze(0)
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
    for i in range(n_q):
        mp = dict(zip(src_idx[i].tolist(), src_z[i].tolist()))
        vals = []
        for j, d in enumerate(target_idx[i].tolist()):
            if d in mp:
                out[i, j] = mp[d]
                vals.append(mp[d])
        if vals:
            fill = float(np.percentile(vals, 15))
            for j, d in enumerate(target_idx[i].tolist()):
                if d not in mp:
                    out[i, j] = fill
    return out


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
    train_d = [item_texts[i] for i in train_pos_ids]
    val_q = [format_query(x) for x in val_instances]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)
    test_q = [format_query(x) for x in test_queries]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_qwen_base(MODEL_NAME).to(DEVICE)

    zs_doc = encode_texts(base_model, tokenizer, item_texts, D_MAX_LEN, batch_size=128, desc="ZS Qwen3 Docs")
    zs_val = encode_texts(base_model, tokenizer, val_q, Q_MAX_LEN, batch_size=96, desc="ZS Qwen3 Val")
    r1, r10, r50, r100 = eval_val_dense(zs_val, zs_doc, val_targets)
    print(f"[Zero-shot Qwen3-Embedding-0.6B VAL] R@1={r1:.4f} | R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
    del zs_doc, zs_val
    torch.cuda.empty_cache()

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    def collate_p1(batch):
        qs, ds = zip(*batch)
        return tokenize_left_eos(tokenizer, list(qs), Q_MAX_LEN), tokenize_left_eos(tokenizer, list(ds), D_MAX_LEN)

    g1 = torch.Generator()
    g1.manual_seed(SEED)
    p1_loader = DataLoader(
        Phase1Dataset(train_q, train_d),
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
        for q_enc, d_enc in tqdm(p1_loader, desc=f"Qwen3 P1 E{epoch}/{P1_EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            bsz = q_enc["input_ids"].size(0)
            labels = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vec = encode_batch_train(model, q_enc)
                d_vec = encode_batch_train(model, d_enc)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_texts(model, tokenizer, item_texts, D_MAX_LEN, batch_size=128, desc=f"Val Docs P1E{epoch}")
        val_emb = encode_texts(model, tokenizer, val_q, Q_MAX_LEN, batch_size=96, desc=f"Val Q P1E{epoch}")
        r1, r10, r50, r100 = eval_val_dense(val_emb, doc_emb, val_targets)
        print(
            f"[Qwen3 Phase1 E{epoch}] loss={total_loss/len(p1_loader):.4f} | "
            f"R@1={r1:.4f} | R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best LoRA checkpoint (R@10={best_r10:.4f})")
        del doc_emb, val_emb
        torch.cuda.empty_cache()

    del optimizer, scheduler
    torch.cuda.empty_cache()

    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v3.npy")

    def collate_p2(batch):
        qs, pos_txts, pos_ids, neg_txts_l, neg_ids_l = zip(*batch)
        flat_negs = [t for sub in neg_txts_l for t in sub]
        flat_neg_ids = [nid for sub in neg_ids_l for nid in sub]
        all_docs = list(pos_txts) + flat_negs
        return (
            tokenize_left_eos(tokenizer, list(qs), Q_MAX_LEN),
            tokenize_left_eos(tokenizer, all_docs, D_MAX_LEN),
            torch.tensor(list(pos_ids), dtype=torch.long),
            torch.tensor(list(pos_ids) + flat_neg_ids, dtype=torch.long),
        )

    g2 = torch.Generator()
    g2.manual_seed(SEED + 1)
    p2_loader = DataLoader(
        Phase2Dataset(train_q, train_pos_ids, hard_negs, item_texts, num_negs=P2_HARD_NEGS),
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
        for q_enc, d_enc, pos_ids, all_doc_ids in tqdm(p2_loader, desc=f"Qwen3 P2 E{epoch}/{P2_EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}
            pos_ids = pos_ids.to(DEVICE, non_blocking=True)
            all_doc_ids = all_doc_ids.to(DEVICE, non_blocking=True)
            bsz = pos_ids.size(0)
            ar = torch.arange(bsz, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vec = encode_batch_train(model, q_enc)
                d_vec = encode_batch_train(model, d_enc)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                same_item = pos_ids.unsqueeze(1) == all_doc_ids.unsqueeze(0)
                same_item[ar, ar] = False
                logits = logits.masked_fill(same_item, -1e4)
                loss = 0.8 * F.cross_entropy(logits, ar) + 0.2 * F.cross_entropy(logits[:, :bsz].T, ar)

            optimizer2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer2.step()
            scheduler2.step()
            total_loss += loss.item()

        torch.cuda.empty_cache()
        doc_emb = encode_texts(model, tokenizer, item_texts, D_MAX_LEN, batch_size=128, desc=f"Val Docs P2E{epoch}")
        val_emb = encode_texts(model, tokenizer, val_q, Q_MAX_LEN, batch_size=96, desc=f"Val Q P2E{epoch}")
        r1, r10, r50, r100 = eval_val_dense(val_emb, doc_emb, val_targets)
        print(
            f"[Qwen3 Phase2 E{epoch}] loss={total_loss/len(p2_loader):.4f} | "
            f"R@1={r1:.4f} | R@10={r10:.4f} | R@50={r50:.4f} | R@100={r100:.4f}"
        )
        if r10 > best_r10:
            best_r10 = r10
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best LoRA checkpoint (R@10={best_r10:.4f})")
        del doc_emb, val_emb
        torch.cuda.empty_cache()

    del model, base_model, optimizer2, scheduler2
    torch.cuda.empty_cache()

    print("\nMerging best LoRA adapter for fast full-catalog encoding...")
    merged_base = load_qwen_base(MODEL_NAME).to(DEVICE)
    merged_model = PeftModel.from_pretrained(merged_base, CKPT_DIR).merge_and_unload()

    q3_doc = encode_texts(merged_model, tokenizer, item_texts, D_MAX_LEN, batch_size=128, desc="Final Qwen3 Docs")
    q3_val = encode_texts(merged_model, tokenizer, val_q, Q_MAX_LEN, batch_size=96, desc="Final Qwen3 Val")
    q3_test = encode_texts(merged_model, tokenizer, test_q, Q_MAX_LEN, batch_size=96, desc="Final Qwen3 Test")
    q3_train = encode_texts(merged_model, tokenizer, train_q, Q_MAX_LEN, batch_size=96, desc="Final Qwen3 Train")

    np.savez(
        CACHE_DIR / "qwen3_06b_embs.npz",
        doc_emb=q3_doc.numpy().astype(np.float16),
        val_q_emb=q3_val.numpy().astype(np.float16),
        test_q_emb=q3_test.numpy().astype(np.float16),
    )
    print(f"Saved fp16 embeddings: {CACHE_DIR / 'qwen3_06b_embs.npz'}")

    del merged_model, merged_base
    torch.cuda.empty_cache()

    print("\nCaching train_hard_negs_v5.npy from Qwen3-0.6B...")
    q3_doc_gpu = q3_doc.to(DEVICE, dtype=torch.float32)
    tr_negs = np.empty((len(train_instances), 50), dtype=np.int32)
    for start in tqdm(range(0, len(train_instances), 512), desc="Train Hard Negs v5"):
        end = min(start + 512, len(train_instances))
        sc = torch.matmul(q3_train[start:end].to(DEVICE, dtype=torch.float32), q3_doc_gpu.T)
        top55 = torch.topk(sc, k=55, dim=1).indices.cpu().numpy()
        for i in range(end - start):
            tgt = int(train_pos_ids[start + i])
            tr_negs[start + i] = [int(x) for x in top55[i] if int(x) != tgt][:50]
    np.save(CACHE_DIR / "train_hard_negs_v5.npy", tr_negs)
    del q3_train

    all_instances = val_instances + test_queries
    n_val = len(val_instances)
    n_all = len(all_instances)
    n_docs = len(catalog)

    print("\nBuilding Multi-field BM25 + Loading Cached Contriever & MR-RoBERTa Embeddings...")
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
    q3_q_all = torch.cat([q3_val, q3_test], dim=0)

    S_q3 = torch.empty((n_all, n_docs), dtype=torch.float16, device=DEVICE)
    S_ens = torch.empty((n_all, n_docs), dtype=torch.float16, device=DEVICE)

    for start in tqdm(range(0, n_all, 256), desc="Building Full v5 Matrices"):
        end = min(start + 256, n_all)
        q3_sc = torch.matmul(q3_q_all[start:end].to(DEVICE, dtype=torch.float32), q3_doc_gpu.T)
        c_sc = torch.matmul(c_q_all[start:end].to(DEVICE, dtype=torch.float32), c_doc_gpu.T)
        mr_sc = compute_mr_scores_chunk(mr_q_all[start:end], mr_r_all[start:end], mr_v_all[start:end], mr_doc_gpu)
        bm_np = (
            2.0 * (Qt_all[start:end] @ Xt).toarray()
            + 1.5 * (Qs_all[start:end] @ Xs).toarray()
            + 1.0 * (Qb_all[start:end] @ Xb).toarray()
        )
        bm_sc = torch.from_numpy(bm_np).to(DEVICE, dtype=torch.float32)

        q3_z = zscore_torch(q3_sc)
        S_q3[start:end] = q3_z.half()
        ens_z = 0.55 * q3_z + 0.25 * zscore_torch(c_sc) + 0.14 * zscore_torch(mr_sc) + 0.06 * zscore_torch(bm_sc)
        S_ens[start:end] = ens_z.half()

    del q3_doc_gpu, mr_doc_gpu, c_doc_gpu, mr_q_all, mr_r_all, mr_v_all, c_q_all, q3_q_all
    torch.cuda.empty_cache()

    print("\n[Qwen3-0.6B Alone + Transductive Hubness]")
    q3_hub = topk_hub_bias(S_q3, ratio=0.005)
    best_q3_b, best_q3_r10 = 0.7, -1.0
    for beta in [0.0, 0.5, 0.7, 0.9]:
        idx_v, _ = extract_topk(S_q3, -beta * q3_hub, top_k=100, row_slice=(0, n_val))
        r1, r5, r10, r25, r50, r100 = eval_recall_np(idx_v, val_targets)
        print(f"  Qwen3 beta={beta:.1f} -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
        if r10 > best_q3_r10:
            best_q3_r10 = r10
            best_q3_b = beta

    q3_test_hub = topk_hub_bias(S_q3[n_val:], ratio=0.005)
    q3_t10, _ = extract_topk(S_q3[n_val:], -best_q3_b * q3_test_hub, top_k=10)
    write_submission(SUB_DIR / "qwen3_06b_hub.csv", test_queries, q3_t10, catalog_ids)
    del S_q3
    torch.cuda.empty_cache()

    print("\n[v5 Stage-1 Ensemble (Qwen3-0.6B + Contriever + MR-RoBERTa + BM25) + Hubness]")
    ens_hub = topk_hub_bias(S_ens, ratio=0.005)
    best_e_b, best_e_r10 = 0.7, -1.0
    for beta in [0.0, 0.5, 0.7, 0.9]:
        idx_v, _ = extract_topk(S_ens, -beta * ens_hub, top_k=100, row_slice=(0, n_val))
        r1, r5, r10, r25, r50, r100 = eval_recall_np(idx_v, val_targets)
        print(f"  v5-Ens beta={beta:.1f} -> R@1={r1:.4f} | R@10={r10:.4f} | R@25={r25:.4f} | R@50={r50:.4f} | R@100={r100:.4f}")
        if r10 > best_e_r10:
            best_e_r10 = r10
            best_e_b = beta

    val_top100, val_sc100 = extract_topk(S_ens, -best_e_b * ens_hub, top_k=100, row_slice=(0, n_val))
    ens_test_hub = topk_hub_bias(S_ens[n_val:], ratio=0.005)
    test_top100, test_sc100 = extract_topk(S_ens[n_val:], -best_e_b * ens_test_hub, top_k=100)

    write_submission(SUB_DIR / "ensemble_v5_qwen3_stage1.csv", test_queries, test_top100[:, :10], catalog_ids)
    np.savez_compressed(CACHE_DIR / "val_cand100_v5.npz", indices=val_top100, scores=val_sc100)
    np.savez_compressed(CACHE_DIR / "test_cand100_v5.npz", indices=test_top100, scores=test_sc100)

    print("\n[Immediate Blend: v5 Stage-1 + Cached ELECTRA & MiniLM]")
    el_val = np.load(CACHE_DIR / "val_rerank_electra_top40.npz")
    el_test = np.load(CACHE_DIR / "test_rerank_electra_top40.npz")
    mr_val = np.load(CACHE_DIR / "val_rerank_minilm.npz")
    mr_test = np.load(CACHE_DIR / "test_rerank_minilm.npz")

    v_s1_z = zscore_np(val_sc100)
    v_el_z = align_scores(val_top100, el_val["indices"], el_val["electra_scores"])
    v_ml_z = align_scores(val_top100, mr_val["indices"], mr_val["rerank_scores"])

    best_bl = (-1.0, (0.0, 0.0))
    for w_el in [0.0, 0.10, 0.20, 0.30]:
        for w_ml in [0.0, 0.05, 0.15]:
            sc = v_s1_z + w_el * v_el_z + w_ml * v_ml_z
            ranked = np.take_along_axis(val_top100, np.argsort(-sc, axis=1), axis=1)
            r1, r5, r10, _, _, _ = eval_recall_np(ranked, val_targets)
            if r10 > best_bl[0]:
                best_bl = (r10, (w_el, w_ml))
                print(f"  * w_el={w_el:.2f}, w_ml={w_ml:.2f} -> R@1={r1:.4f} | R@5={r5:.4f} | R@10={r10:.4f}")

    w_el_b, w_ml_b = best_bl[1]
    t_s1_z = zscore_np(test_sc100)
    t_el_z = align_scores(test_top100, el_test["indices"], el_test["electra_scores"])
    t_ml_z = align_scores(test_top100, mr_test["indices"], mr_test["rerank_scores"])
    t_sc = t_s1_z + w_el_b * t_el_z + w_ml_b * t_ml_z
    t_top10 = np.take_along_axis(test_top100, np.argsort(-t_sc, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "ensemble_v5_qwen3_reranked.csv", test_queries, t_top10, catalog_ids)
    print("ALL DONE! Ready for Qwen3-Reranker LoRA next.")


if __name__ == "__main__":
    main()
