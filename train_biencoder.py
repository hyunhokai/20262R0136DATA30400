import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
CKPT_DIR = BASE / "checkpoints" / "biencoder_v1"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = "/home/ec2-user/SageMaker/hf"

MODEL_NAME = "facebook/contriever-msmarco"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 4
BATCH_SIZE = 64
LR = 3e-5
TEMP = 0.05
Q_MAX_LEN = 320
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


def format_query(instance, words_per_review=75):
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


class PairDataset(Dataset):
    def __init__(self, queries, items):
        self.queries = queries
        self.items = items

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        return self.queries[idx], self.items[idx]


@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_len, batch_size=256):
    model.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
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
    train_d = [item_texts[id2idx[x["item_id"]]] for x in train_instances]
    val_q = [format_query(x) for x in val_instances]
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.gradient_checkpointing_enable()

    def collate_fn(batch):
        qs, ds = zip(*batch)
        q_enc = tokenizer(
            list(qs), padding=True, truncation=True, max_length=Q_MAX_LEN, return_tensors="pt"
        )
        d_enc = tokenizer(
            list(ds), padding=True, truncation=True, max_length=D_MAX_LEN, return_tensors="pt"
        )
        return q_enc, d_enc

    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(
        PairDataset(train_q, train_d),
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
        for q_enc, d_enc in tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            q_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in q_enc.items()}
            d_enc = {k: v.to(DEVICE, non_blocking=True) for k, v in d_enc.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vec = F.normalize(mean_pool(model(**q_enc).last_hidden_state, q_enc["attention_mask"]), p=2, dim=-1)
                d_vec = F.normalize(mean_pool(model(**d_enc).last_hidden_state, d_enc["attention_mask"]), p=2, dim=-1)
                logits = torch.matmul(q_vec, d_vec.T) / TEMP
                labels = torch.arange(logits.size(0), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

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
            model.save_pretrained(CKPT_DIR)
            tokenizer.save_pretrained(CKPT_DIR)
            print(f"  -> saved best checkpoint (R@10={best_r10:.4f})")

    best_model = AutoModel.from_pretrained(CKPT_DIR).to(DEVICE)
    doc_emb = encode_texts(best_model, tokenizer, item_texts, D_MAX_LEN)
    test_q = [format_query(x) for x in test_queries]
    test_emb = encode_texts(best_model, tokenizer, test_q, Q_MAX_LEN)
    test_top10 = search_topk(test_emb, doc_emb, top_k=10)

    out_path = SUB_DIR / "biencoder_v1.csv"
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, 11)]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, preds in zip(test_queries, test_top10):
            row = {"query_id": inst["query_id"]}
            for rank, idx in enumerate(preds, start=1):
                row[f"item_id_{rank}"] = catalog_ids[idx]
            writer.writerow(row)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
