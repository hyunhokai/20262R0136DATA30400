import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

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
CKPT_DIR = BASE / "checkpoints" / "qwen3_reranker_06b_lora"
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
INSTRUCTION = (
    "Given five customer reviews of a product, determine whether the candidate product catalog "
    "listing is the exact matching product."
)

TOP_K_RERANK = 30
MAX_Q_TOKENS = 290
MAX_D_TOKENS = 140

EPOCHS = 1
NUM_HARD_NEGS = 2
BATCH_QUERIES = 8
GRAD_ACCUM = 2
LR = 1.0e-4


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def truncate_words(text, max_words):
    if not text:
        return ""
    return " ".join(str(text).split()[:max_words])


def format_item(item):
    parts = [f"Title: {truncate_words(item.get('title', ''), 45)}"]
    if item.get("store"):
        parts.append(f"Store: {truncate_words(item['store'], 15)}")
    if item.get("features"):
        parts.append(f"Features: {truncate_words(item['features'], 60)}")
    if item.get("description"):
        parts.append(f"Description: {truncate_words(item['description'], 30)}")
    return " | ".join(parts)


def pack_reviews_with_rating(reviews, total_budget=180):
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


def build_q_prefix_str(instance):
    packed = pack_reviews_with_rating(instance["reviews"], total_budget=180)
    return f"{PREFIX}<Instruct>: {INSTRUCTION}\n<Query>: {packed}\n<Document>:"


def pretokenize_lists(tokenizer, texts, max_len, prefix_space=False, suffix_ids=None, desc="Tokenizing"):
    out = []
    for t in tqdm(texts, desc=desc):
        s = (" " + t) if prefix_space else t
        ids = tokenizer.encode(s, add_special_tokens=False)[:max_len]
        if suffix_ids is not None:
            ids = ids + suffix_ids
        out.append(ids)
    return out


def get_backbone_and_yesno(model, true_id, false_id):
    m = model.get_base_model() if isinstance(model, PeftModel) else model
    yes_no_w = m.lm_head.weight[[true_id, false_id]]
    return m.model, yes_no_w


def load_reranker_base(name_or_path):
    try:
        m = AutoModelForCausalLM.from_pretrained(
            name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    except Exception:
        m = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=torch.bfloat16)
    return m


def pad_right(seqs, pad_id):
    max_l = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
    seq_idx = torch.empty(bsz, dtype=torch.long)
    for i, s in enumerate(seqs):
        l = len(s)
        input_ids[i, :l] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, :l] = 1
        seq_idx[i] = l - 1
    return input_ids, attn_mask, seq_idx


def repeat_past_kv(pkv, repeats):
    if hasattr(pkv, "batch_repeat_interleave"):
        pkv.batch_repeat_interleave(repeats)
        return pkv
    from transformers.cache_utils import DynamicCache
    new_cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(zip(pkv.key_cache, pkv.value_cache)):
        new_cache.update(k.repeat(repeats, 1, 1, 1), v.repeat(repeats, 1, 1, 1), layer_idx)
    return new_cache


@torch.inference_mode()
def score_one_query_kv(backbone, yes_no_w, q_ids_list, d_ids_lists, pad_id):
    k = len(d_ids_lists)
    l_q = len(q_ids_list)
    q_ids = torch.tensor([q_ids_list], dtype=torch.long, device=DEVICE)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_p = backbone(input_ids=q_ids, use_cache=True)
        pkv = repeat_past_kv(out_p.past_key_values, k)

        d_ids, d_mask, seq_idx = pad_right(d_ids_lists, pad_id)
        d_ids = d_ids.to(DEVICE, non_blocking=True)
        d_mask = d_mask.to(DEVICE, non_blocking=True)
        seq_idx = seq_idx.to(DEVICE, non_blocking=True)
        l_d = d_ids.size(1)

        full_mask = torch.cat(
            [torch.ones((k, l_q), dtype=torch.long, device=DEVICE), d_mask], dim=1
        )
        cache_pos = torch.arange(l_q, l_q + l_d, dtype=torch.long, device=DEVICE)
        pos_ids = cache_pos.unsqueeze(0).expand(k, -1)

        out_d = backbone(
            input_ids=d_ids,
            attention_mask=full_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=pkv,
            use_cache=False,
        )
        last_h = out_d.last_hidden_state[torch.arange(k, device=DEVICE), seq_idx]
        logits_2 = F.linear(last_h, yes_no_w)
        scores = (logits_2[:, 0] - logits_2[:, 1]).float().cpu().numpy()
    return scores


@torch.inference_mode()
def score_pairs_standard(backbone, yes_no_w, q_ids_all, d_ids_all, cand_indices, pad_id, bs=32, desc="Scoring"):
    n_q, k = cand_indices.shape
    q_idx_flat = np.repeat(np.arange(n_q, dtype=np.int32), k)
    d_idx_flat = cand_indices.reshape(-1).astype(np.int32)

    q_lens = np.array([len(x) for x in q_ids_all], dtype=np.int32)
    d_lens = np.array([len(x) for x in d_ids_all], dtype=np.int32)
    order = np.argsort(q_lens[q_idx_flat] + d_lens[d_idx_flat], kind="mergesort")

    sorted_scores = np.empty(n_q * k, dtype=np.float32)
    for pos in tqdm(range(0, n_q * k, bs), desc=desc):
        sl = order[pos : pos + bs]
        seqs = [q_ids_all[q_idx_flat[i]] + d_ids_all[d_idx_flat[i]] for i in sl]
        inp, mask, seq_idx = pad_right(seqs, pad_id)
        inp = inp.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)
        seq_idx = seq_idx.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=inp, attention_mask=mask, use_cache=False)
            last_h = out.last_hidden_state[torch.arange(inp.size(0), device=DEVICE), seq_idx]
            logits_2 = F.linear(last_h, yes_no_w)
            sc = (logits_2[:, 0] - logits_2[:, 1]).float().cpu().numpy()
        sorted_scores[pos : pos + len(sl)] = sc

    scores = np.empty_like(sorted_scores)
    scores[order] = sorted_scores
    return scores.reshape(n_q, k)


@torch.inference_mode()
def check_kv_cache_exact(model, true_id, false_id, q_ids_all, d_ids_all, cand_indices, pad_id):
    model.eval()
    backbone, yes_no_w = get_backbone_and_yesno(model, true_id, false_id)
    try:
        sub_cands = cand_indices[:1, :4]
        kv_sc = score_one_query_kv(
            backbone, yes_no_w, q_ids_all[0], [d_ids_all[int(d)] for d in sub_cands[0]], pad_id
        )
        std_sc = score_pairs_standard(
            backbone, yes_no_w, q_ids_all[:1], d_ids_all, sub_cands, pad_id, bs=4, desc="KV-Check"
        )[0]
        diff = float(np.max(np.abs(kv_sc - std_sc)))
        print(f"[KV-Cache Sanity Check] max_abs_diff={diff:.5f} | kv={np.round(kv_sc, 3)} | std={np.round(std_sc, 3)}")
        return diff < 0.10
    except Exception as e:
        print(f"[KV-Cache Fallback] error={e}; using standard inference.")
        return False


@torch.inference_mode()
def score_candidates(model, true_id, false_id, q_ids_all, d_ids_all, cand_indices, pad_id, use_kv=True, desc="Scoring"):
    model.eval()
    backbone, yes_no_w = get_backbone_and_yesno(model, true_id, false_id)
    if not use_kv:
        return score_pairs_standard(backbone, yes_no_w, q_ids_all, d_ids_all, cand_indices, pad_id, bs=32, desc=desc)

    n_q, k = cand_indices.shape
    scores = np.empty((n_q, k), dtype=np.float32)
    for i in tqdm(range(n_q), desc=desc):
        d_lists = [d_ids_all[int(d)] for d in cand_indices[i]]
        scores[i] = score_one_query_kv(backbone, yes_no_w, q_ids_all[i], d_lists, pad_id)
    return scores


class ListwiseRerankDataset(Dataset):
    def __init__(self, q_ids, pos_ids, hard_negs, d_ids):
        self.q_ids = q_ids
        self.pos_ids = pos_ids
        self.hard_negs = hard_negs
        self.d_ids = d_ids

    def __len__(self):
        return len(self.q_ids)

    def __getitem__(self, idx):
        pool = self.hard_negs[idx]
        n1 = int(pool[random.randint(0, 9)])
        pool2 = [int(x) for x in pool[10:35] if int(x) != n1]
        n2 = random.choice(pool2)
        pos_id = int(self.pos_ids[idx])
        cands = [pos_id, n1, n2]
        q = self.q_ids[idx]
        return [q + self.d_ids[c] for c in cands]


class ListwiseCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        bsz = len(batch)
        k_cands = len(batch[0])
        flat_seqs = [s for row in batch for s in row]
        inp, mask, seq_idx = pad_right(flat_seqs, self.pad_id)
        return inp, mask, seq_idx, bsz, k_cands


def zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    return (x - mu) / sd


def eval_recall(cand_indices, scores, targets, ks=(1, 5, 10, 20, 30)):
    order = np.argsort(-scores, axis=1)
    ranked = np.take_along_axis(cand_indices, order, axis=1)
    res = {}
    for k in ks:
        kk = min(k, ranked.shape[1])
        res[k] = float(np.any(ranked[:, :kk] == targets[:, None], axis=1).mean())
    return res, ranked


def align_scores(target_idx, src_idx, src_scores):
    src_z = zscore_rows(src_scores)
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

    train_pos_ids = np.array([id2idx[x["item_id"]] for x in train_instances], dtype=np.int32)
    val_targets = np.array([id2idx[x["item_id"]] for x in val_instances], dtype=np.int32)

    v5_val = np.load(CACHE_DIR / "val_cand100_v5.npz")
    v5_test = np.load(CACHE_DIR / "test_cand100_v5.npz")
    hard_negs = np.load(CACHE_DIR / "train_hard_negs_v5.npy")

    val_topK = v5_val["indices"][:, :TOP_K_RERANK]
    val_v5_sc = v5_val["scores"][:, :TOP_K_RERANK]
    test_topK = v5_test["indices"][:, :TOP_K_RERANK]
    test_v5_sc = v5_test["scores"][:, :TOP_K_RERANK]

    base_res, _ = eval_recall(val_topK, val_v5_sc, val_targets)
    print(
        f"[v5 Stage-1 Top-{TOP_K_RERANK} Pool] "
        f"R@1={base_res[1]:.4f} | R@5={base_res[5]:.4f} | R@10={base_res[10]:.4f} | "
        f"R@20={base_res[20]:.4f} | R@30={base_res[30]:.4f}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    true_id = tokenizer.convert_tokens_to_ids("yes")
    false_id = tokenizer.convert_tokens_to_ids("no")
    assert true_id is not None and false_id is not None and true_id != false_id
    print(f"Token IDs -> yes={true_id}, no={false_id}, pad={pad_id}")

    suffix_ids = tokenizer.encode(SUFFIX, add_special_tokens=False)
    d_ids_all = pretokenize_lists(
        tokenizer, item_texts, MAX_D_TOKENS, prefix_space=True, suffix_ids=suffix_ids, desc="Tok Docs"
    )
    val_q_ids = pretokenize_lists(
        tokenizer, [build_q_prefix_str(x) for x in val_instances], MAX_Q_TOKENS, desc="Tok Val Q"
    )
    train_q_ids = pretokenize_lists(
        tokenizer, [build_q_prefix_str(x) for x in train_instances], MAX_Q_TOKENS, desc="Tok Train Q"
    )
    test_q_ids = pretokenize_lists(
        tokenizer, [build_q_prefix_str(x) for x in test_queries], MAX_Q_TOKENS, desc="Tok Test Q"
    )

    base_model = load_reranker_base(MODEL_NAME).to(DEVICE)
    use_kv = check_kv_cache_exact(base_model, true_id, false_id, val_q_ids, d_ids_all, val_topK, pad_id)

    zs_scores = score_candidates(
        base_model, true_id, false_id, val_q_ids, d_ids_all, val_topK, pad_id, use_kv=use_kv, desc="ZS Qwen3-Reranker Val"
    )
    zs_res, _ = eval_recall(val_topK, zs_scores, val_targets)
    print(
        f"[Zero-shot Qwen3-Reranker-0.6B VAL] "
        f"R@1={zs_res[1]:.4f} | R@5={zs_res[5]:.4f} | R@10={zs_res[10]:.4f} | R@20={zs_res[20]:.4f}"
    )
    np.savez_compressed(CACHE_DIR / "val_rerank_qwen3_zs_top30.npz", indices=val_topK, scores=zs_scores)

    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        ListwiseRerankDataset(train_q_ids, train_pos_ids, hard_negs, d_ids_all),
        batch_size=BATCH_QUERIES,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
        generator=g,
        collate_fn=ListwiseCollator(pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = (len(train_loader) + GRAD_ACCUM - 1) // GRAD_ACCUM
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    backbone_tr, yes_no_w_tr = get_backbone_and_yesno(model, true_id, false_id)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for step, (inp, mask, seq_idx, bsz, k_cands) in enumerate(
            tqdm(train_loader, desc=f"Qwen3-Reranker E{epoch}/{EPOCHS}"), start=1
        ):
            inp = inp.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            seq_idx = seq_idx.to(DEVICE, non_blocking=True)
            labels = torch.zeros(bsz, dtype=torch.long, device=DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone_tr(input_ids=inp, attention_mask=mask, use_cache=False)
                last_h = out.last_hidden_state[torch.arange(inp.size(0), device=DEVICE), seq_idx]
                logits_2 = F.linear(last_h, yes_no_w_tr)
                scores_flat = (logits_2[:, 0] - logits_2[:, 1]).float().view(bsz, k_cands)
                loss = F.cross_entropy(scores_flat, labels)

            total_loss += loss.item()
            (loss / GRAD_ACCUM).backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        print(f"[Epoch {epoch} Train Finished] avg_loss={total_loss/len(train_loader):.4f}")
        model.save_pretrained(CKPT_DIR)
        tokenizer.save_pretrained(CKPT_DIR)
        print(f"Saved LoRA checkpoint to {CKPT_DIR}")

    del model, base_model, optimizer, scheduler
    torch.cuda.empty_cache()

    print("\nMerging LoRA weights for fast Prefix KV-Cache inference...")
    merged_base = load_reranker_base(MODEL_NAME).to(DEVICE)
    merged_model = PeftModel.from_pretrained(merged_base, CKPT_DIR).merge_and_unload()
    merged_model.eval()
    merged_model.config.use_cache = True

    val_scores = score_candidates(
        merged_model, true_id, false_id, val_q_ids, d_ids_all, val_topK, pad_id, use_kv=use_kv, desc="Val Qwen3-Reranker Top-30"
    )
    ft_res, _ = eval_recall(val_topK, val_scores, val_targets)
    print(
        f"[Fine-tuned Qwen3-Reranker-0.6B VAL] "
        f"R@1={ft_res[1]:.4f} | R@5={ft_res[5]:.4f} | R@10={ft_res[10]:.4f} | R@20={ft_res[20]:.4f}"
    )

    val_qr_z = zscore_rows(val_scores)
    val_v5_z = zscore_rows(val_v5_sc)

    el_val = np.load(CACHE_DIR / "val_rerank_electra_top40.npz")
    el_test = np.load(CACHE_DIR / "test_rerank_electra_top40.npz")
    val_el_z = align_scores(val_topK, el_val["indices"], el_val["electra_scores"])

    has_tax = (CACHE_DIR / "val_labelgcn_v5.npz").exists()
    if has_tax:
        val_tax_z = zscore_rows(np.load(CACHE_DIR / "val_labelgcn_v5.npz")["tax_cos_all"][:, :TOP_K_RERANK])
        test_tax_z = zscore_rows(np.load(CACHE_DIR / "test_labelgcn_v5.npz")["tax_cos_all"][:, :TOP_K_RERANK])
    else:
        val_tax_z = np.zeros_like(val_qr_z)
        test_tax_z = np.zeros_like(test_v5_sc)

    best_cfg = (0.5, 0.1, 0.0)
    best_r10 = -1.0
    print("\n[Val Fusion Grid: Qwen3-Reranker + v5 Stage-1 + ELECTRA + LabelGCN]")
    for w_v5 in [0.0, 0.3, 0.5, 0.7, 1.0, 1.3]:
        for w_el in [0.0, 0.10, 0.20]:
            for w_tx in ([0.0, 0.08, 0.15] if has_tax else [0.0]):
                sc = val_qr_z + w_v5 * val_v5_z + w_el * val_el_z + w_tx * val_tax_z
                res, _ = eval_recall(val_topK, sc, val_targets, ks=(1, 5, 10))
                if res[10] > best_r10:
                    best_r10 = res[10]
                    best_cfg = (w_v5, w_el, w_tx)
                    print(
                        f"  * w_v5={w_v5:.2f}, w_el={w_el:.2f}, w_tax={w_tx:.2f} -> "
                        f"R@1={res[1]:.4f} | R@5={res[5]:.4f} | R@10={res[10]:.4f}"
                    )

    w_v5_b, w_el_b, w_tx_b = best_cfg
    val_fused = val_qr_z + w_v5_b * val_v5_z + w_el_b * val_el_z + w_tx_b * val_tax_z
    np.savez_compressed(
        CACHE_DIR / "val_rerank_qwen3_top30.npz",
        indices=val_topK.astype(np.int32),
        qwen3_rerank_scores=val_scores.astype(np.float32),
        fused_scores=val_fused.astype(np.float32),
    )
    print(f"Saved Val rerank cache (Best Val R@10={best_r10:.4f}). Starting Test Top-{TOP_K_RERANK} inference...")

    test_scores = score_candidates(
        merged_model, true_id, false_id, test_q_ids, d_ids_all, test_topK, pad_id, use_kv=use_kv, desc="Test Qwen3-Reranker Top-30"
    )
    test_qr_z = zscore_rows(test_scores)
    test_v5_z = zscore_rows(test_v5_sc)
    test_el_z = align_scores(test_topK, el_test["indices"], el_test["electra_scores"])
    test_fused = test_qr_z + w_v5_b * test_v5_z + w_el_b * test_el_z + w_tx_b * test_tax_z

    np.savez_compressed(
        CACHE_DIR / "test_rerank_qwen3_top30.npz",
        indices=test_topK.astype(np.int32),
        qwen3_rerank_scores=test_scores.astype(np.float32),
        fused_scores=test_fused.astype(np.float32),
    )

    pure_top10 = np.take_along_axis(test_topK, np.argsort(-test_scores, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "reranker_qwen3_06b_pure.csv", test_queries, pure_top10, catalog_ids)

    fused_top10 = np.take_along_axis(test_topK, np.argsort(-test_fused, axis=1)[:, :10], axis=1)
    write_submission(SUB_DIR / "reranker_qwen3_06b_fused.csv", test_queries, fused_top10, catalog_ids)
    print("ALL DONE! Qwen3-Reranker-0.6B finished cleanly.")


if __name__ == "__main__":
    main()
