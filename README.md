# DATA304 Final Project: Which Product Are These Reviews About?

- **Student:** Jiung Jeong (2025320592, Department of Artificial Intelligence, Korea University)
- **Best Kaggle Public Leaderboard Recall@10:** **0.88095** (`submissions/2025320592_final.csv`)
- **Random Seed:** Fixed at `42` across Python, NumPy, and PyTorch in every script.

## System Overview
1. **Stage 1 (Hybrid Retrieval + LabelGCN Taxonomy):** Multi-field BM25 + Contriever-MSMARCO (hard-negative fine-tuned) + Multi-Review RoBERTa (Smooth-MaxSim) + Qwen3-Embedding-0.6B (LoRA + Hubness CSN) + 500-node LabelGCN taxonomy encoder (`Val R@50 = 0.9350`).
2. **Stage 2A (Heterogeneous Cross-Encoders + Temporal Era + Multi-GBDT LTR):** Date-aware `DeBERTa-v3-base`, `Qwen3-Reranker-0.6B` (LoRA), and `ELECTRA-base` combined with 5-fold cross-fitted Item Era predictions (unseen MAE = 1.855 yr) and 68 engineered features via a 5-fold OOF ensemble (`LightGBM LambdaRank/Binary` + `CatBoost` + `XGBoost` + `Logistic Regression`).
3. **Stage 2B (Seen-Item Review Metadata Compatibility):** 29-dimensional size-invariant distributional compatibility classifier over timestamp, helpful votes, rating, verified purchase, and review length (`5-fold OOF AUC = 0.9160`).
4. **Stage 3 (Global 1:1 Bipartite Matching):** Vectorized Sum-Product Belief Propagation enforcing global query-item exclusivity over the `19,858 x 50,000` Top-50 candidate graph.

## Experimental Progression (Kaggle Public Leaderboard Recall@10)

| Stage / Method | Val R@10 | Public LB R@10 |
| :--- | :---: | :---: |
| Multi-Field BM25 (`bm25_baseline.py`) | 0.4080 | 0.42743 |
| Zero-Shot Dense (`dense_zeroshot.py`, Contriever-MSMARCO) | 0.4310 | 0.44183 |
| Fine-Tuned Contriever v2 (+ Hard Negative Mining) | 0.6895 | 0.69755 |
| Qwen3-Embedding-0.6B (LoRA + Hubness CSN) | 0.7215 | 0.72756 |
| Hybrid Stage 1 (`v5`: 4 Retrievers) | 0.7530 | 0.76624 |
| Early LightGBM LTR (Pre-Qwen3 Pool) | 0.7450 | 0.75385 |
| v6 Linear Ensemble (v5 + DeBERTa-v3 + Qwen3-Reranker + ELECTRA) | 0.7715 | 0.78708 |
| Stage 2A: Multi-GBDT LTR + 5-Fold Item Era + LabelGCN (`ltr_v7_temporal_stack.csv`) | 0.7895 | 0.80511 |
| Stage 2B: + Seen-Item Metadata Compatibility (`ltr_v7_meta_compat.csv`) | 0.8385* | 0.87068 |
| Stage 3: + 1:1 Global BP Matching (Conservative `final_v7_bp_s10.csv`) | 0.8400* | 0.87601 |
| **Stage 3: + 1:1 Global BP Matching (Final `2025320592_final.csv`)** | **0.8400*** | **0.88095** |

*Measured on leak-free 40% Seen / 60% Unseen validation simulation (2-review memory vs. 5-review test memory).

## Environment Setup
Executed on AWS SageMaker (`ml.g6.xlarge`, NVIDIA L4 24GB, Python 3.10, PyTorch 2.x):

    pip install torch "transformers>=4.51.0,<5.0.0" peft accelerate sentencepiece protobuf lightgbm catboost xgboost scikit-learn scipy matplotlib tqdm

## Reproducing the Final Result (0.88095)
Place `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt` in `./data/` and run:

    bash run_all.sh

With precomputed Stage-1/Stage-2 caches inside `./cache/`, reproduce `submissions/2025320592_final.csv` in ~6 minutes on CPU:

    python3 run_final_v7_stack_meta_bp.py

## Honor Code & Pretrained Models
All pretrained models are public checkpoints with no Amazon product fine-tuning: `facebook/contriever-msmarco`, `roberta-base`, `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Reranker-0.6B`, `google/electra-base-discriminator`, `microsoft/deberta-v3-base`, `cross-encoder/ms-marco-MiniLM-L-12-v2`. No external datasets or external LLM APIs were used.