#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRANSFORMERS_VERBOSITY=error
PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" bm25_baseline.py
"$PYTHON_BIN" dense_zeroshot.py
"$PYTHON_BIN" train_biencoder.py
"$PYTHON_BIN" hybrid_and_mine.py
"$PYTHON_BIN" train_biencoder_v2.py
"$PYTHON_BIN" train_multireview_roberta.py
"$PYTHON_BIN" train_qwen3_emb_lora.py
"$PYTHON_BIN" infer_qwen3_emb_v5.py
"$PYTHON_BIN" train_label_gcn.py
"$PYTHON_BIN" rescore_electra_v5.py
"$PYTHON_BIN" train_deberta_v3_date.py
"$PYTHON_BIN" run_final_v7_stack_meta_bp.py
