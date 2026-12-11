#!/usr/bin/env bash
set -euo pipefail

# Clean 4-way Fair Test of Smart Merging at s_bar=3.0 (where TST beats NTP at 64M)
# Fixes ALL 3 confounders from Wave 1:
#   1. pool_norm=sqrt (variance-preserving embedding norm across variable s_i)
#   2. mce_weighting=token (zero frequency skew on common vs rare tokens)
#   3. Clause/punctuation boundary guard (never merges across periods/commas/newlines/EOT)
#
# 4 GPUs parallel:
#   GPU 0: fixed_s3              (Nous baseline, s=3)
#   GPU 1: random_clause_s3      (Stochastic variable-s control matching lm_clause histogram, sqrt + token MCE)
#   GPU 2: pmi_phrase_s3         (Zero-teacher word + high-PMI bigram/trigram merging, sqrt + token MCE)
#   GPU 3: lm_clause_s3          (Clause-guarded GPT-2 surprisal packing, sqrt + token MCE)

DATA_DIR="${DATA_DIR:-data_s3}"
RESULTS_DIR="${RESULTS_DIR:-results_s3_fair}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-520000000}"   # Disjoint unseen Phase-2 stream shared by all 4 runs
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

# 950M tokens = 520M Phase-1 prefix (plenty for s=3 * 150M = 450M) + 430M unseen Phase-2 stream
if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  echo "[1/3] Preparing 950M FineWeb-Edu uint16 shards..."
  python3 prepare_data.py --out_dir "$DATA_DIR" --train_tokens 950000000 --val_tokens "$EVAL_TOKENS" || [ -f "$DATA_DIR/train.bin" ]
fi

SURP_FULL="$DATA_DIR/surp_gpt2_520m.fp16.npy"
if [ ! -f "$SURP_FULL" ]; then
  echo "[2/3] Scoring 520M Phase-1 prefix with GPT-2 across $NGPUS GPUs (~6 min)..."
  python3 score_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$SURP_FULL" \
    --max_tokens 520000000 \
    --ngpus "$NGPUS" \
    --batch_size 32
fi

COMMON_ARGS=(
  --arch "$ARCH"
  --train_path "$DATA_DIR/train.bin"
  --val_path "$DATA_DIR/val.bin"
  --total_compute_tokens "$COMPUTE_TOKENS"
  --warmup_compute_tokens "$WARMUP_TOKENS"
  --eval_tokens "$EVAL_TOKENS"
  --phase1_ratio 0.30
  --phase2_offset "$PHASE2_OFFSET"
  --target_s 3.0
  --s_max 8
  --seq_len 1024
  --batch_size 16
  --grad_accum 4
  --lr 1e-3
  --min_lr 1e-4
  --compile
)

run_job() {
  local gpu="$1"
  local tag="$2"
  shift 2
  echo "[GPU $gpu] Launching $tag ..."
  CUDA_VISIBLE_DEVICES="$gpu" python3 -u train_pilot.py \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out_json "$RESULTS_DIR/${tag}.json" \
    > "$RESULTS_DIR/${tag}.log" 2>&1
}

echo "[3/3] Launching 4-way fair s_bar=3.0 test across 4 GPUs..."
run_job 0 "fixed_s3" --mode fixed --pool_norm mean --mce_weighting bag &
run_job 1 "random_clause_s3" --mode random_clause --pool_norm sqrt --mce_weighting token --respect_words --surp_cache "$SURP_FULL" &
run_job 2 "pmi_phrase_s3" --mode pmi_phrase --pool_norm sqrt --mce_weighting token --respect_words &
run_job 3 "lm_clause_s3" --mode lm_clause --pool_norm sqrt --mce_weighting token --respect_words --surp_cache "$SURP_FULL" &
wait

echo "ALL 4 RUNS COMPLETE! Results in $RESULTS_DIR/"
