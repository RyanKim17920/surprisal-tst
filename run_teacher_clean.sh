#!/usr/bin/env bash
set -euo pipefail

# Cleanest Apples-to-Apples Teacher vs. Fixed TST Test (s=3 and s=6)
# Both Fixed and Teacher share:
#   - True raw-token-position RoPE (--true_pos_rope: pos = bag_end_token_idx)
#   - Fixed-horizon power-law MCE (--fixed_horizon_k=s, --power_alpha=1.25 from Nous arXiv:2605.06546)
#   - Variance-preserving embedding pooling (--pool_norm=sqrt)
#   - ZERO heuristics (no clause rules, no random, no frequency skew, no Jensen penalty!)
#
# 4 GPUs parallel:
#   GPU 0: fixed_s3_clean   (uniform s=3, true-pos RoPE, K=3 power-law MCE)
#   GPU 1: teacher_s3_clean (GPT-2 surprisal s_bar=3, true-pos RoPE, K=3 power-law MCE)
#   GPU 2: fixed_s6_clean   (uniform s=6, true-pos RoPE, K=6 power-law MCE)
#   GPU 3: teacher_s6_clean (GPT-2 surprisal s_bar=6, true-pos RoPE, K=6 power-law MCE)

DATA_DIR="${DATA_DIR:-data_clean}"
RESULTS_DIR="${RESULTS_DIR:-results_teacher_clean}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-1000000000}"  # 1.00B Phase-1 prefix + 400M disjoint unseen Phase-2 stream
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  echo "[1/3] Preparing 1.40B FineWeb-Edu uint16 shards..."
  python3 prepare_data.py --out_dir "$DATA_DIR" --train_tokens 1400000000 --val_tokens "$EVAL_TOKENS" || [ -f "$DATA_DIR/train.bin" ]
fi

SURP_FULL="$DATA_DIR/surp_gpt2_1b.fp16.npy"
if [ ! -f "$SURP_FULL" ]; then
  echo "[2/3] Scoring 1.00B Phase-1 prefix with GPT-2 across $NGPUS GPUs (~12 min)..."
  python3 score_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$SURP_FULL" \
    --max_tokens 1000000000 \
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
  --pool_norm sqrt
  --power_alpha 1.25
  --true_pos_rope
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

echo "[3/3] Launching 4-way clean Fixed vs. Teacher test (s=3, s=6) across 4 GPUs..."
run_job 0 "fixed_s3_clean" --mode fixed --target_s 3 --s_max 12 --fixed_horizon_k 3 &
run_job 1 "teacher_s3_clean" --mode lm_full --target_s 3 --s_max 12 --fixed_horizon_k 3 --surp_cache "$SURP_FULL" &
run_job 2 "fixed_s6_clean" --mode fixed --target_s 6 --s_max 18 --fixed_horizon_k 6 &
run_job 3 "teacher_s6_clean" --mode lm_full --target_s 6 --s_max 18 --fixed_horizon_k 6 --surp_cache "$SURP_FULL" &
wait

echo "ALL 4 RUNS COMPLETE! Results in $RESULTS_DIR/"
