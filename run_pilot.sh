#!/usr/bin/env bash
set -euo pipefail

# Surprisal-Budgeted TST 4-GPU Pilot Launcher (Wave 1 + Wave 2)
# Wave 1 (4 GPUs parallel, s_bar=6): ntp, fixed_s6, random_s6, lm_full_s6
# Wave 2 (4 GPUs parallel): ngram_s6 (0-teacher), lm_full_s6_sqrt, fixed_s12, lm_full_s12

DATA_DIR="${DATA_DIR:-data}"
RESULTS_DIR="${RESULTS_DIR:-results_pilot}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"   # 500M compute tokens (8x Chinchilla NTP, ~20x raw TST!)
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-1850000000}"    # Disjoint unseen Phase-2 stream shared by all runs
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  echo "[1/4] Preparing 2.40B FineWeb-Edu uint16 shards..."
  python3 prepare_data.py --out_dir "$DATA_DIR" --train_tokens 2400000000 --val_tokens "$EVAL_TOKENS"
fi

SURP_FULL="$DATA_DIR/surp_gpt2_full.fp16.npy"
if [ ! -f "$SURP_FULL" ]; then
  echo "[2/4] Scoring 1.85B Phase-1 prefix with GPT-2 across $NGPUS GPUs in parallel..."
  python3 score_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$SURP_FULL" \
    --max_tokens 1850000000 \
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

WAVE="${WAVE:-all}"

if [ "$WAVE" = "1" ] || [ "$WAVE" = "all" ]; then
  echo "[3/4] Launching Wave 1 (Gate 1 + Gate 2 at s_bar=6) across 4 GPUs..."
  run_job 0 "ntp_s1" --mode ntp &
  run_job 1 "fixed_s6" --mode fixed --target_s 6 --s_max 12 &
  run_job 2 "random_s6" --mode random --target_s 6 --s_max 12 --respect_words --surp_cache "$SURP_FULL" &
  run_job 3 "lm_full_s6" --mode lm_full --target_s 6 --s_max 12 --respect_words --surp_cache "$SURP_FULL" &
  wait
  echo "Wave 1 complete!"
fi

if [ "$WAVE" = "2" ] || [ "$WAVE" = "all" ]; then
  echo "[4/4] Launching Wave 2 (zero-teacher ngram, sqrt-norm, ceiling s=12) across 4 GPUs..."
  run_job 0 "ngram_s6" --mode ngram --target_s 6 --s_max 12 --respect_words &
  run_job 1 "lm_full_s6_sqrt" --mode lm_full --target_s 6 --s_max 12 --respect_words --pool_norm sqrt --surp_cache "$SURP_FULL" &
  run_job 2 "fixed_s12" --mode fixed --target_s 12 --s_max 24 &
  run_job 3 "lm_full_s12" --mode lm_full --target_s 12 --s_max 24 --respect_words --surp_cache "$SURP_FULL" &
  wait
  echo "Wave 2 complete!"
fi

echo "ALL RUNS COMPLETE! Results in $RESULTS_DIR/"
