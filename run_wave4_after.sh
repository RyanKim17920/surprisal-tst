#!/usr/bin/env bash
set -euo pipefail

# Wave 4: Cut-AFTER Surprisal + Cut-AFTER Layer-6 Hidden-Cosine Cuts (s=3 and s=6)
# Reuses data_clean/train.bin, val.bin, and surp_gpt2_1b.fp16.npy on the exact same node
# for 100% apples-to-apples comparison against fixed_s3_clean and fixed_s6_clean!

DATA_DIR="${DATA_DIR:-data_clean}"
RESULTS_DIR="${RESULTS_DIR:-results_wave4_after}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-1000000000}"
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

SURP_FULL="$DATA_DIR/surp_gpt2_1b.fp16.npy"
H6_SHIFT="$DATA_DIR/h6_shift_after_1b.fp16.npy"

if [ ! -f "$H6_SHIFT" ]; then
  echo "[1/2] Scoring 1.00B Phase-1 prefix with GPT-2 Layer-6 hidden cosine shift (~2 min)..."
  python3 score_h6_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$H6_SHIFT" \
    --max_tokens 1000000000 \
    --layer_idx 6 \
    --ngpus "$NGPUS" \
    --batch_size 64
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

echo "[2/2] Launching Wave 4 (Cut-AFTER Surprisal + Cut-AFTER Layer-6 Hidden-Cos) across 4 GPUs..."
run_job 0 "teacher_after_s3" --mode lm_after --target_s 3 --s_max 12 --fixed_horizon_k 3 --surp_cache "$SURP_FULL" &
run_job 1 "teacher_after_s6" --mode lm_after --target_s 6 --s_max 18 --fixed_horizon_k 6 --surp_cache "$SURP_FULL" &
run_job 2 "hidden_cos_after_s3" --mode hidden_cos_after --target_s 3 --s_max 12 --fixed_horizon_k 3 --surp_cache "$H6_SHIFT" &
run_job 3 "hidden_cos_after_s6" --mode hidden_cos_after --target_s 6 --s_max 18 --fixed_horizon_k 6 --surp_cache "$H6_SHIFT" &
wait

echo "WAVE 4 COMPLETE! Results in $RESULTS_DIR/"
