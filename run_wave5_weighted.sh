#!/usr/bin/env bash
set -euo pipefail

# Wave 5: Teacher-Weighted Fixed-s Superposition (std(s_i)=0, zero coverage gaps, zero RoPE jitter!)
# Compares uniform (beta=0.0) vs. surprisal-weighted (w_t = I_t^beta) inside fixed s=6 and s=12 bags:
#   GPU 0: fixed_s6_b00  (uniform s=6 control)
#   GPU 1: fixed_s6_b05  (teacher-weighted s=6, beta=0.5: w_t = sqrt(I_t))
#   GPU 2: fixed_s12_b00 (uniform s=12 control)
#   GPU 3: fixed_s12_b10 (teacher-weighted s=12, beta=1.0: w_t = I_t)

DATA_DIR="${DATA_DIR:-data_w5}"
RESULTS_DIR="${RESULTS_DIR:-results_wave5_weighted}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-1850000000}"  # 1.85B Phase-1 prefix + 400M unseen Phase-2 stream
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  echo "[1/3] Preparing 2.25B FineWeb-Edu uint16 shards..."
  python3 prepare_data.py --out_dir "$DATA_DIR" --train_tokens 2250000000 --val_tokens "$EVAL_TOKENS" || [ -f "$DATA_DIR/train.bin" ]
fi

SURP_FULL="$DATA_DIR/surp_gpt2_1850m.fp16.npy"
if [ ! -f "$SURP_FULL" ]; then
  echo "[2/3] Scoring 1.85B Phase-1 prefix with GPT-2 across $NGPUS GPUs (~22 min)..."
  python3 score_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$SURP_FULL" \
    --max_tokens 1850000000 \
    --ngpus "$NGPUS" \
    --batch_size 32
fi

COMMON_ARGS=(
  --arch "$ARCH"
  --mode fixed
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

echo "[3/3] Launching Wave 5 (Teacher-Weighted Fixed-s at s=6 and s=12) across 4 GPUs..."
run_job 0 "fixed_s6_b00"  --target_s 6  --s_max 6  --fixed_horizon_k 6  --surp_weight_beta 0.0 &
run_job 1 "fixed_s6_b05"  --target_s 6  --s_max 6  --fixed_horizon_k 6  --surp_weight_beta 0.5 --surp_cache "$SURP_FULL" &
run_job 2 "fixed_s12_b00" --target_s 12 --s_max 12 --fixed_horizon_k 12 --surp_weight_beta 0.0 &
run_job 3 "fixed_s12_b10" --target_s 12 --s_max 12 --fixed_horizon_k 12 --surp_weight_beta 1.0 --surp_cache "$SURP_FULL" &
wait

echo "WAVE 5 COMPLETE! Results in $RESULTS_DIR/"
