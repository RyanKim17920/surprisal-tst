#!/usr/bin/env bash
set -euo pipefail

# Wave 6: Final Surgical 4-GPU Test at s=6 (Forward Predictive Value + True-Pos RoPE Ablation)
#   GPU 0: fixed_s6_uniform  (control: true_pos_rope + power_alpha=1.25 + uniform w=1)
#   GPU 1: fixed_s6_recency  (zero-teacher recency weights w_k = (s - k)^(-0.75))
#   GPU 2: fixed_s6_fwd_attn (Teacher Forward-Attention Weighting: sum_{q in next K} Attn(q -> t))
#   GPU 3: fixed_s6_bag_rope (control WITHOUT true_pos_rope: isolates true_pos_rope vs power_alpha=1.25!)

DATA_DIR="${DATA_DIR:-data_w6}"
RESULTS_DIR="${RESULTS_DIR:-results_wave6_fwd}"
ARCH="${ARCH:-64m}"
COMPUTE_TOKENS="${COMPUTE_TOKENS:-500000000}"
WARMUP_TOKENS="${WARMUP_TOKENS:-15000000}"
EVAL_TOKENS="${EVAL_TOKENS:-2097152}"
PHASE2_OFFSET="${PHASE2_OFFSET:-1000000000}"  # 1.00B Phase-1 prefix + 400M unseen Phase-2 stream
NGPUS="${NGPUS:-4}"
mkdir -p "$RESULTS_DIR"

if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  echo "[1/3] Preparing 1.40B FineWeb-Edu uint16 shards..."
  python3 prepare_data.py --out_dir "$DATA_DIR" --train_tokens 1400000000 --val_tokens "$EVAL_TOKENS" || [ -f "$DATA_DIR/train.bin" ]
fi

FWD_CACHE="$DATA_DIR/fwd_attn_s6_1b.fp16.npy"
if [ ! -f "$FWD_CACHE" ]; then
  echo "[2/3] Scoring 1.00B Phase-1 prefix with GPT-2 Forward-Attention across $NGPUS GPUs (~6 min)..."
  python3 score_fwd_attn_4gpu.py \
    --train_path "$DATA_DIR/train.bin" \
    --out_path "$FWD_CACHE" \
    --max_tokens 1000000000 \
    --s 6 --k 6 \
    --block_size 516 \
    --batch_size 32 \
    --ngpus "$NGPUS"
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
  --target_s 6
  --s_max 6
  --fixed_horizon_k 6
  --pool_norm sqrt
  --power_alpha 1.25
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

echo "[3/3] Launching Wave 6 across 4 GPUs..."
run_job 0 "fixed_s6_uniform"  --true_pos_rope &
run_job 1 "fixed_s6_recency"  --true_pos_rope --recency_gamma 0.75 &
run_job 2 "fixed_s6_fwd_attn" --true_pos_rope --surp_weight_beta 0.5 --surp_cache "$FWD_CACHE" &
run_job 3 "fixed_s6_bag_rope" &
wait

echo "WAVE 6 COMPLETE! Results in $RESULTS_DIR/"
