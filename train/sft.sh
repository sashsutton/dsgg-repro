#!/bin/bash
# LoRA SFT of Qwen3-VL-8B with ms-swift on a build_sft.py JSONL (settings: train/configs/qwen3vl8b_trs.sh).
# Usage: bash train/sft.sh DATA.jsonl OUT_DIR [--kill-resume STEP] [extra swift args, e.g. --learning_rate 4e-5]
#   --kill-resume STEP: save a checkpoint every STEP steps, kill the run once the log passes STEP+10 steps,
#   then resume from checkpoint-STEP and finish (checks save + resume; the overlap steps are compared in the report).
# Writes OUT_DIR/{logging.jsonl, checkpoint-*, timing.txt, gpu_mem.csv}. Runs on the GPU VM (system Python).
set -e
cd /root/dsgg-repro
DATA=$1; OUT=$2; shift 2
KR=0
if [ "$1" = "--kill-resume" ]; then KR=$2; shift 2; fi
. train/configs/qwen3vl8b_trs.sh
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$OUT/gpu_mem.csv" &
SMI=$!
SAVE=${KR:-0}; [ "$SAVE" = 0 ] && SAVE=100
step() { python3 -c "import json,sys;l=[json.loads(x) for x in open('$OUT/logging.jsonl') if 'global_step/max_steps' in x];print(int(l[-1]['global_step/max_steps'].split('/')[0]) if l else 0)" 2>/dev/null || echo 0; }
T0=$(date +%s)
echo "start $T0" > "$OUT/timing.txt"
if [ "$KR" != 0 ]; then
  swift sft $SWIFT_ARGS --dataset "$DATA" --output_dir "$OUT" --save_steps "$SAVE" "$@" > "$OUT/train_part1.log" 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    if [ -d "$OUT/checkpoint-$KR" ] && [ "$(step)" -ge $((KR + 10)) ]; then
      pkill -f "cli/sft.py" || true; kill $PID 2>/dev/null || true; break
    fi
    sleep 15
  done
  wait $PID 2>/dev/null || true
  pkill -f "cli/sft.py" || true
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do pkill -9 -f "cli/sft.py" || true; sleep 5; done
  T1=$(date +%s); echo "killed $T1 at_step $(step)" >> "$OUT/timing.txt"
  cp "$OUT/logging.jsonl" "$OUT/logging_part1.jsonl"
  swift sft $SWIFT_ARGS --dataset "$DATA" --output_dir "$OUT" --save_steps "$SAVE" \
    --resume_from_checkpoint "$OUT/checkpoint-$KR" "$@" > "$OUT/train_part2.log" 2>&1
else
  swift sft $SWIFT_ARGS --dataset "$DATA" --output_dir "$OUT" --save_steps "$SAVE" "$@" > "$OUT/train.log" 2>&1
fi
T2=$(date +%s); echo "end $T2 total_s $((T2 - T0))" >> "$OUT/timing.txt"
kill $SMI 2>/dev/null || true
