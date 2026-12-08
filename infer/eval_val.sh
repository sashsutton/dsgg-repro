#!/bin/sh
# Generate on AG val with vLLM, then score: SGCls+ recall (padding on) and GT-only precision.
# Usage: [GT=clips.jsonl] sh infer/eval_val.sh MODEL PROMPT(zs|ft) OUT_DIR [extra generate.py args]
# GT defaults to the full AG val split; the same file is the generation input and the scoring GT.
# Runs on the GPU VM: generation in the vLLM venv, metrics in the system Python.
set -e
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
MODEL=$1; PROMPT=$2; OUT=$3; shift 3
GT=${GT:-$DSGG_DATA/processed/ag/val.jsonl}
/root/vllm-venv/bin/python infer/generate.py --model "$MODEL" --prompt "$PROMPT" --clips "$GT" --out-dir "$OUT" "$@"
python3 eval/recall.py --gt "$GT" --pred "$OUT/preds.jsonl" --dataset ag --mode sgcls_plus --out "$OUT/recall_sgcls_plus.json"
python3 eval/precision_judge.py --gt "$GT" --pred "$OUT/preds.jsonl" --dataset ag --mode sgcls_plus --out "$OUT/precision_gt_only.json"
