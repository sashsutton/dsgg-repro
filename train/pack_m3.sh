#!/bin/bash
# Pack M3 outputs on the VM for copy-back.  Usage: bash train/pack_m3.sh NAME [CKPT_DIR] RUN_DIR...
#   /root/out/NAME_results.tgz -> results/m3/NAME/: swift args, trainer_state, logging, timing, gpu_mem, metrics,
#                                 parse stats, 20 example raw outputs, prompt example
#   /root/out/NAME_data.tgz    -> $DSGG_DATA/m3/NAME/: preds.jsonl, raw.jsonl, judge requests, final LoRA adapter
set -e
NAME=$1; CK=$2; shift 2
T=/root/out/stage/$NAME; rm -rf $T; mkdir -p $T/results $T/data /root/out
if [ -n "$CK" ] && [ -d "$CK" ]; then
  L=$(ls -d $CK/checkpoint-* | sort -V | tail -1)
  mkdir -p $T/results/train $T/data/adapter
  cp $CK/args.json $CK/timing.txt $CK/gpu_mem.csv $CK/logging*.jsonl $T/results/train/ 2>/dev/null || true
  cp $L/trainer_state.json $T/results/train/
  cp /root/dsgg-repro/train/configs/qwen3vl8b_trs.sh $T/results/train/
  for f in train.log train_part1.log train_part2.log; do
    [ -f $CK/$f ] && tr '\r' '\n' < $CK/$f | grep -v "Train:" | tail -200 > $T/results/train/${f%.log}_tail.log
  done
  cp $L/adapter_model.safetensors $L/adapter_config.json $T/data/adapter/
  echo "$L" > $T/data/adapter/SOURCE
fi
for R in "$@"; do
  b=$(basename $R); mkdir -p $T/results/$b $T/data/$b
  cp $R/*.json $R/examples.jsonl $R/prompt_example.txt $T/results/$b/ 2>/dev/null || true
  cp $R/preds.jsonl $R/raw.jsonl $T/data/$b/ 2>/dev/null || true
  cp $R/top20.jsonl $R/judge_requests.jsonl $R/judge_cache.jsonl $T/data/$b/ 2>/dev/null || true
done
tar czf /root/out/${NAME}_results.tgz -C $T/results .
tar czf /root/out/${NAME}_data.tgz -C $T/data .
ls -la /root/out/${NAME}_*.tgz
