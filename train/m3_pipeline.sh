#!/bin/bash
# M3 queue on the GPU VM (scope of 2026-12-08 20:15 UTC): TRS 10% (with kill/resume check) -> frame-wise 10%
# -> MAIN TRS run on the largest fraction that trains in ~75 min -> AG test eval. Each stage writes STATUS lines.
# Usage: nohup bash train/m3_pipeline.sh > /root/pipeline.log 2>&1 &
set -e
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
R=/root/runs; C=/root/ckpt; M=/root/merged; S=/root/sft
mkdir -p $R $C $M $S
log() { echo "STATUS $(date -u +%H:%M:%S) $*"; }
last_ckpt() { ls -d "$1"/checkpoint-* | sort -V | tail -1; }
merge() {  # adapter dir -> merged model dir (skipped if done)
  [ -f "$2/config.json" ] && return 0
  rm -rf "$2"
  USE_HF=1 swift export --adapters "$1" --merge_lora true --output_dir "$2" > "$2.merge.log" 2>&1
}
trained() { grep -q "^end" "$1/timing.txt" 2>/dev/null; }   # stages are idempotent: rerun the script to resume

while pgrep -f "train/sft\.s[h]" > /dev/null; do sleep 30; done   # a training left running by an earlier pipeline
while ! grep -q DONE /root/fetch_train.log 2>/dev/null; do sleep 30; done
log "train frames fetched: $(tail -c 300 /root/fetch_train.log | tr '\n' ' ')"
while pgrep -f "infer/generate.py" > /dev/null; do sleep 30; done   # zero-shot eval holds the GPU

head -n 400 $DSGG_DATA/processed/ag/val.jsonl > $S/val400.jsonl
mkdir -p $R/trs10_val400
python3 -c "
import json; ids = {json.loads(l)['clip_id'] for l in open('$S/val400.jsonl')}
open('$R/trs10_val400/preds.jsonl', 'w').writelines(l for l in open('$R/trs10_val/preds.jsonl') if json.loads(l)['clip_id'] in ids)"
python3 eval/recall.py --gt $S/val400.jsonl --pred $R/trs10_val400/preds.jsonl --dataset ag --mode sgcls_plus --out $R/trs10_val400/recall_sgcls_plus.json > /dev/null
python3 eval/precision_judge.py --gt $S/val400.jsonl --pred $R/trs10_val400/preds.jsonl --dataset ag --mode sgcls_plus --out $R/trs10_val400/precision_gt_only.json > /dev/null
python3 train/build_sft.py --dataset ag --split train --order trs --frac 0.1 --seed 0 --frames-root $DSGG_DATA/ag/frames --out $S/trs10.jsonl
python3 train/build_sft.py --dataset ag --split train --order framewise --frac 0.1 --seed 0 --frames-root $DSGG_DATA/ag/frames --out $S/fw10.jsonl

if [ "${SKIP_TRS10:-0}" = 0 ]; then
  log "TRS10 train start"
  trained $C/trs10 || bash train/sft.sh $S/trs10.jsonl $C/trs10 --kill-resume 50 --learning_rate 4e-5
  log "TRS10 train done: $(tr '\n' ' ' < $C/trs10/timing.txt)"
  merge "$(last_ckpt $C/trs10)" $M/trs10
  [ -f $R/trs10_val/precision_gt_only.json ] || sh infer/eval_val.sh $M/trs10 ft $R/trs10_val --max-tokens 6144
  log "TRS10 eval done"
  rm -rf $M/trs10
fi

if [ "${SKIP_FW10:-0}" = 0 ]; then
  log "FW10 train start"
  trained $C/fw10 || bash train/sft.sh $S/fw10.jsonl $C/fw10 --learning_rate 4e-5
  log "FW10 train done: $(tr '\n' ' ' < $C/fw10/timing.txt)"
  merge "$(last_ckpt $C/fw10)" $M/fw10
  # C3 comparison on a fixed subset (lead, 21:52 UTC): the first 400 val clips in file order; frame-wise outputs are ~3x longer
  [ -f $R/fw10_val400/precision_gt_only.json ] || GT=$S/val400.jsonl sh infer/eval_val.sh $M/fw10 ft $R/fw10_val400 --max-tokens 6144 --chunk 400
  log "FW10 eval done"
  rm -rf $M/fw10
fi

# MAIN: fraction from the measured TRS10 speed (resumed segment only), ~75 min of training, capped at 0.2.
FRAC=${MAIN_FRAC:-$(python3 - <<'EOF'
import json
l = [json.loads(x) for x in open("/root/ckpt/trs10/logging.jsonl") if "train_speed(s/it)" in x]
s_per_step = l[-1]["train_speed(s/it)"]
frac = 75 * 60 / (s_per_step * 21477 / 8)
print(max(0.1, min(0.2, int(frac * 20) / 20)))  # cap lowered 0.3 -> 0.2 at 21:45 UTC: test eval is slow (looping outputs)
EOF
)}
log "MAIN frac $FRAC"
python3 train/build_sft.py --dataset ag --split train --order trs --frac $FRAC --seed 0 --frames-root $DSGG_DATA/ag/frames --out $S/trs_main.jsonl
trained $C/trs_main || bash train/sft.sh $S/trs_main.jsonl $C/trs_main --learning_rate 4e-5
log "MAIN train done: $(tr '\n' ' ' < $C/trs_main/timing.txt)"
merge "$(last_ckpt $C/trs_main)" $M/trs_main
GT=$DSGG_DATA/processed/ag/test.jsonl
O=$R/trs_main_test
/root/vllm-venv/bin/python infer/generate.py --model $M/trs_main --prompt ft --clips $GT --out-dir $O --max-tokens 2048 --chunk 1000   # lead 21:52 UTC: GT TRS <= ~1.8K tokens; caps only looping outputs
python3 eval/recall.py --gt $GT --pred $O/preds.jsonl --dataset ag --mode sgcls_plus --out $O/recall_sgcls_plus.json
python3 eval/topk_trs.py --pred $O/preds.jsonl --out $O/top20.jsonl --k 20
python3 eval/precision_judge.py --gt $GT --pred $O/top20.jsonl --dataset ag --mode sgcls_plus \
  --write-requests $O/judge_requests.jsonl --out $O/precision_gt_only.json
log "MAIN test eval done"
