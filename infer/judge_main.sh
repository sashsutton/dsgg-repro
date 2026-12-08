#!/bin/sh
# M3 step 6: judge the MAIN model's non-GT top-20 tuples on AG test (default protocol of eval/judge_vllm.py),
# then recompute precision with the judge cache. Runs on the GPU VM after train/m3_pipeline.sh.
set -e
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
O=/root/runs/trs_main_test
GT=$DSGG_DATA/processed/ag/test.jsonl
/root/vllm-venv/bin/python eval/judge_vllm.py --requests $O/judge_requests.jsonl --gt $GT --cache $O/judge_cache.jsonl \
  --stats $O/judge_throughput.json
python3 eval/precision_judge.py --gt $GT --pred $O/top20.jsonl --dataset ag --mode sgcls_plus \
  --judge-cache $O/judge_cache.jsonl --out $O/precision_judge.json
echo JUDGE_DONE
