#!/bin/sh
# Judge sanity check (paper Table 1) on the VM. LIMIT=20 for a smoke test.
set -e
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
python3 eval/judge_vllm.py --requests results/judge/sanity_requests.jsonl \
  --gt $DSGG_DATA/processed/ag/test.jsonl --gt $DSGG_DATA/processed/vidvrd/test.jsonl \
  --cache results/judge/sanity_cache.jsonl --stats results/judge/sanity_throughput${LIMIT:+_smoke}.json ${LIMIT:+--limit $LIMIT}
[ -n "$LIMIT" ] || python3 eval/judge_sanity.py report --requests results/judge/sanity_requests.jsonl \
  --cache results/judge/sanity_cache.jsonl --out results/judge/sanity.json
