#!/bin/sh
# Judge any request file from eval/precision_judge.py --write-requests on the VM.
# Usage: sh scripts/judge_run.sh REQS.jsonl CACHE.jsonl [GT.jsonl ...]   (default GT: AG + VidVRD test)
set -e
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
REQ=$1; CACHE=$2; shift 2
GTS=""; for g in "${@:-$DSGG_DATA/processed/ag/test.jsonl $DSGG_DATA/processed/vidvrd/test.jsonl}"; do for x in $g; do GTS="$GTS --gt $x"; done; done
python3 eval/judge_vllm.py --requests "$REQ" --cache "$CACHE" $GTS --stats "${CACHE%.jsonl}_throughput.json"
