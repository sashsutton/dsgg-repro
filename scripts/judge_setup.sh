#!/bin/sh
# One-time setup on the judge VM (vllm/vllm-openai v0.34.0 image, pinned by digest at create time).
# Expects /root/judge.tgz (repo: eval/ data/ scripts/ results/judge/) and /root/processed.tgz (processed test GT).
set -e
mkdir -p /root/dsgg-repro /root/dsgg-data
tar xzf /root/judge.tgz -C /root/dsgg-repro
tar xzf /root/processed.tgz -C /root/dsgg-data
pip list --format=freeze | grep -E "^(torch|torchvision|transformers|vllm)==" > /root/constraints.txt
pip install -q remotezip requests huggingface_hub imageio-ffmpeg -c /root/constraints.txt
cd /root/dsgg-repro
export DSGG_DATA=/root/dsgg-data
python3 scripts/fetch_media.py --dataset ag --source remote --splits test --workers 32 > /root/fetch_ag.log 2>&1 &
python3 scripts/fetch_media.py --dataset vidvrd --source zip --splits test --workers 16 > /root/fetch_vidvrd.log 2>&1 &
python3 -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-VL-30B-A3B-Instruct-FP8')" > /root/dl.log 2>&1 &
wait
