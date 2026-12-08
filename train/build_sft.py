"""Build supervised fine-tuning data (ms-swift JSONL) from processed clips.

One line per clip:
  {"messages": [{"role": "user", "content": "Frame 1: <image>\\n...Frame 8: <image>\\n<prompt>"},
                {"role": "assistant", "content": "<target list>"}],
   "images": ["<frames-root>/<video>/<frame>.jpg", ...],
   "clip_id": "AG/xxx.mp4#0"}
Orders (plan Decisions):
  trs        GT TRS tuples sorted by t0, then subject, relation, object (the "no IAF" control)
  framewise  the same relations expanded to one tuple per frame (t0 == t1), sorted by frame (the C3 control)
  iaf        TRS tuples in importance order from --order-file (M5): {"clip_id": ..., "order": [tuple index, ...]}
Clips without relations are skipped. --frac keeps a seeded random subset of clips (M3 learning-rate check).

Usage: python train/build_sft.py --dataset ag --split train --order trs --frames-root /root/dsgg-data/ag/frames \
          --out /root/sft/ag_train_trs.jsonl [--frac 0.1 --seed 0] [--stats]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA, read_jsonl  # noqa: E402
from infer.textfmt import PROMPT_FT, frame_block, target_text  # noqa: E402


def frame_path(root: str, dataset: str, clip: dict, f) -> str:
    stem = str(f).split(".")[0] if dataset == "ag" else f"{int(f):06d}"
    return f"{root}/{clip['video']}/{stem}.jpg"


def framewise(tuples: list[dict]) -> list[dict]:
    out = [dict(d, t0=t, t1=t) for d in tuples for t in range(d["t0"], d["t1"] + 1)]
    return sorted(out, key=lambda d: (d["t0"], d["sub"], d["rel"], d["obj"]))


def build_row(clip, dataset, order, frames_root, iaf_order=None):
    tuples = clip["triplets"]
    if order == "framewise":
        tuples = framewise(tuples)
    elif order == "iaf":
        tuples = [clip["triplets"][i] for i in iaf_order[clip["clip_id"]]]
    return {
        "messages": [{"role": "user", "content": frame_block(len(clip["frames"])) + PROMPT_FT},
                     {"role": "assistant", "content": target_text(clip, dataset, tuples)}],
        "images": [frame_path(frames_root, dataset, clip, f) for f in clip["frames"]],
        "clip_id": clip["clip_id"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ag", "vidvrd"], required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--order", choices=["trs", "framewise", "iaf"], default="trs")
    ap.add_argument("--order-file")
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    clips = [c for c in read_jsonl(DATA / "processed" / a.dataset / f"{a.split}.jsonl") if c["triplets"]]
    if a.frac < 1:
        rng = random.Random(a.seed)
        clips = sorted(rng.sample(clips, round(a.frac * len(clips))), key=lambda c: c["clip_id"])
    iaf = None
    if a.order == "iaf":
        iaf = {r["clip_id"]: r["order"] for r in read_jsonl(a.order_file)}
    lens = []
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for c in clips:
            row = build_row(c, a.dataset, a.order, a.frames_root, iaf)
            lens.append(len(row["messages"][1]["content"]))
            f.write(json.dumps(row) + "\n")
    rep = {"rows": len(clips), "order": a.order, "target_chars_mean": round(statistics.mean(lens)),
           "target_chars_p95": sorted(lens)[int(0.95 * len(lens))], "target_chars_max": max(lens)}
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
