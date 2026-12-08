"""Stream a (large) clip-format prediction file down to each clip's top-K TRS tuples.

Precision and nDCG only look at the top 20 tuples per clip, but baseline exports hold ~160 frame-wise
triplets per frame (OED: 1.7 GB), too much to load at once on a 14 GB machine. This reads line by line:
  1. optional --class-ids: entity ids collapse to "<class>-0" (AG has one person per video and no repeated
     object classes, measured in M0; OED gives every query its own id, so without this a relation
     could never be merged across frames);
  2. duplicates of the same (sub, rel, obj) in one frame keep the best score;
  3. frame-wise output is merged into TRS intervals (eval.precision_judge.merge_framewise);
  4. the first K tuples in rank order are written.

Usage: python eval/topk_trs.py --pred big_clips.jsonl --out top50.jsonl --k 50 --class-ids
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import cls_of  # noqa: E402
from eval.precision_judge import merge_framewise  # noqa: E402


def reduce_clip(triplets, k, class_ids):
    best = {}
    for d in triplets:
        if class_ids:
            d = dict(d, sub=f"{cls_of(d['sub'])}-0", obj=f"{cls_of(d['obj'])}-0")
        key = (d["sub"], d["rel"], d["obj"], d["t0"], d["t1"])
        s = d.get("score")
        if key not in best or (s is not None and s > best[key].get("score", float("-inf"))):
            best[key] = d
    return merge_framewise(list(best.values()))[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--class-ids", action="store_true")
    a = ap.parse_args()
    n = 0
    with open(a.pred) as fin, open(a.out, "w") as fout:
        for line in fin:
            c = json.loads(line)
            fout.write(json.dumps({"clip_id": c["clip_id"],
                                   "triplets": reduce_clip(c["triplets"], a.k, a.class_ids)}) + "\n")
            n += 1
    print(json.dumps({"clips": n, "k": a.k}))


if __name__ == "__main__":
    main()
