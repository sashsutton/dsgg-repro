"""Map frame-keyed baseline predictions onto the clips of a GT file.

Baselines predict per frame, independent of how we cut clips, and the two AG GT variants
(full / filtersmall) cut clips differently. So baseline exporters write one JSONL line per frame:
  {"video": "001YG.mp4", "frame": "000089.png",
   "triplets": [{"sub": "person-0", "rel": "holding", "obj": "cup/glass/bottle-0", "score": 0.71,
                 "sub_box": [x1,y1,x2,y2], "obj_box": [x1,y1,x2,y2]}]}
(canonical direction person -> object for every AG relation, boxes in original-frame pixels) and this
script turns them into the clip format of eval/common.py for a chosen GT file (t0 = t1 = frame index).
Frames of the GT without a prediction line get none (the evaluators then pad, and report it).

Usage: python eval/framepreds_to_clips.py --frames preds_frames.jsonl \
           --gt $DSGG_DATA/processed/ag_filtersmall/test.jsonl --out preds_clips.jsonl
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by_frame = {(r["video"], r["frame"]): r["triplets"] for r in read_jsonl(a.frames)}
    n_clips = n_frames = n_missing = 0
    with open(a.out, "w") as f:
        for c in read_jsonl(a.gt):
            trips = []
            for t, fr in enumerate(c["frames"]):
                ps = by_frame.get((c["video"], fr))
                n_frames += 1
                if ps is None:
                    n_missing += 1
                    continue
                for d in ps:
                    out = {"sub": d["sub"], "rel": d["rel"], "obj": d["obj"], "t0": t, "t1": t, "score": d["score"]}
                    if d.get("sub_box") is not None:
                        out["sub_box"] = {str(t): d["sub_box"]}
                        out["obj_box"] = {str(t): d["obj_box"]}
                    trips.append(out)
            f.write(json.dumps({"clip_id": c["clip_id"], "triplets": trips}) + "\n")
            n_clips += 1
    print(json.dumps({"clips": n_clips, "gt_frames": n_frames, "gt_frames_without_prediction": n_missing}))


if __name__ == "__main__":
    main()
