"""ImageNet-VidVRD -> 8-frame clips (stride 15) with GT in TRS form.

VidVRD is densely annotated (25-30 fps). We sample every STRIDE-th frame and cut the samples
into non-overlapping windows of 8 (plan decision: ~4 s per clip). A relation instance
(begin_fid inclusive, end_fid exclusive) holds at sampled frame f if begin_fid <= f < end_fid.
Entity ids are "<category>-<k>", k counting tracks of that category in the video by tid.

Usage: python data/prep_vidvrd.py [--stats]
Reads  $DSGG_DATA/vidvrd/vidvrd-dataset/{train,test}/*.json
Writes $DSGG_DATA/processed/vidvrd/{train,val,test}.jsonl, data/splits/vidvrd_val_videos.txt,
       results/data_stats_vidvrd.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from data.common import DATA, REPO, val_split, windows, write_jsonl  # noqa: E402
from data.trs import frames_to_trs  # noqa: E402

CLIP_LEN, MIN_TRAIN_LEN, STRIDE = 8, 4, 15
ROOT = DATA / "vidvrd" / "vidvrd-dataset"


def entity_ids(video):
    seen = collections.Counter()
    ids = {}
    for so in sorted(video["subject/objects"], key=lambda d: d["tid"]):
        ids[so["tid"]] = f"{so['category']}-{seen[so['category']]}"
        seen[so["category"]] += 1
    return ids


def build_clips(video, keep_tail, stats):
    ids = entity_ids(video)
    cls = {so["tid"]: so["category"] for so in video["subject/objects"]}
    n_frames = len(video["trajectories"])
    samples = list(range(0, n_frames, STRIDE))
    for ci, win in enumerate(windows(len(samples), CLIP_LEN, keep_short_tail=keep_tail, min_len=MIN_TRAIN_LEN)):
        fids = [samples[i] for i in win]
        entities, per_frame = {}, []
        for t, fid in enumerate(fids):
            for box in video["trajectories"][fid]:
                b = box["bbox"]
                e = entities.setdefault(ids[box["tid"]], {"cls": cls[box["tid"]], "boxes": {}})
                e["boxes"][str(t)] = [b["xmin"], b["ymin"], b["xmax"], b["ymax"]]
            trips = set()
            for r in video["relation_instances"]:
                if r["begin_fid"] <= fid < r["end_fid"]:
                    trips.add((ids[r["subject_tid"]], r["predicate"], ids[r["object_tid"]]))
            per_frame.append(trips)
        tuples = frames_to_trs(per_frame)
        if not tuples:
            stats["clips_without_relations"] += 1
            if not keep_tail:  # nothing to learn from; test keeps it so recall covers every frame
                continue
        stats["framewise_triplets"] += sum(len(p) for p in per_frame)
        stats["trs_tuples"] += len(tuples)
        yield {
            "clip_id": f"VidVRD/{video['video_id']}#{ci}",
            "dataset": "vidvrd",
            "video": video["video_id"],
            "frames": fids,
            "fps": video["fps"],
            "size": [video["width"], video["height"]],
            "entities": entities,
            "triplets": tuples,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    videos = {s: [json.loads(p.read_text()) for p in sorted((ROOT / s).glob("*.json"))] for s in ("train", "test")}
    val = val_split([v["video_id"] for v in videos["train"]])
    (REPO / "data" / "splits" / "vidvrd_val_videos.txt").write_text("\n".join(sorted(val)) + "\n")
    splits = {
        "train": [v for v in videos["train"] if v["video_id"] not in val],
        "val": [v for v in videos["train"] if v["video_id"] in val],
        "test": videos["test"],
    }
    report = {"source": f"stride {STRIDE}, 8-sample windows", "splits": {}}
    for split, vids in splits.items():
        stats = collections.Counter()
        rows = (c for v in vids for c in build_clips(v, keep_tail=(split == "test"), stats=stats))
        n = write_jsonl(DATA / "processed" / "vidvrd" / f"{split}.jsonl", rows)
        report["splits"][split] = {
            "videos": len(vids), "clips": n, **dict(stats),
            "framewise_per_trs_tuple": round(stats["framewise_triplets"] / max(1, stats["trs_tuples"]), 3),
        }
    allv = videos["train"] + videos["test"]
    report["object_classes"] = len({so["category"] for v in allv for so in v["subject/objects"]})
    report["predicate_classes"] = len({r["predicate"] for v in allv for r in v["relation_instances"]})
    (REPO / "results" / "data_stats_vidvrd.json").write_text(json.dumps(report, indent=2))
    if args.stats:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
