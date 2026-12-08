"""Action Genome -> 8-frame clips with GT in TRS form.

Frame filtering mirrors STTran's loader (dataloader/action_genome.py, filter_nonperson_box_frame=True),
the reference implementation for AG DSGG evaluation:
  * a frame is valid if it has >= 1 visible object and a non-empty person box;
  * a video is kept if it has > 2 valid frames;
  * invisible objects are dropped from the GT.
Clips are non-overlapping windows of 8 consecutive valid (annotated) frames. Train drops a
tail shorter than 4 frames; test keeps it so every evaluated frame is scored exactly once.

Triplets are stored in AG's canonical form (person-0, rel, <class>-k) with rtype in
{att, spa, con}; the SFT builder decides how spatial relations are verbalised.

Usage: python data/prep_ag.py [--stats]
Reads  $DSGG_DATA/ag/annotations/{object_bbox_and_relationship,person_bbox}.pkl
Writes $DSGG_DATA/processed/ag/{train,val,test}.jsonl, data/splits/ag_val_videos.txt,
       results/data_stats_ag.json
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from data.common import DATA, REPO, val_split, windows, write_jsonl  # noqa: E402
from data.trs import frames_to_trs  # noqa: E402

CLIP_LEN, MIN_TRAIN_LEN = 8, 4
RTYPES = (("attention_relationship", "att"), ("spatial_relationship", "spa"), ("contacting_relationship", "con"))


def load(variant: str = "full"):
    ann = DATA / "ag" / "annotations"
    name = "object_bbox_and_relationship_filtersmall.pkl" if variant == "filtersmall" else "object_bbox_and_relationship.pkl"
    with open(ann / name, "rb") as f:
        objs = pickle.load(f)
    with open(ann / "person_bbox.pkl", "rb") as f:
        persons = pickle.load(f)
    return objs, persons


def valid_videos(objs, persons):
    """{split: {video: [frame_key, ...]}} following STTran's filtering."""
    vids = {"train": collections.defaultdict(list), "test": collections.defaultdict(list)}
    for key in persons:  # same iteration source as STTran
        split = objs[key][0]["metadata"]["set"]
        if not any(o["visible"] for o in objs[key]):
            continue
        if persons[key]["bbox"].shape[0] == 0:
            continue
        vids[split][key.split("/")[0]].append(key)
    out = {}
    for split, d in vids.items():
        out[split] = {v: sorted(fs, key=lambda k: int(k.split("/")[1].split(".")[0]))
                      for v, fs in d.items() if len(fs) > 2}
    return out


def frame_graph(key, objs, persons, stats):
    """Returns (entities {id: (cls, xyxy)}, triplets set) for one frame."""
    pb = persons[key]["bbox"][0]
    ents = {"person-0": ("person", [round(float(x), 1) for x in pb])}
    seen = collections.Counter()
    trips = set()
    for o in objs[key]:
        if not o["visible"]:
            continue
        cls = o["class"]
        eid = f"{cls}-{seen[cls]}"
        if seen[cls]:
            stats["duplicate_class_in_frame"] += 1
        seen[cls] += 1
        x, y, w, h = o["bbox"]
        ents[eid] = (cls, [round(float(x), 1), round(float(y), 1), round(float(x + w), 1), round(float(y + h), 1)])
        for field, rtype in RTYPES:
            for rel in o[field] or []:
                trips.add(("person-0", rel, eid))
                stats[f"rtype_{rtype}"] += 1
    return ents, trips


def build_clips(video, frames, split, objs, persons, stats):
    size = persons[frames[0]]["bbox_size"]
    for ci, win in enumerate(windows(len(frames), CLIP_LEN, keep_short_tail=(split == "test"), min_len=MIN_TRAIN_LEN)):
        keys = [frames[i] for i in win]
        entities, per_frame = {}, []
        for t, k in enumerate(keys):
            ents, trips = frame_graph(k, objs, persons, stats)
            for eid, (cls, box) in ents.items():
                entities.setdefault(eid, {"cls": cls, "boxes": {}})["boxes"][str(t)] = box
            per_frame.append(sorted(trips))
        tuples = frames_to_trs(per_frame)
        rtype_of = {}
        for k in keys:
            for o in objs[k]:
                if o["visible"]:
                    for field, rtype in RTYPES:
                        for rel in o[field] or []:
                            rtype_of[rel] = rtype
        for d in tuples:
            d["rtype"] = rtype_of[d["rel"]]
        stats["framewise_triplets"] += sum(len(p) for p in per_frame)
        stats["trs_tuples"] += len(tuples)
        yield {
            "clip_id": f"AG/{video}#{ci}",
            "dataset": "ag",
            "video": video,
            "frames": [k.split("/")[1] for k in keys],
            "size": [int(size[0]), int(size[1])],
            "entities": entities,
            "triplets": tuples,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true", help="print the stats JSON")
    ap.add_argument("--variant", choices=["full", "filtersmall"], default="full",
                    help="filtersmall: STTran's GT where boxes with a short edge < 16 px are marked invisible "
                         "(the standard SGDet evaluation GT); written to processed/ag_filtersmall/")
    args = ap.parse_args()
    out_name = "ag" if args.variant == "full" else "ag_filtersmall"

    objs, persons = load(args.variant)
    vids = valid_videos(objs, persons)
    val = val_split(list(vids["train"]))
    if args.variant == "full":  # the val split is defined once, from the full GT
        (REPO / "data" / "splits").mkdir(parents=True, exist_ok=True)
        (REPO / "data" / "splits" / "ag_val_videos.txt").write_text("\n".join(sorted(val)) + "\n")
    else:
        val = set((REPO / "data" / "splits" / "ag_val_videos.txt").read_text().split())

    split_videos = {
        "train": {v: f for v, f in vids["train"].items() if v not in val},
        "val": {v: f for v, f in vids["train"].items() if v in val},
        "test": vids["test"],
    }
    report = {"source": f"STTran-style filtering, 8-frame windows, GT variant {args.variant}", "splits": {}}
    for split, vd in split_videos.items():
        stats = collections.Counter()
        src_split = "test" if split == "test" else "train"
        rows = (c for v in sorted(vd) for c in build_clips(v, vd[v], src_split, objs, persons, stats))
        n = write_jsonl(DATA / "processed" / out_name / f"{split}.jsonl", rows)
        report["splits"][split] = {
            "videos": len(vd),
            "frames": sum(len(f) for f in vd.values()),
            "clips": n,
            **dict(stats),
            "framewise_per_trs_tuple": round(stats["framewise_triplets"] / max(1, stats["trs_tuples"]), 3),
        }
    classes = sorted({o["class"] for fs in objs.values() for o in fs})
    rels = sorted({r for fs in objs.values() for o in fs if o["visible"] for f, _ in RTYPES for r in (o[f] or [])})
    report["object_classes"] = len(classes) + 1  # + person
    report["relation_classes"] = len(rels)
    out = REPO / "results" / f"data_stats_{out_name}.json"
    out.write_text(json.dumps(report, indent=2))
    if args.stats:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
