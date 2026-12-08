"""Shared evaluation helpers.

Prediction files are JSONL, one line per clip, in the same shape as the processed GT:
  {"clip_id": ..., "triplets": [{"sub": "person-0", "rel": "holding", "obj": "cup-0",
                                 "t0": 0, "t1": 3,
                                 "rank": 0,            # generation order (MLLM), optional
                                 "score": 0.93,        # confidence (baselines), optional
                                 "sub_box": {"0": [x1,y1,x2,y2], ...},  # SGDet only
                                 "obj_box": {...}}]}
Triplets are in the dataset's canonical direction (AG: person -> object for every relation type).
A frame-wise prediction is simply a tuple with t0 == t1.
Ordering: by score (descending) when every triplet has one, else by rank, else by list order.
"""
from __future__ import annotations

import json
import re

AG_RTYPE = {
    **{r: "att" for r in ("looking_at", "not_looking_at", "unsure")},
    **{r: "spa" for r in ("above", "beneath", "in_front_of", "behind", "on_the_side_of", "in")},
    **{r: "con" for r in ("carrying", "covered_by", "drinking_from", "eating", "have_it_on_the_back", "holding",
                          "leaning_on", "lying_on", "not_contacting", "other_relationship", "sitting_on",
                          "standing_on", "touching", "twisting", "wearing", "wiping", "writing_on")},
}

_ID = re.compile(r"-\d+$")


def cls_of(entity_id: str) -> str:
    """'cup/glass/bottle-0' -> 'cup/glass/bottle'."""
    return _ID.sub("", entity_id)


def rtype_of(rel: str, dataset: str) -> str:
    """Relation family used by the with-constraint rule (one predicate per pair per family)."""
    return AG_RTYPE.get(rel, "other") if dataset == "ag" else "rel"


def ordered(triplets: list[dict]) -> list[dict]:
    if triplets and all(d.get("score") is not None for d in triplets):
        return sorted(triplets, key=lambda d: -d["score"])  # stable: ties keep list order
    if triplets and all(d.get("rank") is not None for d in triplets):
        return sorted(triplets, key=lambda d: d["rank"])
    return list(triplets)


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def tiou(a: dict, b: dict) -> float:
    inter = min(a["t1"], b["t1"]) - max(a["t0"], b["t0"]) + 1
    if inter <= 0:
        return 0.0
    union = max(a["t1"], b["t1"]) - min(a["t0"], b["t0"]) + 1
    return inter / union


def load_jsonl(path) -> dict[str, dict]:
    with open(path) as f:
        return {(c := json.loads(line))["clip_id"]: c for line in f}


def gt_box(clip: dict, entity: str, t: int):
    return clip["entities"].get(entity, {}).get("boxes", {}).get(str(t))


def vocab(gt: dict[str, dict]) -> tuple[list[str], list[str], list[str]]:
    """(subject classes, relations, object classes) seen in the GT, sorted, for random padding."""
    subs, rels, objs = set(), set(), set()
    for c in gt.values():
        for d in c["triplets"]:
            subs.add(cls_of(d["sub"]))
            rels.add(d["rel"])
            objs.add(cls_of(d["obj"]))
    return sorted(subs), sorted(rels), sorted(objs)
