"""Clip-level precision@k with GT matching and an MLLM judge (paper §3.2 (1), plan Decisions).

For each clip, predictions are taken as TRS tuples in rank order (frame-wise baseline output is first
merged into intervals; a merged tuple keeps its best score / earliest rank). The top-k are checked:
  1. GT-valid if a GT tuple has the same (subject class, relation, object class) and temporal IoU >= tiou
     (default 0.5, our assumption; --tiou 0 is the sensitivity check). For SGDet the subject and object
     boxes must also have mean IoU >= 0.5 over the overlapping frames.
  2. Otherwise the judge decides: valid if P(yes) > 0.5 (plan assumption).
Clips with fewer than k predictions are padded with random vocabulary triplets over the whole clip
(paper footnote 1); padded triplets are judged like any other.
P@k is averaged over clips. Every non-GT tuple must have a judge score (coverage gate); missing ones are
listed and can be written out with --write-requests for the GPU judge.

Usage: python eval/precision_judge.py --gt GT.jsonl --pred P.jsonl --dataset ag --mode sgcls_plus \
          --judge-cache judge_cache.jsonl [--write-requests reqs.jsonl] [--tiou 0.5] [--out res.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import cls_of, gt_box, iou, load_jsonl, ordered, tiou, vocab  # noqa: E402
from eval.scoring import CacheScorer, request  # noqa: E402

KS = (1, 10, 20)


def merge_framewise(triplets: list[dict]) -> list[dict]:
    """Merge frame-wise predictions (t0 == t1) of the same triplet over consecutive frames."""
    if not triplets or any(d["t0"] != d["t1"] for d in triplets):
        return ordered(triplets)
    groups: dict[tuple, list[dict]] = {}
    for d in triplets:
        groups.setdefault((d["sub"], d["rel"], d["obj"]), []).append(d)
    use_score = all(d.get("score") is not None for d in triplets)
    out = []
    for (s, r, o), ds in groups.items():
        ds = sorted(ds, key=lambda d: d["t0"])
        run = [ds[0]]
        for d in ds[1:] + [None]:
            if d is not None and d["t0"] == run[-1]["t0"] + 1:
                run.append(d)
                continue
            m = {"sub": s, "rel": r, "obj": o, "t0": run[0]["t0"], "t1": run[-1]["t0"],
                 "sub_box": {k: v for x in run for k, v in (x.get("sub_box") or {}).items()},
                 "obj_box": {k: v for x in run for k, v in (x.get("obj_box") or {}).items()}}
            if use_score:
                m["score"] = max(x["score"] for x in run)
            elif all(x.get("rank") is not None for x in run):
                m["rank"] = min(x["rank"] for x in run)
            out.append(m)
            run = [d] if d is not None else []
    return ordered(out)


def _box_ok(p: dict, g: dict, clip: dict) -> bool:
    lo, hi = max(p["t0"], g["t0"]), min(p["t1"], g["t1"])
    s_ious, o_ious = [], []
    for t in range(lo, hi + 1):
        gs, go = gt_box(clip, g["sub"], t), gt_box(clip, g["obj"], t)
        if gs is None or go is None:
            continue
        s_ious.append(iou((p.get("sub_box") or {}).get(str(t)), gs))
        o_ious.append(iou((p.get("obj_box") or {}).get(str(t)), go))
    return bool(s_ious) and sum(s_ious) / len(s_ious) >= 0.5 and sum(o_ious) / len(o_ious) >= 0.5


def gt_valid(p: dict, clip: dict, thr: float, sgdet: bool) -> bool:
    lab = (cls_of(p["sub"]), p["rel"], cls_of(p["obj"]))
    for g in clip["triplets"]:
        if (cls_of(g["sub"]), g["rel"], cls_of(g["obj"])) != lab:
            continue
        ti = tiou(p, g)
        if ti > 0 and ti >= thr and (not sgdet or _box_ok(p, g, clip)):
            return True
    return False


def _pad(tuples, k, voc, n_frames, seed):
    rng = random.Random(zlib.crc32(seed.encode()))
    subs, rels, objs = voc
    while len(tuples) < k:
        tuples.append({"sub": f"{rng.choice(subs)}-0", "rel": rng.choice(rels), "obj": f"{rng.choice(objs)}-0",
                       "t0": 0, "t1": n_frames - 1, "padded": True})
    return tuples


def top_tuples(gt: dict, pred: dict, k: int, pad: bool = True, voc=None) -> dict[str, list[dict]]:
    voc = voc or vocab(gt)
    out = {}
    for cid, clip in gt.items():
        tup = merge_framewise((pred.get(cid) or {}).get("triplets", []))[:k]
        out[cid] = _pad(tup, k, voc, len(clip["frames"]), cid) if pad else tup
    return out


def precision(gt: dict, pred: dict, mode: str, judge, ks=KS, thr: float = 0.5, pad: bool = True, voc=None):
    sgdet = mode == "sgdet"
    tops = top_tuples(gt, pred, max(ks), pad, voc)
    labels: dict[str, list[bool | None]] = {}
    reqs, where = [], []
    for cid, tup in tops.items():
        lab = []
        for i, p in enumerate(tup):
            if gt_valid(p, gt[cid], thr, sgdet):
                lab.append(True)
            else:
                lab.append(None)
                reqs.append(request(cid, p))
                where.append((cid, i))
        labels[cid] = lab
    probs = judge(reqs) if reqs else []
    missing = 0
    for (cid, i), pr in zip(where, probs):
        if pr is None:
            missing += 1
            labels[cid][i] = False
        else:
            labels[cid][i] = pr > 0.5
    res = {f"P@{k}": round(100 * sum(sum(v[:k]) / k for v in labels.values()) / max(1, len(labels)), 2) for k in ks}
    n_top = sum(len(v) for v in labels.values())
    res.update(clips=len(labels), tuples=n_top, judged=len(reqs), judge_missing=missing,
               judge_coverage=round(1 - missing / max(1, len(reqs)), 4), mode=mode, tiou=thr, pad=pad)
    return res, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--dataset", choices=["ag", "vidvrd"], required=True)
    ap.add_argument("--mode", choices=["sgdet", "sgcls_plus"], required=True)
    ap.add_argument("--judge-cache", help="JSONL {key, p}; without it, non-GT tuples count as invalid")
    ap.add_argument("--write-requests", help="write judge requests that the cache lacks")
    ap.add_argument("--tiou", type=float, default=0.5)
    ap.add_argument("--no-pad", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    gt, pred = load_jsonl(a.gt), load_jsonl(a.pred)
    judge = CacheScorer(a.judge_cache)
    res, _ = precision(gt, pred, a.mode, judge, thr=a.tiou, pad=not a.no_pad)
    if a.write_requests:
        res["requests_written"] = judge.write_missing(a.write_requests)
    print(json.dumps(res, indent=2))
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
