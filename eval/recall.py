"""Per-frame triplet recall@K for SGDet and SGCls+ (with / without constraint).

Protocol (ported from STTran's lib/evaluation_recall.py, the AG reference):
  * recall is computed per annotated frame, then averaged over frames;
  * K applies per frame: a TRS tuple covering frames t0..t1 is a candidate in each of them;
  * with constraint: at most one predicate per (subject, object, relation family) per frame
    (AG families: attention / spatial / contacting; VidVRD: one per pair) - the best-ranked one;
  * no constraint: every candidate is kept;
  * SGDet: labels match and subject and object boxes both have IoU >= 0.5 with the GT in that frame;
  * SGCls+: labels match, no box test (plan decision: the model's own grounding, "grounding not required").
  * Several predictions may match one GT triplet; a GT triplet counts once.
Footnote 1 of the paper: when a model outputs fewer than K candidates in a frame, it is padded with
random vocabulary triplets (seeded). Padding never has boxes, so it can only match in SGCls+.

Usage: python eval/recall.py --gt $DSGG_DATA/processed/ag/test.jsonl --pred preds.jsonl \
           --dataset ag --mode sgcls_plus [--no-pad] [--out results/run/recall_sgcls_plus.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import cls_of, gt_box, iou, load_jsonl, ordered, rtype_of, vocab  # noqa: E402

KS = (10, 20, 50)


def _gt_frame(clip: dict, t: int) -> list[tuple]:
    out = []
    for d in clip["triplets"]:
        if d["t0"] <= t <= d["t1"]:
            out.append((cls_of(d["sub"]), d["rel"], cls_of(d["obj"]),
                        gt_box(clip, d["sub"], t), gt_box(clip, d["obj"], t)))
    return out


def _pred_frame(pred_triplets: list[dict], t: int, constraint: bool, dataset: str) -> list[tuple]:
    seen, out = set(), []
    for d in pred_triplets:  # already ordered
        if not d["t0"] <= t <= d["t1"]:
            continue
        if constraint:
            key = (d["sub"], d["obj"], rtype_of(d["rel"], dataset))
            if key in seen:
                continue
            seen.add(key)
        sb = (d.get("sub_box") or {}).get(str(t))
        ob = (d.get("obj_box") or {}).get(str(t))
        out.append((cls_of(d["sub"]), d["rel"], cls_of(d["obj"]), sb, ob))
    return out


def _pad(cands: list[tuple], k: int, voc, seed: str) -> list[tuple]:
    if len(cands) >= k:
        return cands
    rng = random.Random(zlib.crc32(seed.encode()))
    subs, rels, objs = voc
    return cands + [(rng.choice(subs), rng.choice(rels), rng.choice(objs), None, None) for _ in range(k - len(cands))]


def _matches(p: tuple, g: tuple, sgdet: bool) -> bool:
    if p[:3] != g[:3]:
        return False
    return not sgdet or (iou(p[3], g[3]) >= 0.5 and iou(p[4], g[4]) >= 0.5)


def frame_recall(gt_trips, cands, ks, sgdet: bool) -> dict[int, float]:
    first_hit = {}  # gt index -> earliest rank that matches it
    for r, p in enumerate(cands[: max(ks)]):
        for j, g in enumerate(gt_trips):
            if j not in first_hit and _matches(p, g, sgdet):
                first_hit[j] = r
    return {k: sum(1 for r in first_hit.values() if r < k) / len(gt_trips) for k in ks}


def recall(gt: dict[str, dict], pred: dict[str, dict], dataset: str, mode: str, constraint: bool,
           ks=KS, pad: bool = True) -> dict:
    sgdet = mode == "sgdet"
    voc = vocab(gt)
    sums = {k: 0.0 for k in ks}
    n_frames = n_empty = 0
    for cid, clip in gt.items():
        ptrips = ordered((pred.get(cid) or {}).get("triplets", []))
        for t in range(len(clip["frames"])):
            g = _gt_frame(clip, t)
            if not g:
                n_empty += 1
                continue
            c = _pred_frame(ptrips, t, constraint, dataset)
            if pad:
                c = _pad(c, max(ks), voc, f"{cid}|{t}")
            for k, v in frame_recall(g, c, ks, sgdet).items():
                sums[k] += v
            n_frames += 1
    out = {f"R@{k}": round(100 * sums[k] / max(1, n_frames), 2) for k in ks}
    out.update(frames=n_frames, frames_without_gt=n_empty, clips_missing_pred=sum(c not in pred for c in gt),
               mode=mode, constraint="with" if constraint else "no", pad=pad)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--dataset", choices=["ag", "vidvrd"], required=True)
    ap.add_argument("--mode", choices=["sgdet", "sgcls_plus"], required=True)
    ap.add_argument("--no-pad", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    gt, pred = load_jsonl(a.gt), load_jsonl(a.pred)
    res = {c: recall(gt, pred, a.dataset, a.mode, c == "with", pad=not a.no_pad) for c in ("with", "no")}
    print(json.dumps(res, indent=2))
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
