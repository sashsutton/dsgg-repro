"""Export OED SGDet (temporal checkpoint) predictions on AG test in the frame-keyed format.

Input: the raw per-frame dumps written by baselines/oed/infer_dump.py (OED's own model, dataset and
postprocessor; covers all 56,880 frames of ag_test_coco_style.json = every frame of
processed/ag/test.jsonl). Output: one JSON line per frame
  {"video", "frame", "triplets": [{"sub", "rel", "obj", "score", "sub_box", "obj_box"}]}
person -> object for every relation (OED evaluates spatial relations object -> person; only the
direction of the record differs, the labels and boxes are the same).

How OED ranks (models/evaluate_recall.py, run with --use_nms_filter as in eval_temporal_sgdet.py)
  Each of the 100 queries q is one (person box, object box, object class) pair. Subject score is 1,
  object score s_q = max softmax over the 37 object classes (index 0 'background' included).
  Relation distributions: attention softmax (3), spatial sigmoid (6), contacting sigmoid (17).
  Triplet score for predicate p of family f: s_q * P_f(p | q)  -- the same formula in both modes.
  * with constraint: one triplet per (q, family) = arg-max predicate (300 candidates);
  * no constraint:   the top 500 of all (q, p) by that score;
  then in both modes, sorted by score, a "triplet NMS": among predictions with the same
  (subject class, predicate, object class), drop one whose sub-IoU * obj-IoU > 0.9 with a higher
  scored one. IoUs are computed on OED's *normalized* boxes with OED's "+1" area convention, so we
  reproduce it on the normalized boxes, not on pixels.
  So the two modes share the score but not the candidate set: no-constraint keeps non-arg-max
  predicates, and NMS sees different competitors in the two lists.

What we keep per frame: union of the top --keep-no (100) of OED's no-constraint list and the top
--keep-with (100) of its with-constraint list (both after NMS), sorted by the shared score.
Entities: every query contributes its own person and object detection (OED has no entity merging),
numbered per class by descending detection score (persons from subjects: score 1, ties broken by s_q;
then any object predicted as person). Distinct ids per query make our evaluator's with-constraint
rule (one predicate per (sub id, obj id, family)) the same as OED's per-query arg-max.

Usage: python baselines/export_oed.py --dump /root/oed_dump --out $DSGG_DATA/preds/oed/ag_test_frames.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np

OBJ = ("background", "person", "bag", "bed", "blanket", "book", "box", "broom", "chair", "closet/cabinet",
       "clothes", "cup/glass/bottle", "dish", "door", "doorknob", "doorway", "floor", "food", "groceries",
       "laptop", "light", "medicine", "mirror", "paper/notebook", "phone/camera", "picture", "pillow",
       "refrigerator", "sandwich", "shelf", "shoe", "sofa/couch", "table", "television", "towel", "vacuum",
       "window")
REL = ("looking_at", "not_looking_at", "unsure", "above", "beneath", "in_front_of", "behind", "on_the_side_of",
       "in", "carrying", "covered_by", "drinking_from", "eating", "have_it_on_the_back", "holding", "leaning_on",
       "lying_on", "not_contacting", "other_relationship", "sitting_on", "standing_on", "touching", "twisting",
       "wearing", "wiping", "writing_on")
FAM = ((0, 3), (3, 9), (9, 26))  # attention, spatial, contacting column ranges
NQ = 100


def cxcywh_to_xyxy(b):
    return np.stack([b[:, 0] - 0.5 * b[:, 2], b[:, 1] - 0.5 * b[:, 3], b[:, 0] + 0.5 * b[:, 2], b[:, 1] + 0.5 * b[:, 3]], 1)


def pairwise_nms(tb, scores, thres=0.9):
    """OED's pairwise_nms (alpha = beta = 1, thres 0.9, '+1' areas), verbatim semantics."""
    s, o = tb[:, :4], tb[:, 4:]
    sa = (s[:, 2] - s[:, 0] + 1) * (s[:, 3] - s[:, 1] + 1)
    oa = (o[:, 2] - o[:, 0] + 1) * (o[:, 3] - o[:, 1] + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i, rest = order[0], order[1:]
        keep.append(i)
        sw = np.maximum(0.0, np.minimum(s[i, 2], s[rest, 2]) - np.maximum(s[i, 0], s[rest, 0]) + 1)
        sh = np.maximum(0.0, np.minimum(s[i, 3], s[rest, 3]) - np.maximum(s[i, 1], s[rest, 1]) + 1)
        si = sw * sh
        ow = np.maximum(0.0, np.minimum(o[i, 2], o[rest, 2]) - np.maximum(o[i, 0], o[rest, 0]) + 1)
        oh = np.maximum(0.0, np.minimum(o[i, 3], o[rest, 3]) - np.maximum(o[i, 1], o[rest, 1]) + 1)
        oi = ow * oh
        ovr = (si / (sa[i] + sa[rest] - si)) * (oi / (oa[i] + oa[rest] - oi))
        order = rest[np.where(ovr <= thres)[0]]
    return keep


def triplet_nms(trip, tboxes, scores):
    """OED's triplet_nms_filter: group by identical (sub cls, pred, obj cls), NMS within, keep sorted index order."""
    groups: dict[tuple, list[int]] = {}
    for i, t in enumerate(map(tuple, trip.tolist())):
        groups.setdefault(t, []).append(i)
    keep = []
    for idx in groups.values():
        idx = np.array(idx)
        keep.extend(idx[pairwise_nms(tboxes[idx], scores[idx])].tolist())
    return sorted(keep)


def oed_lists(pred):
    """Return (no-constraint list, with-constraint list) of (row, predicate, score), in OED's ranked order.

    Row r in [0, 300): family r // 100, query r % 100 (OED's rels_i layout: attention, spatial, contacting)."""
    labels = pred["pred_labels"].astype(int)
    oscore = pred["pred_scores"].astype(np.float64)
    nb = cxcywh_to_xyxy(pred["pred_boxes"].astype(np.float64))
    R = np.zeros((3 * NQ, 26))
    R[:NQ, 0:3] = pred["attention_distribution"]
    R[NQ:2 * NQ, 3:9] = pred["spatial_distribution"]
    R[2 * NQ:, 9:26] = pred["contacting_distribution"]
    q = np.arange(3 * NQ) % NQ
    pair = np.stack([q, q + NQ], 1)
    pair[NQ:2 * NQ] = pair[NQ:2 * NQ, ::-1]  # spatial rows: object -> person, as in OED
    obj_per_rel = oscore[pair].prod(1)  # subject score is 1

    def rank(rows, preds):
        pscore = R[rows, preds]
        sc = obj_per_rel[rows] * pscore
        # OED: _triplet -> sort by prod(class scores, predicate score) descending
        order = sc.argsort()[::-1]
        rows, preds, sc = rows[order], preds[order], sc[order]
        prs = pair[rows]
        trip = np.stack([labels[prs[:, 0]], preds, labels[prs[:, 1]]], 1)
        tb = np.concatenate([nb[prs[:, 0]], nb[prs[:, 1]]], 1)
        keep = triplet_nms(trip, tb, sc)
        return [(int(rows[k]), int(preds[k]), float(sc[k])) for k in keep]

    overall = obj_per_rel[:, None] * R
    flat = np.argsort(-overall.ravel())[:500]
    r_no, p_no = np.unravel_index(flat, overall.shape)
    rows_w = np.arange(3 * NQ)
    return rank(r_no, p_no), rank(rows_w, R.argmax(1))


def entity_ids(pred):
    labels = pred["pred_labels"].astype(int)
    sc = pred["pred_scores"].astype(np.float64)
    names = [OBJ[l] for l in labels]
    # detection score: subjects 1 (OED), objects s_q; persons from subjects ordered by their pair's s_q
    key = [(-sc[i], -sc[i + NQ] if i < NQ else 0.0, i) for i in range(2 * NQ)]
    ids, count = [None] * (2 * NQ), {}
    for i in sorted(range(2 * NQ), key=lambda i: (names[i], key[i])):
        ids[i] = f"{names[i]}-{count.get(names[i], 0)}"
        count[names[i]] = count.get(names[i], 0) + 1
    return ids


def export_frame(fr, keep_no, keep_with):
    pred = fr["pred"]
    h, w = (float(x) for x in fr["orig_size"])
    no, wi = oed_lists(pred)
    sel = {}
    for row, p, s in no[:keep_no] + wi[:keep_with]:
        sel[(row, p)] = s
    ids = entity_ids(pred)
    px = cxcywh_to_xyxy(pred["pred_boxes"].astype(np.float64)) * np.array([w, h, w, h])
    px[:, 0::2] = px[:, 0::2].clip(0, w)
    px[:, 1::2] = px[:, 1::2].clip(0, h)
    out = []
    for (row, p), s in sorted(sel.items(), key=lambda kv: -kv[1]):
        qi = row % NQ
        out.append({"sub": ids[qi], "rel": REL[p], "obj": ids[qi + NQ], "score": float(f"{s:.5g}"),
                    "sub_box": [round(float(x), 1) for x in px[qi]],
                    "obj_box": [round(float(x), 1) for x in px[qi + NQ]]})
    _, video, frame = fr["img_path"].split("/")
    return {"video": video, "frame": frame, "triplets": out}


def _work(job):
    path, out, keep_no, keep_with = job
    n = 0
    with open(out, "w") as f:
        for fr in pickle.load(open(path, "rb")):
            f.write(json.dumps(export_frame(fr, keep_no, keep_with), separators=(",", ":")) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="directory of shard_*.pkl from baselines/oed/infer_dump.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-no", type=int, default=100)
    ap.add_argument("--keep-with", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    shards = sorted(glob.glob(os.path.join(a.dump, "shard_*.pkl")))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    parts = [f"{a.out}.part{i:05d}" for i in range(len(shards))]
    with Pool(a.workers) as p:
        n = sum(p.map(_work, [(s, o, a.keep_no, a.keep_with) for s, o in zip(shards, parts)], chunksize=1))
    with open(a.out, "w") as f:
        for part in parts:
            with open(part) as g:
                for line in g:
                    f.write(line)
            os.remove(part)
    print(json.dumps({"frames": n, "out": a.out}))


if __name__ == "__main__":
    main()
