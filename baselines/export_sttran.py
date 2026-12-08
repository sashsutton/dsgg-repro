"""Export STTran SGDet predictions on the full Action Genome test frame set, frame-keyed.

Runs inside STTran's own environment (Python 3.6, PyTorch 1.1, compiled Faster R-CNN; see
baselines/sttran/README.md) from the STTran repo root, e.g.
  cd STTran && python /path/to/export_sttran.py -mode sgdet -datasize large \
      -data_path /root/ag/ -model_path /root/ckpt/sgdet.tar --out /root/preds/ag_test_frames.jsonl

Frame selection: STTran's AG loader with filter_small_box=False (the full GT annotation), so the frames of
both GT variants (full and filtersmall, a subset) are covered. Inference is test.py's code path unchanged.

Scoring reproduces STTran's ranking in lib/evaluation_recall.py:
  score = sub (person) detection score x obj detection score x predicate probability,
  attention = softmax over 3, spatial / contacting = sigmoid outputs as the model emits them.
STTran evaluates spatial triplets as object -> person; we write them person -> object (canonical) with the
same score (the score is symmetric in sub/obj).
Kept per frame: union of (a) the top-100 candidates by score (STTran's no-constraint list) and (b) the
arg-max predicate of every (pair, family) (STTran's with-constraint list).
Entity id = <class>-<k>, k numbering that class's detections in the frame by descending detection score.

Also runs STTran's own BasicSceneGraphEvaluator (with / semi / no) on this full-GT frame set and prints it,
as a cross-check (these are NOT the published filtersmall numbers; test.py gives those).
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())  # STTran repo root
from dataloader.action_genome import AG, cuda_collate_fn  # noqa: E402
from lib.config import Config  # noqa: E402
from lib.evaluation_recall import BasicSceneGraphEvaluator  # noqa: E402
from lib.object_detector import detector  # noqa: E402
from lib.sttran import STTran  # noqa: E402

TOPK = 100


def _pop(flag, default=None, cast=str):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return cast(v)
    return default


def frame_records(pred, ds, n_frames):
    """Yield one list of triplet dicts per frame index of the video."""
    boxes = pred["boxes"].cpu().numpy()  # [N, 5] (frame idx, x1, y1, x2, y2) in original-frame pixels
    labels = pred["pred_labels"].cpu().numpy()
    scores = pred["pred_scores"].cpu().numpy()
    pair = pred["pair_idx"].cpu().numpy()
    im_idx = pred["im_idx"].cpu().numpy()
    att = torch.softmax(pred["attention_distribution"], dim=1).cpu().numpy()  # raw logits in pred
    spa = pred["spatial_distribution"].cpu().numpy()  # already sigmoid
    con = pred["contacting_distribution"].cpu().numpy()  # already sigmoid
    fam = [("att", att, ds.attention_relationships), ("spa", spa, ds.spatial_relationships),
           ("con", con, ds.contacting_relationships)]
    out = []
    for f in range(n_frames):
        # entity ids for this frame's detections
        idx = np.where(boxes[:, 0] == f)[0]
        names, counter = {}, {}
        for g in sorted(idx, key=lambda g: -scores[g]):
            c = ds.object_classes[labels[g]]
            names[g] = "%s-%d" % (c, counter.get(c, 0))
            counter[c] = counter.get(c, 0) + 1
        rows = np.where(im_idx == f)[0]
        cands = []  # (score, pair row, family idx, predicate idx)
        for r in rows:
            s, o = pair[r]
            so = float(scores[s]) * float(scores[o])
            for fi, (_, dist, _) in enumerate(fam):
                p = dist[r]
                for k in range(len(p)):
                    cands.append((so * float(p[k]), r, fi, k))
        keep = set()
        order = sorted(range(len(cands)), key=lambda i: -cands[i][0])
        keep.update(order[:TOPK])
        best = {}
        for i, (sc, r, fi, k) in enumerate(cands):
            if (r, fi) not in best or sc > cands[best[(r, fi)]][0]:
                best[(r, fi)] = i
        keep.update(best.values())
        trips = []
        for i in sorted(keep, key=lambda i: -cands[i][0]):
            sc, r, fi, k = cands[i]
            s, o = pair[r]
            trips.append({"sub": names[s], "rel": fam[fi][2][k], "obj": names[o],
                          "score": float("%.7g" % sc),
                          "sub_box": [round(float(x), 2) for x in boxes[s, 1:]],
                          "obj_box": [round(float(x), 2) for x in boxes[o, 1:]]})
        out.append(trips)
    return out


def main():
    out_path = _pop("--out")
    limit = _pop("--limit", None, int)
    conf = Config()
    assert conf.mode == "sgdet", "export is for SGDet"
    ds = AG(mode="test", datasize=conf.datasize, data_path=conf.data_path, filter_nonperson_box_frame=True,
            filter_small_box=False)
    loader = torch.utils.data.DataLoader(ds, shuffle=False, num_workers=0, collate_fn=cuda_collate_fn)
    dev = torch.device("cuda:0")
    det = detector(train=False, object_classes=ds.object_classes, use_SUPPLY=True, mode=conf.mode).to(device=dev)
    det.eval()
    model = STTran(mode=conf.mode, attention_class_num=len(ds.attention_relationships),
                   spatial_class_num=len(ds.spatial_relationships),
                   contact_class_num=len(ds.contacting_relationships), obj_classes=ds.object_classes,
                   enc_layer_num=conf.enc_layer, dec_layer_num=conf.dec_layer).to(device=dev)
    model.eval()
    ckpt = torch.load(conf.model_path, map_location=dev)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    evs = {c: BasicSceneGraphEvaluator(mode=conf.mode, AG_object_classes=ds.object_classes,
                                       AG_all_predicates=ds.relationship_classes,
                                       AG_attention_predicates=ds.attention_relationships,
                                       AG_spatial_predicates=ds.spatial_relationships,
                                       AG_contacting_predicates=ds.contacting_relationships,
                                       iou_threshold=0.5, constraint=c, semithreshold=0.9)
           for c in ("with", "semi", "no")}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0 = time.time()
    n_frames = n_trips = 0
    with open(out_path, "w") as fo, torch.no_grad():
        for b, data in enumerate(loader):
            if limit is not None and b >= limit:
                break
            im_data, im_info = data[0].cuda(0), data[1].cuda(0)
            gt_boxes, num_boxes = data[2].cuda(0), data[3].cuda(0)
            gt_annotation = ds.gt_annotations[data[4]]
            entry = det(im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all=None)
            pred = model(entry)
            frames = ds.video_list[data[4]]
            for fi, trips in enumerate(frame_records(pred, ds, len(frames))):
                video, frame = frames[fi].split("/")
                fo.write(json.dumps({"video": video, "frame": frame, "triplets": trips}) + "\n")
                n_frames += 1
                n_trips += len(trips)
            for ev in evs.values():  # evaluate_scene_graph softmaxes attention in its own dict copy
                ev.evaluate_scene_graph(gt_annotation, dict(pred))
            if b % 50 == 0:
                print("video %d/%d frames %d %.1fs" % (b, len(ds), n_frames, time.time() - t0), flush=True)
    print(json.dumps({"videos": b + 1 if limit is None else min(limit, len(ds)), "frames": n_frames,
                      "triplets": n_trips, "seconds": round(time.time() - t0, 1)}))
    for c, ev in evs.items():
        print("------------------------- STTran evaluator, full GT, %s constraint -------------------------" % c)
        ev.print_stats()


if __name__ == "__main__":
    main()
