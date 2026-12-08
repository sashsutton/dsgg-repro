"""Score dumped OED outputs with OED's own evaluator (models/evaluate_recall.py, unmodified).

Feeds each dumped frame to two `BasicSceneGraphEvaluator(mode='sgdet', iou_threshold=0.5,
constraint='with'|'no', nms_filter=True)` exactly as engine.evaluate_dsgg does, in parallel over
shards, then averages the per-frame recall lists like `print_stats` (np.mean over frames).
Optionally restrict to a frame list (e.g. the filtersmall frames) to see how the GT variant matters.

Usage: python baselines/oed/eval_dump.py --oed-root /root/OED --dump /root/oed_dump \
           --out oed_own_eval.json [--workers 30]
"""
import argparse
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool

OED_ROOT = None


def _init(root):
    global OED_ROOT
    OED_ROOT = root
    sys.path.insert(0, root)
    os.chdir("/tmp")  # evaluator writes its 'tmp' save_file to cwd


def _score(path):
    import torch
    from models.evaluate_recall import BasicSceneGraphEvaluator

    ev = {c: BasicSceneGraphEvaluator(mode="sgdet", iou_threshold=0.5, constraint=c, nms_filter=True,
                                      save_file=f"/tmp/oed_eval_{os.getpid()}.txt") for c in ("with", "no")}
    per_frame = []
    for fr in pickle.load(open(path, "rb")):
        tgt = {k: torch.as_tensor(v) for k, v in fr["gt"].items()}
        tgt["img_path"] = fr["img_path"]
        rec = {}
        for c, e in ev.items():
            n0 = len(e.result_dict["sgdet_recall"][10])
            e.evaluate_scene_graph([tgt], [fr["pred"]])
            rec[c] = {k: e.result_dict["sgdet_recall"][k][n0] for k in (10, 20, 50, 100)} \
                if len(e.result_dict["sgdet_recall"][10]) > n0 else None
        per_frame.append((fr["img_path"], rec))
    return per_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oed-root", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--frames-from", action="append", default=[],
                    help="processed GT jsonl; also report recall restricted to its frames (repeatable)")
    a = ap.parse_args()
    shards = sorted(glob.glob(os.path.join(a.dump, "shard_*.pkl")))
    with Pool(a.workers, initializer=_init, initargs=(a.oed_root,)) as p:
        per_frame = [x for part in p.map(_score, shards, chunksize=1) for x in part]

    def summary(rows):
        out = {}
        for c in ("with", "no"):
            vals = [r[c] for _, r in rows if r[c] is not None]
            out[c] = {f"R@{k}": round(100 * sum(v[k] for v in vals) / max(1, len(vals)), 2) for k in (10, 20, 50, 100)}
            out[c]["frames"] = len(vals)
        return out

    res = {"all_dumped_frames": summary(per_frame), "frames_dumped": len(per_frame)}
    for gt in a.frames_from:
        keep = set()
        for line in open(gt):
            c = json.loads(line)
            keep.update(f"frames/{c['video']}/{f}" for f in c["frames"])
        res[f"restricted_to:{os.path.basename(os.path.dirname(gt))}"] = summary(
            [x for x in per_frame if x[0] in keep])
    print(json.dumps(res, indent=2))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    with open(a.out.replace(".json", "_per_frame.jsonl"), "w") as f:
        for path, rec in per_frame:
            f.write(json.dumps({"img_path": path, **{c: rec[c] for c in rec}}) + "\n")


if __name__ == "__main__":
    main()
