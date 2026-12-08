"""Run eval/framepreds_to_clips.py + eval/recall.py (unmodified) in video chunks to bound memory.

The OED frame-keyed export is ~1.3 GB / 9.1 M triplets; both eval scripts load everything into
Python dicts, which would likely exceed the 14 GB workstation's RAM (not tried unchunked). Recall is a mean over frames,
so per-chunk results combine exactly by frame-weighted averaging (each chunk's R@K is rounded to
2 decimals by recall.py, so the combined value is exact to within 0.005).

Writes the concatenated clip predictions to --clips-out and the combined recall JSON to --out
(same shape as recall.py's output, plus "chunks").

Usage: python baselines/oed/eval_chunked.py --frames preds/oed/ag_test_frames.jsonl[.gz] \
          --gt processed/ag_filtersmall/test.jsonl --clips-out preds/oed/ag_test_clips_filtersmall.jsonl \
          --modes sgdet sgcls_plus --out-prefix results/m2/oed_{mode}_filtersmall.json --chunks 12
"""
import argparse
import gzip
import json
import pathlib
import subprocess
import sys
import tempfile
import zlib

REPO = pathlib.Path(__file__).resolve().parents[2]


def opener(p):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--clips-out", required=True)
    ap.add_argument("--modes", nargs="+", default=["sgdet", "sgcls_plus"])
    ap.add_argument("--out-template", required=True, help="path with {mode}")
    ap.add_argument("--chunks", type=int, default=12)
    a = ap.parse_args()
    K = a.chunks
    chunk = lambda video: zlib.crc32(video.encode()) % K  # noqa: E731
    with tempfile.TemporaryDirectory(dir=str(pathlib.Path(a.clips_out).parent)) as tmp:
        tmp = pathlib.Path(tmp)
        gts = [open(tmp / f"gt{i}.jsonl", "w") for i in range(K)]
        with open(a.gt) as f:
            for line in f:
                gts[chunk(json.loads(line)["video"])].write(line)
        for g in gts:
            g.close()
        frs = [open(tmp / f"fr{i}.jsonl", "w") for i in range(K)]
        with opener(a.frames) as f:
            for line in f:
                v = line[line.index('"video":') + 8:].lstrip().split('"')[1]
                frs[chunk(v)].write(line)
        for g in frs:
            g.close()
        sums = {m: {} for m in a.modes}
        with open(a.clips_out, "w") as out:
            for i in range(K):
                gt_i, fr_i, cl_i = tmp / f"gt{i}.jsonl", tmp / f"fr{i}.jsonl", tmp / f"cl{i}.jsonl"
                subprocess.run([sys.executable, str(REPO / "eval/framepreds_to_clips.py"), "--frames", str(fr_i),
                                "--gt", str(gt_i), "--out", str(cl_i)], check=True)
                fr_i.unlink()
                for m in a.modes:
                    r = subprocess.run([sys.executable, str(REPO / "eval/recall.py"), "--gt", str(gt_i), "--pred", str(cl_i),
                                        "--dataset", "ag", "--mode", m, "--no-pad"], check=True, capture_output=True, text=True)
                    res = json.loads(r.stdout)
                    for c, d in res.items():
                        s = sums[m].setdefault(c, {"frames": 0, "frames_without_gt": 0, "clips_missing_pred": 0})
                        n = d["frames"]
                        for k, v in d.items():
                            if k.startswith("R@"):
                                s[k] = s.get(k, 0.0) + v * n
                        for k in ("frames", "frames_without_gt", "clips_missing_pred"):
                            s[k] += d[k]
                        s.update(mode=d["mode"], constraint=d["constraint"], pad=d["pad"])
                with open(cl_i) as g:
                    for line in g:
                        out.write(line)
                cl_i.unlink()
                print(f"chunk {i + 1}/{K} done", flush=True)
    for m in a.modes:
        res = {}
        for c, s in sums[m].items():
            res[c] = {k: (round(v / s["frames"], 2) if k.startswith("R@") else v) for k, v in s.items()}
            res[c]["chunks"] = K
        p = pathlib.Path(a.out_template.format(mode=m))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))
        print(m, json.dumps(res))


if __name__ == "__main__":
    main()
