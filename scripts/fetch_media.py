"""Fetch videos and extract only the frames our clips use, as JPEG.

AG:     frames named after AG's frame keys (ffmpeg 1-based index: 000089.png == decoded frame n=88),
        written to $DSGG_DATA/ag/frames/<video>/<stem>.jpg
VidVRD: sampled fids (0-based), written to $DSGG_DATA/vidvrd/frames/<video_id>/<fid:06d>.jpg

Sources:
  --source zip     download the full zip once to $DSGG_DATA/raw (GPU machines; fast network)
  --source remote  read single videos out of the remote zip with HTTP range requests (smoke tests)

Run data/prep_ag.py / data/prep_vidvrd.py first; the frame lists come from the processed clips.
Usage: python scripts/fetch_media.py --dataset ag --source zip --workers 16
       python scripts/fetch_media.py --dataset ag --source remote --limit 5
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA, read_jsonl  # noqa: E402

CHARADES = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
VIDVRD = [("shangxd/imagenet-vidvrd", "vidvrd-videos-part1.zip"), ("shangxd/imagenet-vidvrd", "vidvrd-videos-part2.zip")]


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # bundled static binary, installed inside the env

    return imageio_ffmpeg.get_ffmpeg_exe()


def needed_frames(dataset: str, splits=("train", "val", "test")) -> dict[str, list[int]]:
    """{video: sorted 0-based decoded frame indices} over the given splits."""
    need = collections.defaultdict(set)
    for split in splits:
        for c in read_jsonl(DATA / "processed" / dataset / f"{split}.jsonl"):
            for f in c["frames"]:
                need[c["video"]].add(int(str(f).split(".")[0]) - 1 if dataset == "ag" else int(f))
    return {v: sorted(s) for v, s in need.items()}


SELECT_CHUNK = 40  # ffmpeg's expression parser fails on very long eq()+eq()+... chains (seen at 107 terms)


def extract(video_path: str, indices: list[int], out_dir: pathlib.Path, dataset: str) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for c in range(0, len(indices), SELECT_CHUNK):
        chunk = indices[c:c + SELECT_CHUNK]
        expr = "+".join(f"eq(n\\,{i})" for i in chunk)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [ffmpeg_bin(), "-loglevel", "error", "-i", video_path, "-vf", f"select='{expr}'",
                   "-fps_mode", "passthrough", "-q:v", "2", f"{tmp}/%06d.jpg"]  # needs ffmpeg >= 5.1
            subprocess.run(cmd, check=True, capture_output=True)
            got = sorted(os.listdir(tmp))
            for i, name in zip(chunk, got):
                stem = f"{i + 1:06d}" if dataset == "ag" else f"{i:06d}"
                shutil.move(f"{tmp}/{name}", out_dir / f"{stem}.jpg")
            n += len(got)
    return n


class Source:
    """Opens member videos either from local zips or remote zips."""

    def __init__(self, dataset: str, mode: str):
        self.urls = [CHARADES] if dataset == "ag" else [self._hf(r, f) for r, f in VIDVRD]
        self.mode = mode
        self.zips = []
        for u in self.urls:
            if mode == "zip":
                local = DATA / "raw" / u.split("/")[-1].split("?")[0]
                if not local.exists():
                    local.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-o", f"{local}.part", u], check=True)
                    os.rename(f"{local}.part", local)
                self.zips.append(local)
            else:
                self.zips.append(u)
        self.index = {}
        for z in self.zips:
            with self._open(z) as zf:
                for n in zf.namelist():
                    if n.endswith(".mp4"):
                        self.index[os.path.basename(n).removesuffix(".mp4")] = (z, n)

    @staticmethod
    def _hf(repo, fname):
        from huggingface_hub import hf_hub_url

        return hf_hub_url(repo, fname, repo_type="dataset")

    def _open(self, z):
        if self.mode == "zip":
            return zipfile.ZipFile(z)
        from remotezip import RemoteZip

        return RemoteZip(z)

    def materialise(self, video: str, tmpdir: str) -> str:
        z, member = self.index[video.removesuffix(".mp4")]
        with self._open(z) as zf:
            return zf.extract(member, tmpdir)


def work(args):
    src, dataset, video, idx = args
    out_dir = DATA / dataset / "frames" / video
    if out_dir.exists() and len(os.listdir(out_dir)) == len(idx):
        return video, len(idx), "cached"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = src.materialise(video, tmp)
            n = extract(path, idx, out_dir, dataset)
    except Exception as e:  # one bad video must not stop the run; it is reported and retried on rerun
        err = e.stderr.decode()[-200:] if isinstance(e, subprocess.CalledProcessError) and e.stderr else repr(e)[:200]
        return video, 0, f"short:error {err}"
    return video, n, "ok" if n == len(idx) else f"short:{n}/{len(idx)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ag", "vidvrd"], required=True)
    ap.add_argument("--source", choices=["zip", "remote"], default="zip")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (smoke test)")
    ap.add_argument("--splits", default="train,val,test", help="comma-separated, e.g. test")
    a = ap.parse_args()

    t0 = time.time()
    need = needed_frames(a.dataset, tuple(a.splits.split(",")))
    videos = sorted(need)[: a.limit or None]
    src = Source(a.dataset, a.source)
    missing = [v for v in videos if v.removesuffix(".mp4") not in src.index]
    jobs = [(src, a.dataset, v, need[v]) for v in videos if v not in missing]
    status = collections.Counter()
    bad = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, (v, n, s) in enumerate(ex.map(work, jobs), 1):
            status[s.split(":")[0]] += 1
            if s.startswith("short"):
                bad.append((v, s))
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} videos, {time.time() - t0:.0f}s", flush=True)
    report = {"dataset": a.dataset, "source": a.source, "videos": len(videos), "missing_videos": missing,
              "status": dict(status), "short": bad[:50], "frames_expected": sum(len(need[v]) for v in videos),
              "seconds": round(time.time() - t0)}
    print(json.dumps(report, indent=2))
    out = pathlib.Path(__file__).resolve().parents[1] / "results" / f"media_{a.dataset}{'_smoke' if a.limit else ''}.json"
    out.write_text(json.dumps(report, indent=2))
    sys.exit(1 if (missing or bad) else 0)


if __name__ == "__main__":
    main()
