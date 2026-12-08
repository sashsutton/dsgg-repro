"""MLLM-as-a-Judge with vLLM (paper §3.2 (1), App. B): P(Yes) for (clip, triplet, interval) requests.

Reads a request JSONL as written by `eval/precision_judge.py --write-requests`
({key, clip_id, sub, rel, obj, t0, t1}), looks up each clip's frames in the processed GT JSONL(s),
asks Qwen3-VL-30B-A3B-Instruct-FP8 one forward pass per request, and appends {"key", "p"} lines to a
cache JSONL (resumable: keys already in the cache are skipped).

    p = P(Yes) / (P(Yes) + P(No)) from the first generated token's top-20 logprobs.
    "Yes" mass sums the tokens that strip to "Yes"/"yes" (same for "No"); with neither in the
    top-20, p = 0.5 (counted as invalid by the p > 0.5 rule and reported as `no_yes_no`).

Prompt (user turn; frames first, triplet text last, so all requests of a clip share one prefix and
vLLM prefix caching reuses the vision tokens):
    Frame 1: <image> Frame 2: <image> ... Frame n: <image>
    Given the video and the following subject-relation-object triplet, determine if the triplet is
    valid based on the video. Answer Yes or No.
    Triplet: <sub> <rel> <obj>            (AG spatial relations: "<obj> <rel> person", see AG_FLIP)
    Time interval: from frame <t0+1> to frame <t1+1> of the <n> frames.      (or "in frame k of the n frames.")
The first paragraph is App. B verbatim; the frame labels and the interval line are ours (the paper judges
validity "within the corresponding temporal interval" but gives no wording). Underscores -> spaces.
Frames are passed as n images (not a video) so frame k in the text is exactly the k-th image; images are
downscaled so the long side is <= --max-side (AG 480p frames are untouched at the default 640).

Usage (on the GPU VM):
    python eval/judge_vllm.py --requests reqs.jsonl --gt $DSGG_DATA/processed/ag/test.jsonl \
        --cache results/judge/cache.jsonl [--gt .../vidvrd/test.jsonl] [--limit 20] [--stats out.json]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import time

DATA = pathlib.Path(os.environ.get("DSGG_DATA", pathlib.Path.home() / "dsgg-data"))
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8"
APPB = ("Given the video and the following subject-relation-object triplet, determine if the triplet is "
        "valid based on the video. Answer Yes or No.")


def frame_paths(gt_files: list[str], clip_ids: set[str]) -> dict[str, list[pathlib.Path]]:
    out = {}
    for gf in gt_files:
        with open(gf) as f:
            for line in f:
                c = json.loads(line)
                cid = c["clip_id"]
                if cid not in clip_ids:
                    continue
                if cid.startswith("AG/"):
                    out[cid] = [DATA / "ag" / "frames" / c["video"] / f"{str(fr).split('.')[0]}.jpg" for fr in c["frames"]]
                elif cid.startswith("VidVRD/"):
                    out[cid] = [DATA / "vidvrd" / "frames" / c["video"] / f"{int(fr):06d}.jpg" for fr in c["frames"]]
                else:
                    raise ValueError(f"unknown dataset prefix: {cid}")
    return out


# AG spatial labels describe where the OBJECT is relative to the person ("beneath" is mostly chair/floor/sofa,
# "behind" chair/sofa/bed, "in_front_of" food/cup/table in AG test), so person->object text such as
# "person beneath chair" states the opposite of the annotation. With ag_spatial_flip the text becomes
# "chair beneath person". "in" (person in doorway/clothes) keeps the person first.
AG_FLIP = {"above", "beneath", "behind", "in_front_of", "on_the_side_of"}


def phrase(r: dict, ag_spatial_flip: bool = True) -> str:
    s, rel, o = r["sub"], r["rel"], r["obj"]
    if ag_spatial_flip and r["clip_id"].startswith("AG/") and rel in AG_FLIP:
        s, o = o, s
    return f"{s} {rel} {o}".replace("_", " ")


def question(r: dict, n: int, ag_spatial_flip: bool = True, interval: str = "frames") -> str:
    q = f"{APPB}\nTriplet: {phrase(r, ag_spatial_flip)}"
    if interval == "frames":
        t0, t1 = int(r["t0"]) + 1, int(r["t1"]) + 1
        when = f"in frame {t0} of the {n} frames." if t0 == t1 else f"from frame {t0} to frame {t1} of the {n} frames."
        q += f"\nTime interval: {when}"
    return q


def load_images(paths, max_side):
    from PIL import Image

    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        s = max(im.size)
        if s > max_side:
            im = im.resize((round(im.size[0] * max_side / s), round(im.size[1] * max_side / s)), Image.BICUBIC)
        ims.append(im)
    return ims


def p_yes(top: dict) -> tuple[float, float]:
    """(p, yes+no probability mass) from a {token_id: Logprob} dict."""
    y = n = 0.0
    for lp in top.values():
        t = (lp.decoded_token or "").strip()
        if t in ("Yes", "yes"):
            y += math.exp(lp.logprob)
        elif t in ("No", "no"):
            n += math.exp(lp.logprob)
    return (y / (y + n) if y + n > 0 else 0.5), y + n


class Judge:
    """Loads the model once; score() yields (keys, ps, masses) per chunk of clips."""

    def __init__(self, model=MODEL, gpu_mem=0.90, max_num_seqs=256, max_side=640):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.proc = AutoProcessor.from_pretrained(model)
        t = time.time()
        self.llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=gpu_mem, enable_prefix_caching=True,
                       limit_mm_per_prompt={"image": 8, "video": 1}, max_num_seqs=max_num_seqs, seed=0)
        self.load_seconds = time.time() - t
        self.sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        self.max_side = max_side
        self.pool = cf.ThreadPoolExecutor(16)
        self.gen_seconds = 0.0

    def prompt(self, n: int, text: str, frame_labels: bool = True, video: bool = False) -> str:
        content = [{"type": "video"}] if video else []
        for i in range(0 if video else n):
            if frame_labels:
                content.append({"type": "text", "text": f"Frame {i + 1}:"})
            content.append({"type": "image"})
        content.append({"type": "text", "text": text})
        return self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)

    def score(self, by_clip: dict[str, list[dict]], paths: dict, chunk_clips: int = 400, ag_spatial_flip=True,
              interval="frames", frame_labels=True, video=False, note="", crop=False):
        """video=True passes the frames as one Qwen3-VL video (2 fps timestamps, temporal patches of 2 frames)
        instead of n labelled images (experiment only; frame-number intervals are then approximate).
        note: extra sentence appended to the question (experiment only).
        crop=True shows only the frames inside [t0, t1] and asks without an interval (no shared clip prefix)."""
        import numpy as np

        clips = list(by_clip)
        for s in range(0, len(clips), chunk_clips):
            chunk = clips[s: s + chunk_clips]
            imgs = dict(zip(chunk, self.pool.map(lambda c: load_images(paths[c], self.max_side), chunk)))
            batch, keys = [], []
            for cid in chunk:
                for r in by_clip[cid]:  # requests of a clip are adjacent: shared prefix for the prefix cache
                    ims = imgs[cid][int(r["t0"]): int(r["t1"]) + 1] if crop else imgs[cid]
                    n = len(ims)
                    text = question(r, n, ag_spatial_flip, "none" if crop else interval) + (f"\n{note}" if note else "")
                    if video:
                        arr = np.stack([np.asarray(im) for im in (ims * 2 if n == 1 else ims)])  # Qwen3-VL needs >= 2 frames
                        m = len(arr)
                        meta = {"fps": 2.0, "duration": m / 2.0, "total_num_frames": m, "frames_indices": list(range(m)),
                                "video_backend": "opencv", "do_sample_frames": False}
                        mm = {"video": [(arr, meta)]}
                    else:
                        mm = {"image": ims}
                    batch.append({"prompt": self.prompt(n, text, frame_labels, video), "multi_modal_data": mm})
                    keys.append(r["key"])
            t = time.time()
            outs = self.llm.generate(batch, self.sp, use_tqdm=False)
            self.gen_seconds += time.time() - t
            pm = [p_yes(o.outputs[0].logprobs[0]) for o in outs]
            yield s + len(chunk), keys, [x[0] for x in pm], [x[1] for x in pm]


def group(reqs: list[dict], skip: set = frozenset(), limit: int = 0) -> dict[str, list[dict]]:
    """Dedupe by key, drop keys in skip, group by clip (first-appearance order); limit = first N requests."""
    seen, by_clip, n = set(skip), {}, 0
    for r in reqs:
        if r["key"] in seen or (limit and n >= limit):
            continue
        seen.add(r["key"])
        by_clip.setdefault(r["clip_id"], []).append(r)
        n += 1
    return by_clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--gt", action="append", required=True, help="processed GT JSONL(s) holding the clips")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--chunk-clips", type=int, default=400, help="clips per generate() call (cache is flushed after each)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pending requests (smoke test)")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--no-ag-spatial-flip", action="store_true", help="literal person->object text for AG spatial")
    ap.add_argument("--interval", choices=["frames", "none"], default="frames")
    ap.add_argument("--no-frame-labels", action="store_true")
    ap.add_argument("--crop", action="store_true", help="show only frames t0..t1, no interval text")
    ap.add_argument("--note", default="", help="extra sentence after the question (sanity-tested leniency note: see "
                    "results/judge/REPORT_judge.md)")
    ap.add_argument("--stats", help="write throughput stats JSON here")
    a = ap.parse_args()

    cache = pathlib.Path(a.cache)
    done = set()
    if cache.exists():
        done = {json.loads(l)["key"] for l in cache.read_text().splitlines() if l.strip()}
    by_clip = group([json.loads(l) for l in open(a.requests)], done, a.limit)
    n_req = sum(len(v) for v in by_clip.values())
    print(f"{len(done)} cached, {n_req} pending requests in {len(by_clip)} clips", flush=True)
    if not n_req:
        return
    paths = frame_paths(a.gt, set(by_clip))
    lost = [c for c in by_clip if c not in paths]
    if lost:
        raise SystemExit(f"{len(lost)} clips not in --gt files, e.g. {lost[:3]}")

    judge = Judge(a.model, a.gpu_mem, a.max_num_seqs, a.max_side)
    cache.parent.mkdir(parents=True, exist_ok=True)
    n_out = low_mass = no_yn = n_pos = 0
    with open(cache, "a") as fout:
        for n_clips, keys, ps, masses in judge.score(by_clip, paths, a.chunk_clips, not a.no_ag_spatial_flip,
                                                     a.interval, not a.no_frame_labels, crop=a.crop, note=a.note):
            for k, p, m in zip(keys, ps, masses):
                low_mass += m < 0.9
                no_yn += m == 0
                n_pos += p > 0.5
                fout.write(json.dumps({"key": k, "p": round(p, 6)}) + "\n")
            fout.flush()
            n_out += len(keys)
            print(f"{n_out}/{n_req} requests, {n_clips}/{len(by_clip)} clips, "
                  f"{n_out / judge.gen_seconds:.1f} req/s (generate time)", flush=True)
    t_gen = judge.gen_seconds
    stats = {"model": a.model, "requests": n_out, "clips": len(by_clip), "req_per_clip": round(n_out / len(by_clip), 2),
             "generate_seconds": round(t_gen, 1), "load_seconds": round(judge.load_seconds, 1),
             "req_per_s": round(n_out / t_gen, 2), "clips_per_s": round(len(by_clip) / t_gen, 3),
             "frac_p_gt_0.5": round(n_pos / n_out, 4), "yes_no_mass_below_0.9": low_mass, "no_yes_no": no_yn,
             "max_side": a.max_side, "ag_spatial_flip": not a.no_ag_spatial_flip, "interval": a.interval,
             "frame_labels": not a.no_frame_labels, "crop": a.crop, "note": a.note}
    print(json.dumps(stats, indent=2))
    if a.stats:
        pathlib.Path(a.stats).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.stats).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
