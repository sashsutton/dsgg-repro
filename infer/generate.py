"""Generate dynamic scene graphs with vLLM (greedy) and parse them into our clip format.

Input: a processed clips JSONL (e.g. $DSGG_DATA/processed/ag/val.jsonl). For each clip the user turn is
    Frame 1: <image>\nFrame 2: <image>\n...Frame n: <image>\n<prompt>
exactly as in train/build_sft.py, where <prompt> is PROMPT_FT (fine-tuned models) or PROMPT_ZS filled with the
dataset vocabulary and n (zero-shot). `<image>` becomes Qwen's <|vision_start|><|image_pad|><|vision_end|>,
the same expansion ms-swift's qwen3_vl template uses, so train and inference prompts match token for token
(checked on the VM with swift's template, see results/m3/REPORT_m3.md).

Images are given at native size unless they exceed --max-pixels (default 960x480 = 460,800 px, so every
480p Charades/AG frame, at most 854x480, stays native); bigger frames are downscaled with PIL.

Outputs in --out-dir:
  raw.jsonl          {clip_id, text, out_tokens, finish}
  preds.jsonl        {clip_id, frames, triplets}: infer.textfmt.parse output, rank = generation order
  parse_stats.json   totals of parse() stats; a clip with 0 kept tuples or format "none" is a parse failure
  examples.jsonl     the first --n-examples raw outputs (for results/)

Usage (GPU VM, vLLM venv):
  python infer/generate.py --model Qwen/Qwen3-VL-8B-Instruct --prompt zs --clips $DSGG_DATA/processed/ag/val.jsonl \
      --out-dir /root/runs/zs_val
  python infer/generate.py --model /root/ckpt/merged --prompt ft --clips ... --out-dir ...
  python infer/generate.py --reparse --prompt ft --clips ... --out-dir ...   # parse an existing raw.jsonl again
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infer.textfmt import PROMPT_FT, PROMPT_ZS, frame_block, parse  # noqa: E402

DATA = pathlib.Path(os.environ.get("DSGG_DATA", pathlib.Path.home() / "dsgg-data"))
IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def cls_of(eid: str) -> str:
    return eid.rsplit("-", 1)[0] if eid.rsplit("-", 1)[-1].isdigit() else eid


def vocabulary(dataset: str) -> tuple[list[str], list[str]]:
    """Entity classes and relations seen in the dataset's processed GT (train + val + test), sorted."""
    ents, rels = set(), set()
    for split in ("train", "val", "test"):
        p = DATA / "processed" / dataset / f"{split}.jsonl"
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                c = json.loads(line)
                ents.update(e.get("cls") or cls_of(k) for k, e in c["entities"].items())
                rels.update(d["rel"] for d in c["triplets"])
    return sorted(ents), sorted(rels)


def frame_paths(clip: dict, dataset: str) -> list[pathlib.Path]:
    if dataset == "ag":
        return [DATA / "ag" / "frames" / clip["video"] / f"{str(f).split('.')[0]}.jpg" for f in clip["frames"]]
    return [DATA / dataset / "frames" / clip["video"] / f"{int(f):06d}.jpg" for f in clip["frames"]]


def user_text(n: int, mode: str, ents, rels) -> str:
    if mode == "ft":
        p = PROMPT_FT
    else:
        p = PROMPT_ZS.format(entities=", ".join(ents), relations=", ".join(rels), n=n)
    return frame_block(n) + p


def chat(user: str) -> str:
    """Qwen3-VL chat template (no system turn, as ms-swift's qwen3_vl template renders it)."""
    return f"<|im_start|>user\n{user.replace('<image>', IMG)}<|im_end|>\n<|im_start|>assistant\n"


def load_images(paths, max_pixels):
    from PIL import Image

    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        if w * h > max_pixels:
            s = (max_pixels / (w * h)) ** 0.5
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
        ims.append(im)
    return ims


def generate(a, clips, ents, rels, out: pathlib.Path):
    from vllm import LLM, SamplingParams

    kw = {}
    if a.lora:
        kw.update(enable_lora=True, max_lora_rank=a.max_lora_rank)
    t = time.time()
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0,
              limit_mm_per_prompt={"image": 8, "video": 0}, max_num_seqs=a.max_num_seqs,
              enable_prefix_caching=True, **kw)
    load_s = time.time() - t
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    lreq = None
    if a.lora:
        from vllm.lora.request import LoRARequest

        lreq = LoRARequest("adapter", 1, a.lora)
    done = set()
    raw_p = out / "raw.jsonl"
    if raw_p.exists():
        done = {r["clip_id"] for r in read_jsonl(raw_p)}
    todo = [c for c in clips if c["clip_id"] not in done]
    pool = cf.ThreadPoolExecutor(16)
    gen_s, n_out = 0.0, 0
    with open(raw_p, "a") as f:
        for s in range(0, len(todo), a.chunk):
            chunk = todo[s:s + a.chunk]
            imgs = list(pool.map(lambda c: load_images(frame_paths(c, a.dataset), a.max_pixels), chunk))
            batch = [{"prompt": chat(user_text(len(c["frames"]), a.prompt, ents, rels)), "multi_modal_data": {"image": im}}
                     for c, im in zip(chunk, imgs)]
            t = time.time()
            outs = llm.generate(batch, sp, use_tqdm=False, lora_request=lreq)
            gen_s += time.time() - t
            for c, o in zip(chunk, outs):
                g = o.outputs[0]
                n_out += len(g.token_ids)
                f.write(json.dumps({"clip_id": c["clip_id"], "text": g.text, "out_tokens": len(g.token_ids),
                                    "finish": g.finish_reason}) + "\n")
            f.flush()
            print(f"{s + len(chunk)}/{len(todo)} clips, {gen_s:.0f}s generating", flush=True)
    return {"load_seconds": round(load_s), "gen_seconds": round(gen_s), "clips_generated": len(todo),
            "clips_per_s": round(len(todo) / max(gen_s, 1e-9), 3), "out_tokens_per_s": round(n_out / max(gen_s, 1e-9))}


def write_parsed(a, clips, ents, rels, out: pathlib.Path, timing: dict | None):
    raw = {r["clip_id"]: r for r in read_jsonl(out / "raw.jsonl")}
    tot = collections.Counter()
    fmts = collections.Counter()
    finish = collections.Counter()
    fails, toks = [], []
    eset, rset = set(ents), set(rels)
    with open(out / "preds.jsonl", "w") as fp, open(out / "examples.jsonl", "w") as fe:
        for i, c in enumerate(clips):
            r = raw[c["clip_id"]]
            trips, st = parse(r["text"], a.dataset, len(c["frames"]), eset, rset)
            for k in ("matched", "bad_label", "bad_pair", "duplicate", "kept"):
                tot[k] += st[k]
            fmts[st["format"]] += 1
            finish[r["finish"]] += 1
            toks.append(r["out_tokens"])
            if st["kept"] == 0 or st["format"] == "none":
                fails.append(c["clip_id"])
            fp.write(json.dumps({"clip_id": c["clip_id"], "frames": c["frames"], "triplets": trips}) + "\n")
            if i < a.n_examples:
                fe.write(json.dumps({**r, "parse_stats": st}) + "\n")
    n = len(clips)
    toks.sort()
    stats = {"model": a.model, "lora": a.lora, "prompt": a.prompt, "clips": n, "parse_failures": len(fails),
             "parse_failure_rate": round(100 * len(fails) / max(n, 1), 2), "failed_clips": fails[:50],
             "formats": dict(fmts), "finish_reasons": dict(finish), **dict(tot),
             "kept_per_clip": round(tot["kept"] / max(n, 1), 2),
             "out_tokens_mean": round(sum(toks) / max(n, 1)), "out_tokens_max": toks[-1] if toks else 0,
             "max_pixels": a.max_pixels, "max_tokens": a.max_tokens}
    if timing:
        stats["timing"] = timing
    elif (out / "parse_stats.json").exists():
        old = json.loads((out / "parse_stats.json").read_text())
        if "timing" in old:
            stats["timing"] = old["timing"]
    (out / "parse_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "failed_clips"}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--lora", help="LoRA adapter dir served through vLLM (default: --model is already merged)")
    ap.add_argument("--max-lora-rank", type=int, default=32)
    ap.add_argument("--prompt", choices=["ft", "zs"], required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--dataset", default="ag")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-pixels", type=int, default=960 * 480)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--chunk", type=int, default=300, help="clips per generate() call (raw.jsonl is flushed after each)")
    ap.add_argument("--n-examples", type=int, default=20)
    ap.add_argument("--reparse", action="store_true", help="only re-parse an existing raw.jsonl")
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips = read_jsonl(a.clips)[: a.limit or None]
    ents, rels = vocabulary(a.dataset)
    (out / "prompt_example.txt").write_text(chat(user_text(8, a.prompt, ents, rels)))
    timing = None if a.reparse else generate(a, clips, ents, rels, out)
    write_parsed(a, clips, ents, rels, out, timing)


if __name__ == "__main__":
    main()
