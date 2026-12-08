"""Run OED's SGDet temporal model on AG test once and dump its raw per-frame outputs.

Runs inside a checkout of https://github.com/guanw-pku/OED (pass --oed-root), builds the model,
dataset and postprocessor exactly as `scripts/eval_temporal_sgdet.py` -> `main.py --eval` does
(same flags, same `evaluate_dsgg` loop body from engine.py), but instead of scoring inline it saves:
  * the postprocessor output (`PostProcessDSGG`: pred_scores/labels/boxes, pair_idx, attention/
    spatial/contacting distributions), boxes normalized cxcywh as OED emits them;
  * the GT fields OED's evaluator reads (boxes, labels, obj_labels, attn/spatial/contacting labels),
    img_path and orig_size.
Shards of --shard-size frames go to --out/shard_XXXXX.pkl. Scoring with OED's own evaluator is done
on CPU by baselines/oed/eval_dump.py; the frame-keyed export by baselines/export_oed.py.

Why not just the official script: it scores each frame inline with a single-threaded evaluator
(~0.35 s/frame, ~9 h on AG test). The model forward here is identical; only the scoring moves.

Usage (on the GPU VM, from the OED checkout):
  python /root/dsgg-repro/baselines/oed/infer_dump.py --oed-root /root/OED \
      --ag-path data/action-genome --ckpt exps/params/sgdet/temporal/checkpoint_3.pth \
      --out /root/oed_dump --num-workers 4
"""
import argparse
import os
import pickle
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oed-root", required=True)
    ap.add_argument("--ag-path", default="data/action-genome")
    ap.add_argument("--ckpt", default="exps/params/sgdet/temporal/checkpoint_3.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (smoke test)")
    a = ap.parse_args()

    os.chdir(a.oed_root)
    sys.path.insert(0, a.oed_root)
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, SequentialSampler, Subset

    import main as oed_main
    import util.misc_multi as utils
    from datasets import build_dataset
    from models import build_model

    # identical flags to scripts/eval_temporal_sgdet.py
    flags = ["--dataset_file", "ag_multi", "--ag_path", a.ag_path, "--backbone", "resnet50",
             "--num_queries", "100", "--dec_layers_hopd", "6", "--dec_layers_interaction", "6",
             "--eval", "--batch_size", "1", "--num_workers", str(a.num_workers), "--freeze_mode", "1",
             "--query_temporal_interaction", "--use_nms_filter", "--pretrained", a.ckpt, "--dsgg_task", "sgdet"]
    parser = argparse.ArgumentParser(parents=[oed_main.get_args_parser()])
    args = parser.parse_args(flags)
    args.distributed = False
    device = torch.device(args.device)
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    model, _, postprocessors = build_model(args)
    model.to(device)
    ckpt = torch.load(args.pretrained, map_location="cpu", weights_only=False)
    res = model.load_state_dict(ckpt["model"], strict=False)  # as main.py (strict=False)
    print("missing keys:", res.missing_keys, "\nunexpected keys:", res.unexpected_keys, flush=True)
    model.eval()

    ds = build_dataset(image_set="val", args=args)
    if a.limit:
        ds = Subset(ds, range(a.limit))
    dl = DataLoader(ds, 1, sampler=SequentialSampler(ds), drop_last=False, collate_fn=utils.collate_fn,
                    num_workers=a.num_workers, pin_memory=False)
    os.makedirs(a.out, exist_ok=True)

    buf, shard, t0 = [], 0, time.time()

    def flush():
        nonlocal buf, shard
        if buf:
            with open(os.path.join(a.out, f"shard_{shard:05d}.pkl"), "wb") as f:
                pickle.dump(buf, f, protocol=4)
            shard += 1
            buf = []

    with torch.no_grad():
        for i, (samples, targets) in enumerate(dl):
            # --- engine.evaluate_dsgg loop body (sgdet, ag_multi) ---
            samples = samples.to(device)
            if type(targets[0]) == list:
                targets = [{k: v for k, v in t.items() if k != "filename"} for target in targets for t in target]
            in_targets = None  # sgdet and not use_matched_query
            if "cur_idx" in targets[0].keys():
                outputs = model(samples, targets=in_targets, cur_idx=targets[0]["cur_idx"].item())
            else:
                outputs = model(samples, targets=in_targets)
            if len(targets) > 1:
                targets = [targets[0]]
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            results = postprocessors["dsgg"](outputs, orig_target_sizes)
            # ---------------------------------------------------------
            t, r = targets[0], results[0]
            buf.append({
                "img_path": t["img_path"],
                "orig_size": t["orig_size"].numpy(),  # (h, w)
                "gt": {k: t[k].numpy() for k in ("boxes", "labels", "obj_labels", "attn_labels",
                                                  "spatial_labels", "contacting_labels")},
                "pred": {k: np.asarray(v) for k, v in r.items()},
            })
            if len(buf) >= a.shard_size:
                flush()
            if i % 500 == 0:
                el = time.time() - t0
                print(f"{i}/{len(ds)} frames, {el:.0f}s, {el / (i + 1):.3f}s/frame", flush=True)
    flush()
    print(f"done: {len(ds)} frames in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
