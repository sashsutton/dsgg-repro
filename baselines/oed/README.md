# OED baseline (SGDet, temporal checkpoint) on Action Genome

Upstream: https://github.com/guanw-pku/OED @ 4880df7 (2024-03-27). Checkpoint `exps/params/sgdet/temporal/checkpoint_3.pth`
and `ag_{train,test}_coco_style.json` from the Google Drive folders linked in its README (`gdown --folder`;
gdown nests them one level deeper, move them up).

## Compat fixes applied to the OED checkout (PyTorch 2.15 / torchvision 0.29 / NumPy 2.5)
1. `main.py`: `torch.load(..., weights_only=False)` (both calls). PyTorch >= 2.6 defaults to `weights_only=True`,
   and the checkpoint holds an argparse Namespace.
2. `datasets/coco_video_parser.py`, `datasets/parsers/coco_video_parser.py`: `np.int` -> `np.int64` (removed in NumPy 1.24).
3. Extra pip packages: `pycocotools scipy opencv-python-headless matplotlib six thop tensorboard` (constrained to the image's torch).
4. Paths: `--ag_path` set via `$AG_PATH` in `scripts/eval_temporal_sgdet.py`; frames are our JPEGs symlinked as
   `frames/<video>/<frame>.png` (OED opens them with PIL, so the extension does not matter).
`torch.distributed.launch` still works (deprecation warning only). `util/misc*.interpolate` has a broken
`torchvision.__version__[:3]` check, but it takes the plain `F.interpolate` branch for non-empty input, so it is left alone.

## Pipeline
1. `infer_dump.py` — OED's model/dataset/postprocessor with the eval script's exact flags; dumps raw per-frame outputs + GT.
   (The official script scores inline, single-threaded, ~0.57 s/frame = ~9 h; the dump runs at 0.106 s/frame on an L4.)
2. `eval_dump.py` — OED's own `BasicSceneGraphEvaluator` (unmodified) on the dump, parallel over shards.
   Checked: on a 70-frame subset it gives the same numbers as `scripts/eval_temporal_sgdet.py` to 2 decimals.
3. `../export_oed.py` — frame-keyed export (see its docstring for the ranking rules).

## Test frames and GT used by OED
`ag_test_coco_style.json` = 1,750 videos, 56,880 frames — exactly the frames of `processed/ag/test.jsonl`
(frames with >= 1 visible object and a person box), all visible objects, **no small-box (filtersmall) filtering**.
It is a superset of the 54,371 filtersmall frames. Only the first person box is used (`person_bbox[...]['bbox'][0]`).

## Results (2026-12-08, L4 VM, 56,880 frames)
| | W R@10/20/50 | N R@10/20/50 |
|---|---|---|
| Published (README, paper Tab 4) | 33.5 / 40.9 / 48.9 | 35.3 / 44.0 / 51.8 |
| OED's own evaluator, its GT (= full) | 32.98 / 40.41 / 48.35 | 34.80 / 43.42 / 51.33 |
| Ours `eval/recall.py` SGDet, full GT | 33.01 / 40.43 / 48.38 | 34.80 / 43.41 / 51.29 |
| Ours SGDet, filtersmall GT | 35.55 / 43.58 / 52.27 | 37.63 / 46.99 / 55.58 |
| Ours SGCls+, full GT (paper Tab 2: W 41.2/52.3/63.6, N 44.3/55.9/66.8) | 42.08 / 52.59 / 64.09 | 43.79 / 55.40 / 66.20 |
| Ours SGCls+, filtersmall GT | 43.33 / 53.69 / 64.95 | 45.41 / 57.30 / 67.96 |
The with-constraint-only export (`--keep-no 0`) gives 32.99 / 40.42 / 48.35 with our evaluator (full GT) — the same as OED's own.
The local eval runs go through `eval_chunked.py`, because the 1.3 GB export (9.1 M triplets) would likely not fit in the workstation's 14 GB of RAM as Python dicts (not tried unchunked).
