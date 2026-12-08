# STTran SGDet baseline on Action Genome (M2, track A)

Upstream: https://github.com/yrcong/STTran at commit 6b559e1 (unmodified).

## Environment that worked (2026-12-08)
- Lor GPU VM, `--gpu-type T4`, image `docker.io/pytorch/pytorch:1.1.0-cuda10.0-cudnn7.5-devel`
  (Ubuntu 16.04, Python 3.6.8, torch 1.1.0, torchvision 0.2.2, nvcc 10.0). The host driver (620.x, CUDA 13.5 UMD)
  runs the CUDA 10.0 container fine.
- `setup_vm.sh`: clone, `pip install scipy==1.1.0 cython dill easydict h5py opencv-python-headless==4.1.2.30 pandas
  tqdm pyyaml gdown==4.6.0 pillow==6.2.2`, build `lib/draw_rectangles`, `lib/fpn/box_intersections_cpu` and
  `fasterRCNN/lib` (`TORCH_CUDA_ARCH_LIST=7.5 python setup.py build develop`), gdown both checkpoints.
- Extra fixes needed:
  - `apt-get install -y libglib2.0-0` (cv2 import needs libgthread).
  - GloVe 6B 200d: nlp.stanford.edu is unreachable from the VM; take `glove.6B.zip` from the HF repo
    `stanfordnlp/glove`, extract `glove.6B.200d.txt` to both `/home/cong/Dokumente/neural-motifs-master/data/`
    (hard-coded in `lib/sttran.py`) and `STTran/data/` (relative path in `ObjectClassifier`). The checkpoint holds
    all embedding weights, so the GloVe values only matter for init and are overwritten.
- Frames: `scripts/fetch_media.py --dataset ag --source remote --splits test --workers 32` run from a uv Python 3.11
  venv (the image's Python is 3.6). The `imageio-ffmpeg` wheel has no binary for glibc 2.23, so a static ffmpeg 7.0.2
  (johnvansickle.com) was put on PATH. Frames are JPEG; `png_links.py` makes `<video>/<frame>.png` symlinks under
  the STTran data path (`/root/ag/frames`), and `/root/ag/annotations` links to the AG annotation dir.
  `object_bbox_and_relationship_filtersmall.pkl` is copied into `STTran/dataloader/`.

## Runs
- `python test.py -mode sgdet -datasize large -data_path /root/ag/ -model_path /root/ckpt/sgdet.tar`
  (STTran's own protocol, filtersmall GT).
- `python ../dsgg-repro/baselines/export_sttran.py <same flags> --out ag_test_frames.jsonl` (run from the STTran
  repo root): full frame set (`filter_small_box=False`), frame-keyed export, plus STTran's own evaluator on the
  full GT as a cross-check.
