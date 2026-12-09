# dsgg-repro

An independent reproduction of **"A Closer Look at Dynamic Scene Graph Generation in the Era of Multimodal Large Language Models"** (Cui et al., NeurIPS 2026, [arXiv 2503.15846](https://arxiv.org/abs/2503.15846)).

The paper fine-tunes an MLLM (Qwen3-VL-8B) to write video scene graphs top-down: relations first, then grounding with SAM 3. It outputs relations as time intervals (*Temporal Relation Sets*, TRS) and orders them by importance (*Importance-Aware Fine-tuning*, IAF). It also proposes five new evaluation metrics. The authors have not released code. This repo rebuilds the data pipeline, the evaluation suite and the baselines from the paper's text, checks each piece against published numbers, and then trains the model.

The full plan, with every decision, risk, milestone and a running log of surprises, is in [`docs/PLAN.md`](docs/PLAN.md). **For writing the paper, start with [`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md):** a self-contained brief with claim-by-claim verdicts, every results table with its source file, implementation details, deviations, limitations and costs.

---

## Status

| Milestone | What | Status |
|---|---|---|
| M0 | Data: Action Genome + VidVRD → 8-frame clips with TRS ground truth; frame extraction | ✅ done |
| M1 | Evaluators: recall (SGDet / SGCls+), precision, nDCG; 25 tests | ✅ done |
| M2 | Calibrate evaluators on published baselines (STTran, OED); MLLM judge | ✅ done (judge gate failed, see below) |
| M3+ | Zero-shot Qwen3-VL-8B; LoRA on 10% (TRS vs frame-wise); main TRS run on 20% evaluated on AG test; judge | ✅ done (re-scoped for budget) |
| — | IAF/nDCG, SAM 3 SGDet, VidVRD, PVSG, SGQA/SGRet, full-data training | ❌ dropped (budget) |
| Paper | Reproducibility report | in progress (`docs/PAPER_NOTES.md`) |

### Findings so far

**1. Our evaluator reproduces the community protocol.** On each baseline's own predictions from its official checkpoint, our `eval/recall.py` agrees with that baseline's own evaluator:

| AG SGDet, R@10/20/50 | With constraint | No constraint |
|---|---|---|
| OED, published | 33.5 / 40.9 / 48.9 | 35.3 / 44.0 / 51.8 |
| OED, its own evaluator (our run) | 32.98 / 40.41 / 48.35 | 34.80 / 43.42 / 51.33 |
| OED, **our evaluator** | 33.01 / 40.43 / 48.38 | 34.80 / 43.41 / 51.29 |
| STTran, published | 25.2 / 34.1 / 37.0 | 24.6 / 36.2 / 48.8 |
| STTran, its own `test.py` (our run) | 24.53 / 33.66 / 36.92 | 23.88 / 35.43 / 48.52 |
| STTran, **our evaluator** | 24.44 / 33.49 / 36.72 | 23.80 / 35.28 / 48.27 |

- The STTran gap of 0.25 or less is its +1-pixel IoU convention. With that convention swapped in, the two match within 0.01.
- The 0.5–0.8 gap to the published numbers is probably due to our re-extracted JPEG frames. That's a guess; I haven't checked it.

**2. The baselines used different ground truth.** OED evaluates on the full AG annotation. STTran's SGDet evaluation drops boxes with a short edge under 16 px ("filtersmall": 13% of visible test objects). The paper's SGCls+ numbers for each baseline match that baseline's own variant, so this repo keeps both variants. Comparisons against OED use the full one.

**3. MLLM-as-a-judge precision did not reproduce.** We used the paper's judge model and prompt (Qwen3-VL-30B-A3B-FP8, App. B). It confirms only 57.5% of true triplets and rejects 84.0% of corrupted ones (paper Table 1: 96–99%). Seven prompt variants did not fix it. Worse, it changes which method looks better:

| SGCls+ precision P@1/10/20 (AG test) | GT only (no judge) | With our judge | Paper (Table 8) |
|---|---|---|---|
| OED | 51.0 / 34.9 / 23.7 | 70.6 / 61.9 / 54.7 | 54.1 / 35.2 / 22.8 |
| STTran | 30.8 / 20.2 / 15.8 | 84.2 / 63.4 / 56.5 | 32.7 / 22.6 / 16.9 |

The paper's baseline precision matches **GT-only** precision within 0–3 points. Our judge accepts about 40% of the baselines' non-GT triplets and puts STTran above OED. **Decision:** GT-only precision is the primary number. Judge precision is reported alongside it, with the judge's measured reliability. Details: [`results/judge/REPORT_judge.md`](results/judge/REPORT_judge.md).

**4. Method replication at reduced scale** (Qwen3-VL-8B + LoRA, AG, SGCls+, full GT; source: `results/m3/`).

| | Eval set | No-constraint R@10/20/50 | GT-only P@1/10/20 |
|---|---|---|---|
| Zero-shot | val | 19.1 / 21.5 / 24.2 | 45.7 / 14.7 / 8.6 |
| TRS, 10% of train | val | 36.4 / 38.4 / 40.5 | 51.6 / 25.8 / 14.9 |
| **TRS, 20% of train** | **test** | **35.1 / 36.9 / 38.9** | **52.4 / 28.0 / 16.1** |
| OED (official checkpoint) | test | 43.8 / 55.4 / 66.2 | 51.0 / 34.9 / 23.7 |
| Paper, full data | test | 46.6 / 60.3 / 69.5 | (judge) 59.1 / 53.1 / 38.2 |

- **Fine-tuning works:** it roughly doubles zero-shot recall, and unparseable outputs fall from 7.5% to under 0.3%.
- **TRS vs frame-wise** (10% of the data): training is 1.55× faster (the paper says 2.3×), and TRS scores higher on every metric.
- **Not reproduced at 20% data:** the model doesn't beat OED. Its recall barely grows with K, because it emits few distinct relations per frame.
- **Looping outputs:** 30–48% of greedy outputs repeat until the token cap, which contradicts the paper's claim that MLLMs "know when to stop".

**5. Action Genome spatial labels describe the object relative to the person.** `beneath` is mostly chair or floor. Any text shown to a model (judge prompts, fine-tuning targets) must read "chair beneath person", not "person beneath chair". Internally, triplets are stored person → object.

**Compute spend:** about $33 of cloud GPU/VM time in total (breakdown in `docs/PAPER_NOTES.md` §8).

---

## Repository layout

```
data/        dataset preparation (CPU)
  prep_ag.py            Action Genome -> 8-frame clips, STTran-style frame filtering; --variant full|filtersmall
  prep_vidvrd.py        ImageNet-VidVRD -> 8-frame clips (every 15th frame)
  trs.py                frame-wise graphs <-> Temporal Relation Sets
  common.py             paths ($DSGG_DATA), windows, train/val split
  splits/               held-out validation videos (5% of train, seed 0)
eval/        metrics (CPU) and the judge (GPU)
  recall.py             per-frame recall@K, SGDet / SGCls+, with / no constraint (STTran protocol)
  precision_judge.py    clip-level precision@k: GT match first, then an optional cached judge
  ndcg.py               importance-aware nDCG (informativeness + rank-dependent diversity)
  scoring.py            request/cache plumbing between metrics and GPU models
  topk_trs.py           streams huge prediction files down to each clip's top-K intervals
  framepreds_to_clips.py  frame-keyed baseline predictions -> clips of a chosen GT file
  judge_vllm.py         MLLM-as-a-judge with vLLM (Qwen3-VL-30B-A3B-FP8)
  judge_sanity.py       judge reliability check (1,000 true + 1,000 corrupted triplets)
baselines/   STTran and OED: setup notes, inference, exporters
  sttran/README.md      T4 + PyTorch 1.1 image recipe; export_sttran.py
  oed/README.md         compat patch for modern PyTorch; infer_dump.py, eval_dump.py, eval_chunked.py; export_oed.py
infer/       MLLM text format and inference
  textfmt.py            prompts (fine-tuned / zero-shot), TRS target text, robust output parser
  generate.py           vLLM batch inference -> predictions in our clip format (+ parse stats)
train/       LoRA fine-tuning with ms-swift
  build_sft.py          clips -> ms-swift JSONL (--order trs|framewise|iaf, --frac)
  configs/qwen3vl8b_trs.sh  training arguments (LoRA r32/a64, lr 4e-5, 1 epoch, bs1 x GA8)
  sft.sh, m3_pipeline.sh    the M3 runs as executed on one H100
scripts/
  check_access.py       which models, repos and datasets are reachable -> results/access.json
  fetch_media.py        download videos and extract only the frames we use (JPEG)
  overlay.py            draw GT boxes on a clip's frames (alignment check)
  oracle_preds.py       GT-as-prediction / empty predictions, for evaluator sanity checks
  judge_*.sh            judge VM setup, sanity run, batch run
tests/       pytest: TRS round trip on all clips, recall / precision / nDCG unit cases
results/     every reported number as JSON, by milestone (m2/, judge/, sanity/, data_stats_*.json)
docs/PLAN.md       the experiment plan and progress log
docs/PAPER_NOTES.md  self-contained brief for writing the reproducibility paper
```

---

## Setup

### Environment
Local CPU work uses one conda env. Nothing is installed outside it.

```bash
conda create -n dsgg-hackathon python=3.12
conda activate dsgg-hackathon
pip install -r requirements.txt
```

GPU work runs on separate cloud machines with their own images: Lor GPU VMs in this project. The image and setup for each component are in `baselines/*/README.md`, `scripts/judge_setup.sh` and the M3+ configs.

### Data
Data and checkpoints live outside the repo in `$DSGG_DATA` (default `~/dsgg-data`):

```bash
export DSGG_DATA=~/dsgg-data
# Action Genome annotations (Google Drive folder from github.com/JingweiJ/ActionGenome)
gdown --folder https://drive.google.com/drive/folders/1LGGPK_QgGbh9gH9SDFv_9LIhBliZbZys -O $DSGG_DATA/ag/annotations
# STTran's small-box-filtered variant (for the SGDet protocol)
gdown 19BkAwjCw5ByyGyZjFo174Oc3Ud56fkaT -O $DSGG_DATA/ag/annotations/object_bbox_and_relationship_filtersmall.pkl
# ImageNet-VidVRD annotations (Hugging Face dataset shangxd/imagenet-vidvrd)
python -c "from huggingface_hub import hf_hub_download as d; d('shangxd/imagenet-vidvrd','vidvrd-annotations.zip',repo_type='dataset',local_dir='$DSGG_DATA/vidvrd')"
unzip $DSGG_DATA/vidvrd/vidvrd-annotations.zip -d $DSGG_DATA/vidvrd

# Build the clips, then run the tests
python data/prep_ag.py --stats
python data/prep_ag.py --variant filtersmall --stats
python data/prep_vidvrd.py --stats
python -m pytest -q tests/
```

Frames, which only GPU machines need:
```bash
python scripts/fetch_media.py --dataset ag --source remote --workers 64       # ~22 min, 228,391 frames, 4.8 GB
python scripts/fetch_media.py --dataset vidvrd --source zip                   # ~3 min, 12,411 frames, 1 GB
python scripts/fetch_media.py --dataset ag --source remote --splits test      # test only, ~7 min
```
`--source remote` reads single videos out of the Charades zip with parallel HTTP range requests. AI2 serves the full 16 GB zip at only about 4 MB/s per connection, so downloading it whole would take about an hour.

### Clips after preparation
| | Videos | Clips | Frames |
|---|---|---|---|
| AG train / val / test | 7,205 / 379 / 1,750 | 21,477 / 1,195 / 7,888 | test: 56,880 |
| AG test, filtersmall | 1,737 | 7,570 | 54,371 |
| VidVRD train / val / test | 760 / 40 / 200 | 1,209 / 60 / 500 | test: 3,273 |

The TRS form stores about 3× fewer entries than frame-wise graphs on AG (2.2–4.4× on VidVRD).

---

## Data formats

**GT clip** (`$DSGG_DATA/processed/<dataset>/<split>.jsonl`, one line per 8-frame clip):
```json
{"clip_id": "AG/00607.mp4#0", "video": "00607.mp4", "frames": ["000016.png", "..."], "size": [270, 480],
 "entities": {"person-0": {"cls": "person", "boxes": {"0": [x1, y1, x2, y2], "...": "..."}}, "table-0": {"...": "..."}},
 "triplets": [{"sub": "person-0", "rel": "in_front_of", "obj": "table-0", "t0": 0, "t1": 1, "rtype": "spa"}]}
```
`t0..t1` is an inclusive run of frame indices within the clip.

**Predictions** use the same shape: `{"clip_id", "triplets": [...]}`. Each triplet can also carry `rank` (generation order, for MLLMs) or `score` (baselines), plus optional per-frame `sub_box` / `obj_box` for SGDet. Frame-wise predictions are tuples with `t0 == t1`. Baselines export frame-keyed files (`{"video", "frame", "triplets"}`) that `eval/framepreds_to_clips.py` maps onto either GT variant.

---

## Evaluation

```bash
GT=$DSGG_DATA/processed/ag/test.jsonl
python eval/recall.py --gt $GT --pred preds.jsonl --dataset ag --mode sgcls_plus      # or --mode sgdet; --no-pad
python eval/topk_trs.py --pred preds.jsonl --out top50.jsonl --k 50 --class-ids       # stream big files first
python eval/precision_judge.py --gt $GT --pred top50.jsonl --dataset ag --mode sgcls_plus \
       [--judge-cache cache.jsonl] [--write-requests reqs.jsonl] [--tiou 0.5]
python eval/ndcg.py --gt $GT --pred top50.jsonl --inf-cache inf.jsonl --emb-cache emb.jsonl
```

### Protocol
- **Recall@K.** Per annotated frame, averaged over frames; K applies per frame, so a TRS tuple is a candidate in every frame it covers.
  - *With constraint:* one predicate per (subject, object, relation family). AG's families are attention, spatial and contacting.
  - *SGDet:* labels match and both boxes reach IoU ≥ 0.5.
  - *SGCls+:* the model's own boxes go in, and matching is on labels only.
  - Outputs shorter than K are padded with random triplets (paper footnote 1); `--no-pad` turns this off for baselines.
- **Precision@k.** Clip-level, over the top-k TRS tuples. A tuple counts as valid if its labels match a GT tuple with temporal IoU ≥ 0.5. With a judge cache, the remaining tuples count as valid when P(Yes) > 0.5.
- **nDCG@p.** Importance = 0.5 · informativeness + 0.5 · diversity, where diversity is 1 minus the mean cosine similarity to the triplets ranked above. The ideal ranking is a greedy order of the GT. Scores are capped at 1.
- **Sanity anchors** (AG test, GT as the prediction): no-constraint R@50 = 100, R@10 = 92.7 (some frames have more than 10 GT triplets), with-constraint ceiling 92.8; a random predictor gives R@10 = 1.1.

### Things the paper leaves open
These decisions are recorded in `docs/PLAN.md`:
- the learning-rate conflict (1e-5 in §4.1, 4e-5 in App. C);
- frame indices instead of seconds for intervals;
- the SGCls+ definition;
- the temporal-IoU rule for precision;
- the nDCG relevance;
- how informativeness and diversity are combined.

---

## Reproducing M2 (baselines and judge)
- **STTran:** T4 GPU, `pytorch/pytorch:1.1.0-cuda10.0-cudnn7.5-devel`, official SGDet checkpoint. See `baselines/sttran/README.md`. Inference over the full test set takes about 3.5 h (about $4).
- **OED:** L4 GPU, a modern PyTorch image with `baselines/oed/oed_compat.patch`, official SGDet temporal checkpoint. See `baselines/oed/README.md`. About 1.7 h (about $3).
- **Judge:** H100, `vllm/vllm-openai` v0.34.0 pinned by digest (see `results/judge/REPORT_judge.md`). Setup: `scripts/judge_setup.sh`. Batch run: `scripts/judge_run.sh REQS.jsonl CACHE.jsonl`. About 0.25 H100-hours per 150K requests.

The OED export is 1.7 GB. Score it with `baselines/oed/eval_chunked.py` or stream it through `eval/topk_trs.py`. Loading it whole can exhaust a 14 GB machine.

---

## Licences and data use
- Action Genome and Charades are for non-commercial research. Frames are not redistributed; `scripts/fetch_media.py` rebuilds them.
- `jinaai/jina-embeddings-v3` (the diversity encoder) is CC BY-NC 4.0.
- `facebook/sam3` is gated on Hugging Face and needs an accepted licence and a token.
- STTran is MIT-licensed and OED is Apache-2.0. Their code is not vendored here; see the setup notes.
