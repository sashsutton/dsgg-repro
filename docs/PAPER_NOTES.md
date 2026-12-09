# Paper notes: a self-contained brief for writing the reproducibility report

**For the AI or person writing the paper.** This file summarises the whole project. Every number here comes from a file in this repo (path given), and `docs/PLAN.md` holds the full decision and surprise log. Read the original paper alongside this file: Cui et al., *A Closer Look at Dynamic Scene Graph Generation in the Era of Multimodal Large Language Models*, NeurIPS 2026, arXiv 2503.15846v4. Table and figure numbers below refer to that paper. When in doubt, the JSON under `results/` wins over prose.

---

## 1. Summary (abstract material)

We reproduce the evaluation suite and the core method of Cui et al. (2026) without the authors' code, which has not been released. They fine-tune Qwen3-VL-8B to emit Temporal Relation Sets (TRS) and argue for precision-aware evaluation with an MLLM judge.

**Evaluation.**
- We rebuilt the Action Genome (AG) recall protocol. On their own official checkpoints, it matches the original evaluators of STTran (within 0.25) and OED (within 0.04).
- The published baseline numbers in the paper come from **two different ground-truth (GT) protocols**. OED uses the full annotation; STTran uses a version with boxes under 16 px removed. The choice moves OED's SGDet R@50 by about 4 points.
- The **MLLM-as-a-judge** precision protocol did not reproduce. With the paper's judge model and prompt, the judge confirms 57.5% of true triplets and rejects 84.0% of corrupted ones; the paper reports 96–99%. No prompt variant exceeded 72.7% balanced accuracy.
- That judge **reverses the ranking of the two baselines**. Precision computed against the GT alone reproduces the paper's baseline precision within 0–3 points.

**Method, at reduced scale** (LoRA on 10–20% of AG train, set by a fixed compute budget):
- Fine-tuning roughly doubles zero-shot recall.
- TRS beats frame-wise targets: training is 1.55× faster (the paper says 2.3×), and accuracy is higher.
- At 20% of the data, the fine-tuned model does **not** beat OED on recall or precision. Its recall saturates with K, because it emits few distinct relations per frame.
- 30–48% of greedy outputs loop until the token cap. That contradicts the claim that MLLMs "know when to stop".

---

## 2. What was done

| Stage | What | Where |
|---|---|---|
| Data | AG and ImageNet-VidVRD turned into non-overlapping 8-frame clips with GT in TRS form. AG frame filtering follows STTran's loader. Two AG GT variants: *full* and *filtersmall*. | `data/prep_ag.py`, `data/prep_vidvrd.py`, `results/data_stats_*.json` |
| Evaluators | Recall@K (SGDet / SGCls+, with / no constraint), clip-level precision@k with an optional judge, importance-aware nDCG. 31 unit and regression tests. | `eval/`, `tests/` |
| Calibration | STTran and OED official SGDet checkpoints run on AG test. Their own evaluators are compared with ours on the same predictions. | `baselines/`, `results/m2/` |
| Judge | Qwen3-VL-30B-A3B-Instruct-FP8 on vLLM 0.34 with the App. B prompt. Reliability test on 1,000 true and 1,000 corrupted triplets, 8 protocol variants, then used to judge both baselines and our model. | `eval/judge_*.py`, `results/judge/` |
| Method | Qwen3-VL-8B-Instruct: zero-shot; LoRA on 10% of AG train (TRS and frame-wise targets); main TRS run on 20% of train, evaluated on the full AG test. | `infer/`, `train/`, `results/m3/` |

**Not done**, for budget reasons. Say so explicitly in the paper:
- IAF and nDCG (paper Tab 5);
- SAM 3 grounding, and with it SGDet for our model (Tab 4 for "Ours");
- VidVRD (Tab 3);
- PVSG (Tab 7);
- SGRet and SGQA (Tab 6, Tab 14);
- the InternVL3.5 backbone;
- the cross-judge test (Tab 10);
- error analysis (Tab 11);
- proprietary zero-shot models (Tab 12);
- open-vocabulary experiments (Tab 13);
- full-data training.

The nDCG evaluator exists and is tested, but was never run on model outputs.

---

## 3. Claims and verdicts

| Claim (paper) | Our evidence | Verdict |
|---|---|---|
| Zero-shot MLLMs do poorly on dense DSGG (Fig 4) | Zero-shot Qwen3-VL-8B on AG val: N R@50 24.2, 7.5% unparseable, 48% of outputs loop | **Reproduced** |
| Fine-tuning fixes it (Fig 4) | 10% LoRA on AG val: N R@50 40.5 vs 24.2 zero-shot; parse failures 0.25% | **Reproduced** (direction) |
| C1: MLLM recall > OED (Tab 2, 4) | Ours (20% data) on AG test, SGCls+ N R@10/20/50 = 35.1/36.9/38.9 vs OED 43.8/55.4/66.2 | **Not reproduced at 20% data**; untested at full data |
| C2: much higher precision than OED (Tab 8) | GT-only P@10 28.0 vs OED 34.9; with our judge 54.7 vs 61.9 | **Not reproduced at 20% data** |
| C3: TRS faster and better than frame-wise (Fig 8, Tab 9) | 10% data: training 1.55× faster (paper 2.3×), memory 37 vs 57 GiB, N R@10 +3.6, P@1 +5.8 | **Direction reproduced; magnitudes differ** |
| C4: IAF improves ranking (Tab 5) | not run | **Untested** |
| C5: downstream utility (Tab 6) | not run | **Untested** |
| C6: judge is robust and reliable (Tab 1, 10) | Truthful 57.5% / adversarial rejection 84.0% vs paper 96–99%; the judge reorders baselines | **Not reproduced** (Tab 1); Tab 10 untested |
| C7: VidVRD (Tab 3) | not run | **Untested** |
| "MLLMs know when to stop" (footnote 1, §4.3) | 30–48% of greedy outputs, zero-shot and fine-tuned, loop to the token cap | **Contradicted** in our setting |
| Baseline numbers in Tab 2, 4, 8 | Reproduced from official checkpoints within ~0.5–0.9 (recall) and 0–3 (precision, GT-only) | **Reproduced**, but with mixed GT protocols (§4.2) |

---

## 4. Results tables (with sources)

All results are on AG test unless noted. W = with constraint, N = no constraint. Recall is R@10/20/50 and precision is P@1/10/20.

### 4.1 Evaluator calibration (SGDet)
Sources: `results/m2/*_sgdet_*.json`, `baselines/oed/README.md`, `baselines/sttran/README.md`.

| | GT | W R@10/20/50 | N R@10/20/50 |
|---|---|---|---|
| OED published (Tab 4 / OED README) | n/a | 33.5 / 40.9 / 48.9 | 35.3 / 44.0 / 51.8 |
| OED's own evaluator, our run | full | 32.98 / 40.41 / 48.35 | 34.80 / 43.42 / 51.33 |
| **Our evaluator**, same predictions | full | 33.01 / 40.43 / 48.38 | 34.80 / 43.41 / 51.29 |
| STTran published (Tab 4) | n/a | 25.2 / 34.1 / 37.0 | 24.6 / 36.2 / 48.8 |
| STTran's own `test.py`, our run | filtersmall | 24.53 / 33.66 / 36.92 | 23.88 / 35.43 / 48.52 |
| **Our evaluator**, same predictions | filtersmall | 24.44 / 33.49 / 36.72 | 23.80 / 35.28 / 48.27 |

- **Remaining STTran gap:** STTran's `bbox_overlaps` adds +1 px to box sizes. With that IoU swapped in, the two agree within 0.01.
- **Gap to the published numbers** (about 0.5–0.8): we re-extracted frames as JPEG with ffmpeg rather than using AG's PNG dumps. That is a hypothesis we have not tested.

### 4.2 Ground-truth protocol matters
Sources: `results/m2/{oed,sttran}_{sgdet,sgcls_plus}_{full,filtersmall}.json`.

*Filtersmall* is STTran's `object_bbox_and_relationship_filtersmall.pkl`, which marks boxes with a short edge under 16 px as invisible. That removes 13% of visible test objects and leaves 1,737 test videos / 54,371 frames. The full GT has 1,750 videos / 56,880 frames. OED evaluates on the full GT (its `ag_test_coco_style.json` has exactly our full frames).

| Model, mode | full W / N R@50 | filtersmall W / N R@50 |
|---|---|---|
| OED, SGDet | 48.38 / 51.29 | 52.27 / 55.58 |
| OED, SGCls+ | 64.09 / 66.20 | 64.95 / 67.96 |
| STTran, SGDet | 34.40 / 44.83 | 36.72 / 48.27 |
| STTran, SGCls+ | 46.07 / 59.64 | 47.34 / 61.93 |

- The paper's Tab 2 (SGCls+) matches OED on the **full** GT (all values within 0.9) and STTran on **filtersmall** (N within 0.7). Each baseline was apparently scored with its own codebase's GT, so the published rows mix protocols.
- STTran's with-constraint SGCls+ R@20/50 sit 3–5 points above Tab 2 under both GTs. This difference is unexplained.

### 4.3 Precision: GT-only vs judge vs paper (SGCls+, full GT)
Sources: `results/m2/*_precision_*.json`, `results/m3/trs_main/trs_main_test/precision_*.json`.

| | GT-only P@1/10/20 | Our judge P@1/10/20 | Paper Tab 8 |
|---|---|---|---|
| STTran | 30.8 / 20.2 / 15.8 | 84.2 / 63.4 / 56.5 | 32.7 / 22.6 / 16.9 |
| OED | 51.0 / 34.9 / 23.7 | 70.6 / 61.9 / 54.7 | 54.1 / 35.2 / 22.8 |
| Ours, TRS 20% | 52.4 / 28.0 / 16.1 | 81.8 / 54.7 / 40.2 | (Ours, full data: 59.1 / 53.1 / 38.2) |

- The judge accepts 40.7% of OED's non-GT tuples and about 40% of STTran's. With the judge, STTran ranks above OED, the opposite of the GT-only ranking and of the paper.
- For the SGDet setting, a label-only judge ignores boxes, so judged SGDet precision is not meaningful. GT-only SGDet P@1/10/20: OED 42.0/27.0/17.8 (paper 43.6/27.2/17.4), STTran 25.3/15.5/11.6 (paper 26.3/17.6/13.1).

### 4.4 Judge reliability (paper Tab 1)
Sources: `results/judge/REPORT_judge.md`, `results/judge/sanity.json`, `results/judge/variants*/`.

- **Sanity set:** 500 true GT TRS tuples each from AG test and VidVRD test (seed 0). The adversarial copies swap the relation for one of the same family that is absent for that class pair in the clip. `unsure` and `other_relationship` are excluded.
- **Default protocol:** AG spatial relations phrased object-first, the App. B prompt word for word, and the frame interval stated. Truthful acceptance is AG 55.8 / VidVRD 59.2 / all 57.5; adversarial rejection is 84.0 / 84.0 / 84.0. AUC is 0.79 (AG) and 0.82 (VidVRD).
- **Variants** (interval-only frames, native video input, a leniency note, and others): the best held-out balanced accuracy is 72.7.
- **Worst relations:** `not_contacting` 23.6% and `not_looking_at` 35.8% truthful. Excluding them raises AG truthful acceptance only to 63.0%.
- **Qualitative:** the judge's free-text reasons are usually correct about the scene, and many "No" answers trace to label noise.
- **Throughput:** about 250 requests/s on one H100 with prefix caching (frames first, triplet last), so about 0.25 H100-h per 150K requests.

### 4.5 MLLM replication (SGCls+, full GT)
Sources: `results/m3/*/…/recall_sgcls_plus.json`, `precision_gt_only.json`, `parse_stats.json`.

| Model | Eval set | W R@10/20/50 | N R@10/20/50 | GT-only P@1/10/20 | Parse fail | Hit token cap |
|---|---|---|---|---|---|---|
| Zero-shot Qwen3-VL-8B | val (1,195) | 17.9 / 19.7 / 22.4 | 19.1 / 21.5 / 24.2 | 45.7 / 14.7 / 8.6 | 7.5% | 48% (4,096) |
| TRS, 10% train | val (1,195) | 33.2 / 34.3 / 36.5 | 36.4 / 38.4 / 40.5 | 51.6 / 25.8 / 14.9 | 0.25% | 41% (6,144) |
| **TRS, 20% train (main)** | **test (7,888)** | 32.5 / 33.6 / 35.8 | 35.1 / 36.9 / 38.9 | 52.4 / 28.0 / 16.1 | 0.06% | 30.5% (2,048) |
| OED (official) | test | 42.1 / 52.6 / 64.1 | 43.8 / 55.4 / 66.2 | 51.0 / 34.9 / 23.7 | n/a | n/a |
| Paper "Ours (Qwen3VL)", full data | test | 47.3 / 61.1 / 71.7 | 46.6 / 60.3 / 69.5 | 59.1 / 53.1 / 38.2 (judge) | n/a | n/a |

- **Recall vs K:** our recall rises little from K=10 to K=50 (35→39), while OED rises from 44 to 66. The model emits few distinct relations per frame, and padding (paper footnote 1) adds random triplets that rarely match.
- **Token caps differ between runs** (2,048, 4,096 and 6,144), so cap-hit rates are not comparable across rows.

### 4.6 TRS vs frame-wise (C3), 10% of AG train, same 2,148 clips and settings
Sources: `results/m3/trs10*/`, `results/m3/fw10/`. Evaluated on the first 400 val clips in file order, with TRS recomputed on the same clips.

| | Train time | s/step | Peak GPU mem | N R@10/20/50 | W R@10/20/50 | P@1/10/20 | Parse fail |
|---|---|---|---|---|---|---|---|
| TRS | ~1,043 s | 3.88 | 37.4 GiB | 35.0 / 37.0 / 39.0 | 32.0 / 33.2 / 35.3 | 50.8 / 25.5 / 14.8 | 0.5% |
| Frame-wise | 1,619 s | 6.02 | 57.2 GiB | 31.4 / 32.9 / 35.0 | 28.4 / 29.5 / 31.6 | 45.0 / 22.9 / 12.4 | 1.25% |

- TRS targets are 3.0× shorter in characters on AG train (mean 1,270 vs 3,822; `train/build_sft.py --stats`). The training speed-up is 1.55×, because the 8 images (~450 tokens each) are a fixed cost.
- Inference speed could not be compared, because looping outputs dominate both.

---

## 5. Implementation details (methods section)

**Data**
- Clips are 8 consecutive annotated AG keyframes in non-overlapping windows. Train drops a tail shorter than 4 frames; test keeps it, so every test frame is scored once.
- Validation is 5% of train videos (seed 0).
- AG: 7,205 / 379 / 1,750 videos, giving 21,477 / 1,195 / 7,888 clips.
- VidVRD (prepared but not used for training): every 15th frame.

**TRS**
- Each tuple is ⟨sub, rel, obj, t0, t1⟩ over consecutive frames, and the conversion is lossless (tested on all clips).
- Frame-wise targets are 3.0× longer on AG.

**Target text** (`infer/textfmt.py`)
- Format: `[(("person-0", x, y), "holding", ("cup/glass/bottle-0", x, y), t0, t1), ...]`. Frame numbers are 1-based. (x, y) is the box centre at t0, in 0–1000 coordinates.
- Order: by t0, then subject, relation, object (no IAF).
- AG spatial relations above / beneath / behind / in_front_of / on_the_side_of describe the object relative to the person, so they are written object-first ("chair beneath person"); `in` is person-first. We measured this from AG's label statistics: `beneath` is mostly chair and floor, and `in` is mostly doorway, blanket and clothes.
- The parser canonicalises using the side that names the person, then drops unknown labels and duplicates.

**Prompts**
- Fine-tuned model: the App. B prompt, with frame numbers instead of seconds.
- Zero-shot: the Fig 11 prompt with the AG vocabulary.
- Frames are passed as 8 labelled images ("Frame k: <image>").

**Training** (`train/configs/qwen3vl8b_trs.sh`)
- ms-swift 4.6.2, LoRA r 32 / α 64 / dropout 0.05 on all linear layers of the LLM; vision tower and aligner frozen.
- lr 4e-5 (App. C; §4.1 says 1e-5, and the conflict was not swept), cosine schedule with 5% warmup, 1 epoch.
- Batch 1 × grad-accum 8, bf16, gradient checkpointing, sdpa attention, max_length 12,288.
- One H100: 2.06 samples/s, so a full AG epoch takes about 2.9 H100-h.
- Loss went 0.52 → 0.26 (10% run); final train loss 0.27 for the main run.
- A save/resume check matched losses to 1e-4.

**Inference**
- vLLM 0.34 with the merged LoRA, greedy decoding.
- max_tokens: 2,048 (test), 6,144 (val).
- Images at native 480p, up to 460,800 pixels.

**Metrics**
- *Recall:* per frame, averaged over frames, following the STTran protocol.
  - With constraint: one predicate per (subject, object, family), where AG's families are attention, spatial and contacting.
  - SGCls+: the model's own output, scored on labels only, with no box test. This is our reading of the paper's §3.2. It is supported by the fact that SGCls+ > SGDet for both OED and the paper's model, and that OED ships no SGCls model.
  - Outputs with fewer than K triplets are padded with random triplets (footnote 1).
- *Precision:* clip-level over the top-k TRS tuples. A tuple counts as a GT match if its labels match and temporal IoU ≥ 0.5. Otherwise the judge decides (P(Yes)/(P(Yes)+P(No)) > 0.5). Baselines' frame-wise outputs are merged into intervals (best score kept), and entity ids are collapsed to class level.

---

## 6. Deviations and open ambiguities in the paper
1. **Learning rate:** 1e-5 in §4.1 vs 4e-5 in App. C. We used 4e-5.
2. **LoRA α:** "scaling factor 32" in §4.1 vs α 64 in App. C. We used 64.
3. **Interval units:** the prompts ask for seconds, but samples are 8 irregular keyframes. We used frame numbers.
4. **SGCls+ GT matching rule:** unspecified. Our reading is labels only.
5. **GT protocol per baseline:** unstated, and mixed (§4.2).
6. **Judge:** how its triplets were sampled, how the interval is presented and the decision threshold are all unspecified. We could not reproduce Tab 1. Separately, AG's spatial label direction must be respected in any text prompt.
7. **nDCG:** "importance = combination of informativeness and diversity", with no weights given. We used 0.5/0.5 greedy (implemented, not run on models).
8. **Main-table variant:** Tab 12 shows the headline model uses IAF.
9. **Scale:** our training used 10–20% of AG train for budget reasons.

---

## 7. Limitations (state these plainly)
- **Reduced scale:** training used 10% and 20% of AG train on one GPU. C1 and C2 are untested at full scale; our numbers are a lower bound for the method.
- **Missing experiments:** no IAF, no SGDet with SAM 3 for our model, no VidVRD, PVSG, SGQA or SGRet, and a single seed.
- **Judge:** our failed judge replication may reflect protocol details the paper does not give, not a flaw of MLLM judges in general.
- **Frames:** re-extracted from video as JPEG, which probably costs about 0.5 recall against published numbers (a hypothesis).
- **Frame-wise comparison:** evaluated on 400 val clips only.

---

## 8. Compute and cost
| Stage | Hardware | Wall time | ≈ Cost |
|---|---|---|---|
| Frame extraction test | 16-vCPU CPU VM | 0.75 h | $0.5 |
| STTran inference | 1× T4 (PyTorch 1.1 image) | 3.9 h | $4.1 |
| OED inference | 1× L4 | 2.6 h | $3.2 |
| Judge sanity, variants, throughput | 1× H100 | 0.8 h | $4 |
| Judging the baselines | 1× H100 | 0.63 h | $3.2 |
| Zero-shot, 10% TRS, 10% FW, 20% main run, judging main | 1× H100 | 3.75 h | $18 |
| **Total GPU/VM** | | | **≈ $33** |

All prices are Lor on-demand. AI-agent usage was billed separately and is not included.

---

## 9. Suggested outline
1. Introduction: the paper's claims, our goals, and why evaluation needs scrutiny.
2. Reproduction setup: data, clips, TRS, evaluators, calibration (§4.1).
3. Evaluation findings: GT protocol (§4.2), judge reliability (§4.4), precision (§4.3).
4. Method replication: zero-shot vs fine-tuned, TRS vs frame-wise, main run vs OED (§4.5, §4.6), and output looping.
5. Discussion: what is reproducible, what is under-specified, recommendations (release the GT protocol, report GT-only precision, publish the judge sanity set).
6. Limitations (§7) and compute (§8).

---

## 10. File index
- `docs/PLAN.md`: full plan, Decisions table, Surprises (chronological findings), Decision log.
- `README.md`: overview, setup, formats, metric protocol.
- `results/data_stats_*.json`: dataset and clip statistics.
- `results/sanity/`: GT-as-prediction and random-predictor recall anchors.
- `results/m2/`: baseline recall and precision (full and filtersmall, GT-only and judged).
- `results/judge/`: judge report, sanity set and cache, variants, throughput.
- `results/m3/<run>/train/`: `args.json`, `trainer_state.json`, `logging.jsonl`, `timing.txt`, `gpu_mem.csv`.
- `results/m3/<run>/<eval>/`: `recall_sgcls_plus.json`, `precision_gt_only.json`, `precision_judge.json` (main only), `parse_stats.json`, `examples.jsonl` (20 raw outputs), `prompt_example.txt`.
- `baselines/{oed,sttran}/README.md`: exact environments and fixes.
- Not in the repo (in `$DSGG_DATA`, default `~/dsgg-data`): frames, full predictions, raw generations, LoRA adapters (`m3/`), judge caches.
