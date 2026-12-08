# Plan: Reproduce "A Closer Look at Dynamic Scene Graph Generation in the Era of MLLMs"

Paper: Cui et al., arXiv 2503.15846v4 (NeurIPS 2026). Source PDF: `/tmp/lor/inputs/6735002f-…-2503.15846v4.pdf`, text dump `/tmp/paper.txt`.

> **Confirmed by you (2026-12-07):** core scope (Action Genome + VidVRD, Qwen3-VL-8B, all five new metrics, TRS/IAF ablations; PVSG, InternVL3.5, open-vocab and proprietary zero-shot as stretch); replicate first and leave hooks for extensions; GPU work on Lor H100s.

## 1. Goal

Build an independent pipeline that tests the paper's seven main claims (table below) on Action Genome (AG) and VidVRD. It covers a finetuned Qwen3-VL-8B scene-graph generator (reason-then-locate, TRS output, IAF ordering), SAM 3 grounding, and the paper's evaluation suite: recall, MLLM-judge precision, nDCG, SGRet, SGQA and SGCls+. The output is a results report that puts our numbers next to the paper's. Each claim gets one of three verdicts: *reproduced*, *direction holds but the size differs*, or *not reproduced*.

| # | Claim | Paper evidence | Reproduced if |
|---|---|---|---|
| C1 | Finetuned MLLM beats the best bottom-up model on recall | Tab 2, 4 (AG SGCls+ No-C R@50 69.5 vs OED 66.8. SGDet W-C R@50 62.2 vs OED 48.9) | Ours > OED (we rerun OED) on R@{10,20,50}, SGCls+ and SGDet, with and without constraint |
| C2 | Much higher precision | Tab 8 (SGCls+ P@10 53.1 vs 35.2) | Ours P@10 ≥ OED P@10 + 10 |
| C3 | TRS is faster and slightly better than frame-wise output | Fig 8 (2.3× train, up to 8.6× infer), Tab 9 (+1.3 R@10) | Training ≥ 1.8× faster, and R@10 not worse |
| C4 | IAF improves ranking | Tab 5 (+6.4 nDCG@5) | nDCG@5 gain ≥ +3 |
| C5 | Downstream utility | Tab 6 (SGRet R@5 36.8 vs 16.3. SGQA 48.9 vs 36.2) | Ours > OED on both by ≥ 5 points |
| C6 | The judge is robust | Tab 10 (method ranking identical, spread ≤ 1.8) | Same ranking across 2 judges from different model families |
| C7 | Results carry over to VidVRD | Tab 3 | Ours > OED on SGCls+ R@50 and P@10 |

You can see it working in `results/REPORT.md` (one row per claim, with ours, the paper's number, the delta and the verdict) and in the per-run JSON files under `results/`.

## 2. Non-goals

- PVSG (Tab 7), open-vocabulary VidVRD (Tab 13), proprietary zero-shot runs (Tab 12) and the InternVL3.5 backbone. These are stretch milestones S1–S4, run only after M8.
- Retraining the full bottom-up zoo (TRACE, DSG-DETR, UNO, …). For SGDet recall of methods we don't rerun, we quote the paper's numbers.
- Any new method. The repo keeps clean interfaces for extensions, but this plan adds none.
- Long videos. Every sample is an 8-frame clip, as in the paper.

## 3. Current state

- **No code has been released.** Appendix E says "we will release the code, datasets, and evaluation pipeline". A web search on 2026-12-07 found only the arXiv, NeurIPS and author-PDF pages. The search tool then lost network access, so M0 checks GitHub again. If the code turns up, M1–M2 shrink to auditing it.
- **This machine:** 16 CPUs, 14 GB RAM, no GPU, 81 GB free disk. Data and models live on the GPU VM or in a bucket. Only code and result JSON live here.
- **What the paper specifies** (all of it is collected in the Decisions table): LoRA r=32 on 2×H100, 1 epoch, batch 1 × grad-accum 8. 8 consecutive annotated frames per sample. Generator prompt (App B): `((subject-id, start-x, start-y), relation, (object-id, start-x, start-y), start_time, end_time)`. Judge: Qwen3-VL-30B-A3B-Instruct-FP8, logit of "Yes". Informativeness: Qwen3-VL-2B, P("Yes"). Diversity: Jina v3 embeddings. SGRet: Qwen3-VL-Embedding-2B over a 1,000-clip pool. SGQA: 1,000 MCQs built by Gemini 2.5 Pro (prompt in Fig 10) and answered by Qwen3-8B from the top-20 triplets. Grounding: SAM 3 with the triplet as a referring expression, keeping the mask whose centroid is nearest the predicted point.

## 4. Design

```mermaid
flowchart LR
  V[8-frame clip] --> G[Qwen3-VL-8B + LoRA]
  G -->|TRS tuples in generation order| P[parse + vocab check]
  P --> S[SAM 3 grounding]
  S --> PR[(predictions.jsonl)]
  B[Baselines: STTran, OED] -->|frame-wise + scores| PR
  PR --> R[recall: SGDet / SGCls+]
  PR --> J[precision: GT match, then judge]
  PR --> N[nDCG: informativeness + diversity]
  PR --> RT[SGRet]
  PR --> Q[SGQA]
  GT[(AG / VidVRD GT as TRS)] --> R & J & N & Q
  GT -->|importance ordering| T[SFT data, IAF]
  T --> G
```

**Repo** `~/dsgg-repro` (git; mirrored to the VM with `lor vm cp`):

```
dsgg-repro/
  data/      prep_ag.py  prep_vidvrd.py  trs.py (frame-wise <-> TRS)  splits/
  train/     build_sft.py (plain | iaf ordering)  configs/*.yaml
  infer/     generate.py (vLLM, greedy)  parse.py  ground_sam3.py
  importance/ informativeness.py  diversity.py  order.py
  baselines/ export_sttran.py  export_oed.py  (to the common format)
  eval/      recall.py  precision_judge.py  ndcg.py  sgret.py  sgqa/{build.py,answer.py}
  tests/     test_trs.py  test_recall.py  test_ndcg.py  test_parse.py
  results/   <run>/<metric>.json   REPORT.md
```

**Common prediction format** (one JSON line per clip; GT uses the same shape):

```json
{"clip_id": "AG/50N4E.mp4#0", "frames": ["000123", "..."],
 "triplets": [{"sub": "person-0", "rel": "holding", "obj": "cup-0", "t0": 0, "t1": 5,
               "rank": 0, "score": null,
               "sub_box": {"0": [x1, y1, x2, y2]}, "obj_box": {"0": [x1, y1, x2, y2]}}]}
```

`t0` and `t1` are frame indices from 0 to 7. For MLLM output, `rank` is the generation order and `score` is null. For baselines, `rank` follows `score`.

## 5. Decisions (including gaps the paper leaves open)

| Topic | Decision | Alternatives | Why |
|---|---|---|---|
| LR and LoRA α conflict | Default **lr 4e-5, α 64** (App C). M3 also runs lr 1e-5 on a 10% subset and keeps the better one by validation R@20 | §4.1 says lr 1e-5, "rank and scaling 32" | The appendix is more specific. A cheap subset run settles the conflict |
| Training framework | **ms-swift** for LoRA SFT, vLLM for inference and the judge | LLaMA-Factory, hand-written TRL | ms-swift supports Qwen3-VL and InternVL3.5 video SFT. If it fails the M3 smoke test, fall back to LLaMA-Factory |
| Time unit in TRS | **Frame index 0–7** | Seconds (as in the Fig 11 prompt) | AG keyframes are irregularly spaced. Indices map directly onto frame-wise evaluation |
| Point coordinates | Qwen3-VL's native **0–1000 relative** ints | Pixels | Matches pretraining, so the model needs nothing new to learn |
| Clip sampling | Non-overlapping windows of 8 consecutive annotated frames. Train drops a tail of fewer than 4 frames. **Test keeps the short tail**, so every evaluated frame is scored exactly once. Frame filtering follows STTran's loader | Sliding windows | "Consecutive frames whenever there is annotation" (App B). Keeping the test tail keeps per-frame recall comparable |
| Validation split | Hold out 5% of AG train videos | Tune on test | Keeps the test set clean |
| VidVRD clip sampling | 8 frames at stride 15 (0.5 s), so a clip covers about 4 s | 8 consecutive frames (≈0.3 s) | VidVRD is annotated densely at 30 fps, so consecutive frames would show almost no relation changes. This is an assumption |
| Recall unit (K) | K applies **per annotated frame**, as in STTran's evaluator. Ours and the baselines are scored on the same set of AG test frames | Per clip | Keeps C1 comparable with published numbers. `tests/test_recall.py` pins it down |
| AG classes and visibility | 36 entity classes (person + 35 objects) and 25 relations, using STTran's class list. Filter invisible objects out of the GT, as the standard protocol does (L1407) | Keep invisible objects | The standard protocol does this. M2 calibration checks it |
| Order of targets without IAF | Sort by `t0`, then subject, relation, object | Random | Deterministic. This is the "w/o IAF" control |
| IAF importance | Greedy MMR: score = 0.5·inf + 0.5·(1 − mean cos-sim to triplets already chosen) | Product, or other weights | The paper only says "combination". The weight is logged as an assumption; S5 sweeps it. **Caveat:** the same scorer orders IAF targets and scores nDCG, so IAF partly optimizes its own metric. M5 adds nDCG computed with a second informativeness model as a check |
| **SGCls+ meaning** | The model's own boxes go in, and matching is on **labels per frame with no IoU** | Same as SGDet | §3.2 says "grounding not required". The numbers back this: SGCls+ recall is above SGDet recall for both OED (66.8 vs 51.5) and ours |
| With-constraint recall | Port STTran's AG evaluator (`evaluation_recall.py`) semantics, with a label-only branch for SGCls+ | Write from scratch | It is the standard AG protocol, and M2 checks it against published baseline numbers |
| Ranking MLLM output for R@K/P@K | Generation order. Expand each TRS tuple over [t0,t1]. Pad with random vocab triplets when there are fewer than K (footnote 1) | Score by log-prob | Follows the paper |
| Precision unit | A TRS tuple at clip level. Baseline frame-wise output is merged into intervals and ranked by max score. A tuple is GT-valid if its labels match GT with tIoU ≥ 0.5; otherwise the judge decides: P(Yes)/(P(Yes)+P(No)) > 0.5. For SGDet precision, a GT match also needs box IoU ≥ 0.5 on the subject and object in their overlapping frames | tIoU 0 (labels only) | The paper only says to drop triplets "already in the GT" (L236) and use the "Yes" logit. Our tIoU and P(Yes) cut-offs are assumptions; M4 reports tIoU 0 as a sensitivity check |
| nDCG relevance | **Primary:** rel_i = importance of the i-th predicted triplet, with diversity computed against the triplets ranked above it (no validity gate). IDCG = GT triplets in greedy importance order. nDCG is clipped at 1 | Gated: rel_i = 0 for invalid triplets | The paper says rel_i is "the importance score of the i-th triplet" (L322). The gated version is our own addition, so it is reported only as a secondary number. M5 checks against OED nDCG@5 ≈ 32.3 |
| SGRet text and k | `"{sub} {rel} {obj} from frame {t0} to {t1}."` joined over the **top-20** triplets for Tab 6. Also sweep k ∈ {1,5,10,20,50} (Fig 9) | Pick k by best score | Tab 6 does not give k. k=20 matches SGQA (L1172), and the sweep covers every k |
| SGQA data | Rebuild with Gemini 2.5 Pro and the Fig 10 prompt: 200 AG test clips × 5 dimensions. Use the authors' release if it appears | Another frontier model | Matches the paper. **Needs your Gemini API key** (M6) |
| Baselines rerun | **OED** on AG from official checkpoints, and on VidVRD trained from scratch with its AG config (as the paper did, L637). **STTran on AG only, to calibrate the evaluator.** TEMPURA is a stretch | All five | Every claim compares against OED. STTran's checkpoints and evaluator are the reference for the AG protocol |
| Headline "Ours" | **TRS+IAF is the primary model**, with TRS alone as a secondary row | Report both equally | Table 12's "Ours (Qwen3VL)" row pairs the Tab 2/8 recall and precision (R@10 46.6, P@1 59.1) with the IAF nDCG of 44.3/47.6 (L760). So the headline tables use IAF. Table 9's R@10 is SGCls+ No-C |

## 6. Risks

| Risk | Settled by |
|---|---|
| Our recall evaluator differs from the community's, so every comparison drifts | M2: STTran and OED official checkpoints must reproduce their published AG SGDet recall within ±1.5 |
| SGCls+ reading is wrong | M2: OED SGCls+ No-C R@{10,20,50} should land near 44.3/55.9/66.8. If not, try the other reading and record it |
| The judge is lenient, so precision is inflated | M2: rerun the paper's Tab 1 check on 1K true and 1K adversarial (swapped-relation) triplets. Need ≥ 95% on both. M8: cross-judge check |
| nDCG definition doesn't match | M5: OED nDCG@5/10 should be within ±4 of 32.3/35.2. If not, try the alternative relevance definition and record it |
| ms-swift video/LoRA path fails on Qwen3-VL-8B | M3 smoke test. Fall back to LLaMA-Factory |
| SAM 3 weights or API are gated or behave differently | M0 checks access. If blocked, fall back to Grounding-DINO + SAM 2 and record the change (affects SGDet only) |
| AG data: Charades videos plus AG annotations are large and slow to download | M0 does it once into a bucket or VM disk (~100 GB with frames) |
| Compute overrun | Before each paid step, a smoke run on one GPU, then the full run. The budget estimate in §8 is a guess and is re-estimated after M3 |
| Access and licences: Gemini 2.5 Pro may be retired. SAM 3 and Gemma 4 may be gated on Hugging Face. OED checkpoints may be missing for some tasks. Charades/AG and Jina v3 (CC BY-NC) are non-commercial only. VidVRD mirrors are fragile | M0 checks each one and writes `results/access.json`. A missing item gets its fallback logged before it blocks a milestone. The plan is research-only, so non-commercial licences are fine. **Tell me if this is for commercial use** |
| Training OED on VidVRD is unbudgeted and may not converge with the AG config | M7 starts with a smoke run, and the run gets its own line in the §8 budget. Gate: OED VidVRD SGCls+ R@50 ≈ 55.2 (Tab 3) |
| SGQA cannot be built (no Gemini key) | M6 runs SGRet anyway. SGQA waits for your key, or for your OK to use another frontier model as the generator |

## 7. Milestones

> **Re-scoped 2026-12-08 (budget):** the user cannot add funds. Remaining credit was $49.43 (GPU and AI usage share it). Everything below M2 is replaced by **one GPU session on the M3 H100 VM** (hard stop 01:30 UTC, about 5.5 h, about $27), in priority order:
> 1. zero-shot Qwen3-VL-8B on AG val;
> 2. 10% TRS run, which doubles as the smoke/resume check;
> 3. 10% frame-wise run (C3: training time and recall), replacing the lr sweep (lr fixed at App. C's 4e-5);
> 4. MAIN: TRS on about 30% of AG train, evaluated on full AG test (SGCls+ recall, GT-only precision) vs OED (C1, C2);
> 5. IAF on 10%, with nDCG on val (C4), if time allows;
> 6. judge precision for the main model, if time allows.
>
> Dropped: full-data training, SAM 3/SGDet, VidVRD, PVSG, SGQA/SGRet, InternVL, second judge.
> Then the **paper**: a reproducibility study. It combines the evaluation findings (GT-protocol mismatch, unreliable judge, GT-only precision matching the paper's baselines, calibrated evaluators) with the reduced-scale replication of C1–C4. Written locally (no GPU).
> The original M4–M8 below are kept for reference only.


**M0 — Infrastructure and data** · Depends on: none
- *Outcome:* AG and VidVRD clips, frames and GT exist in the common TRS format on GPU-reachable storage. Model weights are cached.
- *Changes:* `data/prep_ag.py` (Charades 480p videos and AG `object_bbox_and_relationship.pkl`/`person_bbox.pkl`, giving 8-frame windows; invisible objects filtered out), `data/prep_vidvrd.py` (stride-15 sampling), `data/trs.py`, `data/splits/`, `tests/test_trs.py`, `results/access.json`. VM setup script. Check GitHub again for an official release, and check access to every model and dataset listed under Risks.
- *Verification:* `pytest tests/test_trs.py` (frame-wise → TRS → frame-wise is lossless on all of AG train). `python data/prep_ag.py --stats` prints video, clip and triplet counts per split, with 35 objects and 25 relations for AG.
- *Done when:* the round-trip test passes, the counts are logged in `results/data_stats.json`, and `results/access.json` lists every dependency as available or with a named fallback.

**M1 — Evaluation harness (CPU)** · Depends on: M0
- *Outcome:* recall (SGDet, SGCls+, with and without constraint), the precision pipeline (with a mockable judge) and nDCG all run on the common format.
- *Changes:* `eval/recall.py`, `eval/precision_judge.py`, `eval/ndcg.py`, `tests/test_recall.py`, `tests/test_ndcg.py`.
- *Verification:* `pytest tests/` checks that GT-as-prediction gives R@50 = 100 and P = 100, a random predictor gives R@10 < 5, a hand-worked 3-triplet nDCG example matches (including the clip at 1), and a test checks that K is applied per frame (a 3-frame TRS tuple counts once in each frame).
- *Done when:* all tests pass.

**M2 — Baselines and evaluator calibration (GPU)** · Depends on: M1
- *Outcome:* STTran and OED predictions on AG test in the common format. The judge is served and validated.
- *Changes:* `baselines/export_sttran.py`, `baselines/export_oed.py`, `eval/judge_server.sh` (vLLM, Qwen3-VL-30B-A3B-FP8), `eval/judge_sanity.py`.
- *Verification:* `python eval/recall.py --pred results/oed/ag_sgdet.jsonl --mode sgdet` and `--mode sgcls_plus` for OED and STTran. `judge_sanity.py` reports truthful and adversarial accuracy. Baseline P@10 is compared with Tab 8.
- *Done when:* every check is within ±1.5 of its reference:
  - OED SGDet W-C R@10/20/50 vs 33.5/40.9/48.9 and No-C vs 35.3/44.0/51.8 (Tab 4; the same numbers as OED's own README);
  - STTran SGDet W-C 25.2/34.1/37.0 and No-C 24.6/36.2/48.8 (Tab 4);
  - OED SGCls+ W-C 41.2/52.3/63.6 and No-C 44.3/55.9/66.8. STTran SGCls+ W-C 30.2/37.6/44.2 and No-C 31.1/45.7/62.1 (Tab 2);
  - the judge scores ≥ 95% on both sanity sets.

  If any check fails, stop and record the gap before moving on.

**M3 — MLLM pipeline smoke test** · Depends on: M0, M1 (needs no M2)
- *Outcome:* zero-shot Qwen3-VL-8B numbers (Fig 4). LoRA SFT runs end to end on a small subset.
- *Changes:* `train/build_sft.py`, `train/configs/qwen3vl8b_trs.yaml`, `infer/generate.py`, `infer/parse.py`, `tests/test_parse.py`.
- *Verification:* a 200-step run on 1 H100 shows falling loss, a saved checkpoint, resume working, and peak memory logged. The parse failure rate on 200 validation clips is < 2%. Zero-shot SGCls+ R@20 is well below the finetuned run (Fig 4). An lr 1e-5 vs 4e-5 run on 10% of the data picks the learning rate.
- *Done when:* the finetuned subset model beats zero-shot on validation R@20, and per-run GPU-hours are measured to re-estimate the budget.

**M4 — Main AG runs: frame-wise vs TRS, and grounding** · Depends on: M2, M3
- *Outcome:* a full 1-epoch *TRS* run on AG. The *frame-wise* control runs on a 25% subset, alongside a TRS run on the same subset (this is only for C3, and keeps the cost down). SAM 3 grounding gives SGDet. The TRS run feeds C1 and C2 as the secondary row. The primary row comes from M5.
- *Changes:* `train/configs/qwen3vl8b_framewise.yaml`, `infer/ground_sam3.py`, `results/qwen3vl_{fw,trs}/`.
- *Verification:* recall, precision (with the tIoU 0 sensitivity check) and timing, side by side with Tab 2, 4, 8, 9 and Fig 8.
- *Done when:* parse failures are < 2% on the full test set, SAM 3 returns a mask for ≥ 95% of predicted entities, the judge covers 100% of non-GT tuples, and the C3 verdict is written in `results/REPORT.md`.

**M5 — IAF** · Depends on: M4
- *Outcome:* importance scores for every GT triplet, the **primary TRS+IAF run** on AG, and nDCG for every method. Tests C1, C2 and C4.
- *Changes:* `importance/{informativeness,diversity,order}.py`, `train/configs/qwen3vl8b_trs_iaf.yaml`.
- *Verification:* `python eval/ndcg.py` for OED, STTran, TRS and TRS+IAF, compared with Tab 5. Spot-check 20 clips where IAF puts action relations before `not_looking_at`-style ones (Fig 2).
- *Done when:* OED nDCG is within ±4 of the paper's, the M4 engineering gates pass for this run, nDCG from the second informativeness scorer (Qwen3-VL-8B base) agrees in sign, and the C1, C2 and C4 verdicts are recorded.

**M6 — Downstream: SGRet and SGQA** · Depends on: M5 (SGQA also needs a Gemini key)
- *Outcome:* Tab 6, Tab 14 and the Fig 9 top-k curve. Tests C5.
- *Changes:* `eval/sgret.py`, `eval/sgqa/build.py`, `eval/sgqa/answer.py`, `data/sgqa_ag.jsonl`.
- *Verification:* SGRet with GT graphs at k=20 should land near R@5 68.4. SGQA with GT graphs should be near 63.8%, and with no graph near chance (~25–35%), which shows the questions need the graph.
- *Done when:* the GT upper bounds are within ±5 of the paper's, and all methods are scored.

**M7 — VidVRD** · Depends on: M4 (M5 for the IAF variant)
- *Outcome:* Tab 3 and the VidVRD column of Tab 9, from TRS and TRS+IAF runs plus OED trained from scratch on VidVRD with its AG config (as the paper did). Tests C7.
- *Verification:* a 1-GPU OED smoke run (loss falls, checkpoint saves) before the full run. Then `eval/recall.py` and `eval/precision_judge.py` on VidVRD test for all three models.
- *Done when:* our OED's VidVRD SGCls+ R@50 is within ±3 of 55.2 (Tab 3). If it isn't, use our OED as the reference and log the gap. The M4 engineering gates pass, and the C7 verdict is recorded.

**M8 — Robustness and analysis** · Depends on: M5
- *Outcome:* cross-judge P@10 on OED, TRS and TRS+IAF with one independent open judge (Gemma 4 26B-A4B; Gemini 3.5 Flash-Lite is optional) (Tab 10). Per-class SGCls+ recall and precision for the 15 rarest relations, **compared with OED** instead of TEMPURA (Fig 7). Tests C6. Table 11 (the error taxonomy) is cut, because no claim depends on it.
- *Done when:* the second judge has scored 100% of non-GT tuples for all three methods, all seven claims have verdicts, and `REPORT.md` is complete.

**Stretch** (only on your request): S1 InternVL3.5-8B backbone. S2 PVSG (Tab 7). S3 open-vocabulary VidVRD (Tab 13). S4 zero-shot GPT/Gemini (Tab 12). S5 sweep of the IAF weight {0.3, 0.5, 0.7}.

## 8. Execution rules

- Each milestone is one commit to `~/dsgg-repro` with its `results/` JSON. `pytest tests/` must pass before every commit.
- GPU: one H100 VM, set up once, with `--expires-at` and deleted when idle. Full training runs as `lor compute` jobs on 2×H100, after a 1-GPU smoke run. Rough budget, a guess to re-estimate after M3: ~5 SFT runs at ≤10 H100-h each (AG TRS, AG TRS+IAF, 25% subset frame-wise and TRS, VidVRD ×2), ~40 H100-h for judge, SAM 3 and importance scoring, ~10 for AG baseline inference, **~30–60 for training OED on VidVRD**, and ~30 for setup overhead. That totals **~150–300 H100-h** for the core scope.
- Every number has a run ID and a config hash. Decoding is greedy everywhere (the paper's determinism claim).
- Stop and ask only for: paid spend beyond about 1.5× the estimate, API keys (Gemini), or a calibration gate failing in M2, M5 or M6 in a way that would make later numbers meaningless. Resolve everything else, and log it in the Decision log.

## 9. Progress log

**Progress**
- [x] M0 — done 2026-12-08 00:40 CET (commits 3e95d9c, b61cabb, f89fd62) · [x] M1 — done 2026-12-08 (commit below; 25 tests) · [x] M2 — done 2026-12-08 20:35 CET: evaluator calibration PASSED for both baselines; judge sanity gate FAILED (handled per Decision log) · [x] M3+ — done 2026-12-09 00:50 CET (commit 7329e61; ~$18 GPU; steps 1–4 and 6 ran, IAF dropped) · [ ] M4 · [ ] M5 · [ ] M6 · [ ] M7 · [ ] M8

**Surprises**
- (paper) §4.1 gives lr 1e-5 and "rank and scaling factor 32". App C gives lr 4e-5, r 32, α 64. Resolved in M3.
- (M0) VidVRD train relations are labelled in fixed 30-frame segments covering 64% of frames (median duration 30), while test relations are merged spans covering 95% (mean duration 107). Train labels are sparser than test labels. This is a property of the data, not a conversion bug. 296 of 1,505 train clips have no relations and are dropped from training.
- (M0) Access: every model is public except `facebook/sam3`, which is gated and **needs an HF token with its licence accepted before M4**. `jinaai/jina-embeddings-v3` is CC BY-NC. No official code release was found (GitHub search and the first author's repos, 2026-12-07).
- (M0) AG after STTran filtering: train 7,205 videos / 21,477 clips, val 379 / 1,195, test 1,750 / 7,888 clips (56,880 frames). TRS cuts frame-wise triplets by about 3.0× on AG and 2.2–4.4× on VidVRD, which is the basis of the C3 speed-up. The test frame count is not yet checked against STTran's own printout; M2 does that.
- (M0) Media: AI2 serves the Charades zip at only ~4 MB/s per connection, so the full download takes about an hour. Pulling single videos in parallel by HTTP range requests (`fetch_media.py --source remote --workers 64`) extracted all 9,259 AG videos (228,391 frames, 4.8 GB JPEG) in 22 min on 16 vCPUs. VidVRD: 810 videos, 12,411 frames, 1 GB, 150 s from HF. Zero failures in both. Box alignment was checked by eye on random clips.
- (M0) ffmpeg's `select` expression fails on long `eq()+...` chains (107 terms). Fixed by selecting in chunks of 40.
- (M1) Ceilings on AG test, measured with GT as the prediction: no-constraint R@10/20/50 = 92.7/99.9/100 (some frames have more than 10 GT triplets). With-constraint R@50 = 92.8, because AG labels several spatial and contacting predicates per pair. A random predictor scores R@10 = 1.1. Evaluators take about 8 s on all 56,880 test frames.
- (M1) Judge volume: up to about 155K non-GT tuples per method on AG test (top-20 × 7,888 clips). M2's judge must group requests by clip, with the video first and the triplet last in the prompt, so vLLM prefix caching reuses the video tokens. Otherwise the judge cost grows about 20×.
- (M2) **Correction:** `pdftotext` scrambled Table 4 rows. Checked against the rendered PDF: OED's SGDet is W-C 33.5/40.9/48.9 and No-C 35.3/44.0/51.8 (matching OED's README). The "–" row is TPT. The review's claim that OED has no W-C numbers was wrong, and the M2 gate is restored to both settings. OED ships only SGDet and PredCls checkpoints, so SGCls+ for baselines means running the SGDet model and scoring on labels. This is consistent with our reading of SGCls+.
- (M2) STTran's SGDet evaluation uses `object_bbox_and_relationship_filtersmall.pkl` (boxes with a short edge under 16 px marked invisible). That removes 13% of visible test objects and leaves 1,737 test videos / 54,371 frames. It is now `processed/ag_filtersmall/`, the GT for SGDet calibration. Which variant the paper used for SGCls+ is settled in M2 by comparing against Table 2.
- (M2) OED's test GT (`ag_test_coco_style.json`) is our **full** GT (56,880 frames), while STTran's SGDet uses filtersmall. The published baseline numbers mix two GT protocols. Smoke tests: our `eval/recall.py` reproduces STTran's own evaluator exactly (3 videos) and OED's within 0.16 (70 frames).
- (M2) AG spatial labels mean **object rel person** (`beneath` is mostly chair/floor, `in_front_of` mostly food/cup). Any text shown to a model (judge prompt, SFT targets in M3, SGQA/SGRet text) must say "chair beneath person", not "person beneath chair". Our internal storage stays canonical person→object.
- (M2) **Judge gate FAILED (final):** Qwen3-VL-30B-A3B-FP8 (vLLM 0.34) on 1,000 true + 1,000 adversarial triplets gives truthful 57.5%, adversarial rejection 84.0% (gate 95%; paper Tab 1 reports 96–99%). None of 7 prompt variants (interval-only frames, native video, leniency note, …) beats 72.7% balanced accuracy on held-out data. AUC is 0.79–0.82, so no threshold fixes it. The worst relations are the negations (`not_contacting` 23.6%, `not_looking_at` 35.8%), but excluding them only reaches 63%. Throughput is fine: about 0.25 H100-h per 155K requests. See `results/judge/REPORT_judge.md`. Proposed handling: GT-only precision as the primary number, with judge precision reported alongside its measured reliability.
- (M2) **Evaluator calibration PASSED.** OED (official SGDet temporal checkpoint, full GT): OED's own evaluator gives W 32.98/40.41/48.35, N 34.80/43.42/51.33 (published 33.5/40.9/48.9 and 35.3/44.0/51.8). Ours on the same predictions agrees within 0.04. STTran (official SGDet checkpoint, filtersmall GT): its `test.py` gives W 24.53/33.66/36.92, N 23.88/35.43/48.52 (published 25.2/34.1/37.0 and 24.6/36.2/48.8). Ours agrees within 0.25; the rest is STTran's +1-pixel IoU convention, which matches within 0.01 when swapped in. The ~0.5–0.8 gap to the published numbers is probably our re-extracted JPEG frames (a guess, unverified).
- (M2) SGCls+ GT variant: OED matches the paper's Tab 2 on the **full** GT (all within 0.9), and STTran matches on **filtersmall** (No-C within 0.7). So the paper probably scored each baseline with its own codebase's GT. **Decision:** ours vs OED comparisons use the full GT (OED's protocol). STTran's with-constraint SGCls+ R@20/50 sit 3–5 above Tab 2 under both GTs, an unexplained difference in the with-constraint rule.
- (M2) GT-only precision (no judge) on full GT, P@1/10/20: OED SGDet 42.0/27.0/17.8 (paper, with judge: 43.6/27.2/17.4), OED SGCls+ 51.0/34.9/23.7 (54.1/35.2/22.8), STTran SGDet 25.3/15.5/11.6 (26.3/17.6/13.1), STTran SGCls+ 30.8/20.2/15.8 (32.7/22.6/16.9). GT-only already lands within 0–3 of the paper's judge-based numbers. The paper's judge credited few extra baseline triplets.
- (M2) Memory: this machine has 14 GB and rebooted once while the 1.7 GB OED export was being scored. Large prediction files are now streamed (`eval/topk_trs.py`, ~18 MB peak). The plan's working copy now lives in `docs/PLAN.md` (the reboot wiped `/tmp`).
- (M2) **Judge-based precision is unreliable and reorders methods.** With our judge (default protocol, 100% coverage), SGCls+ P@1/10/20 becomes OED 70.6/61.9/54.7 and STTran 84.2/63.4/56.5. Without the judge it is OED 51.0/34.9/23.7 and STTran 30.8/20.2/15.8, and the paper's Tab 8 has OED 54.1/35.2/22.8 and STTran 32.7/22.6/16.9. The judge accepts 40.7% of OED's and ~40% of STTran's non-GT tuples, and puts STTran above OED, the reverse of both the GT-only ranking and the paper. The paper's baseline precision is close to GT-only, so its judge must have accepted almost no extra baseline triplets. Its protocol cannot be recovered from the text. Also, our judge sees only labels, so SGDet judge precision ignores boxes and is not meaningful (66.0/58.4/52.1 for OED).
- (M3) The AG spatial relation `in` reads person-first (top objects: doorway, blanket, clothes), unlike the other five spatial relations. Training targets write above/beneath/behind/in_front_of/on_the_side_of object-first and everything else person-first. The parser canonicalises by whichever side names the person. Target length on AG train: TRS mean 1,270 chars (p95 2,420, max ~5K); frame-wise mean 3,822 chars (3.0× longer, max ~15K).
- (M3+) **Results on AG, SGCls+, full GT.** W/N R@10/20/50; GT-only P@1/10/20.
  - Zero-shot Qwen3-VL-8B (val): 17.9/19.7/22.4, 19.1/21.5/24.2; 45.7/14.7/8.6. 7.5% parse failures.
  - TRS fine-tuned on 10% (val): 33.2/34.3/36.5, 36.4/38.4/40.5; 51.6/25.8/14.9.
  - **MAIN, TRS on 20% (test):** 32.5/33.6/35.8, 35.1/36.9/38.9; 52.4/28.0/16.1; judge P 81.8/54.7/40.2.
  - OED (test): 42.1/52.6/64.1, 44.3→43.8/55.4/66.2; 51.0/34.9/23.7; judge P 70.6/61.9/54.7.
  - Paper's own model: 47.3/61.1/71.7, 46.6/60.3/69.5; judge P 59.1/53.1/38.2.
  - At 20% data, C1 (recall > OED) and C2 (precision > OED) are **not reproduced**. Our recall saturates from K=10 to K=50 (35→39), because the model emits few distinct relations per frame. OED keeps gaining with K, and so does the paper's model.
- (M3+) **C3 (TRS vs frame-wise, 10%, 400 val clips):** TRS training is 1.55× faster (paper 2.3×) and uses 37 vs 57 GiB. TRS scores higher: N R@10/20/50 35.0/37.0/39.0 vs 31.4/32.9/35.0, P@1/10/20 50.8/25.5/14.8 vs 45.0/22.9/12.4. Direction reproduced; the size differs (paper +1.3 R@10).
- (M3+) **Looping:** greedy decoding repeats tuples until the token cap in 30–48% of outputs (zero-shot and fine-tuned alike). This contradicts the paper's claim that MLLMs "know when to stop". Full epoch measured at about 2.9 H100-h (2.06 samples/s, LoRA r32, sdpa).
- (paper) The Fig 11 prompt asks for `start_second`. Clips are 8 irregularly spaced keyframes. We use frame indices.

**Decision log**
- 2026-12-08: **Budget re-scope** (the user can't add funds; $49.43 left, shared by GPU and AI). One GPU session; subagents run on Claude Sonnet 5.5 and check in sparsely. The lr conflict is resolved by using App. C's 4e-5 without a sweep. The paper becomes a reproducibility study.
- 2026-12-08: **Precision protocol.** The primary precision is GT-only (no judge): reproducible, and it matches the paper's baseline numbers within 0–3. Judge-based SGCls+ precision is reported as secondary, with the judge's measured reliability (57.5% truthful / 84.0% adversarial rejection). SGDet uses GT-only precision only. C2 is judged on GT-only precision. C6 (judge robustness) is re-scoped to report how judge choice changes method rankings, and M8 adds Gemma-4 as a second judge.
- 2026-12-08: Ours vs OED comparisons use the full AG GT (OED's own protocol, and it matches the paper's Tab 2 for OED).
- 2026-12-08: M2 started. Table 4 gates corrected from the rendered PDF (see Surprises).
- 2026-12-07: plan drafted. You confirmed core scope, replicate-then-extend, and Lor H100s.
- 2026-12-07: local environment is the conda env `dsgg-hackathon` (your request). Nothing is installed outside it.
- 2026-12-07: folded in a cold review (subagent d429d3e1):
  - M2 gates now use only numbers the paper reports, plus SGCls+ checks;
  - the headline model is TRS+IAF (Table 12, L760);
  - nDCG is ungated, rank-dependent and clipped;
  - the tIoU and P(Yes) cut-offs are logged as assumptions, with a sensitivity check;
  - OED on VidVRD is budgeted and gated;
  - added VidVRD stride, per-frame K, invisible-object filtering, SGRet k=20, access checks and engineering gates;
  - Fig 7 compares with OED, and Table 11 is cut;
  - STTran is kept only for calibration, and the frame-wise run uses a 25% subset.

**Outcome**
- (empty)
