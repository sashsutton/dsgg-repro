# Judge (M2 track C): Qwen3-VL-30B-A3B-Instruct-FP8 on vLLM v0.34.0

Image: docker.io/vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1 (Qwen3-VL needs vLLM >= 0.11.0). 1x H100. Deterministic: the literal-prompt run repeated bit-for-bit.

Default protocol (`eval/judge_vllm.py`): 8 images labelled "Frame k:", then App. B prompt verbatim, then
"Triplet: <sub> <rel> <obj>" (underscores -> spaces; AG above/beneath/behind/in_front_of/on_the_side_of phrased "<obj> <rel> person",
because AG spatial labels describe the object relative to the person), then "Time interval: from frame t0+1 to frame t1+1 of the n frames."
p = P(Yes)/(P(Yes)+P(No)) over the first token's top-20 logprobs; valid if p > 0.5.

## Sanity (1000 true + 1000 adversarial; `eval/judge_sanity.py`, seed 0) -- GATE FAILED

| variant | AG true | AG adv | VidVRD true | VidVRD adv | all true | all adv | bal. acc sel-half | bal. acc held-half | AUC sel |
|---|---|---|---|---|---|---|---|---|---|
| literal (person beneath chair) | 48.4 | 83.4 | 59.2 | 84.0 | 53.8 | 83.7 | 68.4 | 69.1 | 0.780 |
| **flip (default)** | 55.8 | 84.0 | 59.2 | 84.0 | 57.5 | 84.0 | 70.3 | 71.2 | 0.809 |
| flip, no interval | 56.8 | 82.4 | 62.6 | 80.4 | 59.7 | 81.4 | | | |
| flip, no interval, no frame labels | 57.0 | 80.8 | 65.8 | 78.6 | 61.4 | 79.7 | | | 0.774 (AG) |
| crop to [t0,t1] | 58.0 | 81.0 | 63.2 | 80.8 | 60.6 | 80.9 | 71.4 | 70.1 | 0.810 |
| native video, no interval | 52.8 | 81.4 | 63.2 | 80.2 | 58.0 | 80.8 | 70.6 | 68.2 | 0.796 |
| flip + leniency note | 60.2 | 82.4 | 66.0 | 80.6 | 63.1 | 81.5 | 71.9 | 72.7 | 0.809 |
| crop + leniency note | 57.2 | 82.8 | 59.6 | 83.0 | 58.4 | 82.9 | 70.9 | 70.4 | 0.812 |

Paper Table 1: 96-99. No variant or threshold gets near (best any-threshold accuracy ~73-75%).
Default per family (truthful / adv. rejection): AG attention 52.9/81.2, spatial 55.8/79.6, contacting 56.9/89.5; VidVRD 59.2/84.0.
AG truthful excluding not_contacting/not_looking_at: 63.0 (n=392). Worst AG truthful: not_contacting 23.6 (n=55), not_looking_at 35.8 (53),
in_front_of 38.3 (94), behind 39.1 (23). VidVRD: stop_* 0-20, walk_front/left 14-17, front 16.7.
Free-text answers show label noise/ambiguity (jacket labelled towel; same-class pairs "monkey sit left monkey").
`unsure` and `other_relationship` were excluded from the sanity set from the start.

## Throughput (default protocol, generate time)
- 20,000 requests over 1,000 AG test clips (20/clip, random vocab triplets): 237 req/s, 11.9 clips/s.
- Sanity set (2.7 req/clip): 57 req/s, 20.9 clips/s. Fit: ~41 ms per clip (vision prefill) + ~2.2 ms per request.
- 155,000 requests (~21/clip): ~650 s generate + 1-4 min load => ~0.25 H100-hours (~$1.3 at $5.09/h).
