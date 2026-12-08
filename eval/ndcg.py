"""Importance-aware ranking quality: nDCG@p (paper §3.2 (4), plan Decisions).

importance_i = a * informativeness_i + (1 - a) * diversity_i,  a = 0.5 (plan assumption)
  informativeness_i = P("Yes") from an MLLM asked whether the triplet is an important
                      action/event/visual component of the clip (cached scorer, see eval/scoring.py)
  diversity_i       = 1 - mean cosine similarity of triplet i's text embedding to every triplet ranked
                      above it (1 for the first), clipped to [0, 1]. So importance depends on the ranking.
DCG_p  = sum_{i<p} (2^importance_i - 1) / log2(i + 2)
IDCG_p = DCG of the GT tuples in greedy importance order (each step takes the GT tuple with the highest
         importance given those already chosen).
nDCG_p = min(1, DCG_p / IDCG_p), averaged over clips with GT.
Primary (paper, L322): no validity gate. Secondary (--gate): importance_i = 0 for tuples judged invalid
by the precision step (needs --judge-cache).

Usage: python eval/ndcg.py --gt GT.jsonl --pred P.jsonl --inf-cache inf.jsonl --emb-cache emb.jsonl \
          [--write-requests inf_reqs.jsonl] [--gate --judge-cache judge.jsonl --mode sgcls_plus] [--out res.json]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import load_jsonl  # noqa: E402
from eval.precision_judge import merge_framewise, precision  # noqa: E402
from eval.scoring import CacheScorer, request, triplet_text  # noqa: E402

PS = (5, 10)
ALPHA = 0.5


class EmbeddingCache:
    """text -> unit vector, from a JSONL cache {"text": ..., "vec": [...]}; missing texts are collected."""

    def __init__(self, path):
        self.path = pathlib.Path(path) if path else None
        self.vecs: dict[str, np.ndarray] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                v = np.asarray(r["vec"], dtype=np.float32)
                self.vecs[r["text"]] = v / (np.linalg.norm(v) + 1e-12)
        self.missing: set[str] = set()

    def __call__(self, texts: list[str]) -> list[np.ndarray | None]:
        out = []
        for t in texts:
            if t not in self.vecs:
                self.missing.add(t)
            out.append(self.vecs.get(t))
        return out


def _div(v, prev) -> float:
    if not prev or v is None:
        return 1.0
    sims = [float(np.dot(v, u)) for u in prev if u is not None]
    return float(np.clip(1 - (sum(sims) / len(sims) if sims else 0.0), 0.0, 1.0))


def ranked_importance(infs, vecs, alpha=ALPHA, gate=None) -> list[float]:
    out, prev = [], []
    for i, (p, v) in enumerate(zip(infs, vecs)):
        imp = alpha * (p or 0.0) + (1 - alpha) * _div(v, prev)
        if gate is not None and not gate[i]:
            imp = 0.0
        out.append(imp)
        prev.append(v)
    return out


def ideal_importance(infs, vecs, p: int, alpha=ALPHA) -> list[float]:
    left, chosen_vecs, out = list(range(len(infs))), [], []
    while left and len(out) < p:
        best = max(left, key=lambda j: alpha * (infs[j] or 0.0) + (1 - alpha) * _div(vecs[j], chosen_vecs))
        out.append(alpha * (infs[best] or 0.0) + (1 - alpha) * _div(vecs[best], chosen_vecs))
        chosen_vecs.append(vecs[best])
        left.remove(best)
    return out


def dcg(imps, p: int) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(imps[:p]))


def ndcg(gt: dict, pred: dict, inf, emb, ps=PS, alpha=ALPHA, labels=None) -> dict:
    sums = {p: 0.0 for p in ps}
    n = missing_inf = 0
    for cid, clip in gt.items():
        if not clip["triplets"]:
            continue
        ptup = merge_framewise((pred.get(cid) or {}).get("triplets", []))[: max(ps)]
        gtup = clip["triplets"]
        pinf = inf([request(cid, d) for d in ptup]) if ptup else []
        ginf = inf([request(cid, d) for d in gtup])
        missing_inf += sum(x is None for x in pinf) + sum(x is None for x in ginf)
        pv, gv = emb([triplet_text(d) for d in ptup]), emb([triplet_text(d) for d in gtup])
        gate = labels.get(cid) if labels is not None else None
        imps = ranked_importance(pinf, pv, alpha, gate)
        ideal = ideal_importance(ginf, gv, max(ps), alpha)
        for p in ps:
            idcg = dcg(ideal, p)
            sums[p] += min(1.0, dcg(imps, p) / idcg) if idcg > 0 else 0.0
        n += 1
    res = {f"nDCG@{p}": round(100 * sums[p] / max(1, n), 2) for p in ps}
    res.update(clips=n, inf_missing=missing_inf, emb_missing=len(getattr(emb, "missing", ())), alpha=alpha,
               gated=labels is not None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--inf-cache")
    ap.add_argument("--emb-cache")
    ap.add_argument("--write-requests", help="informativeness requests the cache lacks (JSONL)")
    ap.add_argument("--write-texts", help="triplet texts the embedding cache lacks (one per line)")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--judge-cache")
    ap.add_argument("--mode", choices=["sgdet", "sgcls_plus"], default="sgcls_plus")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--out")
    a = ap.parse_args()
    gt, pred = load_jsonl(a.gt), load_jsonl(a.pred)
    inf, emb = CacheScorer(a.inf_cache), EmbeddingCache(a.emb_cache)
    labels = None
    if a.gate:
        _, labels = precision(gt, pred, a.mode, CacheScorer(a.judge_cache), ks=(max(PS),), pad=False)
    res = ndcg(gt, pred, inf, emb, alpha=a.alpha, labels=labels)
    if a.write_requests:
        res["requests_written"] = inf.write_missing(a.write_requests)
    if a.write_texts:
        pathlib.Path(a.write_texts).write_text("\n".join(sorted(emb.missing)) + "\n")
    print(json.dumps(res, indent=2))
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
