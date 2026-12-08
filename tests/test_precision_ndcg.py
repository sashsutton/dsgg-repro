"""Precision with GT matching + mock judge, frame-wise merging, and hand-worked nDCG."""
import itertools
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA  # noqa: E402
from eval.common import load_jsonl  # noqa: E402
from eval.ndcg import dcg, ndcg  # noqa: E402
from eval.precision_judge import merge_framewise, precision  # noqa: E402
from eval.scoring import CacheScorer  # noqa: E402


def T(sub, rel, obj, t0, t1, **kw):
    return {"sub": sub, "rel": rel, "obj": obj, "t0": t0, "t1": t1, **kw}


def clip(triplets, n=8):
    return {"clip_id": "c", "frames": list(range(n)), "entities": {}, "triplets": triplets}


def no_judge(reqs):
    return [0.0] * len(reqs)


def test_gt_match_uses_tiou_and_judge_fills_the_rest():
    gt = {"c": clip([T("person-0", "holding", "cup-0", 0, 7)])}
    pred = {"c": {"triplets": [T("person-0", "holding", "cup-0", 0, 1, rank=0),   # tIoU 0.25
                               T("person-0", "eating", "food-0", 2, 3, rank=1)]}}  # not in GT
    judge = lambda reqs: [0.9 if r["rel"] == "eating" else 0.1 for r in reqs]  # noqa: E731
    r, lab = precision(gt, pred, "sgcls_plus", judge, ks=(1, 2), thr=0.5, pad=False)
    assert lab["c"] == [False, True] and r["P@2"] == 50.0 and r["judged"] == 2
    r0, lab0 = precision(gt, pred, "sgcls_plus", judge, ks=(1, 2), thr=0.0, pad=False)  # sensitivity setting
    assert lab0["c"] == [True, True] and r0["judged"] == 1


def test_padding_counts_against_short_outputs():
    gt = {"c": clip([T("person-0", "holding", "cup-0", 0, 7)])}
    pred = {"c": {"triplets": [T("person-0", "holding", "cup-0", 0, 7, rank=0)]}}
    r, lab = precision(gt, pred, "sgcls_plus", no_judge, ks=(1, 10), pad=True, voc=(["dog"], ["bite"], ["ball"]))
    assert r["P@1"] == 100.0 and r["P@10"] == pytest.approx(10.0, abs=0.01) and len(lab["c"]) == 10


def test_cache_scorer_reports_missing_coverage(tmp_path):
    gt = {"c": clip([T("person-0", "holding", "cup-0", 0, 7)])}
    pred = {"c": {"triplets": [T("person-0", "eating", "food-0", 0, 7, rank=0)]}}
    judge = CacheScorer(None)
    r, _ = precision(gt, pred, "sgcls_plus", judge, ks=(1,), pad=False)
    assert r["judge_missing"] == 1 and r["judge_coverage"] == 0.0
    assert judge.write_missing(tmp_path / "req.jsonl") == 1


def test_merge_framewise_keeps_best_score():
    fw = [T("p-0", "r", "o-0", 0, 0, score=0.2), T("p-0", "r", "o-0", 1, 1, score=0.9),
          T("p-0", "r", "o-0", 3, 3, score=0.5)]
    m = merge_framewise(fw)
    assert [(d["t0"], d["t1"], d["score"]) for d in m] == [(0, 1, 0.9), (3, 3, 0.5)]


def test_gt_as_prediction_precision_on_ag():
    path = DATA / "processed" / "ag" / "test.jsonl"
    if not path.exists():
        pytest.skip("processed AG test split missing")
    gt = {k: c for k, c in itertools.islice(load_jsonl(path).items(), 2000) if len(c["triplets"]) >= 10}
    pred = {k: {"triplets": [dict(d, rank=i) for i, d in enumerate(c["triplets"])]} for k, c in gt.items()}
    r, _ = precision(gt, pred, "sgcls_plus", no_judge, ks=(1, 10))
    assert r["P@1"] == 100.0 and r["P@10"] == 100.0 and r["judged"] == 0


# ---------- nDCG ----------
E = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0]), "c": np.array([0, 0, 1.0])}
INF = {"A": 1.0, "B": 0.5, "C": 0.0}


def inf(reqs):
    return [INF[r["rel"]] for r in reqs]


def emb(texts):
    return [E[t.split()[2][0]] for t in texts]  # object class name "a..", "b..", "c.." picks a basis vector


def test_ndcg_hand_worked():
    # orthogonal embeddings -> diversity 1 everywhere -> importance A=1.0, B=0.75, C=0.5
    g = [T("p-0", "A", "a-0", 0, 0), T("p-0", "B", "b-0", 0, 0), T("p-0", "C", "c-0", 0, 0)]
    gt = {"c": clip(g)}
    pred = {"c": {"triplets": [dict(g[2], rank=0), dict(g[1], rank=1), dict(g[0], rank=2)]}}
    idcg = 1 + (2 ** .75 - 1) / math.log2(3) + (2 ** .5 - 1) / 2
    dcg_ = (2 ** .5 - 1) + (2 ** .75 - 1) / math.log2(3) + 1 / 2
    r = ndcg(gt, pred, inf, emb, ps=(3,))
    assert r["nDCG@3"] == pytest.approx(100 * dcg_ / idcg, abs=0.01)  # 82.11
    assert dcg([1.0, 0.75, 0.5], 3) == pytest.approx(idcg)


def test_ndcg_diversity_penalises_repeats_and_is_clipped():
    g = [T("p-0", "A", "a-0", 0, 0)]
    gt = {"c": clip(g)}
    # same triplet text twice: the repeat has diversity 0 -> importance 0.5
    rep = {"c": {"triplets": [dict(g[0], rank=0), T("p-0", "A", "a-1", 1, 1, rank=1)]}}
    r = ndcg(gt, rep, inf, emb, ps=(2,))
    expect = (1 + (2 ** .5 - 1) / math.log2(3)) / 1.0  # IDCG@2 has only one GT tuple = 1
    assert r["nDCG@2"] == 100.0 and expect > 1  # clipped at 1
    one = ndcg(gt, {"c": {"triplets": [dict(g[0], rank=0)]}}, inf, emb, ps=(1,))
    assert one["nDCG@1"] == 100.0


def test_ndcg_gate_zeroes_invalid():
    g = [T("p-0", "A", "a-0", 0, 0)]
    r = ndcg({"c": clip(g)}, {"c": {"triplets": [dict(g[0], rank=0)]}}, inf, emb, ps=(1,), labels={"c": [False]})
    assert r["nDCG@1"] == 0.0
