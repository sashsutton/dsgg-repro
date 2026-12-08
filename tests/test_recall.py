"""Recall@K: protocol unit cases + GT-as-prediction / random-predictor checks on real AG test clips."""
import itertools
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA  # noqa: E402
from eval.common import load_jsonl  # noqa: E402
from eval.recall import recall  # noqa: E402


def T(sub, rel, obj, t0, t1, **kw):
    return {"sub": sub, "rel": rel, "obj": obj, "t0": t0, "t1": t1, **kw}


def clip(triplets, n=3, entities=None):
    return {"clip_id": "c", "frames": list(range(n)), "entities": entities or {}, "triplets": triplets}


def test_k_is_per_frame_and_tuples_expand():
    gt = {"c": clip([T("person-0", "holding", "cup-0", 0, 2), T("person-0", "looking_at", "cup-0", 0, 0)])}
    pred = {"c": {"triplets": [T("person-0", "holding", "cup-0", 0, 2, rank=0),
                               T("person-0", "looking_at", "cup-0", 0, 0, rank=1)]}}
    r = recall(gt, pred, "ag", "sgcls_plus", constraint=False, ks=(1, 2), pad=False)
    # frame 0: GT {holding, looking_at}, top-1 = holding -> 0.5; frames 1, 2: holding only -> 1.0
    assert r["R@1"] == pytest.approx(100 * (0.5 + 1 + 1) / 3, abs=0.01)
    assert r["R@2"] == 100.0
    assert r["frames"] == 3


def test_with_constraint_one_predicate_per_pair_and_family():
    gt = {"c": clip([T("person-0", "touching", "cup-0", 0, 0)], n=1)}
    # holding and touching are both "contacting": with constraint only the first-ranked survives
    pred = {"c": {"triplets": [T("person-0", "holding", "cup-0", 0, 0, rank=0),
                               T("person-0", "touching", "cup-0", 0, 0, rank=1),
                               T("person-0", "looking_at", "cup-0", 0, 0, rank=2)]}}
    w = recall(gt, pred, "ag", "sgcls_plus", constraint=True, ks=(10,), pad=False)
    n = recall(gt, pred, "ag", "sgcls_plus", constraint=False, ks=(10,), pad=False)
    assert w["R@10"] == 0.0 and n["R@10"] == 100.0


def test_score_order_beats_list_order():
    gt = {"c": clip([T("person-0", "touching", "cup-0", 0, 0)], n=1)}
    pred = {"c": {"triplets": [T("person-0", "holding", "cup-0", 0, 0, score=0.1),
                               T("person-0", "touching", "cup-0", 0, 0, score=0.9)]}}
    assert recall(gt, pred, "ag", "sgcls_plus", constraint=True, ks=(1,), pad=False)["R@1"] == 100.0


def test_sgdet_needs_both_boxes():
    ents = {"person-0": {"cls": "person", "boxes": {"0": [0, 0, 10, 10]}},
            "cup-0": {"cls": "cup", "boxes": {"0": [20, 20, 30, 30]}}}
    gt = {"c": clip([T("person-0", "holding", "cup-0", 0, 0)], n=1, entities=ents)}
    good = T("person-0", "holding", "cup-0", 0, 0, rank=0, sub_box={"0": [0, 0, 10, 11]}, obj_box={"0": [20, 20, 30, 30]})
    bad = T("person-0", "holding", "cup-0", 0, 0, rank=0, sub_box={"0": [0, 0, 10, 10]}, obj_box={"0": [40, 40, 50, 50]})
    assert recall(gt, {"c": {"triplets": [good]}}, "ag", "sgdet", False, ks=(1,), pad=False)["R@1"] == 100.0
    assert recall(gt, {"c": {"triplets": [bad]}}, "ag", "sgdet", False, ks=(1,), pad=False)["R@1"] == 0.0
    # SGCls+ ignores boxes
    assert recall(gt, {"c": {"triplets": [bad]}}, "ag", "sgcls_plus", False, ks=(1,), pad=False)["R@1"] == 100.0


def _ag_test(n=500):
    path = DATA / "processed" / "ag" / "test.jsonl"
    if not path.exists():
        pytest.skip("processed AG test split missing")
    return dict(itertools.islice(load_jsonl(path).items(), n))


def _as_pred(gt, boxes):
    pred = {}
    for cid, c in gt.items():
        trips = []
        for i, d in enumerate(c["triplets"]):
            p = dict(d, rank=i)
            if boxes:
                p["sub_box"] = c["entities"][d["sub"]]["boxes"]
                p["obj_box"] = c["entities"][d["obj"]]["boxes"]
            trips.append(p)
        pred[cid] = {"triplets": trips}
    return pred


@pytest.mark.parametrize("mode", ["sgcls_plus", "sgdet"])
def test_gt_as_prediction_is_perfect_without_constraint(mode):
    gt = _ag_test()
    r = recall(gt, _as_pred(gt, boxes=True), "ag", mode, constraint=False, ks=(50,), pad=False)
    assert r["R@50"] == 100.0, r
    w = recall(gt, _as_pred(gt, boxes=True), "ag", mode, constraint=True, ks=(50,), pad=False)
    # multi-label GT (several spatial/contacting predicates per pair) caps with-constraint recall below 100
    assert 50.0 < w["R@50"] < 100.0, w


def test_random_predictor_is_near_zero():
    gt = _ag_test()
    r = recall(gt, {}, "ag", "sgcls_plus", constraint=False, ks=(10,), pad=True)  # pure random padding
    assert r["R@10"] < 5.0, r
    assert recall(gt, {}, "ag", "sgdet", constraint=False, ks=(10,), pad=True)["R@10"] == 0.0
