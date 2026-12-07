"""TRS conversion: unit cases + lossless round trip on every processed AG clip."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA, read_jsonl  # noqa: E402
from data.trs import frames_to_trs, trs_to_frames  # noqa: E402

A = ("person-0", "holding", "cup-0")
B = ("person-0", "looking_at", "tv-0")


def test_split_runs_become_two_tuples():
    frames = [{A}, {A}, set(), {A, B}, {B}]
    trs = frames_to_trs(frames)
    spans = sorted((d["rel"], d["t0"], d["t1"]) for d in trs)
    assert spans == [("holding", 0, 1), ("holding", 3, 3), ("looking_at", 3, 4)]
    assert trs_to_frames(trs, 5) == [set(f) for f in frames]


def test_empty_and_order():
    assert frames_to_trs([set(), set()]) == []
    trs = frames_to_trs([{B}, {A, B}])
    assert [(d["t0"], d["rel"]) for d in trs] == [(0, "looking_at"), (1, "holding")]


def test_out_of_range_clipped():
    assert trs_to_frames([{"sub": "a", "rel": "r", "obj": "b", "t0": -2, "t1": 9}], 3) == [{("a", "r", "b")}] * 3


def _frames_from_clip(clip):
    return trs_to_frames(clip["triplets"], len(clip["frames"]))


@pytest.mark.parametrize("dataset", ["ag", "vidvrd"])
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_round_trip(dataset, split):
    path = DATA / "processed" / dataset / f"{split}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} missing; run data/prep_{dataset}.py")
    n = 0
    for clip in read_jsonl(path):
        frames = _frames_from_clip(clip)
        again = frames_to_trs(frames)
        strip = [{k: d[k] for k in ("sub", "rel", "obj", "t0", "t1")} for d in clip["triplets"]]
        assert again == strip, clip["clip_id"]
        n += 1
    assert n > 0


def test_ag_round_trip_against_raw_pickle():
    """Frame-wise GT rebuilt from TRS equals the triplets read straight from the AG pickle."""
    ann = DATA / "ag" / "annotations" / "object_bbox_and_relationship.pkl"
    path = DATA / "processed" / "ag" / "test.jsonl"
    if not (ann.exists() and path.exists()):
        pytest.skip("raw AG annotations or processed test split missing")
    import pickle

    objs = pickle.load(open(ann, "rb"))
    fields = ("attention_relationship", "spatial_relationship", "contacting_relationship")
    checked = 0
    for clip in read_jsonl(path):
        frames = _frames_from_clip(clip)
        for t, fname in enumerate(clip["frames"]):
            raw = set()
            for o in objs[f"{clip['video']}/{fname}"]:
                if o["visible"]:
                    for f in fields:
                        for r in o[f] or []:
                            raw.add((r, o["class"]))
            got = {(rel, clip["entities"][obj]["cls"]) for _, rel, obj in frames[t]}
            assert got == raw, (clip["clip_id"], t)
            checked += 1
    assert checked > 50_000
