"""Target text <-> parser: lossless round trip on real clips, spatial direction, zero-shot format, robustness."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import DATA, read_jsonl  # noqa: E402
from eval.common import AG_RTYPE, cls_of  # noqa: E402
from infer.textfmt import parse, target_text  # noqa: E402

AG_ENTS = {"person", "chair", "cup/glass/bottle", "floor", "doorway", "table"}
AG_RELS = set(AG_RTYPE)


def strip(ts):
    return [{k: d[k] for k in ("sub", "rel", "obj", "t0", "t1")} for d in ts]


@pytest.mark.parametrize("dataset", ["ag", "vidvrd"])
def test_round_trip_on_all_val_clips(dataset):
    path = DATA / "processed" / dataset / "val.jsonl"
    if not path.exists():
        pytest.skip("processed val split missing")
    clips = list(read_jsonl(path))
    ents = {e["cls"] for c in clips for e in c["entities"].values()}
    rels = {d["rel"] for c in clips for d in c["triplets"]}
    for c in clips:
        got, st = parse(target_text(c, dataset), dataset, len(c["frames"]), ents, rels)
        assert strip(got) == strip(c["triplets"]), c["clip_id"]
        assert [d["rank"] for d in got] == list(range(len(got)))
        assert st["bad_label"] == st["bad_pair"] == st["duplicate"] == 0


def test_ag_spatial_written_object_first_and_parsed_back():
    clip = {"size": [1000, 1000], "frames": list(range(8)),
            "entities": {"person-0": {"cls": "person", "boxes": {"0": [400, 400, 600, 600]}},
                         "chair-0": {"cls": "chair", "boxes": {"0": [0, 800, 200, 1000]}},
                         "doorway-0": {"cls": "doorway", "boxes": {"2": [0, 0, 100, 100]}}},
            "triplets": [{"sub": "person-0", "rel": "beneath", "obj": "chair-0", "t0": 0, "t1": 7},
                         {"sub": "person-0", "rel": "in", "obj": "doorway-0", "t0": 2, "t1": 2}]}
    text = target_text(clip, "ag")
    assert '(("chair-0", 100, 900), "beneath", ("person-0", 500, 500), 1, 8)' in text
    assert '(("person-0", 500, 500), "in", ("doorway-0", 50, 50), 3, 3)' in text  # box at t0, else next frame
    got, _ = parse(text, "ag", 8, AG_ENTS, AG_RELS)
    assert strip(got) == strip(clip["triplets"])
    assert got[0]["sub_pt"] == [500, 500] and got[0]["obj_pt"] == [100, 900]  # points follow the swap


def test_zero_shot_format_ids_and_frame_clipping():
    text = "Here you go:\n[('person', 'holding', 'cup/glass/bottle-1', 0, 3), (\"person-0\", \"sitting_on\", \"chair\", 9, 2)]"
    got, st = parse(text, "ag", 8, AG_ENTS, AG_RELS)
    assert st["format"] == "zs"
    assert strip(got) == [{"sub": "person-0", "rel": "holding", "obj": "cup/glass/bottle-1", "t0": 0, "t1": 2},
                          {"sub": "person-0", "rel": "sitting_on", "obj": "chair-0", "t0": 1, "t1": 7}]


def test_bad_labels_pairs_duplicates_and_truncation_are_counted():
    text = ('[(("person-0", 1, 1), "holding", ("cup/glass/bottle-0", 2, 2), 1, 2),'
            ' (("person-0", 1, 1), "holding", ("cup/glass/bottle-0", 2, 2), 1, 2),'
            ' (("person-0", 1, 1), "flying", ("chair-0", 2, 2), 1, 2),'
            ' (("chair-0", 1, 1), "behind", ("table-0", 2, 2), 1, 2),'
            ' (("person-0", 1, 1), "touching", ("table-0", 2')  # cut off mid-tuple
    got, st = parse(text, "ag", 8, AG_ENTS, AG_RELS)
    assert len(got) == 1 and st == {"matched": 4, "bad_label": 1, "bad_pair": 1, "duplicate": 1, "format": "ft", "kept": 1}
    assert cls_of(got[0]["obj"]) == "cup/glass/bottle"


def test_garbage_gives_nothing():
    got, st = parse("I cannot see any interactions.", "ag", 8, AG_ENTS, AG_RELS)
    assert got == [] and st["format"] == "none"
