"""Shared helpers for dataset preparation."""
from __future__ import annotations

import json
import os
import pathlib
import random

REPO = pathlib.Path(__file__).resolve().parents[1]
# Raw and processed data live outside the repo (large, licensed). Override with DSGG_DATA.
DATA = pathlib.Path(os.environ.get("DSGG_DATA", pathlib.Path.home() / "dsgg-data"))


def windows(n: int, size: int, keep_short_tail: bool, min_len: int) -> list[range]:
    """Non-overlapping windows of `size` over n items.

    The tail window is kept if keep_short_tail (test: every annotated frame must be scored
    exactly once) or if it has at least min_len items (train).
    """
    out = [range(s, min(s + size, n)) for s in range(0, n, size)]
    if out and len(out[-1]) < size and not keep_short_tail and len(out[-1]) < min_len:
        out.pop()
    return out


def val_split(videos: list[str], frac: float = 0.05, seed: int = 0) -> set[str]:
    vids = sorted(set(videos))
    random.Random(seed).shuffle(vids)
    return set(vids[: max(1, round(frac * len(vids)))])


def write_jsonl(path: pathlib.Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def read_jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)
