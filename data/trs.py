"""Frame-wise scene graphs <-> Temporal Relation Sets (TRS).

A frame-wise graph for a clip of T frames is a list of T sets of (sub, rel, obj) triplets.
A TRS is a list of tuples {"sub", "rel", "obj", "t0", "t1"} where t0..t1 is an inclusive
run of consecutive frame indices in which the triplet holds (paper §3.3, Fig 6).
A triplet that holds in frames 0-2 and 5-6 becomes two TRS tuples.
"""
from __future__ import annotations

from typing import Iterable

Triplet = tuple[str, str, str]


def frames_to_trs(frames: list[Iterable[Triplet]]) -> list[dict]:
    """Merge consecutive-frame occurrences of each triplet into TRS tuples.

    Output order: by t0, then sub, rel, obj (the deterministic "no IAF" order).
    """
    open_runs: dict[Triplet, int] = {}
    out: list[dict] = []
    prev: set[Triplet] = set()
    for t, cur in enumerate(list(frames) + [()]):  # sentinel closes every run
        cur = set(cur)
        for trip in prev - cur:
            out.append(_tuple(trip, open_runs.pop(trip), t - 1))
        for trip in cur - prev:
            open_runs[trip] = t
        prev = cur
    out.sort(key=lambda d: (d["t0"], d["sub"], d["rel"], d["obj"], d["t1"]))
    return out


def trs_to_frames(tuples: Iterable[dict], n_frames: int) -> list[set[Triplet]]:
    """Expand TRS tuples back into per-frame triplet sets. Out-of-range indices are clipped."""
    frames: list[set[Triplet]] = [set() for _ in range(n_frames)]
    for d in tuples:
        t0, t1 = max(0, int(d["t0"])), min(n_frames - 1, int(d["t1"]))
        for t in range(t0, t1 + 1):
            frames[t].add((d["sub"], d["rel"], d["obj"]))
    return frames


def _tuple(trip: Triplet, t0: int, t1: int) -> dict:
    return {"sub": trip[0], "rel": trip[1], "obj": trip[2], "t0": t0, "t1": t1}
