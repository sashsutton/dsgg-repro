"""Model-score plumbing shared by precision (MLLM judge) and nDCG (informativeness, text embeddings).

Metrics never call a model directly. They ask a scorer for P(yes) of (clip, triplet) requests:
  * CacheScorer reads a JSONL cache {"key": ..., "p": float}. Missing keys are collected and can be
    written as a request file that a GPU job (M2+) answers, after which the metric is re-run.
  * Any callable(list[dict]) -> list[float] works too (tests use mocks; GPU code can plug in directly).
Requests use class labels, not entity ids, so identical questions are asked once.
"""
from __future__ import annotations

import json
import pathlib

from eval.common import cls_of


def triplet_text(d: dict) -> str:
    return f"{cls_of(d['sub'])} {d['rel']} {cls_of(d['obj'])}".replace("_", " ")


def request(clip_id: str, d: dict) -> dict:
    return {"clip_id": clip_id, "sub": cls_of(d["sub"]), "rel": d["rel"], "obj": cls_of(d["obj"]),
            "t0": int(d["t0"]), "t1": int(d["t1"])}


def key(req: dict) -> str:
    return f"{req['clip_id']}|{req['sub']}|{req['rel']}|{req['obj']}|{req['t0']}|{req['t1']}"


class CacheScorer:
    def __init__(self, path: str | pathlib.Path | None):
        self.path = pathlib.Path(path) if path else None
        self.cache: dict[str, float] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = float(r["p"])
        self.missing: dict[str, dict] = {}

    def __call__(self, reqs: list[dict]) -> list[float | None]:
        out = []
        for r in reqs:
            k = key(r)
            if k in self.cache:
                out.append(self.cache[k])
            else:
                self.missing[k] = r
                out.append(None)
        return out

    def write_missing(self, path) -> int:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for k, r in self.missing.items():
                f.write(json.dumps({"key": k, **r}) + "\n")
        return len(self.missing)
