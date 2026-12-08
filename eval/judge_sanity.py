"""Judge reliability check (paper Table 1): truthful accuracy and adversarial rejection.

build:  500 random GT TRS tuples per dataset (AG + VidVRD test, seed 0) -> "true" requests, and the same
        tuples with the relation swapped for a random relation of the same dataset (AG: same family,
        attention / spatial / contact) that the clip's GT never has for that subject-class/object-class
        pair (class level, because the judge only sees class names) -> "adv" requests.
        `unsure` and `other_relationship` (AG) are neither sampled nor used as replacements: they are not
        visually verifiable relations. Tuples with no admissible replacement are not sampled, so both sets
        hold the same 500 tuples per dataset.
report: reads the judge cache; truthful = p > 0.5 on true, adversarial rejection = p <= 0.5 on adv.

Usage: python eval/judge_sanity.py build --out results/judge/sanity_requests.jsonl
       python eval/judge_sanity.py report --requests results/judge/sanity_requests.jsonl \
              --cache results/judge/sanity_cache.jsonl --out results/judge/sanity.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import AG_RTYPE, cls_of  # noqa: E402
from eval.scoring import key  # noqa: E402

DATA = pathlib.Path(os.environ.get("DSGG_DATA", pathlib.Path.home() / "dsgg-data"))
SKIP = {"unsure", "other_relationship"}
N = 500


def build(out: str, seed: int = 0):
    rng = random.Random(seed)
    rows = []
    for ds in ("ag", "vidvrd"):
        clips = [json.loads(l) for l in open(DATA / "processed" / ds / "test.jsonl")]
        rels = sorted({d["rel"] for c in clips for d in c["triplets"]} - SKIP)
        fam = (lambda r: AG_RTYPE[r]) if ds == "ag" else (lambda r: "rel")
        pool, n_all = [], 0
        for c in clips:
            have = collections.defaultdict(set)
            for d in c["triplets"]:
                have[(cls_of(d["sub"]), cls_of(d["obj"]))].add(d["rel"])
            for d in c["triplets"]:
                n_all += 1
                if d["rel"] in SKIP:
                    continue
                pair = (cls_of(d["sub"]), cls_of(d["obj"]))
                cand = [r for r in rels if fam(r) == fam(d["rel"]) and r not in have[pair]]
                if cand:
                    pool.append((c["clip_id"], d, cand))
        picks = rng.sample(pool, N)
        print(f"{ds}: {n_all} GT tuples, {len(pool)} eligible, sampled {N}")
        for i, (cid, d, cand) in enumerate(picks):
            base = {"clip_id": cid, "sub": cls_of(d["sub"]), "obj": cls_of(d["obj"]), "t0": d["t0"], "t1": d["t1"]}
            for kind, rel in (("true", d["rel"]), ("adv", rng.choice(cand))):
                r = {**base, "rel": rel}
                rows.append({"key": key(r), **r, "set": kind, "dataset": ds, "idx": i,
                             "family": fam(d["rel"]), "gt_rel": d["rel"]})
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} requests ({len({r['key'] for r in rows})} unique keys) to {out}")


def report(reqs: str, cache: str, out: str | None):
    p = {}
    for l in open(cache):
        r = json.loads(l)
        p[r["key"]] = r["p"]
    res = summarise([json.loads(l) for l in open(reqs)], p)
    print(json.dumps(res, indent=2))
    if out:
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(res, indent=2))


def summarise(rows: list[dict], p: dict[str, float]) -> dict:
    miss = [r["key"] for r in rows if r["key"] not in p]
    if miss:
        raise SystemExit(f"{len(miss)} requests not judged, e.g. {miss[:3]}")
    acc = collections.defaultdict(list)
    for r in rows:
        ok = p[r["key"]] > 0.5 if r["set"] == "true" else p[r["key"]] <= 0.5
        for g in (f"{r['dataset']}/{r['set']}", f"all/{r['set']}", f"{r['dataset']}/{r['set']}/{r['family']}"):
            acc[g].append(ok)
    res = {g: {"acc": round(100 * sum(v) / len(v), 2), "n": len(v)} for g, v in sorted(acc.items())}
    res["gate_95_both_overall"] = res["all/true"]["acc"] >= 95 and res["all/adv"]["acc"] >= 95
    # worst relations, for the error analysis
    per_rel = collections.defaultdict(list)
    for r in rows:
        ok = p[r["key"]] > 0.5 if r["set"] == "true" else p[r["key"]] <= 0.5
        per_rel[f"{r['dataset']}/{r['set']}/{r['rel']}"].append(ok)
    res["per_relation"] = {k: [round(100 * sum(v) / len(v), 1), len(v)] for k, v in sorted(per_rel.items())}
    # 50/50 split by tuple index (true and adv of a tuple stay together): pick variants on "sel", report "held"
    for half, m in (("sel", 0), ("held", 1)):
        for g in ("all/true", "all/adv"):
            v = [(p[r["key"]] > 0.5) == (r["set"] == "true") for r in rows
                 if r["idx"] % 2 == m and (g == "all/" + r["set"])]
            res[f"{half}/{g}"] = round(100 * sum(v) / len(v), 2)
    res["worst_relations"] = sorted(([k, round(100 * sum(v) / len(v), 1), len(v)] for k, v in per_rel.items()
                                     if len(v) >= 5), key=lambda x: x[1])[:12]
    return res


def variants(reqs: str, gts: list[str], specs: str, outdir: str):
    """Prompt variants with one model load. specs: JSON {name: Judge.score kwargs}. Writes <outdir>/<name>.jsonl caches."""
    from eval.judge_vllm import Judge, frame_paths, group

    rows = [json.loads(l) for l in open(reqs)]
    by_clip = group(rows)
    paths = frame_paths(gts, set(by_clip))
    judge = Judge()
    summary = {}
    for name, kw in json.loads(specs).items():
        p = {}
        t = judge.gen_seconds
        try:
            for _, keys, ps, _m in judge.score(by_clip, paths, **kw):
                p.update(zip(keys, ps))
        except Exception as e:  # one broken variant must not lose the others
            print(name, "FAILED", repr(e)[:300], flush=True)
            continue
        pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
        with open(f"{outdir}/{name}.jsonl", "w") as f:
            for k, v in p.items():
                f.write(json.dumps({"key": k, "p": round(v, 6)}) + "\n")
        res = summarise(rows, p)
        summary[name] = {"kwargs": kw, "seconds": round(judge.gen_seconds - t, 1),
                         **{g: res[g]["acc"] for g in ("ag/true", "ag/adv", "vidvrd/true", "vidvrd/adv", "all/true", "all/adv")},
                         **{g: res[g] for g in ("sel/all/true", "sel/all/adv", "held/all/true", "held/all/adv")},
                         "ag_spa": [res["ag/true/spa"]["acc"], res["ag/adv/spa"]["acc"]]}
        print(name, json.dumps(summary[name]), flush=True)
    pathlib.Path(f"{outdir}/summary.json").write_text(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--requests", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--out")
    v = sub.add_parser("variants")
    v.add_argument("--requests", required=True)
    v.add_argument("--gt", action="append", required=True)
    v.add_argument("--specs", required=True, help='JSON, e.g. {"flip": {"ag_spatial_flip": true}}')
    v.add_argument("--outdir", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out, a.seed)
    elif a.cmd == "report":
        report(a.requests, a.cache, a.out)
    else:
        variants(a.requests, a.gt, a.specs, a.outdir)


if __name__ == "__main__":
    main()
