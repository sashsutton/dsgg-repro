"""Reference prediction files for sanity-checking the evaluators end to end.

  gt     : the GT itself, in TRS order, with GT boxes (upper bound; recall without constraint = 100)
  empty  : no predictions (evaluators pad with random triplets -> near-zero floor)

Usage: python scripts/oracle_preds.py --gt $DSGG_DATA/processed/ag/test.jsonl --kind gt --out /tmp/gt_pred.jsonl
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.common import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--kind", choices=["gt", "empty"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as f:
        for c in read_jsonl(a.gt):
            trips = []
            if a.kind == "gt":
                for i, d in enumerate(c["triplets"]):
                    trips.append({**{k: d[k] for k in ("sub", "rel", "obj", "t0", "t1")}, "rank": i,
                                  "sub_box": c["entities"][d["sub"]]["boxes"],
                                  "obj_box": c["entities"][d["obj"]]["boxes"]})
            f.write(json.dumps({"clip_id": c["clip_id"], "triplets": trips}) + "\n")


if __name__ == "__main__":
    main()
