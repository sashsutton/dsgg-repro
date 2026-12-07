# dsgg-repro

Reproduction of *A Closer Look at Dynamic Scene Graph Generation in the Era of MLLMs* (arXiv 2503.15846).
The plan, with its decisions, milestones and progress log, is the Lor artifact "Plan: Reproduce MLLM-based DSGG".

## Environment
Local CPU work uses the conda env `dsgg-hackathon` (Python 3.12); nothing is installed outside it.

    conda activate dsgg-hackathon
    pip install -r requirements.txt

Data lives outside the repo in `$DSGG_DATA` (default `~/dsgg-data`).

## M0: data
    python scripts/check_access.py            # -> results/access.json
    python data/prep_ag.py --stats            # needs AG annotations in $DSGG_DATA/ag/annotations
    python data/prep_vidvrd.py --stats        # needs VidVRD annotations in $DSGG_DATA/vidvrd/vidvrd-dataset
    python -m pytest -q tests/
    python scripts/fetch_media.py --dataset ag --source zip     # GPU/CPU VM: frames as JPEG
    python scripts/overlay.py --dataset ag --clip "AG/00607.mp4#0" --out /tmp/sheet.jpg
