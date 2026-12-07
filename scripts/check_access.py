"""M0 access check: is every model, code base and dataset the plan needs reachable?

Writes results/access.json. Run: python scripts/check_access.py
Statuses: ok (public), gated (needs HF login + accepted licence), missing, error.
"""
import json
import pathlib
import sys
import time

import requests

HF_MODELS = {
    "generator": "Qwen/Qwen3-VL-8B-Instruct",
    "informativeness": "Qwen/Qwen3-VL-2B-Instruct",
    "judge": "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
    "judge_crossfamily": "google/gemma-4-26B-A4B-it",
    "sgret_embedder": "Qwen/Qwen3-VL-Embedding-2B",
    "sgqa_answerer": "Qwen/Qwen3-8B",
    "grounding": "facebook/sam3",
    "diversity_encoder": "jinaai/jina-embeddings-v3",
    "stretch_internvl": "OpenGVLab/InternVL3_5-8B",
}

GITHUB_REPOS = {
    "ag_tools": "JingweiJ/ActionGenome",
    "sttran": "yrcong/STTran",
    "oed": "guanw-pku/OED",
    "tempura_stretch": "sayaknag/unbiasedSGG",
}

URLS = {
    "charades_480p_zip": "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip",
    "vidvrd_page": "https://xdshang.github.io/docs/imagenet-vidvrd.html",
}


def hf_model(repo):
    r = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=20)
    if r.status_code == 404:
        return {"status": "missing"}
    if r.status_code != 200:
        return {"status": "error", "http": r.status_code}
    j = r.json()
    gated = j.get("gated", False)
    return {
        "status": "gated" if gated else "ok",
        "gated": gated,
        "license": (j.get("cardData") or {}).get("license"),
        "last_modified": j.get("lastModified"),
    }


def gh_repo(repo):
    r = requests.get(f"https://api.github.com/repos/{repo}", timeout=20)
    if r.status_code == 404:
        return {"status": "missing"}
    if r.status_code != 200:
        return {"status": "error", "http": r.status_code}
    j = r.json()
    return {"status": "ok", "pushed_at": j.get("pushed_at"), "license": (j.get("license") or {}).get("spdx_id"),
            "archived": j.get("archived")}


def url(u):
    r = requests.head(u, timeout=20, allow_redirects=True)
    out = {"status": "ok" if r.status_code == 200 else "error", "http": r.status_code}
    if "Content-Length" in r.headers:
        out["size_gb"] = round(int(r.headers["Content-Length"]) / 1e9, 2)
    return out


def official_release():
    """Look for the authors' code on GitHub (paper says it 'will be released')."""
    q = '"Dynamic Scene Graph" MLLM in:name,description,readme'
    r = requests.get("https://api.github.com/search/repositories", params={"q": q, "per_page": 10}, timeout=20)
    hits = [i["full_name"] for i in r.json().get("items", [])] if r.status_code == 200 else []
    user = requests.get("https://api.github.com/users/xuanmingcui/repos", params={"per_page": 100}, timeout=20)
    names = [i["name"] for i in user.json()] if user.status_code == 200 else []
    dsgg = [n for n in names if any(k in n.lower() for k in ("dsgg", "scene", "sgg", "graph"))]
    return {"search_hits": hits, "first_author_dsgg_repos": dsgg,
            "status": "found" if dsgg else "not_found"}


def safe(fn, arg):
    try:
        return fn(arg)
    except Exception as e:  # network errors are results too
        return {"status": "error", "error": repr(e)[:200]}


def main():
    out = {
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hf_models": {k: {"repo": v, **safe(hf_model, v)} for k, v in HF_MODELS.items()},
        "github": {k: {"repo": v, **safe(gh_repo, v)} for k, v in GITHUB_REPOS.items()},
        "urls": {k: {"url": v, **safe(url, v)} for k, v in URLS.items()},
        "official_release": safe(lambda _: official_release(), None),
        "needs_user": {
            "gemini_2_5_pro": "needs the user's API key; availability unchecked",
        },
    }
    path = pathlib.Path(__file__).resolve().parents[1] / "results" / "access.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    bad = [k for sec in ("hf_models", "github", "urls") for k, v in out[sec].items() if v["status"] not in ("ok", "gated")]
    print("NOT OK:", bad or "none", file=sys.stderr)


if __name__ == "__main__":
    main()
