"""Fetch the fixed benchmark subset the agentic evaluation runs on.

The full benchmark is ~35 GB; this pulls only the frames in ``SUBSET`` from the
HuggingFace dataset and stores each as ``<out>/<embryo>/T####.npz`` (uint16,
(Z, Y, X)), where #### is the frame's index in that embryo's full series — the
same timepoint numbering the ground truth uses.

    python experiments/tools/fetch_subset.py --out /var/tmp/gp-data/volumes
"""
from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

HF = "https://huggingface.co"
REPO = "gently-project/gently-perception-benchmark"
GT_DIR = Path(__file__).resolve().parents[2] / "data" / "ground_truth"


def transitions() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for name in ("59799c78.json", "2cfd8f4e.json"):
        out.update(json.loads((GT_DIR / name).read_text())["transitions"])
    return out


def subset() -> dict[str, list[int]]:
    """Every 2nd frame across bean -> early pretzel and around the hatch.

    Weighted to the hard pairs on purpose: the ~350 min of "early" that
    dominate the full benchmark are left out. embryo_2 is left out because the
    reference examples were cut from it; embryo_5 contributes only its last
    frames, the late-pretzel run that PR #11 found misread as hatching.
    """
    gt = transitions()
    frames: dict[str, list[int]] = {}
    for e in ("embryo_1", "embryo_3", "embryo_4", "embryo_6", "embryo_7"):
        t = gt[e]
        frames[e] = list(range(t["bean"] - 4, t["pretzel"] + 7, 2)) + list(
            range(t["hatched"] - 12, t["hatched"] + 3, 2)
        )
    frames["embryo_5"] = list(range(150, 177, 2))
    return frames


# Frames after the hatch, for the blank-frame diagnosis set (hatched_away).
DIAGNOSIS_EXTRA = {e: [4, 6, 8, 12] for e in ("embryo_1", "embryo_3", "embryo_6")}


def _listing(embryo: str) -> list[str]:
    url = f"{HF}/api/datasets/{REPO}/tree/main/data/volumes/{embryo}?limit=1000"
    paths: list[str] = []
    while url:
        with urllib.request.urlopen(url) as r:
            paths += [f["path"] for f in json.load(r) if f["path"].endswith(".tif")]
            m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
        url = m.group(1) if m else ""
    return sorted(paths)  # the filename timestamp sorts chronologically


def _fetch(path: str, dest: Path) -> None:
    if dest.exists():
        return
    with urllib.request.urlopen(f"{HF}/datasets/{REPO}/resolve/main/{path}") as r:
        vol = np.squeeze(tifffile.imread(io.BytesIO(r.read())))
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, np.clip(vol, 0, 65535).astype(np.uint16))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    gt = transitions()
    wanted = subset()
    for e, offs in DIAGNOSIS_EXTRA.items():
        wanted[e] = sorted(set(wanted[e]) | {gt[e]["hatched"] + o for o in offs})
    jobs = []
    for e, tps in wanted.items():
        paths = _listing(e)
        jobs += [(paths[t], args.out / e / f"T{t:04d}.npz") for t in tps if t < len(paths)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: _fetch(*j), jobs))
    print(f"{len(jobs)} volumes in {args.out}")


if __name__ == "__main__":
    main()
