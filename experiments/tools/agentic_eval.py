"""Measure the agentic perceiver: stage accuracy against single-shot, and blank-frame diagnosis.

    python experiments/tools/fetch_subset.py --out /var/tmp/gp-data/volumes
    python experiments/tools/agentic_eval.py stage --volumes /var/tmp/gp-data/volumes --out runs/stage.jsonl
    python experiments/tools/agentic_eval.py blank --volumes /var/tmp/gp-data/volumes --out runs/blank.jsonl
    python experiments/tools/agentic_eval.py report runs/stage.jsonl runs/blank.jsonl

`stage` runs two arms on the same frames and model: AgenticPerceiver with
max_looks=0 (the single-shot hybrid reading) and with looks. Each arm keeps its
own per-embryo history, as the perceiver does in a run.

`blank` builds cases from real volumes (an embryo shifted out of the field over
its last frames, scaled down into the noise, an empty field, a real hatch, a
dead or saturated frame) and asks the perceiver to diagnose the last frame.
The existing BlankImageDetector answers the same frames yes/no.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.testset import _create_three_view_image as render  # noqa: E402
from experiments.tools.fetch_subset import subset, transitions  # noqa: E402
from gently_perception.analysis import Frame, main_object  # noqa: E402
from gently_perception.api import STAGES  # noqa: E402
from gently_perception.investigator import AgenticPerceiver  # noqa: E402
from gently_perception.perceiver import Observation, Session  # noqa: E402

GT = transitions()


def truth(embryo: str, t: int) -> str:
    return max((s for s in STAGES if GT[embryo].get(s, 1 << 30) <= t), key=STAGES.index)


def load(volumes: Path, embryo: str, t: int) -> np.ndarray:
    return np.load(volumes / embryo / f"T{t:04d}.npz")["arr_0"]


def record(result) -> dict:
    return {
        "pred": result.answer, "confidence": result.confidence, "reasoning": result.reasoning,
        "evidence": result.evidence, "details": result.details,
        "looks": [{k: v for k, v in look.items() if k != "image_shape"} for look in result.looks],
        "trace": result.trace,
    }


# --- Stage -------------------------------------------------------------------


async def run_stage(args) -> None:
    out = args.out.open("a")

    async def one_embryo(arm: str, embryo: str, tps: list[int]) -> None:
        perceiver = AgenticPerceiver(model=args.model, effort=args.effort, max_looks=0 if arm == "baseline" else args.max_looks, diagnose_blank=False)
        for t in tps:
            vol = load(args.volumes, embryo, t)
            row = {"task": "stage", "arm": arm, "embryo": embryo, "t": t, "truth": truth(embryo, t)}
            try:
                row.update(record(await perceiver(embryo, t, render(vol), datetime.now(), volume=vol)))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(arm, embryo, t, row["truth"], row.get("pred"), row.get("trace", {}).get("tools"), flush=True)

    frames = {e: tps for e, tps in subset().items() if not args.embryos or e in args.embryos}
    await asyncio.gather(*(one_embryo(arm, e, tps) for arm in args.arms for e, tps in frames.items()))


# --- Blank-frame cases ---------------------------------------------------------


def shifted(vol: np.ndarray, empty: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """`vol` moved by (dx, dy) pixels; what it vacates is the real empty field."""
    out = empty.copy()
    _, h, w = vol.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    if abs(dx) < w and abs(dy) < h:
        out[:, yd, xd] = vol[:, ys, xs]
    return out


def dimmed(vol: np.ndarray, empty: np.ndarray, factor: float) -> np.ndarray:
    """The embryo's signal scaled by `factor`, on a real empty field's background and noise."""
    signal = (vol.astype(np.float32) - np.median(vol)) * factor
    # Counts are integers: round at random so a fraction of a count survives on average.
    dither = np.random.default_rng(0).random(vol.shape, dtype=np.float32)
    return np.clip(np.floor(empty + signal + dither), 0, 65535).astype(np.uint16)


def blank_cases(volumes: Path) -> list[dict]:
    """Each case: truth, direction, and `frames()` -> [(timepoint, volume, stage read at the time)].

    `frames` is a function so that a case's volumes are loaded when it runs and
    dropped when it is done, not all held at once.
    """
    cases: list[dict] = []

    def series(e: str, phase: str) -> list[tuple[int, np.ndarray, str]]:
        h = GT[e]["hatched"]
        if phase == "late":
            tps = list(range(h - 12, h - 1, 2))
        else:  # six frames from the start of 2fold; the subset holds every 2nd frame
            tps = [t + (t - GT[e]["bean"]) % 2 for t in (GT[e]["2fold"] + 2 * i for i in range(6))]
        return [(t, load(volumes, e, t), truth(e, t)) for t in tps]

    def empty(e: str, i: int = 4) -> np.ndarray:
        """The same field after the worm has gone: real background, noise and debris."""
        return load(volumes, e, GT[e]["hatched"] + (2, 4, 6, 8, 12)[i % 5])

    def add(name, truth_, frames, direction="none"):
        cases.append({"case": name, "truth": truth_, "direction": direction, "frames": frames})

    def drift(e, phase, direction):
        def frames():
            real = series(e, phase)
            _, h, w = real[0][1].shape
            f = Frame.from_volume(0, real[-1][1])
            o = main_object(f)
            cx, cy = o["x"] / f.um_per_px * (w / f.xy.shape[1]), o["y"] / f.um_per_px * (h / f.xy.shape[0])
            full = {"right": (w - cx + 260, 0), "left": (-(cx + 260), 0), "down": (0, h - cy + 160), "up": (0, -(cy + 160))}[direction]
            return [(t, shifted(vol, empty(e, i), int(full[0] * frac), int(full[1] * frac)) if frac else vol, stage if frac < 1 else None)
                    for i, ((t, vol, stage), frac) in enumerate(zip(real, (0, 0.15, 0.35, 0.6, 0.8, 1.0)))]

        add(f"drift_{direction}_{e}_{phase}", "drifted_out", frames, direction)

    def dim(e, phase, factors):
        def frames():
            return [(t, vol if f == 1 else dimmed(vol, empty(e, i), f), stage if f > 0.3 else None)
                    for i, ((t, vol, stage), f) in enumerate(zip(series(e, phase), factors))]

        add(f"dim_{e}_{phase}_{'gradual' if factors[2] < 1 else 'abrupt'}", "object_dim", frames)

    def failure(e, kind):
        def frames():
            real = series(e, "fold")
            shape = real[0][1].shape
            bad = {
                "saturated": lambda: np.full(shape, 65535, np.uint16),
                "zeros": lambda: np.zeros(shape, np.uint16),
                # No light and no camera pattern: white noise at a level the camera never showed.
                "noise": lambda: np.clip(np.random.default_rng(0).normal(60, 2, shape), 0, 65535).astype(np.uint16),
            }[kind]()
            return real[:-1] + [(real[-1][0], bad, None)]

        add(f"failure_{kind}_{e}", "acquisition_failure", frames)

    drift("embryo_1", "fold", "right")
    drift("embryo_3", "fold", "left")
    drift("embryo_6", "fold", "up")
    drift("embryo_1", "fold", "down")
    drift("embryo_3", "late", "left")  # at late pretzel: must not be read as a hatch
    dim("embryo_1", "fold", (1, 1, 0.6, 0.4, 0.25, 0.15))
    dim("embryo_3", "fold", (1, 1, 1, 1, 1, 0.15))
    dim("embryo_6", "fold", (1, 1, 1, 1, 1, 0.12))
    dim("embryo_6", "late", (1, 1, 1, 1, 1, 0.15))
    for e in ("embryo_1", "embryo_3"):
        add(f"never_{e}", "never_there", lambda e=e: [(i, empty(e, i), None) for i in range(5)])
    for e in ("embryo_1", "embryo_3", "embryo_6"):
        add(f"hatched_{e}", "hatched_away", lambda e=e: series(e, "late") + [(GT[e]["hatched"] + 2, empty(e, 0), None)])
        add(f"present_{e}", "object_present", lambda e=e: series(e, "fold"))
    for e, kind in (("embryo_1", "saturated"), ("embryo_3", "zeros"), ("embryo_6", "noise")):
        failure(e, kind)
    return cases


async def run_blank(args) -> None:
    import anthropic

    from gently_perception.detectors import BlankImageDetector

    cases = [c for c in blank_cases(args.volumes) if not args.cases or any(k in c["case"] for k in args.cases)]
    done = {json.loads(line)["case"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    cases = [c for c in cases if c["case"] not in done]
    detector = BlankImageDetector(claude_client=anthropic.Anthropic())  # as shipped: its own default model
    out = args.out.open("a")

    async def one(case: dict) -> None:
        perceiver = AgenticPerceiver(model=args.model, effort=args.effort, max_looks=args.max_looks)
        eid = case["case"]
        session = perceiver.sessions.setdefault(eid, Session(eid))
        frames = case["frames"]()
        for t, vol, stage in frames:
            perceiver.observe(eid, t, render(vol), vol)
            if stage:  # the stage the perceiver read when that frame was taken (here: ground truth)
                session.observations.append(Observation(t, datetime.now(), stage, ""))
        t, vol, _ = frames[-1]
        del frames
        row = {"task": "blank", "case": eid, "truth": case["truth"], "direction": case["direction"]}
        try:
            row.update(record(await perceiver.diagnose(eid)))
            det = await detector.run(vol, {"embryo_id": eid, "timepoint": t})
            row["detector"] = {"is_blank": det.findings.get("is_blank"), "reasoning": det.reasoning, "error": det.error}
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(eid, case["truth"], "->", row.get("pred"), row.get("details"), row.get("trace", {}).get("tools"), row.get("detector"), flush=True)

    sem = asyncio.Semaphore(2)  # a case holds six volumes while it is built

    async def bounded(case):
        async with sem:
            await one(case)

    await asyncio.gather(*(bounded(c) for c in cases))


# --- Report ------------------------------------------------------------------


def _acc(rows) -> str:
    return f"{sum(r['pred'] == r['truth'] for r in rows) / len(rows):.1%} ({len(rows)})" if rows else "-"


def report(paths: list[Path]) -> None:
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines()]
    stage = [r for r in rows if r["task"] == "stage" and "pred" in r]
    blank = [r for r in rows if r["task"] == "blank" and "pred" in r]
    print(f"errors: {sum('error' in r for r in rows)}")

    if stage:
        arms = sorted({r["arm"] for r in stage}, key=["baseline", "agentic"].index)
        late = lambda r: r["embryo"] == "embryo_5" or r["t"] >= GT[r["embryo"]].get("hatched", 1 << 30) - 12  # noqa: E731
        groups = {
            "overall": lambda r: True,
            "comma/1.5fold/2fold": lambda r: r["truth"] in ("comma", "1.5fold", "2fold") and not late(r),
            "late pretzel vs hatch": late,
            **{s: (lambda r, s=s: r["truth"] == s) for s in STAGES if any(r["truth"] == s for r in stage)},
        }
        print("\n| | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms))
        for name, keep in groups.items():
            print(f"| {name} | " + " | ".join(_acc([r for r in stage if r["arm"] == a and keep(r)]) for a in arms) + " |")
        mean = lambda a, k: np.mean([r["trace"][k] for r in stage if r["arm"] == a])  # noqa: E731
        for label, key, fmt in (("calls / frame", "calls", ".2f"), ("looks / frame", "looks", ".2f"), ("output tokens / frame", "output_tokens", ".0f"),
                                ("cost / frame ($)", "cost_usd", ".4f"), ("latency / frame (s)", "latency_s", ".1f")):
            print(f"| {label} | " + " | ".join(format(mean(a, key), fmt) for a in arms) + " |")
        print("total cost: " + ", ".join(f"{a} ${sum(r['trace']['cost_usd'] for r in stage if r['arm'] == a):.2f}" for a in arms))

        ag = [r for r in stage if r["arm"] == "agentic"]
        if ag:
            looked = [r for r in ag if r["trace"]["looks"]]
            print(f"\nagentic looked on {len(looked)}/{len(ag)} frames ({len(looked) / len(ag):.0%}); tools: {dict(Counter(t for r in looked for t in r['trace']['tools']))}")
            print(f"accuracy where it looked {_acc(looked)}, where it did not {_acc([r for r in ag if not r['trace']['looks']])}")
            print("looked, by true stage: " + str(dict(Counter(r["truth"] for r in looked))))
            change = Counter()
            for r in looked:
                first = r["details"].get("first_reading")
                kind = "kept" if first == r["pred"] else "changed"
                change[f"{kind}, {'right' if r['pred'] == r['truth'] else ('was right, now wrong' if first == r['truth'] else 'wrong')}"] += 1
            print("after looking (first reading -> answer): " + str(dict(change)))
            base = {(r["embryo"], r["t"]): r for r in stage if r["arm"] == "baseline"}
            pair = Counter()
            for r in ag:
                b = base.get((r["embryo"], r["t"]))
                if b:
                    pair[(b["pred"] == b["truth"], r["pred"] == r["truth"], bool(r["trace"]["looks"]))] += 1
            print("paired (baseline right, agentic right, looked): " + str({str(k): v for k, v in sorted(pair.items())}))
            for a in arms:
                conf = Counter((r["truth"], r["pred"]) for r in stage if r["arm"] == a and r["pred"] != r["truth"])
                print(f"{a} confusions (truth -> pred): " + ", ".join(f"{t}->{p} {n}" for (t, p), n in conf.most_common(8)))

    if blank:
        print(f"\nblank-frame diagnosis: cause right {_acc(blank)}")
        by = defaultdict(list)
        for r in blank:
            by[r["truth"]].append(r)
        for cause, rs in by.items():
            print(f"  {cause}: {_acc(rs)}  answers: {dict(Counter(r['pred'] for r in rs))}")
        drift = [r for r in blank if r["truth"] == "drifted_out"]
        print(f"  drift direction right: {sum(r['details'].get('direction') == r['direction'] for r in drift)}/{len(drift)}")
        det = [r for r in blank if r.get("detector") and r["detector"]["is_blank"] is not None]
        ok = sum(r["detector"]["is_blank"] == (r["truth"] != "object_present") for r in det)
        print(f"  BlankImageDetector, blank yes/no (anything but object_present counts as blank): {ok}/{len(det)}; "
              f"called blank: {dict(Counter(r['truth'] for r in det if r['detector']['is_blank']))}; called valid: {dict(Counter(r['truth'] for r in det if not r['detector']['is_blank']))}")
        t = [r["trace"] for r in blank]
        print(f"  looks / case {np.mean([x['looks'] for x in t]):.1f}, cost / case ${np.mean([x['cost_usd'] for x in t]):.3f}, "
              f"latency {np.mean([x['latency_s'] for x in t]):.0f} s, total ${sum(x['cost_usd'] for x in t):.2f}; tools: {dict(Counter(n for x in t for n in x['tools']))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage", "blank"):
        p = sub.add_parser(name)
        p.add_argument("--volumes", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--model", default="claude-opus-5-6")
        p.add_argument("--effort", default="medium")
        p.add_argument("--max-looks", type=int, default=4 if name == "stage" else 6)
    sub.choices["stage"].add_argument("--arms", nargs="+", default=["baseline", "agentic"])
    sub.choices["stage"].add_argument("--embryos", nargs="*")
    sub.choices["blank"].add_argument("--cases", nargs="*")
    sub.add_parser("report").add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args()
    if args.cmd == "report":
        report(args.paths)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        asyncio.run(run_stage(args) if args.cmd == "stage" else run_blank(args))


if __name__ == "__main__":
    main()
