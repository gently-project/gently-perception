"""Live smoke test of gently_perception.tasks, run by hand (it spends about $0.30).

    python scripts/tasks_smoke.py [--model claude-opus-5-6] [--stage comma]

Reads `stage` and a custom question on a bundled reference image, and `blank`
and `dopaminergic` on a synthetic volume, at once; prints each reading and the
total cost.
"""
import argparse
import asyncio
import base64
import json
from pathlib import Path

import anthropic
import numpy as np

from gently_perception import tasks


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=tasks.DEFAULT_MODEL)
    p.add_argument("--stage", default="comma", help="which reference image to read")
    args = p.parse_args()

    image = sorted((Path(__file__).parent.parent / "data" / "examples" / args.stage).glob("*.jp*g"))[-1]
    rng = np.random.default_rng(0)
    volume = rng.normal(110, 4, (20, 256, 256))
    z, y, x = np.mgrid[:20, :256, :256]
    volume[((x - 128) / 60) ** 2 + ((y - 128) / 38) ** 2 + ((z - 10) / 8) ** 2 < 1] += 25  # a dim body
    for cx, cy in ((110, 120), (140, 135)):
        volume[(x - cx) ** 2 + (y - cy) ** 2 + (z - 10) ** 2 < 9] += 900  # two puncta

    runner = tasks.Runner(model=args.model, client=anthropic.AsyncAnthropic())
    runner.add_task("folded", "Has the embryo begun to fold back on itself?", choices=["yes", "no", "cannot tell"])
    readings = await runner.read_all(
        ["stage", "folded", "blank", "dopaminergic"], "smoke", 0,
        volume=volume.clip(0, 65535).astype(np.uint16), image_b64=base64.b64encode(image.read_bytes()).decode(),
    )
    for r in readings:
        print(json.dumps(r.to_dict(), indent=2)[:1500], "\n")
    print(f"image: {image}")
    for r in readings:
        print(f"{r.task:14} {r.status:8} {r.answer!s:12} ${r.trace.get('cost_usd') or 0:.4f}  {r.trace.get('latency_s')}s")
    print(f"total ${sum(r.trace.get('cost_usd') or 0 for r in readings):.4f}")
    json.dumps(runner.state())


if __name__ == "__main__":
    asyncio.run(main())
