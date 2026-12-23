# harness/tasks/ — multi-task perception

A **Task** is one perception objective (stage classification, signal onset,
anomaly detection). v1 ships a single onset task (`dopaminergic`) and the
machinery to add more by writing a ~30-line `SignalSpec`.

## Running the dopaminergic eval

```bash
# 0. One-time environment
pip install -e . && pip install -r requirements.txt scikit-image pytest
export ANTHROPIC_API_KEY=...
hf auth login                    # SLS762 dataset is gated

# 1. Pull the dataset (writes data/sls762/)
python setup_data.py --dataset sls762

# 2. Fill in ground-truth onset timepoints from the dataset README
$EDITOR data/ground_truth/onset/sls762.json

# 3. Smoke run: 5 frames per embryo, embryos 3-6 only
python -m harness eval-task --task dopaminergic --limit 5

# 4. Full run, 3 seeds
python -m harness eval-task --task dopaminergic --n-runs 3

# 5. Inspect a frame's perceiver/classifier transcript
python -m harness view runs/task-dopaminergic/.../seed0/events.jsonl --frame embryo_3/T042
```

Output lands in `runs/task-dopaminergic/{model}/{ts}/seedN/events.jsonl` with a
`summary.json` reporting `miss_rate`, `mean_latency_frames`, `fp_rate`, and
`tokens` per seed.

## Adding a new onset detector

```python
# harness/tasks/onset/my_signal.py
from harness.core.types_v2 import ArmingPolicy, Intensity, RenderSpec, SetCadence, SignalSpec
from harness.tasks._base import make_onset_task

SPEC = SignalSpec(
    name="my_signal",
    describe_prompt="...",
    rubric={Intensity.NONE: "...", Intensity.WEAK: "...", ...},
    threshold=Intensity.MEDIUM,
    render=RenderSpec("single_view_fixed"),
    arming=ArmingPolicy(predicate=lambda s: ..., latch=True, sentinel_every=10),
    on_detect=SetCadence(interval_s=60, reason="my_signal onset"),
)
TASK = make_onset_task(SPEC)
DATASET = "my_dataset"   # key in harness/io/datasets.py
```

Then register it in `harness/tasks/__init__.py:get_tasks()` and add the dataset
in `harness/io/datasets.py`.

## Reading tasks at runtime

`gently_perception.tasks.Runner` reads every task registered here for a live run: several per
volume, one `Reading` each, with debounce and arming held per embryo. It is documented in the
repository README ("Several tasks per volume"). A task registered in `get_tasks()` with a
`SignalSpec` is readable there with no further code.

The dopaminergic task has two readers. The runtime default is
`gently_perception.detectors.DopaminergicSignalDetector`, which is what gently has run; the
`SignalSpec` here is read with `Runner(use_spec={"dopaminergic"})`. They are not the same reading:

| | Detector (runtime default) | `SignalSpec` (this eval) |
|---|---|---|
| Describe prompt | `_PERCEIVER_PROMPT` | `EVAL_DESCRIBE_PROMPT`: no burst clause, no "then a further-brighter blob", a shorter hatching sentence |
| Classify | one prompt, JSON reply: `intensity_level` (with `UNCERTAIN`), `structure_quality`, `has_hatched` | rubric in the system prompt, strict `classify_intensity` tool: five levels, no `UNCERTAIN` |
| Render | XY max projection, `(counts - 100) / 4` clipped to 8 bits, PNG; dark/flat correction when calibrated | `single_view_fixed`, `lo=120 hi=800`, JPEG |

Both describe prompts live in `gently_perception/detectors/dopaminergic_signal.py`. Which reading
is better has not been measured against the other.

## Invariants

- `grep -r ground_truth harness/core harness/tools harness/solvers harness/tasks` → empty
- `TaskInput` is frozen; `own_history` is an immutable tuple of this task's own
  observations. No GT field.
- Perceiver/classifier parse failures raise `ModelOutputError` — never coerced
  to `Intensity.NONE`.

## Not yet implemented (v2)

- `harness/routers/` — `always_on`, `gated`, `shared_perceiver`
- Stage classification scored as a `Task` — `harness/tasks/runtime.py` declares `stage`,
  `blank` and `blank_cause` so the registry lists them, but they are read only by the runtime
- `harness/core/policy.py` — observations → microscope actions
- Router scoring (`tokens_per_frame` × `miss_rate` Pareto)
