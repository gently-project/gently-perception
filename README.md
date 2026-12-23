# gently-perception

VLM-based perception harness for microscopy stage classification.

Two-layer architecture: a **harness** (pip-installable library) provides fixed infrastructure, and **experiments** use the harness to explore different perception strategies organized by the dimension of the optimization landscape they vary (prompt, representation, tools).

## Usage

### From gently (production)

```python
from gently_perception import Perceiver

perceiver = Perceiver()  # self-contained: loads its own examples and default strategy

result = await perceiver(embryo_id, timepoint, image_b64, timestamp)
result.stage      # "pretzel"
result.reasoning  # "dense coiled mass filling eggshell"
```

### Asking it to investigate

`AgenticPerceiver` is a `Perceiver` with the same call and result. The model is first
shown what the single-shot reading is shown; it may answer, or call image-analysis
tools (`gently_perception/analysis.py`) that compute from the volume and the
embryo's earlier timepoints, and answer when it has the evidence.

```python
from gently_perception import AgenticPerceiver

perceiver = AgenticPerceiver(model="claude-opus-5-6", max_looks=4)

result = await perceiver(embryo_id, timepoint, image_b64, timestamp, volume=volume)
result.stage, result.confidence, result.evidence   # as before, plus what it rests on
result.looks                                       # each tool call: input, why, what it saw
result.trace                                       # calls, tokens, cost_usd, latency_s

why = await perceiver.diagnose(embryo_id)          # a blank frame: object_dim, drifted_out (+ direction),
why.answer, why.details["action"]                  # hatched_away, never_there, acquisition_failure
await perceiver.ask(embryo_id, "Is the embryo cut off at the top of the stack?")
```

Pass `volume` (Z, Y, X): without it the tools work on the rendered image only, with no
z and no camera counts. A stage reading of `no_object` is diagnosed and the diagnosis
is attached as `result.details["diagnosis"]`. `max_looks=0` is the single-shot reading.
Measured in `experiments/tools/agentic_eval.py`; results in `data/results/agentic/`.

### Several tasks per volume

`gently_perception/tasks.py` is how a harness asks more than one thing of each volume and
gets the same record back for each. The tasks are the `Task`s registered in
`harness/tasks/`; each is read by what the library already had (`Perceiver`, a detector, a
`SignalSpec`, `AgenticPerceiver`), so nothing about how a task reads changes by asking it here.

```python
from gently_perception import tasks

tasks.available()   # TaskInfo: name, label, description, levels, source, cost, onset, threshold, debounce, action

runner = tasks.Runner(model="claude-opus-5-6", client=anthropic.AsyncAnthropic())   # one per run
runner.add_task("cut_off", "Is the embryo cut off at the edge of the field?", choices=["yes", "no"])

readings = await runner.read_all(["stage", "dopaminergic", "blank", "cut_off"], embryo_id, timepoint,
                                 volume=volume, image_b64=projection, timestamp=acquired_at)
for r in readings:
    store(r.to_dict())                      # plain JSON
    if r.fired:                             # an onset signal crossed its threshold for `debounce` readings
        consider(r.action)                  # {"kind": "set_cadence", "interval_s": 60, ...}: data, never executed here

save(runner.state())                        # a plain dict; runner.restore(state) on resume
```

| Task | Read by | Answer |
|---|---|---|
| `stage` | `Perceiver` (the default hybrid reading, with the embryo's session) | a stage, or `no_object` |
| `dopaminergic` | `DopaminergicSignalDetector` by default; its `SignalSpec` with `Runner(use_spec={"dopaminergic"})` | `none` … `saturating` (the detector may also say `uncertain`); fires at `weak` held for 2 readings |
| `blank` | `BlankImageDetector`: a numerical check, then one call | `valid` or `blank` |
| `blank_cause` | `AgenticPerceiver.diagnose` | one of six causes, with `details["action"]` |
| a custom task | `AgenticPerceiver.ask`, from `runner.add_task(name, words, choices=...)`; `runner.drop_task(name)` | one of `choices`, or free text |

A **`Reading`** is one task's reading of one embryo at one timepoint:

- `task`, `embryo_id`, `timepoint`, `timestamp`, `question` (the task's label, or a custom task's words).
- `status`: `ok`, `failed`, `refused`, or `skipped`. Only an `ok` reading has an `answer`. Where a reader
  would have fallen back to a default (the stage reader's `early` on an unparseable reply, the
  detector's `UNCERTAIN` on a refusal), the reading is `failed` or `refused` with `error` set, and it
  enters neither the embryo's stage history nor a signal's debounce.
- `answer` is what the task stands by; `raw_answer` is what the reader said of this frame. They are the
  same today except in case (`medium` / `MEDIUM`): no registered task decodes its series yet, and one
  that does keeps the undecoded reading in `raw_answer`.
- `reasoning`, `evidence`, `details` (a detector's findings, an investigation's extras), `looks`.
- `trace`: `model`, `calls`, token counts, `cost_usd`, `latency_s`, `stop_reason`.
- `stated_confidence`: the model's own figure where the reader returned one. Kept for audit; nothing
  here decides on it.
- `stable_for`: consecutive `ok` readings with this answer, this one included.
- Onset signals only: `fired` (true on the one reading where threshold and debounce are crossed),
  `action` (the task's declared `on_detect`, set when it fires), `armed` (whether the task's
  `ArmingPolicy` holds). Arming is reported, not enforced: every task asked for is read, as the
  detector always was. `Runner(honor_arming=True)` leaves an unarmed signal unread (`skipped`) except on
  its sentinel frames.

One task's failure is its own `failed` reading; the others return. Ask a task once per timepoint: each
reading advances its debounce and `stable_for`. `source` on a task says which image to hand in
(`"volume"`, or `"brightfield"` for a reader of the brightfield image, passed as `image_b64`).
`Runner(models={"blank": "claude-haiku-5-5"})` names a different model for one task.

**Adding a task.** An onset signal is a `SignalSpec` (see `harness/tasks/README.md`): write it, register
it in `harness/tasks/__init__.py:get_tasks()`, and `Runner` reads it with no further code. Any other
task is declared in `harness/tasks/runtime.py` (name, label, description, levels, source, cost) and
given a reader in `Runner._read`. `scripts/tasks_smoke.py` runs four tasks live, by hand.

### Standalone (benchmarks)

```bash
pip install -e .
python setup_data.py           # download volumes from HuggingFace (~35 GB)
cd experiments
python run.py --variant hybrid --stages pretzel 2fold 1.5fold --force
```

## Version

`gently_perception/_version.py` holds the one literal, `__version__ = "0.1"`. Work lands on `development`. A release is the pull request that changes that line: merged to `development` it is build `0.2.0`, and when `main` is moved up to it `.github/workflows/release.yml` tags it `v0.2.0`. Everything that lands on `development` after it is `0.2.1`, `0.2.2`, … with nobody writing the number:

```python
import gently_perception as gp

gp.build_id()      # "0.1.12", or "0.1.12+local" on a branch or with uncommitted edits
gp.build_commit()  # "a15d26ed"
gp.build_date()    # when that commit was made
```

Outside a full git checkout (a wheel, a shallow clone) `build_id()` is the bare `0.1`. The scheme is gently's.

## Results

The best prompt experiment (hybrid) achieves **83.2%** exact accuracy on hard stages. See [experiments/prompt/README.md](experiments/prompt/README.md) for the full results table, variant descriptions, and key findings.

## Architecture

```
gently-perception/
|
+-- gently_perception/          THE HARNESS (pip install, fixed infrastructure)
|   |-- perceiver.py            Perceiver + Session + Observation
|   |-- tasks.py                Runner + Reading: several tasks per volume
|   |-- api.py                  call_claude, parsing, content builders
|   |-- temporal.py             analyze_temporal() pure function
|   |-- examples.py             load reference images from package data
|   |-- organism.py             OrganismConfig + C. elegans defaults
|   +-- types.py                PerceptionOutput(stage, reasoning)
|
+-- experiments/                AUTORESEARCH WORKSPACE (organized by dimension)
|   |-- CLAUDE.md               agent instructions
|   |-- program.md              experiment history & findings
|   |-- run.py                  benchmark runner
|   |
|   |-- prompt/                 dimension 1: prompt ablation (15 variants)
|   |   |-- hybrid.py           83.2% - stage-adaptive prompt switching
|   |   |-- temporal.py         81.0% - temporal anchoring
|   |   |-- scientific.py       82.6% - eggshell fill fraction
|   |   +-- ...
|   |
|   |-- representation/         dimension 2: volume-to-image (future)
|   +-- tools/                  dimension 5: agentic workflows (future)
|
+-- benchmark/                  FIXED evaluation infrastructure
|   |-- testset.py              volume loading, 3-view projections
|   |-- ground_truth.py         stage transition annotations
|   +-- metrics.py              accuracy, confusion matrix
|
+-- data/
    |-- examples/               reference images per stage (ships with package)
    |-- volumes/                3D light-sheet data (downloaded)
    |-- ground_truth/           stage annotations
    +-- results/                experiment outputs
```

## Adding a New Experiment

1. Create `experiments/prompt/my_experiment.py`:
   ```python
   from gently_perception.api import call_claude, build_reference_content, response_to_output

   MY_PROMPT = "..."

   async def perceive_my_experiment(image_b64, references, history, timepoint, **kw):
       content = build_reference_content(references)
       content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}})
       raw = await call_claude(system=MY_PROMPT, content=content)
       return response_to_output(raw)
   ```
2. Run: `cd experiments && python run.py --variant my_experiment --stages pretzel 2fold 1.5fold --force`

See `experiments/program.md` for detailed experiment history and promising directions.

## Related

- [gently](https://github.com/pskeshu/gently) — the microscopy agent framework
- [benchmark dataset](https://huggingface.co/datasets/pskeshu/gently-perception-benchmark) — volumes, ground truth, paper
- [autoresearch](https://github.com/karpathy/autoresearch) — inspiration for this framework pattern
