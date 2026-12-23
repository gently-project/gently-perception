"""Several questions about one volume, one record shape back.

A harness that images an embryo every few minutes asks more than one thing of
each volume: its stage, whether a reporter has come on, whether the frame is
blank, and whatever a person adds in plain words while the run is going.
``Runner`` reads any of them and returns a ``Reading`` for each::

    from gently_perception import tasks

    tasks.available()                       # what can be asked, and what each costs
    runner = tasks.Runner(model="claude-opus-5-6", client=anthropic.AsyncAnthropic())
    runner.add_task("cut_off", "Is the embryo cut off at the edge of the field?", choices=["yes", "no"])
    readings = await runner.read_all(["stage", "dopaminergic", "cut_off"], embryo_id, timepoint,
                                     volume=volume, image_b64=projection)

The tasks are the ``Task``s registered in ``harness.tasks`` (``Task``,
``SignalSpec``, ``ArmingPolicy`` are the harness's). Each is read by what the
library already had: ``stage`` by ``Perceiver``, an onset signal by its
detector or its ``SignalSpec``, ``blank`` by ``BlankImageDetector``,
``blank_cause`` and custom questions by ``AgenticPerceiver``. No prompt, render
or decision rule lives here.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from harness.core.types_v2 import FrameState, Intensity, Stage, Task, TaskInput
from harness.tasks import get_tasks

from . import api
from .api import DEFAULT_MODEL
from .investigator import BLANK, OPEN_SYSTEM, AgenticPerceiver, Investigation, Question, _cost
from .perceiver import Perceiver, Session

logger = logging.getLogger(__name__)

# An onset task whose runtime reader is a detector rather than its SignalSpec.
# The detector is what gently has run so far, so it stays the default.
DETECTORS = {"dopaminergic": "dopaminergic_signal"}

# Stop reasons whose content is not an answer.
_NO_ANSWER = ("max_tokens", "schema_enforcement_failed")
_USAGE = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


@dataclass(frozen=True)
class TaskInfo:
    """What a harness is shown about a task before it asks it."""

    name: str
    label: str
    description: str
    levels: tuple[str, ...] | None  # ordered answer levels, or the choices; None: free text
    source: str  # "volume" | "brightfield": which image of the embryo to hand in
    cost: str  # "low" | "medium" | "high"
    onset: bool = False  # an onset signal: it fires once, at threshold held for debounce readings
    threshold: str | None = None
    debounce: int | None = None
    action: dict[str, Any] | None = None  # what the task declares should follow its firing
    custom: bool = False  # added to one Runner at runtime

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reading:
    """One task's reading of one embryo at one timepoint. The same for every task."""

    task: str
    embryo_id: str
    timepoint: int
    question: str = ""  # the task's label, or a custom task's words
    status: str = "ok"  # ok | failed | refused | skipped (not armed; only with honor_arming)
    answer: str | None = None  # what the task stands by; None unless status is ok
    raw_answer: str | None = None  # what the reader said of this frame, before any decoding over the series
    reasoning: str = ""
    evidence: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)  # a detector's findings, an investigation's extras
    looks: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)  # model, calls, tokens, cost_usd, latency_s, stop_reason
    stated_confidence: float | None = None  # the model's own figure, for audit; nothing here decides on it
    stable_for: int = 0  # consecutive ok readings with this answer, this one included
    fired: bool | None = None  # onset signals: threshold and debounce crossed at this reading
    armed: bool | None = None  # onset signals: whether the task's ArmingPolicy holds for this embryo
    action: dict[str, Any] | None = None  # set when fired: the task's declared action, as data, never executed
    error: str | None = None
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _info(task: Task) -> TaskInfo:
    spec = task.spec
    return TaskInfo(
        name=task.name,
        label=task.label or task.name,
        description=task.description,
        levels=task.levels or None,
        source=task.source,
        cost=task.cost,
        onset=spec is not None,
        threshold=spec.threshold.value if spec else None,
        debounce=spec.debounce if spec else None,
        action=asdict(spec.on_detect) if spec and spec.on_detect else None,
    )


def available() -> list[TaskInfo]:
    """Every registered task. A ``Runner`` adds its own custom ones to this."""
    return [_info(t) for t in get_tasks().values()]


class _Meter:
    """The run's client, counting what one reading spends on it."""

    def __init__(self, client: Any):
        self._client = client
        self.calls, self.stops = 0, []
        self.usage = dict.fromkeys(_USAGE, 0)
        self.messages = self

    async def create(self, **request: Any) -> Any:
        response = await self._client.messages.create(**request)
        self.calls += 1
        self.stops.append(getattr(response, "stop_reason", None))
        for key in _USAGE:
            self.usage[key] += getattr(getattr(response, "usage", None), key, 0) or 0
        return response


class Runner:
    """Reads tasks for the embryos of one run, and holds what the readers remember.

    Per embryo it keeps the stage reader's session, each signal's debounce and
    arming, each task's run of identical answers, and the investigator's
    frames. ``state()`` gives all but the frames as a plain dict; ``restore``
    takes it back, so a resumed run keeps its debounce and arming.

    ``models`` names a different model for one task (``{"blank": "claude-haiku-5-5"}``;
    ``"dopaminergic.classifier"`` for the detector's second call). ``use_spec``
    names onset tasks to read by their ``SignalSpec`` (the eval's describe and
    classify, with the spec's render) instead of their detector.
    ``honor_arming`` leaves a signal unread (``status="skipped"``) on a frame
    its ``ArmingPolicy`` neither arms nor samples; by default arming is reported
    and every task asked for is read, as the detector always was.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        client: Any = None,
        references: dict[str, list[str]] | None = None,
        models: dict[str, str] | None = None,
        perceiver: Perceiver | None = None,
        use_spec: Collection[str] = (),
        honor_arming: bool = False,
    ):
        self.model, self.models = model, dict(models or {})
        self._client = client
        self.use_spec, self.honor_arming = set(use_spec), honor_arming
        self.perceiver = perceiver or Perceiver(references=references)
        if isinstance(self.perceiver, AgenticPerceiver):
            self.investigator = self.perceiver
        else:
            self.investigator = AgenticPerceiver(model=model, client=client, references=self.perceiver.references)
            self.investigator.sessions = self.perceiver.sessions  # a question is shown the stages read so far
        self._custom: dict[str, dict[str, Any]] = {}
        self._signals: dict[str, dict[str, dict[str, Any]]] = {}  # embryo -> task -> streak, fired, armed, seen
        self._stable: dict[str, dict[str, dict[str, Any]]] = {}  # embryo -> task -> answer, n
        self._t0: dict[str, float] = {}  # embryo -> when its first volume was read

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self.investigator.client
        return self._client

    # --- What can be asked --------------------------------------------------

    def available(self) -> list[TaskInfo]:
        return available() + [self._custom_info(name) for name in self._custom]

    def add_task(
        self, name: str, question: str, *, choices: Sequence[str] | None = None, label: str | None = None, source: str = "volume"
    ) -> TaskInfo:
        """A task from plain words, answered by ``AgenticPerceiver.ask``. With ``choices`` the answer is one of them."""
        if name in get_tasks():
            raise ValueError(f"{name!r} is a registered task")
        if not question.strip():
            raise ValueError("a task needs a question")
        self._custom[name] = {"question": question, "choices": list(choices) if choices else None, "label": label or question, "source": source}
        return self._custom_info(name)

    def drop_task(self, name: str) -> None:
        """Take a custom task away, with what was remembered of its answers."""
        del self._custom[name]
        for per_embryo in self._stable.values():
            per_embryo.pop(name, None)

    def _custom_info(self, name: str) -> TaskInfo:
        c = self._custom[name]
        levels = tuple(c["choices"]) if c["choices"] else None
        return TaskInfo(name=name, label=c["label"], description=c["question"], levels=levels, source=c["source"], cost="high", custom=True)

    # --- State --------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """Everything a resumed run needs but the investigator's frames, as plain JSON."""
        return {
            "version": 1,
            "sessions": {eid: s.to_dict() for eid, s in self.perceiver.sessions.items()},
            "signals": {eid: {t: dict(s) for t, s in per.items()} for eid, per in self._signals.items()},
            "stable": {eid: {t: dict(s) for t, s in per.items()} for eid, per in self._stable.items()},
            "t0": dict(self._t0),
            "custom": {name: dict(c) for name, c in self._custom.items()},
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.perceiver.sessions.clear()  # in place: the investigator reads the same dict
        self.perceiver.sessions.update({eid: Session.from_dict(s) for eid, s in state.get("sessions", {}).items()})
        self._signals = {eid: {t: dict(s) for t, s in per.items()} for eid, per in state.get("signals", {}).items()}
        self._stable = {eid: {t: dict(s) for t, s in per.items()} for eid, per in state.get("stable", {}).items()}
        self._t0 = dict(state.get("t0", {}))
        self._custom = {name: dict(c) for name, c in state.get("custom", {}).items()}

    # --- Reading ------------------------------------------------------------

    async def read(
        self,
        task: str,
        embryo_id: str,
        timepoint: int,
        *,
        volume: Any = None,
        image_b64: str | None = None,
        timestamp: datetime | None = None,
        context: dict[str, Any] | None = None,
    ) -> Reading:
        """One task. See ``read_all``."""
        return (await self.read_all([task], embryo_id, timepoint, volume=volume, image_b64=image_b64, timestamp=timestamp, context=context))[0]

    async def read_all(
        self,
        tasks: Sequence[str],
        embryo_id: str,
        timepoint: int,
        *,
        volume: Any = None,
        image_b64: str | None = None,
        timestamp: datetime | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[Reading]:
        """Read several tasks on one volume at once: one ``Reading`` each, in the order asked.

        ``volume`` is (Z, Y, X); ``image_b64`` is the rendered projection the
        stage reader is shown (a brightfield task is handed its image the same
        way). The frame is taken in once and shared. A task that fails gives a
        ``failed`` reading and the others are unaffected. Ask a task once per
        timepoint: each reading advances its debounce and ``stable_for``.
        ``context`` goes to the detectors (``calibration``).
        """
        timestamp = timestamp or datetime.now()
        held: str | None = None
        try:
            # Off the event loop: taking a frame in projects the whole volume.
            await asyncio.to_thread(self.investigator.observe, embryo_id, timepoint, image_b64, volume)
        except Exception as e:  # no frame, or a volume of the wrong shape: every task says so
            held = f"{type(e).__name__}: {e}"
        self._t0.setdefault(embryo_id, timestamp.timestamp())
        return list(await asyncio.gather(*(self._read(name, embryo_id, timepoint, volume, image_b64, timestamp, context or {}, held) for name in tasks)))

    async def _read(self, name, embryo_id, timepoint, volume, image_b64, timestamp, context, held) -> Reading:
        r = Reading(task=name, embryo_id=embryo_id, timepoint=timepoint, timestamp=timestamp.isoformat())
        task = get_tasks().get(name)
        meter = _Meter(self.client)
        model = self.models.get(name, self.model)
        started = time.monotonic()
        invoked: str | None = "asked"  # why an onset signal is read on this frame
        try:
            if held:
                raise ValueError(held)
            if name in self._custom:
                c = self._custom[name]
                r.question = c["question"]
                question = Question(name=name, system=OPEN_SYSTEM, ask=c["question"], choices=tuple(c["choices"]) if c["choices"] else None)
                self._take(r, await self.investigator.ask(embryo_id, question, timepoint))
            elif task is None:
                raise KeyError(f"unknown task {name!r}; known: {[t.name for t in self.available()]}")
            else:
                r.question = task.label or name
                if task.spec is not None:
                    r.armed, invoked = self._arm(task, embryo_id, timepoint, timestamp)
                    if invoked is None and self.honor_arming:
                        r.status = "skipped"
                    else:
                        await self._read_onset(r, task, meter, model, volume, context, timestamp)
                elif name == "stage":
                    await self._read_stage(r, meter, model, volume, image_b64, timestamp)
                elif name == "blank":
                    await self._read_blank(r, meter, model, volume, context)
                elif name == "blank_cause":
                    self._take(r, await self.investigator.diagnose(embryo_id, timepoint))
                else:
                    raise NotImplementedError(f"task {name!r} is registered but has no runtime reader")
        except Exception as e:  # one task's failure is its own reading, never the others'
            logger.warning("task %s failed for %s T%s: %s", name, embryo_id, timepoint, e)
            r.status, r.error = "failed", f"{type(e).__name__}: {e}"

        if not r.trace:  # an investigation brings its own
            r.trace = {"model": model, "calls": meter.calls, **meter.usage, "cost_usd": _cost(model, meter.usage), "stop_reason": meter.stops[-1] if meter.stops else None}
        r.trace["latency_s"] = round(time.monotonic() - started, 2)
        stops = [*meter.stops, r.trace.get("stop_reason")]
        if "refusal" in stops:
            r.status, r.error = "refused", r.error or "the model declined"
        elif r.status in ("ok", "failed") and any(s in _NO_ANSWER for s in stops):
            r.status, r.error = "failed", f"the reply stopped on {next(s for s in stops if s in _NO_ANSWER)}"

        if r.status != "ok":  # nothing a reader fell back to is passed on as an answer
            r.answer = r.raw_answer = r.stated_confidence = None
            r.reasoning, r.evidence, r.details = "", [], {}
        else:
            last = self._stable.setdefault(embryo_id, {}).get(name)
            r.stable_for = last["n"] + 1 if last and last["answer"] == r.answer else 1
            self._stable[embryo_id][name] = {"answer": r.answer, "n": r.stable_for}
        if task is not None and task.spec is not None:
            r.trace["invoked"] = invoked or "asked"
            self._decide(r, task)
        return r

    def _take(self, r: Reading, inv: Investigation) -> None:
        r.trace = dict(inv.trace)
        r.looks = list(inv.looks)
        if not inv.trace.get("answered"):  # inv.answer is then the question's fallback, not a reading
            raise RuntimeError(f"the investigation ended without an answer ({inv.trace.get('stop_reason')})")
        r.answer = r.raw_answer = inv.answer
        r.reasoning, r.evidence, r.details = inv.reasoning, list(inv.evidence), dict(inv.details)
        r.stated_confidence = inv.confidence

    async def _read_stage(self, r: Reading, meter: _Meter, model: str, volume, image_b64, timestamp) -> None:
        if not image_b64:
            raise ValueError("stage is read from the rendered projection: pass image_b64")
        token = api._CALLER.set((meter, model))
        try:
            out = await self.perceiver(r.embryo_id, r.timepoint, image_b64, timestamp, volume=volume)
        finally:
            api._CALLER.reset(token)
        try:
            if isinstance(out, Investigation):
                self._take(r, out)
                return
            if any(s == "refusal" or s in _NO_ANSWER for s in meter.stops):
                raise RuntimeError(f"the reply stopped on {meter.stops[-1]}")
            # The single-shot path answers "early" when the reply held no stage.
            if meter.calls and api.parse_stage_json(out.raw_response).get("stage") != out.stage:
                raise RuntimeError("the reply named no stage")
        except RuntimeError:
            self.perceiver.sessions[r.embryo_id].observations.pop()  # nor does it enter the embryo's history
            raise
        r.answer = r.raw_answer = out.stage
        r.reasoning = out.reasoning
        r.stated_confidence = out.confidence or None

    async def _read_blank(self, r: Reading, meter: _Meter, model: str, volume, context) -> None:
        from .detectors import get_detector

        if volume is None:
            raise ValueError("blank is read from the volume")
        detector = get_detector("blank_image", claude_client=meter, fast_model=model)
        result = await detector.run(volume, {**context, "embryo_id": r.embryo_id, "timepoint": r.timepoint})
        if result.error:
            raise RuntimeError(result.error)
        r.answer = r.raw_answer = "blank" if result.findings["is_blank"] else "valid"
        r.reasoning, r.details = result.reasoning or "", dict(result.findings)

    async def _read_onset(self, r: Reading, task: Task, meter: _Meter, model: str, volume, context, timestamp) -> None:
        if volume is None:
            raise ValueError(f"{task.name} is read from the volume")
        if task.name in DETECTORS and task.name not in self.use_spec:
            from .detectors import get_detector

            detector = get_detector(
                DETECTORS[task.name], claude_client=meter,
                perceiver_model=model, classifier_model=self.models.get(f"{task.name}.classifier", model),
            )
            result = await detector.run(volume, {**context, "embryo_id": r.embryo_id, "timepoint": r.timepoint})
            if result.error:
                raise RuntimeError(result.error)
            r.raw_answer = str(result.findings["intensity_level"])
            r.answer = r.raw_answer.lower()
            r.reasoning, r.details = result.reasoning or "", dict(result.findings)
            if isinstance(result.raw_response, dict):
                r.details["description"] = result.raw_response.get("description", "")
        else:
            from harness.render import render_array  # needs tifffile, which the detector path does not
            from harness.tasks._base import make_onset_task

            image = render_array(task.render.name, volume, task.render.params)
            state = FrameState(r.embryo_id, r.timepoint, 0.0, 0.0, None, frozenset({task.name}), {})
            # No history is handed over: debounce is counted in _decide for both readers.
            obs, _ = await make_onset_task(task.spec, model=model, client=meter).run(
                TaskInput(r.embryo_id, r.timepoint, timestamp.timestamp(), image, Path(), (), state)
            )
            r.answer = r.raw_answer = obs.value.value
            r.reasoning, r.details = obs.reasoning, {"description": obs.raw.get("description", "")}

    # --- Onset signals: arming and debounce ---------------------------------

    def _signal(self, embryo_id: str, name: str) -> dict[str, Any]:
        return self._signals.setdefault(embryo_id, {}).setdefault(name, {"streak": 0, "fired": False, "armed": False, "seen": 0})

    def _arm(self, task: Task, embryo_id: str, timepoint: int, timestamp: datetime) -> tuple[bool, str | None]:
        """Whether the task's ArmingPolicy holds, and why the frame is read: armed, fallback, sentinel, or None."""
        policy, s = task.arming, self._signal(embryo_id, task.name)
        elapsed = timestamp.timestamp() - self._t0.get(embryo_id, timestamp.timestamp())
        session = self.perceiver.sessions.get(embryo_id)
        try:
            stage = Stage(session.current_stage) if session and session.current_stage else None
        except ValueError:  # no_object
            stage = None
        armed_now = frozenset(t for t, st in self._signals.get(embryo_id, {}).items() if st["armed"])
        state = FrameState(embryo_id, timepoint, elapsed, 0.0, stage, armed_now, {})
        why = "armed" if (policy.latch and s["armed"]) or policy.predicate(state) else None
        if why is None and policy.fallback_after_s is not None and elapsed >= policy.fallback_after_s:
            why = "fallback"
        armed = why is not None
        if policy.latch:
            s["armed"] = s["armed"] or armed
        if why is None and policy.sentinel_every and s["seen"] % policy.sentinel_every == 0:
            why = "sentinel"
        s["seen"] += 1
        return armed, why

    def _decide(self, r: Reading, task: Task) -> None:
        """The spec's rule, as make_onset_task has it: fire once, at threshold held for `debounce` readings."""
        spec, s = task.spec, self._signal(r.embryo_id, task.name)
        r.fired = False
        if r.status != "ok":  # a reading that is not one neither extends nor breaks the run
            return
        crossed = r.answer in {i.value for i in Intensity} and Intensity(r.answer) >= spec.threshold
        s["streak"] = s["streak"] + 1 if crossed else 0
        r.fired = not s["fired"] and s["streak"] >= spec.debounce
        if r.fired:
            s["fired"] = True
            r.action = asdict(spec.on_detect) if spec.on_detect else None
