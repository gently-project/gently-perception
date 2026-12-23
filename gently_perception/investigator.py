"""Perception as an investigation: a question about images, answered with evidence.

``investigate`` is the one loop. It shows the model the question and the frame,
and the model either answers or calls analysis tools (``analysis.TOOLS``) to
look further, until it can answer or its looks are spent. The answer is
structured: what, how sure, on what evidence, and the trace of what was looked
at and what it cost.

``AgenticPerceiver`` is ``Perceiver`` with that loop behind it. Its stage call
is one question (``STAGE``) asked of the loop; ``diagnose`` asks why a frame is
blank (``BLANK``); ``ask`` takes any question in plain words.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .analysis import OBJECT_UM, TOOLS, VOXEL_UM, Frame, Scene, Tool, to_jpeg_b64
from .api import DEFAULT_MODEL, STAGES, build_history_text, build_reference_content
from .perceiver import Perceiver, Session, _default_perceive_fn
from .types import PerceptionOutput

logger = logging.getLogger(__name__)

# $ per million tokens (input, output). A cache read is 0.1x input; a 1-hour
# cache write is 2x. A model not listed here is traced with cost None.
PRICES = {
    "claude-opus-5": (4.0, 20.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5": (0.10, 0.50),
    "claude-opus-4": (5.0, 25.0),
}


@dataclass(frozen=True)
class Question:
    """What is being asked, and the shape of an answer to it."""

    name: str
    system: str
    ask: str = ""
    choices: tuple[str, ...] | None = None  # None: the answer is free text
    tools: tuple[str, ...] | None = None  # None: every registered tool
    extra: dict[str, dict] = field(default_factory=dict)  # further answer fields
    fallback: str = "unknown"  # the answer when the model gave none


@dataclass
class Investigation(PerceptionOutput):
    """A ``PerceptionOutput`` that also says what was asked, looked at and spent."""

    question: str = ""
    answer: str = ""
    evidence: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    looks: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The trace record gently writes (predicted_stage, reasoning, raw_response), extended."""
        d = asdict(self)
        d["predicted_stage"] = d.pop("stage")
        return d


LOOKING = """

## LOOKING FURTHER

You are first shown what a single-shot reading is shown. You may answer from that, or call tools to \
look further first. Each tool computes from data already acquired: nothing is re-imaged.

Most frames are clear from the first image: answer those directly, without tools. Look further only \
when you could not defend your answer against the nearest alternative, and then look at the one thing \
that would settle it. A look is not a hint that your first reading was wrong. If what you see does not \
clearly favour the alternative, keep your first reading.

You have at most {max_looks} looks. Your final message is the answer as JSON; cite in `evidence` what \
you saw, including numbers from the tools."""


def _hybrid():
    """The module holding the default (hybrid) prompts, found the way Perceiver finds it."""
    return sys.modules[_default_perceive_fn().__module__]


STAGE = Question(
    name="stage",
    system="",  # the hybrid prompt for the expected stage, chosen per frame
    choices=tuple(STAGES) + ("no_object",),
    tools=("view", "compare_references", "timeline"),
    extra={"first_reading": {"type": "string", "enum": [*STAGES, "no_object"], "description": "The stage you would have given from the first image alone, before any look."}},
    fallback="early",  # what api.response_to_output gives on a parse failure
)

BLANK_CAUSES = {
    "object_present": "an embryo is plainly in the field; the frame is not blank",
    "object_dim": "the embryo is still in the field but too dim to see without stretching the contrast",
    "drifted_out": "the embryo moved out of the field of view (say in which direction)",
    "hatched_away": "the embryo reached late pretzel, hatched, and the worm crawled out of the field",
    "never_there": "no embryo was in this field at any timepoint",
    "acquisition_failure": "the frame is not a valid exposure: dark, flat, pure noise where there was signal, or saturated",
}
BLANK_ACTIONS = {
    "object_present": "continue",
    "object_dim": "raise laser power or exposure",
    "drifted_out": "re-centre the stage on the embryo",
    "hatched_away": "stop imaging this embryo",
    "never_there": "stop imaging this position; check the embryo's coordinates",
    "acquisition_failure": "check illumination and camera; retake the frame",
}

BLANK = Question(
    name="blank_frame",
    system="""\
You are the perception system of a light-sheet microscope (diSPIM) that images C. elegans embryos, one \
embryo per field, every few minutes for hours. A frame of one embryo's time series looks blank or wrong. \
Work out why, because the microscope acts on your answer.

The causes:
"""
    + "\n".join(f"- {k}: {v}." for k, v in BLANK_CAUSES.items())
    + """

Investigate with the tools before you answer: this question is not settled by one look at one image. \
Useful lines of evidence: whether anything of embryo size stands above the background once the contrast \
is stretched or the frame is smoothed; whether the frame's statistics are those of a real exposure; \
where the object was in the earlier timepoints, whether it was moving, toward which edge, and whether \
it was dimming; what stage it had reached (only an embryo at pretzel or later can hatch); and whether \
small fixed features of the field (debris, beads) are still where they were, which shows the field and \
the illumination are unchanged. An embryo is about {object_um[0]:.0f} x {object_um[1]:.0f} um.

Name one cause. Give `direction` (left, right, up, down in the image) only for drifted_out, else none. \
Your final message is the answer as JSON; cite in `evidence` the numbers you relied on. \
You have at most {max_looks} looks.""",
    ask="This frame looks blank or wrong. Why?",
    choices=tuple(BLANK_CAUSES),
    tools=("view", "timeline", "intensity_stats", "find_objects", "track", "difference", "z_profile"),
    extra={"direction": {"type": "string", "enum": ["none", "left", "right", "up", "down"]}},
)

OPEN_SYSTEM = """\
You are the perception system of a light-sheet microscope (diSPIM) that images C. elegans embryos over \
hours. Answer the question about the current frame and its time series. Use the tools to look and \
measure before you answer when the first image does not settle it. An embryo is about \
{object_um[0]:.0f} x {object_um[1]:.0f} um. Your final message is the answer as JSON; cite in `evidence` \
what you saw and measured. You have at most {max_looks} looks."""


def _answer_format(q: Question) -> dict[str, Any]:
    answer: dict[str, Any] = {"type": "string"}
    if q.choices:
        answer["enum"] = list(q.choices)
    props = {
        "answer": answer,
        "confidence": {"type": "number", "description": "0 to 1."},
        "reasoning": {"type": "string", "description": "One or two sentences."},
        "evidence": {"type": "array", "items": {"type": "string"}, "description": "The observations and numbers the answer rests on."},
        **q.extra,
    }
    return {"type": "json_schema", "schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


def _cost(model: str, usage: dict[str, int]) -> float | None:
    price = next((p for prefix, p in PRICES.items() if model.startswith(prefix)), None)
    if price is None:
        return None
    tokens_in = usage["input_tokens"] + 0.1 * usage["cache_read_input_tokens"] + 2.0 * usage["cache_creation_input_tokens"]
    return (tokens_in * price[0] + usage["output_tokens"] * price[1]) / 1e6


def _image_block(b64: str) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


async def investigate(
    question: Question,
    content: list[dict[str, Any]],
    scene: Scene,
    *,
    client: Any,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    max_looks: int = 4,
    max_cost_usd: float = 0.50,
    system: str | None = None,
    tools: dict[str, Tool] = TOOLS,
) -> Investigation:
    """Ask `question` of `scene`, letting the model look before it answers.

    `content` is the first user turn (the question's images and text). The
    request shape is valid on Claude Opus 4.6 and on the current models: tool
    choice is left to the model, thinking is adaptive, the answer's shape is
    enforced by a JSON schema rather than a forced tool call, and assistant
    turns are sent back unchanged.
    """
    offered = [tools[n] for n in (question.tools or tuple(tools)) if n in tools] if max_looks > 0 else []
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": 8000,
        "system": [{"type": "text", "text": system or question.system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort, "format": _answer_format(question)},
    }
    if offered:
        request["tools"] = [t.schema() for t in offered]
    by_name = {t.name: t for t in offered}
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    usage = dict.fromkeys(("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"), 0)
    looks: list[dict[str, Any]] = []
    calls, stop, data, raw = 0, "", {}, ""
    started = time.monotonic()

    # Two calls beyond the looks: one to answer, one spare for a refused look.
    while calls < max_looks + 2:
        response = await client.messages.create(messages=messages, **request)
        calls += 1
        for key in usage:
            usage[key] += getattr(response.usage, key, 0) or 0
        stop = response.stop_reason
        if stop != "tool_use":
            if stop == "end_turn":
                raw = next((b.text for b in reversed(response.content) if b.type == "text"), "")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    stop = "unparseable"
            break
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in (b for b in response.content if b.type == "tool_use"):
            args = dict(block.input)
            why = str(args.pop("why", ""))
            spent = _cost(model, usage) or 0.0
            if len(looks) >= max_looks or spent >= max_cost_usd:
                body: Any = "No looks left. Answer now from what you have seen."
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": body, "is_error": True})
                continue
            look = {"tool": block.name, "input": args, "why": why}
            try:
                # Off the event loop: a look reads and projects whole volumes.
                seen = await asyncio.to_thread(by_name[block.name].fn, scene, **args)
                body = [{"type": "text", "text": seen.text}]
                if seen.image is not None:
                    body.insert(0, _image_block(to_jpeg_b64(seen.image)))
                    look["image_shape"] = list(seen.image.shape)
                look["saw"] = seen.text
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": body})
            except Exception as e:  # a bad argument is the model's to correct, not a crash
                look["error"] = f"{type(e).__name__}: {e}"
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": look["error"], "is_error": True})
            looks.append(look)
        messages.append({"role": "user", "content": results})

    answered = bool(data.get("answer"))
    if not answered:
        logger.warning("investigation %s ended without an answer (stop=%s)", question.name, stop)
    answer = data["answer"] if answered else question.fallback
    known = {"answer", "confidence", "reasoning", "evidence"}
    return Investigation(
        stage=answer,
        reasoning=data.get("reasoning", "") if answered else f"No answer ({stop}).",
        confidence=float(data.get("confidence", 0.0) or 0.0),
        raw_response=raw,
        question=question.name,
        answer=answer,
        evidence=list(data.get("evidence", [])),
        details={k: v for k, v in data.items() if k not in known},
        looks=looks,
        trace={
            "model": model,
            "effort": effort,
            "calls": calls,
            "looks": len(looks),
            "tools": [look["tool"] for look in looks],
            **usage,
            "cost_usd": _cost(model, usage),
            "latency_s": round(time.monotonic() - started, 2),
            "stop_reason": stop,
            "answered": answered,
        },
    )


class AgenticPerceiver(Perceiver):
    """A ``Perceiver`` whose reading of a frame is an investigation.

    Same call and result as ``Perceiver``: ``await perceiver(embryo_id,
    timepoint, image_b64, timestamp, volume=None)`` returns a
    ``PerceptionOutput`` (an ``Investigation``). Pass ``volume`` (Z, Y, X) for
    the tools to measure in camera counts and micrometres and to reach z; with
    only ``image_b64`` they work on the rendered image.

    With ``max_looks=0`` no tools are offered and the call is the single-shot
    hybrid reading, on the same request shape: the baseline to compare against.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_looks: int = 4,
        max_cost_usd: float = 0.50,
        diagnose_blank: bool = True,
        client: Any = None,
        references: dict[str, list[str]] | None = None,
        voxel_um: tuple[float, float, float] = VOXEL_UM,
        object_um: tuple[float, float] = OBJECT_UM,
        keep_frames: int = 60,
    ):
        super().__init__(perceive_fn=self._perceive_stage, references=references)
        self.model, self.effort = model, effort
        self.max_looks, self.max_cost_usd = max_looks, max_cost_usd
        self.diagnose_blank = diagnose_blank
        self.voxel_um, self.object_um, self.keep_frames = voxel_um, object_um, keep_frames
        self._client = client
        self._frames: dict[str, dict[int, Frame]] = {}
        self._volumes: dict[str, tuple[int, np.ndarray]] = {}

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.AsyncAnthropic()
        return self._client

    # --- What the perceiver holds -------------------------------------------

    def observe(self, embryo_id: str, timepoint: int, image_b64: str | None = None, volume=None) -> None:
        """Take in a frame without asking anything about it."""
        frames = self._frames.setdefault(embryo_id, {})
        if volume is not None:
            vol = np.squeeze(np.asarray(volume))
            vol = vol[0] if vol.ndim == 4 else vol  # (views, Z, Y, X): view A
            if vol.ndim != 3:
                raise ValueError(f"volume must be (Z, Y, X); got shape {vol.shape}")
            self._volumes[embryo_id] = (timepoint, vol)
            frames[timepoint] = Frame.from_volume(timepoint, vol, self.voxel_um, image_b64)
        elif image_b64:
            frames[timepoint] = Frame.from_image(timepoint, image_b64)
        else:
            raise ValueError("observe needs a volume or an image")
        for old in sorted(frames)[: -self.keep_frames]:
            del frames[old]
        if image_b64:
            self.sessions.setdefault(embryo_id, Session(embryo_id)).images[timepoint] = image_b64

    def _scene(self, embryo_id: str, timepoint: int | None = None) -> Scene:
        frames = self._frames.get(embryo_id)
        if not frames:
            raise ValueError(f"no frame has been observed for {embryo_id}")
        timepoint = max(frames) if timepoint is None else timepoint
        held_t, vol = self._volumes.get(embryo_id, (None, None))
        # A copy: the looks run in a thread while the run takes in later frames.
        return Scene(dict(frames), timepoint, vol if held_t == timepoint else None, self.voxel_um, self.object_um, self.references)

    # --- Questions ----------------------------------------------------------

    async def ask(self, embryo_id: str, question: Question | str, timepoint: int | None = None) -> Investigation:
        """Ask a question about an embryo's latest (or a given) observed frame."""
        scene = self._scene(embryo_id, timepoint)
        if isinstance(question, str):
            question = Question(name="open", system=OPEN_SYSTEM, ask=question)
        frame = scene.frame()
        session = self.sessions.get(embryo_id)
        content: list[dict[str, Any]] = [{"type": "text", "text": f"Embryo {embryo_id}, timepoint T{frame.timepoint}. {len(scene.frames)} timepoints are held: T{min(scene.frames)} to T{max(scene.frames)}."}]
        if session and session.observations:
            runs = [f"T{o.timepoint}: {o.stage}" for o in session.observations[-8:]]
            content.append({"type": "text", "text": "Stages read at earlier timepoints: " + ", ".join(runs)})
        shown = frame.image_b64
        if not shown:  # a frame observed as a volume only: show its whole-field projection
            field_view = TOOLS["view"].fn(scene, region="field").image
            assert field_view is not None
            shown = to_jpeg_b64(field_view)
        content.append(_image_block(shown))
        content.append({"type": "text", "text": question.ask})
        result = await self._investigate(question, content, scene)
        if question is BLANK:
            result.details["action"] = BLANK_ACTIONS.get(result.answer, "")
        return result

    async def diagnose(self, embryo_id: str, timepoint: int | None = None) -> Investigation:
        """Why is this frame blank: dim, drifted, hatched, never there, or a failed exposure?"""
        return await self.ask(embryo_id, BLANK, timepoint)

    async def _investigate(self, question: Question, content: list, scene: Scene, system: str | None = None) -> Investigation:
        fill = {"max_looks": self.max_looks, "object_um": self.object_um}
        return await investigate(
            question, content, scene,
            client=self.client, model=self.model, effort=self.effort,
            max_looks=self.max_looks, max_cost_usd=self.max_cost_usd,
            system=system or question.system.format(**fill),
        )

    async def _perceive_stage(self, image_b64, references, history, timepoint, volume=None, session=None, **_) -> Investigation:
        """The stage call: the hybrid prompt and first turn, asked as an investigation."""
        embryo_id = session.embryo_id if session else "embryo"
        self.observe(embryo_id, timepoint, image_b64, volume)
        hybrid = _hybrid()
        last_stage = history[-1].get("stage", "early") if history else "early"
        system = hybrid._get_system_prompt(last_stage)
        scientific = system == hybrid.SCIENTIFIC_SYSTEM

        # The first turn is perceive_hybrid's, block for block.
        content = build_reference_content(references)
        content.append({"type": "text", "text": f"\n=== CLASSIFY EMBRYO AT T{timepoint} ==="})
        history_text = build_history_text(history)
        if history_text:
            content.append({"type": "text", "text": history_text})
            content.append({"type": "text", "text": (
                f"The most recent observation was '{last_stage}'. "
                f"Remember: stages change slowly. The current stage is most likely "
                f"'{last_stage}' unless you see a clear morphological change. "
                f"When uncertain, prefer the earlier stage.")})
        content.append(_image_block(image_b64))
        content.append({"type": "text", "text": (
            "Analyze: (1) How much of the eggshell is filled with signal? "
            "(2) How many parallel body segments are visible? "
            "(3) Which reference images match best? Then classify."
            if scientific else
            "Compare this image to the reference images above. Which stage's references does it most closely match? Classify accordingly.")})

        system += "\n\nGive the stage as `answer` in the JSON."
        if self.max_looks > 0:
            system += LOOKING.format(max_looks=self.max_looks)
        result = await self._investigate(STAGE, content, self._scene(embryo_id, timepoint), system=system)
        if result.stage == "no_object" and self.diagnose_blank and self.max_looks > 0:
            result.details["diagnosis"] = (await self.diagnose(embryo_id, timepoint)).to_dict()
        return result
