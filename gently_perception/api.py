"""Claude API wrapper and prompt-building utilities.

Fixed infrastructure — experiments import from here but should not modify it.
"""

import asyncio
import contextvars
import json
import logging
import re
from typing import Any

import anthropic

from .types import PerceptionOutput

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-6"

STAGES = [
    "early", "bean", "comma", "1.5fold", "2fold",
    "pretzel", "hatching", "hatched",
]

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


# Set by tasks.Runner around one reading: (async client, model), so the reading
# runs on the run's client and model and can be metered. Unset, nothing changes.
_CALLER: contextvars.ContextVar[tuple[Any, str] | None] = contextvars.ContextVar("caller", default=None)


def _sampling(model: str, temperature: float) -> dict[str, float]:
    """`temperature` for the models that still take it. Every model after
    Opus 4.6 / Sonnet 4.6 / Haiku 4.5 answers it with a 400."""
    takes_it = ("claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5", "claude-opus-4-5")
    return {"temperature": temperature} if model.startswith(takes_it) else {}


async def call_claude(
    system: str,
    content: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 16000,  # thinking counts against it on current models
) -> str:
    """Single-turn Claude API call with prompt caching on system prompt."""
    system_blocks = [
        {
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]

    caller = _CALLER.get()
    if caller is not None and model == DEFAULT_MODEL:
        model = caller[1]
    request: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        **_sampling(model, temperature),
        system=system_blocks,
        messages=[{"role": "user", "content": content}],
    )
    if caller is not None:
        response = await caller[0].messages.create(**request)
    else:
        response = await asyncio.to_thread(_get_client().messages.create, **request)

    usage = response.usage
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
    if cache_read > 0 or cache_create > 0:
        logger.info(f"Cache: read={cache_read:,}, created={cache_create:,}")

    for block in response.content:
        if block.type == "text":
            return block.text

    return ""


async def call_claude_conversation(
    system: str,
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 16000,  # thinking counts against it on current models
) -> str:
    """Multi-turn Claude API call for agentic experiments."""
    client = _get_client()

    system_blocks = [
        {
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]

    response = await asyncio.to_thread(
        client.messages.create,
        model=model,
        max_tokens=max_tokens,
        **_sampling(model, temperature),
        system=system_blocks,
        messages=messages,
    )

    usage = response.usage
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
    if cache_read > 0 or cache_create > 0:
        logger.info(f"Cache: read={cache_read:,}, created={cache_create:,}")

    for block in response.content:
        if block.type == "text":
            return block.text

    return ""


def parse_stage_json(text: str) -> dict[str, Any]:
    """Extract a JSON object from a VLM response.

    Tries code-fence first, then balanced-brace extraction, then whole-string.
    """
    # Strategy 1: JSON code block
    m = re.search(r"```json?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 2: balanced braces
    start = text.find("{")
    if start >= 0:
        depth = 0
        end = start
        for i, c in enumerate(text[start:], start):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    # Strategy 3: whole string
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    logger.warning("Failed to parse JSON from response")
    return {}


def response_to_output(raw: str) -> PerceptionOutput:
    """Parse a raw VLM text response into a PerceptionOutput."""
    data = parse_stage_json(raw)
    if not data:
        return PerceptionOutput(
            stage="early",
            reasoning="Parse error (no JSON found)",
            raw_response=raw,
        )

    stage = data.get("stage", "early")
    if stage not in STAGES and stage != "no_object":
        stage = "early"

    return PerceptionOutput(
        stage=stage,
        reasoning=data.get("reasoning", ""),
        confidence=float(data.get("confidence", 0.0)),
        raw_response=raw,
    )


def build_reference_content(references: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Build Anthropic content blocks for reference images with caching."""
    content: list[dict[str, Any]] = []
    content.append({"type": "text", "text": "REFERENCE EXAMPLES FOR EACH STAGE:"})

    for stage in STAGES:
        images = references.get(stage, [])
        if not images:
            continue
        content.append({"type": "text", "text": f"\n{stage.upper()}"})
        for img_b64 in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_b64,
                    },
                }
            )

    if content:
        content[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}

    return content


def build_history_text(history: list[dict]) -> str:
    """Format temporal context from history dicts for prompt injection."""
    if not history:
        return ""

    lines = ["PREVIOUS OBSERVATIONS:"]
    for obs in history[-3:]:
        tp = obs.get("timepoint", "?")
        stage = obs.get("stage", "?")
        lines.append(f"- T{tp}: {stage}")

    return "\n".join(lines)
