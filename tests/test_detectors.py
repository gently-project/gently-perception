"""The detectors that moved here from gently: they run on the model the caller names."""

import asyncio
from types import SimpleNamespace

import numpy as np

from gently_perception.api import DEFAULT_MODEL
from gently_perception.detectors import DETECTOR_REGISTRY, get_detector


class _Client:
    """Stands in for anthropic.Anthropic: records the request, answers with ``content``."""

    def __init__(self, content):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)
        self._content = content

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self._content, stop_reason="end_turn")


def _embryo():
    rng = np.random.default_rng(0)
    return rng.integers(0, 4000, size=(4, 64, 64)).astype(np.uint16)


def _run(detector, volume):
    return asyncio.run(detector.run(volume, {"embryo_id": "e1", "timepoint": 3}))


def test_every_name_makes_a_detector_and_an_unknown_one_none():
    for name in DETECTOR_REGISTRY:
        assert get_detector(name).name == name
    assert get_detector("no_such_detector") is None
    assert get_detector(None) is None


def test_hatching_reads_the_tool_call_on_the_model_it_was_given():
    block = SimpleNamespace(type="tool_use", input={"has_hatched": True, "reasoning": "shell open"})
    client = _Client([block])
    result = _run(get_detector("hatching", claude_client=client, fast_model="model-x"), _embryo())
    assert result.error is None
    assert result.findings == {"has_hatched": True}
    assert client.calls[0]["model"] == "model-x"


def test_no_model_named_falls_back_to_the_package_default():
    client = _Client([SimpleNamespace(type="text", text="VALID")])
    result = _run(get_detector("blank_image", claude_client=client), _embryo())
    assert result.findings == {"is_blank": False}
    assert client.calls[0]["model"] == DEFAULT_MODEL


def test_a_dark_frame_is_blank_without_a_call():
    client = _Client([])
    result = _run(get_detector("blank_image", claude_client=client), np.zeros((4, 64, 64)))
    assert result.findings == {"is_blank": True}
    assert client.calls == []


def test_the_reply_is_read_past_a_thinking_block() -> None:
    """Current models think first: the text is not the first block."""
    from types import SimpleNamespace as Block

    from gently_perception.detectors.base import reply_text

    response = Block(content=[Block(type="thinking", thinking=""), Block(type="text", text="VALID")])
    assert reply_text(response) == "VALID"
    assert reply_text(Block(content=[])) == ""


def test_temperature_goes_only_to_the_models_that_take_it() -> None:
    from gently_perception.api import _sampling

    assert _sampling("claude-opus-4-6", 0.0) == {"temperature": 0.0}
    assert _sampling("claude-opus-5-6", 0.0) == {}
    assert _sampling("claude-haiku-5-5", 0.0) == {}
