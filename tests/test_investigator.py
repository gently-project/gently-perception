"""The investigation loop and its tools, against a scripted client. No API calls."""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from gently_perception import AgenticPerceiver, Investigation, PerceptionOutput
from gently_perception.analysis import TOOLS, Frame, Scene, detect, to_jpeg_b64
from gently_perception.investigator import BLANK_ACTIONS
from tests.conftest import arun

VOXEL = (1.0, 0.65, 0.65)  # a 256 x 128 px field is 166 x 83 um, as on the rig


def volume(cx: float | None = 128, cy: float = 64, brightness: float = 60.0, seed: int = 0) -> np.ndarray:
    """Camera noise, plus an embryo-sized (50 x 30 um) ellipsoid at (cx, cy) px unless cx is None."""
    rng = np.random.default_rng(seed)
    vol = rng.normal(100, 3, (20, 128, 256))
    if cx is not None:
        z, y, x = np.mgrid[:20, :128, :256]
        vol[((x - cx) / 38) ** 2 + ((y - cy) / 23) ** 2 + ((z - 10) / 8) ** 2 < 1] += brightness
    return np.clip(vol, 0, 65535).astype(np.uint16)


def jpeg(vol: np.ndarray) -> str:
    proj = vol.max(axis=0).astype(np.float32)
    return to_jpeg_b64(((proj - proj.min()) / max(np.ptp(proj), 1) * 255).astype(np.uint8))


class ScriptedClient:
    """Stands in for AsyncAnthropic: replays responses, records requests."""

    def __init__(self, *turns):
        self.turns, self.requests = list(turns), []
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        blocks, stop = self.turns.pop(0)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage)


def answer(stage: str, **extra):
    body = {"answer": stage, "confidence": 0.8, "reasoning": "r", "evidence": ["e"], **extra}
    return [SimpleNamespace(type="text", text=json.dumps(body))], "end_turn"


def look(name: str, n: int = 1, **args):
    blocks = [SimpleNamespace(type="tool_use", id=f"tu_{name}_{i}", name=name, input={"why": "to settle it", **args}) for i in range(n)]
    return blocks, "tool_use"


def perceive(client, vol=None, **kw):
    vol = volume() if vol is None else vol
    perceiver = AgenticPerceiver(client=client, model="claude-opus-5-6", voxel_um=VOXEL, **kw)
    return perceiver, arun(perceiver("e1", 7, jpeg(vol), datetime.now(), volume=vol))


def test_a_model_that_answers_at_once_costs_one_call():
    client = ScriptedClient(answer("comma", first_reading="comma"))
    perceiver, result = perceive(client)
    assert isinstance(result, PerceptionOutput) and isinstance(result, Investigation)
    assert (result.stage, result.confidence, result.reasoning) == ("comma", 0.8, "r")
    assert result.trace["calls"] == 1 and result.trace["looks"] == 0 and result.looks == []
    assert result.trace["cost_usd"] == pytest.approx((1000 * 4 + 100 * 20) / 1e6)
    assert perceiver.get_session("e1").current_stage == "comma"  # the Perceiver's own bookkeeping still runs


def test_the_request_is_valid_on_the_current_models():
    client = ScriptedClient(answer("comma", first_reading="comma"))
    perceive(client)
    request = client.requests[0]
    assert "tool_choice" not in request and "temperature" not in request  # both are a 400 there
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"]["format"]["schema"]["properties"]["answer"]["enum"][-1] == "no_object"
    assert {t["name"] for t in request["tools"]} == {"view", "compare_references", "timeline"}


def test_a_look_returns_an_image_and_is_traced():
    client = ScriptedClient(look("view", z_from=8, z_to=12), answer("2fold", first_reading="1.5fold"))
    _, result = perceive(client)
    assert result.stage == "2fold" and result.details == {"first_reading": "1.5fold"}
    assert result.trace["calls"] == 2 and result.trace["tools"] == ["view"]
    assert result.looks[0]["why"] == "to settle it" and result.looks[0]["input"] == {"z_from": 8, "z_to": 12}
    assert "z planes 8-12" in result.looks[0]["saw"]
    sent = client.requests[1]["messages"]
    assert sent[1]["content"] is client.requests[1]["messages"][1]["content"]  # the assistant turn goes back as it came
    tool_result = sent[2]["content"][0]
    assert tool_result["tool_use_id"] == "tu_view_0"
    image = Image.open(io.BytesIO(base64.b64decode(tool_result["content"][0]["source"]["data"])))
    assert max(image.size) == 640 and image.mode == "L"


def test_the_loop_stops_at_the_look_budget():
    client = ScriptedClient(look("view", n=2), look("timeline"), look("view"), answer("pretzel", first_reading="pretzel"))
    _, result = perceive(client, max_looks=2)
    assert result.trace["looks"] == 2 and result.trace["calls"] == 4 and result.stage == "pretzel"
    refused = client.requests[2]["messages"][-1]["content"][0]
    assert refused["is_error"] and "No looks left" in refused["content"]


def test_a_model_that_never_answers_ends_with_the_fallback():
    client = ScriptedClient(*[look("view")] * 10)
    _, result = perceive(client, max_looks=2)
    assert result.trace["calls"] == 4 and not result.trace["answered"]
    assert result.stage == "early" and result.confidence == 0.0


def test_a_bad_tool_call_goes_back_as_an_error_not_a_crash():
    client = ScriptedClient(look("view", t=999), answer("comma", first_reading="comma"))
    _, result = perceive(client)
    assert "T999 is not held" in result.looks[0]["error"]
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"]


def test_no_looks_is_the_single_shot_baseline():
    client = ScriptedClient(answer("bean", first_reading="bean"))
    _, result = perceive(client, max_looks=0)
    assert "tools" not in client.requests[0] and "LOOKING FURTHER" not in client.requests[0]["system"][0]["text"]
    assert result.stage == "bean"


def test_the_trace_record_extends_the_one_gently_writes():
    _, result = perceive(ScriptedClient(answer("comma", first_reading="comma")))
    record = result.to_dict()
    assert {"predicted_stage", "reasoning", "raw_response", "looks", "trace", "evidence"} <= set(record)
    json.dumps(record)


def test_a_blank_reading_is_diagnosed():
    client = ScriptedClient(answer("no_object", first_reading="no_object"), look("track"), answer("drifted_out", direction="right"))
    perceiver = AgenticPerceiver(client=client, model="claude-opus-5-6", voxel_um=VOXEL)
    for t, cx in enumerate((128, 170, 215)):
        perceiver.observe("e1", t, volume=volume(cx))
    gone = volume(None)
    result = arun(perceiver("e1", 3, jpeg(gone), datetime.now(), volume=gone))
    diagnosis = result.details["diagnosis"]
    assert result.stage == "no_object" and diagnosis["answer"] == "drifted_out"
    assert diagnosis["details"] == {"direction": "right", "action": BLANK_ACTIONS["drifted_out"]}
    assert "toward the right edge" in diagnosis["looks"][0]["saw"]


def scene(*volumes: np.ndarray) -> Scene:
    frames = {t: Frame.from_volume(t, v, VOXEL, jpeg(v)) for t, v in enumerate(volumes)}
    refs = {"comma": [jpeg(volumes[0])], "2fold": [jpeg(volumes[0])]}
    return Scene(frames, len(volumes) - 1, volumes[-1], VOXEL, references=refs)


def test_every_tool_returns_a_small_image_or_a_few_lines():
    s = scene(volume(100), volume(128))
    args = {"compare_references": {"stage_a": "comma", "stage_b": "2fold"}}
    for name, t in TOOLS.items():
        seen = t.fn(s, **args.get(name, {}))
        assert seen.text and len(seen.text) < 1500, name
        if seen.image is not None:
            assert seen.image.dtype == np.uint8 and seen.image.ndim == 2 and max(seen.image.shape) <= 2000, name
        assert t.schema()["input_schema"]["required"] == ["why"]


def test_an_embryo_is_found_at_its_size_and_place():
    (obj,) = detect(Frame.from_volume(0, volume(128, 64), VOXEL))
    assert obj["kind"] == "embryo-sized" and obj["edges"] == []
    assert obj["x"] == pytest.approx(128 * 0.65, abs=3) and obj["y"] == pytest.approx(64 * 0.65, abs=3)
    # The smoothing that finds dim objects also widens them by a few micrometres.
    assert obj["long"] == pytest.approx(55, abs=10) and obj["short"] == pytest.approx(36, abs=10)


def test_noise_holds_no_object_and_a_dim_embryo_is_still_found():
    assert detect(Frame.from_volume(0, volume(None), VOXEL)) == []
    dim = detect(Frame.from_volume(0, volume(128, 64, brightness=1.5), VOXEL))  # half a sigma per voxel
    assert dim and dim[0]["x"] == pytest.approx(128 * 0.65, abs=6)


def test_track_tells_drift_from_dimming():
    drift = TOOLS["track"].fn(scene(volume(128), volume(170), volume(215), volume(None))).text
    assert "toward the right edge" in drift and "Last seen at T2, touching the right edge" in drift
    dimming = TOOLS["track"].fn(scene(volume(128), volume(128, brightness=20), volume(128, brightness=4))).text
    assert "did not move" in dimming and "100% -> " in dimming


def test_stats_tell_a_dead_frame_from_a_real_one():
    dead = TOOLS["intensity_stats"].fn(scene(volume(128), np.zeros((20, 128, 256), np.uint16))).text
    assert "not a real exposure" in dead and "earlier frames T0-T0: background 10" in dead
    assert "saturated" in TOOLS["intensity_stats"].fn(scene(np.full((20, 128, 256), 65535, np.uint16))).text


def test_tools_work_on_a_rendered_image_alone():
    perceiver = AgenticPerceiver(client=ScriptedClient())
    perceiver.observe("e1", 0, image_b64=jpeg(volume(128)))
    s = perceiver._scene("e1")
    assert "8-bit rendered image" in TOOLS["intensity_stats"].fn(s).text
    assert TOOLS["find_objects"].fn(s).image is not None
    with pytest.raises(ValueError, match="no volume"):
        TOOLS["z_profile"].fn(s)
