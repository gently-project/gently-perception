"""Several tasks on one volume, against a scripted client. No API calls."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from gently_perception import tasks
from tests.conftest import arun
from tests.test_investigator import jpeg, volume

MODEL = "claude-opus-5-6"
T0 = datetime(2026, 12, 23, 9, 0)


def text(body: str, stop: str = "end_turn"):
    return [SimpleNamespace(type="text", text=body)], stop


def as_json(answer: str, **extra):
    return text(json.dumps({"answer": answer, "confidence": 0.7, "reasoning": "r", "evidence": ["e"], **extra}))


class Client:
    """Stands in for AsyncAnthropic. The tasks run at once, so each request is
    answered by what it is, not by its turn: `replies` maps a task to a reply,
    a list of replies to hand out in order, or an exception to raise."""

    def __init__(self, **replies):
        self.replies, self.requests = replies, []
        self.messages = SimpleNamespace(create=self._create)

    @staticmethod
    def _which(request) -> str:
        said = json.dumps([request.get("system", ""), request["messages"][0]["content"]], default=str)
        if "classify_intensity" in json.dumps(request.get("tools", [])):
            return "spec_classify"
        if "Description to classify" in said:
            return "classify"
        if "488 nm light-sheet" in said:
            return "describe"
        if "VALID or BLANK" in said:
            return "blank"
        if "format" in request.get("output_config", {}):
            return "ask"
        return "stage"

    async def _create(self, **request):
        which = self._which(request)
        self.requests.append((which, request))
        reply = self.replies[which]
        if isinstance(reply, list):
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        blocks, stop = reply
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage)

    def sent(self, which: str) -> list[dict]:
        return [request for w, request in self.requests if w == which]


def level(name: str):
    return text(json.dumps({"intensity_level": name, "structure_quality": "PARTIAL", "has_hatched": False, "reasoning": "said so"}))


def stage(name: str):
    return text(json.dumps({"stage": name, "reasoning": "matches the references", "confidence": 0.9}))


def runner(client, **kw) -> tasks.Runner:
    return tasks.Runner(model=MODEL, client=client, references={}, **kw)


def read_all(r: tasks.Runner, names, t: int = 0, vol=None, **kw):
    vol = volume() if vol is None else vol
    return arun(r.read_all(names, "e1", t, volume=vol, image_b64=jpeg(vol), timestamp=T0 + timedelta(minutes=5 * t), **kw))


def test_several_tasks_on_one_volume_give_one_reading_each():
    client = Client(stage=stage("comma"), describe=text("two bright spots"), classify=level("MEDIUM"), blank=text("VALID"), ask=as_json("no"))
    r = runner(client)
    r.add_task("cut_off", "Is the embryo cut off at the edge of the field?", choices=["yes", "no"])
    names = ["stage", "dopaminergic", "blank", "cut_off"]
    readings = read_all(r, names)

    assert [x.task for x in readings] == names and {x.status for x in readings} == {"ok"}
    by = {x.task: x for x in readings}
    assert by["stage"].answer == "comma" and by["stage"].stated_confidence == 0.9
    assert by["dopaminergic"].answer == "medium" and by["dopaminergic"].raw_answer == "MEDIUM"
    assert by["dopaminergic"].details["structure_quality"] == "PARTIAL" and by["dopaminergic"].details["description"] == "two bright spots"
    assert by["blank"].answer == "valid" and by["blank"].details == {"is_blank": False}
    assert by["cut_off"].answer == "no" and by["cut_off"].evidence == ["e"]
    assert by["cut_off"].question == "Is the embryo cut off at the edge of the field?"
    for x in readings:  # every reader is metered on the run's client and model
        assert x.trace["model"] == MODEL and x.trace["cost_usd"] > 0 and "latency_s" in x.trace
        assert x.stable_for == 1 and x.embryo_id == "e1" and x.timepoint == 0
        json.dumps(x.to_dict())
    assert by["dopaminergic"].trace["calls"] == 2 and by["stage"].trace["input_tokens"] == 1000
    assert all(request["model"] == MODEL and "temperature" not in request and "tool_choice" not in request for _, request in client.requests)
    assert r.perceiver.get_session("e1").current_stage == "comma"  # the Perceiver's session, as before


def test_a_failed_task_is_its_own_reading_and_never_an_answer():
    client = Client(
        stage=text("I cannot tell."),  # the single-shot path would have made this "early"
        describe=text("", stop="refusal"), classify=level("NONE"),
        blank=RuntimeError("connection reset"), ask=as_json("yes"),
    )
    r = runner(client)
    r.add_task("q", "Is it there?")
    by = {x.task: x for x in read_all(r, ["stage", "dopaminergic", "blank", "q", "no_such_task"])}

    assert by["q"].status == "ok" and by["q"].answer == "yes"
    assert by["stage"].status == "failed" and "named no stage" in by["stage"].error
    assert by["dopaminergic"].status == "refused"
    assert by["blank"].status == "failed" and "connection reset" in by["blank"].error
    assert by["no_such_task"].status == "failed" and "unknown task" in by["no_such_task"].error
    for name in ("stage", "dopaminergic", "blank", "no_such_task"):
        x = by[name]
        assert x.answer is None and x.raw_answer is None and x.stable_for == 0 and x.details == {}
        json.dumps(x.to_dict())
    assert by["dopaminergic"].fired is False
    assert r.perceiver.get_session("e1").observations == []  # nor does the made-up stage enter the history


def test_a_frame_with_nothing_to_read_fails_every_task_alike():
    readings = arun(runner(Client()).read_all(["stage", "blank"], "e1", 0))
    assert [x.status for x in readings] == ["failed", "failed"] and "needs a volume or an image" in readings[0].error


LEVELS = ["NONE", "WEAK", "NONE", "WEAK", "MEDIUM", "STRONG"]  # the series in the harness's own onset test


def test_a_signal_fires_on_the_second_crossing_and_its_state_survives_a_restart():
    client = Client(describe=[text("d")] * 6, classify=[level(x) for x in LEVELS])
    r = runner(client)
    assert tasks.get_tasks()["dopaminergic"].spec.debounce == 2
    first = [read_all(r, ["dopaminergic"], t)[0] for t in range(4)]
    assert [x.fired for x in first] == [False] * 4  # one crossing at T1, alone, does not fire
    assert [x.answer for x in first] == ["none", "weak", "none", "weak"] and first[3].action is None

    saved = json.loads(json.dumps(r.state()))  # plain JSON
    resumed = runner(client)
    resumed.restore(saved)
    rest = [read_all(resumed, ["dopaminergic"], t)[0] for t in (4, 5)]
    assert [x.fired for x in rest] == [True, False]  # T4 is the second in a row; it fires once
    assert rest[0].action == {"kind": "set_cadence", "interval_s": 60, "reason": "dopaminergic onset"}
    assert rest[0].stable_for == 1 and rest[1].action is None


def test_an_uncertain_reading_is_an_answer_that_crosses_nothing():
    client = Client(describe=[text("d")] * 3, classify=[level("WEAK"), level("UNCERTAIN"), level("WEAK")])
    r = runner(client)
    got = [read_all(r, ["dopaminergic"], t)[0] for t in range(3)]
    assert [(x.status, x.answer, x.fired) for x in got] == [("ok", "weak", False), ("ok", "uncertain", False), ("ok", "weak", False)]


def test_a_signal_can_be_read_by_its_spec_instead_of_its_detector():
    tool = [SimpleNamespace(type="tool_use", name="classify_intensity", input={"intensity_level": "strong", "reasoning": "many"})], "tool_use"
    client = Client(describe=text("many bright spots"), spec_classify=tool)
    (x,) = read_all(runner(client, use_spec={"dopaminergic"}), ["dopaminergic"])
    assert (x.status, x.answer, x.reasoning, x.trace["calls"]) == ("ok", "strong", "many", 2)
    assert x.details == {"description": "many bright spots"}
    assert client.sent("spec_classify")[0]["tool_choice"] == {"type": "auto"}


def test_arming_is_reported_and_only_withholds_a_reading_when_asked_to():
    replies = dict(describe=[text("d")] * 9, classify=[level("NONE")] * 9, stage=stage("2fold"))
    r = runner(Client(**replies))
    got = [read_all(r, ["dopaminergic"], t)[0] for t in range(2)]
    assert [(x.status, x.armed, x.trace["invoked"]) for x in got] == [("ok", False, "sentinel"), ("ok", False, "asked")]

    gated = runner(Client(**replies), honor_arming=True)
    got = [read_all(gated, ["dopaminergic"], t)[0] for t in range(2)]
    assert [(x.status, x.answer) for x in got] == [("ok", "none"), ("skipped", None)]  # T0 is the sentinel sample
    read_all(gated, ["stage"], 2)  # the spec arms at 1.5-fold, and latches
    got = [read_all(gated, ["dopaminergic"], t)[0] for t in (3, 4)]
    assert [(x.status, x.armed, x.trace["invoked"]) for x in got] == [("ok", True, "armed")] * 2
    assert gated.state()["signals"]["e1"]["dopaminergic"]["armed"] is True


def test_a_custom_task_with_choices_comes_and_goes():
    client = Client(ask=[as_json("b"), as_json("b")])
    r = runner(client)
    info = r.add_task("which", "Which half is brighter?", choices=["a", "b"], label="Brighter half")
    assert (info.custom, info.levels, info.label, info.cost) == (True, ("a", "b"), "Brighter half", "high")
    assert [x.stable_for for x in (read_all(r, ["which"], 0)[0], read_all(r, ["which"], 1)[0])] == [1, 2]
    request = client.sent("ask")[0]
    assert request["output_config"]["format"]["schema"]["properties"]["answer"]["enum"] == ["a", "b"]
    assert request["messages"][0]["content"][-1]["text"] == "Which half is brighter?"

    restored = runner(client)
    restored.restore(json.loads(json.dumps(r.state())))
    assert restored.available()[-1] == info  # a custom task is part of the run's state
    r.drop_task("which")
    assert "which" not in [t.name for t in r.available()]
    assert read_all(r, ["which"], 2)[0].status == "failed"
    with pytest.raises(ValueError, match="registered"):
        r.add_task("stage", "What stage?")


def test_available_says_what_a_harness_needs_to_choose():
    by = {t.name: t for t in tasks.available()}
    assert set(by) == {"stage", "blank", "blank_cause", "dopaminergic"}
    assert by["stage"].levels[0] == "early" and by["stage"].levels[-1] == "no_object" and not by["stage"].onset
    d = by["dopaminergic"]
    assert (d.onset, d.threshold, d.debounce, d.source) == (True, "weak", 2, "volume")
    assert d.levels == ("none", "weak", "medium", "strong", "saturating") and d.action["kind"] == "set_cadence"
    assert {t.cost for t in by.values()} <= {"low", "medium", "high"}
    assert all(t.label and t.description and t.source in ("volume", "brightfield") for t in by.values())
    json.dumps([t.to_dict() for t in by.values()])


def test_a_diagnosis_is_a_reading_like_any_other():
    look = [SimpleNamespace(type="tool_use", id="tu_1", name="track", input={"why": "where did it go"})], "tool_use"
    client = Client(ask=[look, as_json("drifted_out", direction="right")])
    r = runner(client)
    for t, cx in enumerate((128, 170, 215)):
        r.investigator.observe("e1", t, volume=volume(cx))
    (x,) = read_all(r, ["blank_cause"], 3, vol=volume(None))
    assert (x.answer, x.details["direction"], x.stated_confidence) == ("drifted_out", "right", 0.7)
    assert x.looks[0]["tool"] == "track" and x.trace["calls"] == 2 and x.trace["cost_usd"] > 0


def test_a_frame_is_taken_in_and_looked_at_off_the_event_loop(monkeypatch):
    import threading
    from dataclasses import replace

    from gently_perception import analysis
    from tests.test_investigator import look

    here, seen = threading.get_ident(), []
    view = analysis.TOOLS["view"]

    def watched(scene, **args):
        seen.append(("look", threading.get_ident()))
        return view.fn(scene, **args)

    client = Client(ask=[look("view", z_from=8, z_to=12), as_json("no")])
    r = runner(client)
    monkeypatch.setitem(analysis.TOOLS, "view", replace(view, fn=watched))
    observe = r.investigator.observe
    monkeypatch.setattr(r.investigator, "observe", lambda *a, **k: (seen.append(("observe", threading.get_ident())), observe(*a, **k))[1])
    r.add_task("q", "Is it there?")

    (reading,) = read_all(r, ["q"])

    assert reading.status == "ok" and reading.looks[0]["tool"] == "view"
    assert [what for what, _ in seen] == ["observe", "look"] and all(thread != here for _, thread in seen)
