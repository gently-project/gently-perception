"""
Dopaminergic-neuron onset detector — strain SLS762, dat-1p::mNeonGreen.

Prompts ported from gently/app/detectors/dopaminergic_signal.py @ 36d4fbc.
The reporter turns on around the 3-fold (pretzel) stage; arming opens at
1.5-fold with sentinel sampling so a stage-classifier lag cannot cause a miss.
"""
from __future__ import annotations

from gently_perception.detectors.dopaminergic_signal import EVAL_DESCRIBE_PROMPT
from harness.core.types_v2 import (
    ArmingPolicy,
    Intensity,
    RenderSpec,
    SetCadence,
    SignalSpec,
    Stage,
)
from harness.tasks._base import make_onset_task

# One file holds the reporter's prompts: the detector's module. The eval's
# describe prompt is the variant kept beside the runtime one there.
DESCRIBE_PROMPT = EVAL_DESCRIBE_PROMPT

RUBRIC = {
    Intensity.NONE: "no puncta in the embryo / blank / nothing above background.",
    Intensity.WEAK: (
        "one dim spot, OR signal explicitly described as barely visible / "
        "could be noise / very faint."
    ),
    Intensity.MEDIUM: "two or more clearly discrete bright spots above background.",
    Intensity.STRONG: "multiple bright, well-resolved spots; neurite traces may be mentioned.",
    Intensity.SATURATING: "signal explicitly saturates the camera.",
}

SPEC = SignalSpec(
    name="dopaminergic",
    describe_prompt=DESCRIBE_PROMPT,
    rubric=RUBRIC,
    threshold=Intensity.WEAK,
    render=RenderSpec("single_view_fixed", {"lo": 120.0, "hi": 800.0}),
    arming=ArmingPolicy(
        predicate=lambda s: (s.stage_estimate or Stage.EARLY).ordinal >= Stage.ONE_HALF_FOLD.ordinal,
        latch=True,
        sentinel_every=10,
        fallback_after_s=6 * 3600,
    ),
    on_detect=SetCadence(interval_s=60, reason="dopaminergic onset"),
)

TASK = make_onset_task(
    SPEC,
    label="Dopaminergic reporter onset",
    description="How strong the dat-1p::mNeonGreen reporter signal is in this volume; fires when the neurons first light up.",
)
DATASET = "sls762"
