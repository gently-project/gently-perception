"""
The tasks the runtime already had readers for, declared as ``Task``s so one
registry lists everything a harness can ask: the stage reading, and the two
blank-frame checks.

They are declarations only. ``gently_perception.tasks.Runner`` reads them with
the library's existing readers (``Perceiver``, ``BlankImageDetector``,
``AgenticPerceiver.diagnose``), which hold per-run state a module-level
``Task.run`` cannot. Wiring them into the eval runner is still the README's v2.
"""
from __future__ import annotations

from gently_perception.investigator import BLANK_CAUSES, STAGE
from harness.core.types_v2 import ObservationBase, RenderSpec, StageObservation, Task, TaskInput


async def _read_by_the_runner(inp: TaskInput):
    raise NotImplementedError(
        "this task is read by gently_perception.tasks.Runner; it has no standalone run yet"
    )


_SHARED = dict(render=RenderSpec("three_view_mip"), run=_read_by_the_runner, scorer=None)

TASKS: tuple[Task, ...] = (
    Task(
        name="stage",
        obs_type=StageObservation,
        label="Developmental stage",
        description="The embryo's stage, read from the three-view projection against the reference images, "
        "with the embryo's earlier readings as context.",
        levels=tuple(STAGE.choices or ()),
        cost="medium",
        **_SHARED,
    ),
    Task(
        name="blank",
        obs_type=ObservationBase,
        label="Blank frame",
        description="Whether the volume shows a specimen at all: a numerical check, then one look if it passes.",
        levels=("valid", "blank"),
        cost="low",
        **_SHARED,
    ),
    Task(
        name="blank_cause",
        obs_type=ObservationBase,
        label="Why the frame is blank",
        description="Investigates a blank or wrong frame across the embryo's earlier timepoints and names one cause.",
        levels=tuple(BLANK_CAUSES),
        cost="high",
        **_SHARED,
    ),
)
