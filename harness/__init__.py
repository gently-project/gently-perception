"""
Agentic perception harness — eval-first, single source of truth.

See harness/CLAUDE.md for the autonomous-agent iteration loop.
"""
import importlib

# Resolved on first use: the solvers import the unpackaged `perception/`
# directory, so importing them here made `import harness.tasks` fail anywhere
# the repo root is not on sys.path (an installed package, gently's runtime).
_LAZY = {
    "Solver": "harness.core.solver",
    "FrameInput": "harness.core.types",
    "Observation": "harness.core.types",
    "Prediction": "harness.core.types",
    "Stage": "harness.core.types",
    "Trajectory": "harness.core.types",
    "Perceiver": "harness.perceiver",
    "tool": "harness.tools",
}

__all__ = ["FrameInput", "Observation", "Perceiver", "Prediction", "Solver", "Stage", "Trajectory", "tool"]


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
