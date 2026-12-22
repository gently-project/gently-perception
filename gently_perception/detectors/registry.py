"""Detector registry — maps role's ``detector_name`` to a Detector factory.

The caller (gently's timelapse orchestrator) holds a ``detector_name`` per
embryo role (e.g. ``"dopaminergic_signal"`` for test, ``"perception"`` for
calibration) and looks the Detector up here for each acquired volume. It
also names the models: this package does not read the app's settings.
"""

from collections.abc import Callable

from .base import Detector

# Factory signature: (claude_client=None, perceiver=None, **models) -> Detector
DetectorFactory = Callable[..., Detector]


def _make_dopaminergic(
    *, claude_client=None, perceiver_model=None, classifier_model=None, **_
) -> Detector:
    from .dopaminergic_signal import DopaminergicSignalDetector

    return DopaminergicSignalDetector(
        claude_client=claude_client,
        perceiver_model=perceiver_model,
        classifier_model=classifier_model,
    )


def _make_hatching(*, claude_client=None, fast_model=None, **_) -> Detector:
    from .hatching import HatchingDetector

    return HatchingDetector(claude_client=claude_client, model=fast_model)


def _make_blank(*, claude_client=None, fast_model=None, **_) -> Detector:
    from .blank_image import BlankImageDetector

    return BlankImageDetector(claude_client=claude_client, model=fast_model)


def _make_perception(*, perceiver=None, **_) -> Detector:
    from .perception_proxy import PerceptionProxy

    return PerceptionProxy(perceiver=perceiver)


DETECTOR_REGISTRY: dict[str, DetectorFactory] = {
    "dopaminergic_signal": _make_dopaminergic,
    "hatching": _make_hatching,
    "blank_image": _make_blank,
    "perception": _make_perception,
}


def get_detector(
    name: str | None,
    *,
    claude_client=None,
    perceiver=None,
    fast_model: str | None = None,
    perceiver_model: str | None = None,
    classifier_model: str | None = None,
) -> Detector | None:
    """Return a Detector instance for ``name``, or None if unknown.

    ``fast_model`` serves the hatching and blank-image checks;
    ``perceiver_model`` and ``classifier_model`` the two stages of the
    dopaminergic detector. One left as None falls back to
    ``gently_perception.api.DEFAULT_MODEL``.

    Unknown / None names return None so the orchestrator can choose
    to skip detection rather than crash.
    """
    if not name:
        return None
    factory = DETECTOR_REGISTRY.get(name)
    if factory is None:
        return None
    return factory(
        claude_client=claude_client,
        perceiver=perceiver,
        fast_model=fast_model,
        perceiver_model=perceiver_model,
        classifier_model=classifier_model,
    )
