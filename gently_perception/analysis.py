"""Image-analysis tools the investigator can call, and the registry they live in.

A tool is a function ``fn(scene, **args) -> Look`` registered with ``@tool``.
It computes from what the perceiver already holds for one embryo (the current
volume, a small raw projection of every earlier timepoint, the reference
examples) and returns a small image and/or a few numbers in physical units.
Adding a tool is adding a function here; the loop in ``investigator.py`` reads
the registry and needs no change.

Coordinates are image coordinates: x to the right, y down, origin top-left.
"""

from __future__ import annotations

import base64
import io
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# diSPIM view A as the benchmark volumes are stored (Z, Y, X), in micrometres.
VOXEL_UM = (1.0, 0.1625, 0.1625)
# A C. elegans embryo in its eggshell: long and short axis, micrometres.
OBJECT_UM = (50.0, 30.0)
_KEEP_PX = 512  # long edge of the projection kept per timepoint


# --- What the tools see ------------------------------------------------------


@dataclass
class Frame:
    """One timepoint as the perceiver keeps it: small raw XY projections."""

    timepoint: int
    xy: np.ndarray  # max projection, float32, camera counts when `unit == "um"`
    mean: np.ndarray  # mean projection: noise averages down over z, so a dim object shows here first
    um_per_px: float  # 1.0 when only a rendered image was given
    unit: str = "um"  # "px" when the frame came from a rendered image
    image_b64: str | None = None  # the standard render the model is shown
    _objects: list[dict] | None = field(default=None, repr=False)

    @classmethod
    def from_volume(cls, timepoint: int, volume: np.ndarray, voxel_um=VOXEL_UM, image_b64=None) -> Frame:
        f = max(1, -(-max(volume.shape[1:]) // _KEEP_PX))
        h, w = (volume.shape[1] // f) * f, (volume.shape[2] // f) * f

        def small(proj: np.ndarray) -> np.ndarray:
            return proj[:h, :w].astype(np.float32).reshape(h // f, f, w // f, f).mean(axis=(1, 3))

        return cls(timepoint, small(volume.max(axis=0)), small(volume.mean(axis=0)), voxel_um[2] * f, "um", image_b64)

    @classmethod
    def from_image(cls, timepoint: int, image_b64: str) -> Frame:
        img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("L")
        img.thumbnail((_KEEP_PX, _KEEP_PX))
        arr = np.asarray(img, dtype=np.float32)
        return cls(timepoint, arr, arr, 1.0, "px", image_b64)


@dataclass
class Scene:
    """Everything a tool may compute from, for one embryo at one timepoint."""

    frames: dict[int, Frame]
    timepoint: int
    volume: np.ndarray | None = None  # (Z, Y, X) of the current timepoint
    voxel_um: tuple[float, float, float] = VOXEL_UM
    object_um: tuple[float, float] = OBJECT_UM
    references: dict[str, list[str]] = field(default_factory=dict)

    def frame(self, t: int | None = None) -> Frame:
        t = self.timepoint if t is None else int(t)
        if t not in self.frames:
            raise ValueError(f"T{t} is not held; held timepoints: {sorted(self.frames)}")
        return self.frames[t]

    def recent(self, n: int) -> list[Frame]:
        tps = [t for t in sorted(self.frames) if t <= self.timepoint]
        return [self.frames[t] for t in tps[-max(1, int(n)) :]]


@dataclass
class Look:
    """What a tool hands back: a small image, a few lines of numbers, or both."""

    text: str = ""
    image: np.ndarray | None = None  # uint8, 2D


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, dict]
    fn: Callable[..., Look]

    def schema(self) -> dict[str, Any]:
        props = {"why": {"type": "string", "description": "What you expect this look to settle, in a few words."}}
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {"type": "object", "properties": {**props, **self.properties}, "required": ["why"]},
        }


TOOLS: dict[str, Tool] = {}


def tool(description: str, **properties: dict):
    """Register an analysis tool under its function name."""

    def register(fn: Callable[..., Look]) -> Callable[..., Look]:
        TOOLS[fn.__name__] = Tool(fn.__name__, " ".join(description.split()), properties, fn)
        return fn

    return register


# --- Shared arithmetic -------------------------------------------------------


def _noise(img: np.ndarray) -> tuple[float, float]:
    """Background level and noise (robust: median and scaled MAD)."""
    med = float(np.median(img))
    return med, float(1.4826 * np.median(np.abs(img - med)))


def _flatten(img: np.ndarray) -> np.ndarray:
    """Subtract the background, including camera column/row pattern and slow gradients.

    The background at (y, x) is the column median plus the row median. A first
    pass finds what stands out; the second takes the medians without it, so a
    large object does not drag down the rows and columns it sits in.
    """
    med = float(np.median(img))

    def minus_medians(data: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a row that is all object has no median
            cols, rows = np.nanmedian(data, axis=0), np.nanmedian(data, axis=1)
        return img - np.nan_to_num(cols, nan=med)[None, :] - np.nan_to_num(rows, nan=med)[:, None] + med

    first = minus_medians(img)
    smooth = ndimage.gaussian_filter(first - med, 4.0)
    standing_out = ndimage.binary_dilation(smooth > 3 * _noise(smooth)[1], iterations=6)
    return minus_medians(np.where(standing_out, np.nan, img)) if standing_out.any() else first


def _stretch(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0, gamma: float = 1.0, limits=None) -> np.ndarray:
    lo, hi = limits if limits is not None else np.percentile(img, [low_pct, high_pct])
    out = np.clip((img - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(img, dtype=np.float32)
    return (out ** (1.0 / max(gamma, 0.05)) * 255).astype(np.uint8)


def _fit(arr: np.ndarray, long_edge: int = 640) -> np.ndarray:
    """Resize so the long edge is `long_edge` (small crops are enlarged)."""
    scale = long_edge / max(arr.shape)
    size = (max(1, round(arr.shape[1] * scale)), max(1, round(arr.shape[0] * scale)))
    return np.asarray(Image.fromarray(arr).resize(size, Image.Resampling.LANCZOS))


def to_jpeg_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")


def _edges(sl: tuple[slice, slice], shape: tuple[int, ...]) -> list[str]:
    ys, xs = sl
    hit = [("top", ys.start <= 1), ("bottom", ys.stop >= shape[0] - 1), ("left", xs.start <= 1), ("right", xs.stop >= shape[1] - 1)]
    return [name for name, touching in hit if touching]


def detect(frame: Frame, object_um: tuple[float, float] = OBJECT_UM) -> list[dict]:
    """Objects standing above the background, largest signal first.

    On the mean projection: flatten the background, smooth at a fraction of the
    expected object size (so an object too dim to see pixel by pixel still adds
    up), threshold at 5 sigma of the smoothed background, and measure each
    connected region.
    """
    if frame._objects is not None:
        return frame._objects
    flat = _flatten(frame.mean)
    med, sigma = _noise(flat)
    known = frame.unit == "um"
    smooth_px = max(1.0, object_um[1] / 8 / frame.um_per_px) if known else max(1.0, min(flat.shape) / 40)
    smooth = ndimage.gaussian_filter(flat - med, smooth_px)
    _, smooth_sigma = _noise(smooth)
    objects: list[dict] = []
    if sigma > 0 and smooth_sigma > 0:
        labels, n = ndimage.label(smooth > 5 * smooth_sigma)
        for i, sl in enumerate(ndimage.find_objects(labels), start=1):
            mask = labels[sl] == i
            if mask.sum() < 4:
                continue
            ys, xs = np.nonzero(mask)
            # Full axes of the equivalent ellipse, from the second moments.
            evals = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])) + np.eye(2) * 1e-6)
            long_, short = (4 * np.sqrt(evals[::-1]) * frame.um_per_px).tolist()
            signal = float((flat[sl][mask] - med).sum())
            kind = "unknown size"
            if known:
                ratio = long_ / object_um[0], short / object_um[1]
                kind = "embryo-sized" if all(0.5 <= r <= 1.6 for r in ratio) else ("smaller than an embryo" if ratio[0] < 0.5 else "not embryo-shaped")
            objects.append({
                "x": (sl[1].start + xs.mean()) * frame.um_per_px,
                "y": (sl[0].start + ys.mean()) * frame.um_per_px,
                "long": long_, "short": short, "kind": kind,
                "snr": float((flat[sl][mask] - med).mean() / sigma),
                "signal": signal, "edges": _edges(sl, flat.shape), "slice": sl,
            })
    objects.sort(key=lambda o: -o["signal"])
    frame._objects = objects
    return objects


def main_object(frame: Frame, object_um=OBJECT_UM) -> dict | None:
    """The embryo-sized object if there is one, else the strongest object."""
    objs = detect(frame, object_um)
    return next((o for o in objs if o["kind"] == "embryo-sized"), objs[0] if objs else None)


def _describe(o: dict, unit: str) -> str:
    edges = f", touching the {' and '.join(o['edges'])} edge" if o["edges"] else ""
    return (f"{o['kind']} object at (x={o['x']:.0f}, y={o['y']:.0f}) {unit}, "
            f"{o['long']:.0f} x {o['short']:.0f} {unit}, mean SNR {o['snr']:.1f}{edges}")


def _field(frame: Frame) -> str:
    h, w = frame.xy.shape
    return f"field {w * frame.um_per_px:.0f} x {h * frame.um_per_px:.0f} {frame.unit}"


def _region(scene: Scene, frame: Frame, region: Any) -> tuple[float, float, float, float]:
    """A region as fractions (x0, y0, x1, y1) of the field."""
    if isinstance(region, (list, tuple)) and len(region) == 4:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in region)
        if x1 - x0 > 0.01 and y1 - y0 > 0.01:
            return x0, y0, x1, y1
        raise ValueError("region must be [x0, y0, x1, y1] as fractions of the field, x1 > x0 and y1 > y0")
    obj = main_object(frame, scene.object_um) if region != "field" else None
    if obj is None:
        return 0.0, 0.0, 1.0, 1.0
    h, w = frame.xy.shape
    sl, pad = obj["slice"], 0.15
    dy, dx = (sl[0].stop - sl[0].start) * pad, (sl[1].stop - sl[1].start) * pad
    return (max(0.0, (sl[1].start - dx) / w), max(0.0, (sl[0].start - dy) / h),
            min(1.0, (sl[1].stop + dx) / w), min(1.0, (sl[0].stop + dy) / h))


_T = {"type": "integer", "description": "Timepoint to use; default is the current one. Earlier timepoints are held as XY projections."}
_REGION = {"description": 'Where to look: "object" (the detected embryo, the default when there is one), "field" (the whole field of view), or [x0, y0, x1, y1] as fractions of the field.'}
_PCT = {
    "low_pct": {"type": "number", "description": "Percentile mapped to black (default 1)."},
    "high_pct": {"type": "number", "description": "Percentile mapped to white (default 99). Lower it, e.g. 90, to pull faint signal out of the background."},
}


# --- Viewing -----------------------------------------------------------------


@tool(
    """Re-render the frame your way. Choose the projection axis (xy from above, xz or yz from the side),
    a range of z planes instead of the whole stack (a max projection hides which fold is in front; a thin
    range or a single plane shows it), a region to enlarge, and the contrast (percentile limits, gamma > 1
    brightens faint signal, flatten removes camera stripes and background gradients).
    axis "standard" returns the standard three-view render of the current or an earlier timepoint.""",
    t=_T,
    axis={"type": "string", "enum": ["xy", "xz", "yz", "standard"]},
    z_from={"type": "integer", "description": "First z plane (xy only, current timepoint)."},
    z_to={"type": "integer", "description": "Last z plane, inclusive."},
    region=_REGION,
    projection={"type": "string", "enum": ["max", "mean"], "description": "max (default) shows the brightest structure; mean averages the noise down over z, so a dim object shows better."},
    gamma={"type": "number"},
    flatten={"type": "boolean"},
    **_PCT,
)
def view(scene: Scene, t=None, axis="xy", z_from=None, z_to=None, region=None, projection="max", low_pct=1.0, high_pct=99.0, gamma=1.0, flatten=False, **_) -> Look:
    frame = scene.frame(t)
    if axis == "standard":
        if not frame.image_b64:
            raise ValueError(f"no standard render is held for T{frame.timepoint}")
        return Look(f"T{frame.timepoint}, standard three-view render.", np.asarray(_decode(frame.image_b64)))
    x0, y0, x1, y1 = _region(scene, frame, region)
    current = frame.timepoint == scene.timepoint and scene.volume is not None
    note = ""
    project = np.mean if projection == "mean" else np.max
    if current:
        vol = scene.volume
        assert vol is not None
        nz, h, w = vol.shape
        ys, xs = slice(int(y0 * h), max(int(y0 * h) + 1, int(y1 * h))), slice(int(x0 * w), max(int(x0 * w) + 1, int(x1 * w)))
        za = 0 if z_from is None else min(nz - 1, max(0, int(z_from)))
        zb = nz - 1 if z_to is None else min(nz - 1, max(za, int(z_to)))
        sub = vol[za : zb + 1, ys, xs]
        dz, dy, dx = scene.voxel_um
        if axis == "xy":
            img = project(sub, axis=0).astype(np.float32)
        else:
            img = project(sub, axis=1 if axis == "xz" else 2).astype(np.float32)
            lateral = dx if axis == "xz" else dy
            # Planes are coarser than pixels: stretch z to its physical height.
            img = np.asarray(Image.fromarray(img).resize((img.shape[1], max(1, round(img.shape[0] * dz / lateral))), Image.Resampling.BILINEAR))
        note = f", z planes {za}-{zb} of 0-{nz - 1} ({(zb - za + 1) * dz:.0f} um)"
    else:
        if axis != "xy" or z_from is not None or z_to is not None:
            raise ValueError("only the XY projection is held for this timepoint; z ranges and side views need the current volume")
        held = frame.mean if projection == "mean" else frame.xy
        h, w = held.shape
        img = held[int(y0 * h) : max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w) : max(int(x0 * w) + 1, int(x1 * w))]
    if flatten and axis == "xy":
        img = _flatten(img)
    h, w = frame.xy.shape
    size = f"{(x1 - x0) * w * frame.um_per_px:.0f} x {(y1 - y0) * h * frame.um_per_px:.0f} {frame.unit}"
    text = (f"T{frame.timepoint} {axis} {projection} projection{note}; region x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f} of the field ({size}); "
            f"contrast {low_pct:g}-{high_pct:g} percentile, gamma {gamma:g}{', flattened' if flatten else ''}.")
    return Look(text, _fit(_stretch(img, low_pct, high_pct, gamma)))


@tool(
    """Put the reference example of two stages either side of the current frame, at the same size,
    to settle which of two neighbouring stages it is.""",
    stage_a={"type": "string"},
    stage_b={"type": "string"},
)
def compare_references(scene: Scene, stage_a: str = "", stage_b: str = "", **_) -> Look:
    frame = scene.frame()
    panels: list[tuple[str, Image.Image]] = []
    for label, b64s in ((stage_a, scene.references.get(stage_a)), ("CURRENT", [frame.image_b64] if frame.image_b64 else None), (stage_b, scene.references.get(stage_b))):
        if not b64s:
            raise ValueError(f"no image for {label!r}; stages with references: {sorted(scene.references)}")
        panels.append((label.upper(), _decode(b64s[-1])))
    height = 420
    sized = [(label, im.resize((round(im.width * height / im.height), height))) for label, im in panels]
    canvas = Image.new("L", (sum(im.width for _, im in sized) + 8 * (len(sized) - 1), height + 16), 0)
    x = 0
    for label, im in sized:
        canvas.paste(im, (x, 16))
        ImageDraw.Draw(canvas).text((x + 4, 2), label, fill=255)
        x += im.width + 8
    canvas.thumbnail((1600, 1600))
    return Look(f"Left: reference {stage_a}. Middle: current frame T{frame.timepoint}. Right: reference {stage_b}.", np.asarray(canvas))


@tool(
    """Film strip of the last n timepoints (XY projection) on ONE shared contrast scale, oldest first,
    so brightness and position are comparable between frames: shows an object dimming, moving across the
    field, or the shape changing over time.""",
    n={"type": "integer", "description": "How many timepoints, 2-8 (default 6)."},
    region=_REGION,
    **_PCT,
)
def timeline(scene: Scene, n=6, region="field", low_pct=1.0, high_pct=99.9, **_) -> Look:
    frames = scene.recent(min(8, max(2, int(n))))
    x0, y0, x1, y1 = _region(scene, frames[-1], region)
    h, w = frames[-1].xy.shape
    frames = [f for f in frames if f.xy.shape == (h, w)]
    crops = [f.xy[int(y0 * h) : max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w) : max(int(x0 * w) + 1, int(x1 * w))] for f in frames]
    limits = np.percentile(np.concatenate([c.ravel() for c in crops]), [low_pct, high_pct])
    tiles = [_fit(_stretch(c, limits=limits), 300) for c in crops]
    th, tw = tiles[0].shape
    cols = min(4, len(tiles))
    rows = -(-len(tiles) // cols)
    canvas = Image.new("L", (cols * (tw + 4), rows * (th + 16)), 40)
    for i, (f, tile) in enumerate(zip(frames, tiles)):
        px, py = (i % cols) * (tw + 4), (i // cols) * (th + 16)
        canvas.paste(Image.fromarray(tile), (px, py + 14))
        ImageDraw.Draw(canvas).text((px + 2, py + 1), f"T{f.timepoint}", fill=255)
    return Look(f"T{frames[0].timepoint} to T{frames[-1].timepoint}, one shared contrast scale ({limits[0]:.0f}-{limits[1]:.0f}); "
                f"region x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f} of the field.", np.asarray(canvas))


# --- Measuring ---------------------------------------------------------------


@tool(
    """Intensity statistics of a frame: background level and noise, the bright tail, how many pixels stand
    above the noise, saturation, and whether neighbouring pixels are correlated (structure) or not (pure
    noise). Use it to tell signal from camera noise, and a dark or saturated frame from a real one.""",
    t=_T,
)
def intensity_stats(scene: Scene, t=None, **_) -> Look:
    frame = scene.frame(t)
    img = frame.xy
    med, sigma = _noise(img)
    flat = _flatten(img)
    fmed, fsigma = _noise(flat)
    p1, p99, p999 = np.percentile(img, [1, 99, 99.9])
    above = float((flat > fmed + 5 * fsigma).mean()) if fsigma > 0 else 0.0
    top = float((img >= img.max()).mean()) if img.max() > med else 1.0
    corr = float(np.corrcoef(flat[:, :-1].ravel(), flat[:, 1:].ravel())[0, 1]) if fsigma > 0 else 0.0
    lines = [
        f"T{frame.timepoint} XY projection ({'camera counts' if frame.unit == 'um' else '8-bit rendered image, not camera counts'}), {_field(frame)}.",
        f"background {med:.0f}, noise sigma {sigma:.1f}; min {img.min():.0f}, p1 {p1:.0f}, p99 {p99:.0f}, p99.9 {p999:.0f}, max {img.max():.0f}.",
        f"brightest signal is {(p999 - med) / sigma:.1f} sigma above background." if sigma > 0 else "the frame is perfectly flat (zero variance): no camera noise at all, so this is not a real exposure.",
        f"{above:.2%} of pixels stand more than 5 sigma above the flattened background (pure noise: about 0%).",
        f"{top:.2%} of pixels sit at the maximum value{' - a plateau: the frame is saturated, clipped or constant' if top > 0.005 else ''}.",
        f"neighbouring-pixel correlation {corr:.2f} (pure noise: about 0; real structure: well above).",
    ]
    earlier = [f for f in scene.recent(9) if f.timepoint < frame.timepoint]
    if earlier:
        ref = [_noise(f.xy) for f in earlier]
        lines.append(f"earlier frames T{earlier[0].timepoint}-T{earlier[-1].timepoint}: background {np.median([r[0] for r in ref]):.0f}, "
                     f"noise sigma {np.median([r[1] for r in ref]):.1f}, p99.9 {np.median([np.percentile(f.xy, 99.9) for f in earlier]):.0f}.")
    return Look("\n".join(lines))


@tool(
    """Find objects in a frame: flatten the background, smooth at the scale of the expected object so that
    an object too dim to see by eye still adds up, threshold, and list what stands out with position, size
    in micrometres, signal-to-noise, and whether it is the size of an embryo or touches an edge of the
    field. Works on the mean projection over z, where noise averages down. Returns that projection,
    flattened and stretched hard, with each object boxed.""",
    t=_T,
)
def find_objects(scene: Scene, t=None, **_) -> Look:
    frame = scene.frame(t)
    objs = detect(frame, scene.object_um)
    flat = ndimage.gaussian_filter(_flatten(frame.mean), 2.0)
    med, sigma = _noise(flat)
    shown = _stretch(flat, limits=(med - 2 * sigma, med + max(12 * sigma, 1.0)))
    canvas = Image.fromarray(shown)
    draw = ImageDraw.Draw(canvas)
    lines = [f"T{frame.timepoint}, {_field(frame)}; expecting an object of about {scene.object_um[0]:.0f} x {scene.object_um[1]:.0f} um."]
    for i, o in enumerate(objs[:5], start=1):
        ys, xs = o["slice"]
        draw.rectangle([xs.start, ys.start, xs.stop, ys.stop], outline=255)
        draw.text((xs.start + 2, max(0, ys.start - 11)), str(i), fill=255)
        lines.append(f"{i}. {_describe(o, frame.unit)}")
    if not objs:
        lines.append("Nothing of any size stands above the background, even after flattening, averaging over z and smoothing.")
    return Look("\n".join(lines), _fit(np.asarray(canvas)))


@tool(
    """Follow the object through the time series: for each of the last n timepoints, where the main object
    is, how big, how bright relative to its brightest frame, and whether it touches an edge; then the
    net movement and its direction. Tells drift (position moves toward an edge, then gone) from dimming
    (position holds, signal falls), sudden disappearance, and an object that was never there.""",
    n={"type": "integer", "description": "How many timepoints back, 2-12 (default 8)."},
)
def track(scene: Scene, n=8, **_) -> Look:
    frames = scene.recent(min(12, max(2, int(n))))
    found = [(f, main_object(f, scene.object_um)) for f in frames]
    peak = max((o["signal"] for _, o in found if o), default=0.0)
    lines = [f"{_field(frames[-1])}; x to the right, y down."]
    for f, o in found:
        lines.append(f"T{f.timepoint}: " + (f"{_describe(o, f.unit)}, signal {o['signal'] / peak:.0%} of peak" if o else "no object above background"))
    seen = [(f, o) for f, o in found if o and o["kind"] != "smaller than an embryo"]
    if len(seen) >= 2:
        (f0, a), (f1, b) = seen[0], seen[-1]
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        steps = max(1, len(seen) - 1)
        heading = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("bottom (down)" if dy > 0 else "top (up)")
        moved = (f"moved {np.hypot(dx, dy):.0f} {f1.unit} ({dx:+.0f} x, {dy:+.0f} y), toward the {heading} edge, about {np.hypot(dx, dy) / steps:.1f} {f1.unit} per frame"
                 if np.hypot(dx, dy) > 0.1 * scene.object_um[1] else "did not move")
        lines.append(f"From T{f0.timepoint} to T{f1.timepoint} the object {moved}; signal went {a['signal'] / peak:.0%} -> {b['signal'] / peak:.0%} of peak.")
    if seen and seen[-1][0].timepoint != frames[-1].timepoint:
        f, o = seen[-1]
        lines.append(f"Last seen at T{f.timepoint}" + (f", touching the {' and '.join(o['edges'])} edge." if o["edges"] else ", well inside the field."))
    if not seen:
        lines.append("No embryo-sized or larger object in any of these frames.")
    return Look("\n".join(lines))


@tool(
    """Difference between the current frame and an earlier one (current minus earlier, mean XY projection):
    mid-grey is no change, bright is signal gained, dark is signal lost. With the correlation between the
    two frames and where signal was lost and gained.""",
    back={"type": "integer", "description": "How many held timepoints back to compare against (default 1)."},
)
def difference(scene: Scene, back=1, **_) -> Look:
    frames = scene.recent(int(back) + 1)
    if len(frames) < 2:
        raise ValueError("no earlier timepoint is held")
    old, new = frames[0], frames[-1]
    if old.xy.shape != new.xy.shape:
        raise ValueError("the two frames differ in size")
    a, b = _flatten(old.mean), _flatten(new.mean)
    diff = ndimage.gaussian_filter(b - a, 2.0)
    scale = max(float(np.percentile(np.abs(diff), 99.9)), 1e-6)
    sigma = _noise(b - a)[1]
    lines = [f"T{new.timepoint} minus T{old.timepoint}. Correlation between the frames {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.2f} (same scene: near 1; unrelated: near 0)."]
    for name, part in (("lost", np.clip(-diff, 0, None)), ("gained", np.clip(diff, 0, None))):
        strong = part > max(5 * sigma / 4, 0.25 * scale)  # the smoothing cut the noise about fourfold
        if strong.mean() > 0.002:
            cy, cx = ndimage.center_of_mass(part * strong)
            lines.append(f"signal {name} around (x={cx * new.um_per_px:.0f}, y={cy * new.um_per_px:.0f}) {new.unit}, over {strong.mean():.1%} of the field.")
        else:
            lines.append(f"no signal {name}.")
    return Look("\n".join(lines), _fit(_stretch(diff, limits=(-scale, scale))))


@tool(
    """Signal in each z plane of the current stack: where along z the object sits, how thick it is in
    micrometres, and whether it is cut off at the first or last plane (the object has drifted in z,
    out of the imaged range).""",
)
def z_profile(scene: Scene, **_) -> Look:
    if scene.volume is None:
        raise ValueError("no volume is held for the current timepoint, only a rendered image")
    vol = scene.volume
    step = max(1, max(vol.shape[1:]) // _KEEP_PX)
    sub = vol[:, ::step, ::step].astype(np.float32)
    med, sigma = _noise(sub)
    mass = np.clip(sub - med - 3 * sigma, 0, None).sum(axis=(1, 2))
    nz, dz = len(mass), scene.voxel_um[0]
    if mass.max() <= 0:
        return Look(f"{nz} planes ({nz * dz:.0f} um): no plane holds signal above the background.")
    rel = mass / mass.max()
    held = np.nonzero(rel > 0.1)[0]
    cut = [name for name, v in (("first", rel[0]), ("last", rel[-1])) if v > 0.5]
    return Look(
        f"{nz} planes, {dz:g} um apart ({nz * dz:.0f} um). Signal peaks at plane {int(rel.argmax())} and spans planes "
        f"{held[0]}-{held[-1]} ({(held[-1] - held[0] + 1) * dz:.0f} um).\n"
        f"Relative signal per plane (0-9): {''.join(str(min(9, int(v * 10))) for v in rel)}\n"
        + (f"Cut off: the {' and '.join(cut)} plane still holds more than half the peak signal, so the object extends beyond the stack."
           if cut else "Not cut off: the signal falls away before both ends of the stack.")
    )
