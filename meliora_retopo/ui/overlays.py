"""Viewport overlays — confidence color per part on the sculpt.

Uses ``gpu`` + ``bgl`` to draw a translucent quad per FaceSample
position, colored by the manifest entry's confidence and pose
confidence. Toggled via the ``show_overlays`` PropertyGroup field.
"""

from __future__ import annotations

import bpy  # type: ignore
from bpy.types import SpaceView3D  # type: ignore

from ..logging_setup import get_logger

_log = get_logger("ui.overlays")

# Color table — RGBA tuples in [0, 1].
_COLORS = {
    "green":  (0.20, 0.85, 0.30, 0.30),
    "yellow": (0.95, 0.85, 0.20, 0.30),
    "orange": (0.95, 0.55, 0.10, 0.30),
    "red":    (0.95, 0.20, 0.20, 0.40),
    "blue":   (0.30, 0.55, 0.95, 0.30),
}

# Flow guide stroke colors — committed strokes vs the one being drawn.
_GUIDE_COLOR = (0.95, 0.55, 0.10, 0.95)
_GUIDE_ACTIVE_COLOR = (1.00, 0.85, 0.25, 1.00)

_draw_handle = None


def _classify_color(entry) -> tuple[float, float, float, float]:
    if entry.confidence == "high" and entry.pose_confidence == "high":
        return _COLORS["green"]
    if entry.stats.hard_surface:
        return _COLORS["orange"]
    if entry.flagged:
        return _COLORS["blue"]
    if entry.confidence in ("medium",) or entry.pose_confidence in ("medium",):
        return _COLORS["yellow"]
    if entry.confidence == "low" or entry.pose_confidence == "low":
        return _COLORS["red"]
    return _COLORS["green"]


def _draw_guide_strokes(gpu, batch_for_shader, shader, scene) -> None:  # pragma: no cover
    """Draw committed guide strokes plus the in-progress one."""
    from .operators import _RUNTIME, get_guide_strokes

    props = getattr(scene, "meliora_retopo", None)
    if props is None or not props.show_guides:
        return

    strokes = get_guide_strokes(scene)
    runtime = _RUNTIME.get(scene.name) or {}
    active = runtime.get("guide_stroke_active")

    to_draw = [(s, _GUIDE_COLOR) for s in strokes]
    if active and len(active) >= 2:
        to_draw.append((active, _GUIDE_ACTIVE_COLOR))
    if not to_draw:
        return

    gpu.state.line_width_set(3.0)
    for stroke, color in to_draw:
        coords = [tuple(p) for p in stroke]
        if len(coords) < 2:
            continue
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": coords})
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)
    gpu.state.line_width_set(1.0)


def _draw_callback() -> None:  # pragma: no cover — runtime-only
    """Per-frame draw callback. Cheap — points + guide polylines only."""
    try:
        import gpu  # type: ignore
        from gpu_extras.batch import batch_for_shader  # type: ignore
    except Exception:
        return

    from ..compat import builtin_color_shader
    from .operators import _RUNTIME

    scene = bpy.context.scene
    props = getattr(scene, "meliora_retopo", None)
    if props is None:
        return

    try:
        shader = builtin_color_shader()
    except Exception:
        return
    gpu.state.blend_set("ALPHA")

    try:
        _draw_guide_strokes(gpu, batch_for_shader, shader, scene)
    except Exception:
        pass

    runtime = _RUNTIME.get(scene.name) or {}
    mf = runtime.get("manifest")
    if mf and props.show_overlays:
        gpu.state.point_size_set(6.0)
        for entry in mf.values():
            color = _classify_color(entry)
            coords = [(s.position.x, s.position.y, s.position.z) for s in entry.stats.samples]
            if not coords:
                continue
            batch = batch_for_shader(shader, "POINTS", {"pos": coords})
            shader.bind()
            shader.uniform_float("color", color)
            batch.draw(shader)

    gpu.state.blend_set("NONE")


def register() -> None:
    global _draw_handle
    if _draw_handle is not None:
        return
    try:
        _draw_handle = SpaceView3D.draw_handler_add(
            _draw_callback, (), "WINDOW", "POST_VIEW"
        )
    except Exception as exc:
        _log.warning("Could not register overlay draw handler: %s", exc)


def unregister() -> None:
    global _draw_handle
    if _draw_handle is None:
        return
    try:
        SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
    except Exception:
        pass
    _draw_handle = None
