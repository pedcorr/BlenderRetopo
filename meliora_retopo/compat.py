"""Cross-version Blender compatibility shim.

Centralizes every API call whose behavior differs between Blender 4.x
and 5.x so the rest of the codebase can stay version-agnostic.

Summary of what's wrapped:

* ``apply_modifier``      — uses ``context.temp_override`` (required
  on 5.x when the modifier owner isn't the active object) and falls
  back to the legacy ``view_layer.objects.active = obj`` path on
  older versions that don't have ``temp_override``.
* ``merge_by_distance``   — calls ``bpy.ops.mesh.merge`` on 5.x and
  ``bpy.ops.mesh.remove_doubles`` on 4.x (both still work on 4.x,
  but ``remove_doubles`` is gone in some 5.1+ builds).
* ``join_objects``        — wraps ``bpy.ops.object.join`` in a
  ``temp_override`` with explicit ``active_object`` and
  ``selected_objects`` so the operator's poll() passes in headless
  contexts on 5.x.
* ``mode_set_on``         — switches mode safely on a specific object.
* ``transform_apply_on``  — applies transform on a specific object
  without leaking active-object state.
* ``ensure_consistent_normals_on`` — runs ``normals_make_consistent``
  on a specific object via Edit mode + temp_override.

The shim is a no-op overhead on 4.x where ``temp_override`` already
exists (it landed in 3.2); on 4.x it's just the cleanest way to call
these ops anyway.

References:
* https://developer.blender.org/docs/release_notes/5.0/python_api/
* https://devtalk.blender.org/t/deprecationwarning-passing-in-context-overrides-is-deprecated-in-favor-of-context-temp-override/27870
"""

from __future__ import annotations

import contextlib
from typing import Iterable, Optional

from .logging_setup import get_logger

_log = get_logger("compat")


def blender_version() -> tuple[int, int, int]:
    """Return Blender's ``bpy.app.version`` triple, ``(0,0,0)`` outside Blender."""
    try:
        import bpy  # type: ignore

        return tuple(bpy.app.version)  # type: ignore[return-value]
    except Exception:
        return (0, 0, 0)


def is_blender_5_or_newer() -> bool:
    return blender_version()[0] >= 5


@contextlib.contextmanager
def temp_override_for(obj, extra_selected: Optional[Iterable] = None):
    """Yield a context with ``obj`` selected, active, and in the override dict.

    Belt-and-suspenders: many Blender operators (notably
    ``transform_apply`` and ``modifier_apply`` on 5.x) call ``poll()``
    against the *actual* selection state, not the override dict. We
    explicitly mutate ``select_set``/``view_layer.objects.active`` AND
    wrap with ``context.temp_override`` when available, then restore
    the prior state on exit.
    """
    import bpy  # type: ignore

    selected = [obj] + [o for o in (extra_selected or []) if o is not None and o is not obj]
    view_layer = bpy.context.view_layer

    prev_active = view_layer.objects.active
    prev_selection: list = []
    for o in view_layer.objects:
        try:
            if o.select_get():
                prev_selection.append(o)
        except Exception:
            pass

    def _apply(state_selected, state_active):
        # Clear current selection then apply desired state.
        for o in view_layer.objects:
            try:
                o.select_set(False)
            except Exception:
                pass
        for o in state_selected:
            try:
                if o is not None and o.name in view_layer.objects:
                    o.select_set(True)
            except Exception:
                pass
        try:
            view_layer.objects.active = state_active
        except Exception:
            pass

    _apply(selected, obj)

    temp_override = getattr(bpy.context, "temp_override", None)
    try:
        if temp_override is not None:
            with temp_override(active_object=obj, selected_objects=selected, object=obj):
                yield
        else:
            yield
    finally:
        try:
            _apply(prev_selection, prev_active)
        except Exception:
            pass


def apply_modifier(obj, modifier_name: str) -> None:
    """Apply ``modifier_name`` on ``obj`` regardless of active-object state.

    On Blender 5.x ``bpy.ops.object.modifier_apply`` polls the active
    object explicitly — passing a dict override raises, so we must use
    ``temp_override``.
    """
    import bpy  # type: ignore

    with temp_override_for(obj):
        bpy.ops.object.modifier_apply(modifier=modifier_name)


def merge_by_distance(obj, threshold: float) -> None:
    """Merge duplicate vertices on ``obj`` by proximity threshold.

    Uses ``bmesh.ops.remove_doubles`` which handles vertex deduplication
    and the resulting duplicate-edge collapse in one atomic operation.
    """
    import bmesh  # type: ignore

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(threshold))
    after = len(bm.verts)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    _log.info("merge_by_distance: removed %d duplicate vertices.", before - after)


def join_objects(active, others: Iterable) -> None:
    """Join ``others`` into ``active`` using a safe context override."""
    import bpy  # type: ignore

    selected = list(others) + [active]
    with temp_override_for(active, extra_selected=selected):
        # Belt and suspenders: ensure selection reflects the override
        # even on Blender versions that don't auto-sync select_set.
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        for o in selected:
            o.select_set(True)
        bpy.context.view_layer.objects.active = active
        bpy.ops.object.join()


def ensure_object_mode() -> None:
    """Leave Edit/Sculpt/whatever mode so object-level operators can run.

    Operators like ``select_all``, ``duplicate`` and ``modifier_apply``
    poll for Object Mode; a user coming straight from sculpting (the
    normal retopo workflow!) would otherwise get a cryptic
    "poll() failed, context is incorrect" error.
    """
    import bpy  # type: ignore

    obj = getattr(bpy.context, "active_object", None)
    if obj is not None and obj.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception as exc:
            _log.warning("Could not switch to Object Mode: %s", exc)


def mode_set_on(obj, mode: str) -> None:
    """Switch ``obj`` into ``mode`` regardless of current active state."""
    import bpy  # type: ignore

    with temp_override_for(obj):
        if obj.mode != mode:
            bpy.ops.object.mode_set(mode=mode)


def transform_apply_on(
    obj,
    location: bool = False,
    rotation: bool = True,
    scale: bool = True,
) -> None:
    """Bake location/rotation/scale into mesh data for a specific object."""
    import bpy  # type: ignore

    with temp_override_for(obj):
        bpy.ops.object.transform_apply(location=location, rotation=rotation, scale=scale)


def ensure_consistent_normals_on(obj) -> None:
    """Run ``mesh.normals_make_consistent(inside=False)`` on ``obj``."""
    import bpy  # type: ignore

    with temp_override_for(obj):
        prev_mode = obj.mode
        if prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        if prev_mode not in ("OBJECT", "EDIT"):
            try:
                bpy.ops.object.mode_set(mode=prev_mode)
            except Exception:
                pass


def builtin_color_shader():
    """Return the GPU shader for solid-color drawing on any 4.x/5.x build.

    The name has been ``UNIFORM_COLOR`` since 3.4. Older 2.8x/3.0
    builds used ``2D_UNIFORM_COLOR`` / ``3D_UNIFORM_COLOR``; the
    fallback covers those without affecting modern builds.
    """
    import gpu  # type: ignore

    for name in ("UNIFORM_COLOR", "3D_UNIFORM_COLOR", "2D_UNIFORM_COLOR"):
        try:
            return gpu.shader.from_builtin(name)
        except Exception:
            continue
    raise RuntimeError("No suitable builtin GPU color shader found.")
