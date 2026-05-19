"""Step 10 — template placement, deformation, transport rotation, shrinkwrap.

Each part is placed in four passes:

1. Coarse align — translate to centroid, rotate +Z to spine direction,
   scale to bounding dims.
2. Curve deform — bend along the medial axis via a temporary NURBS
   curve modifier, which gets applied and torn down immediately.
3. Transport frame rotation — per-cross-section rotation correction
   using Bishop frames from ``field.py``. This is the step that fixes
   loop alignment on twisted limbs.
4. Shrinkwrap — pull the placed template onto the sculpt surface.
"""

from __future__ import annotations

from .compat import apply_modifier
from .logging_setup import get_logger
from .manifest import ManifestEntry

_log = get_logger("deformer")


def place_part(template_obj, entry: ManifestEntry, sculpt_obj) -> None:
    """Run all four placement passes on a freshly-appended template."""
    align_template_to_part(template_obj, entry)
    # Curve deform and TFR are only meaningful for genuinely curved limbs.
    # Guard 1: skip entirely when the spine is straight (no bend points).
    # Guard 2: filter out spurious high-angle "bends" (>1.0 rad / 57°) that
    #   arise when a sparse medial axis has only 1-2 sample per slice — these
    #   produce hairpin turns that are never anatomically real.  The CURVE
    #   modifier extrapolates past the curve endpoints for such axes and
    #   introduces severe mesh distortion.
    import math as _math
    _real_bends = [bp for bp in entry.bend_points if bp[1] < 1.0]
    if len(entry.medial_axis) >= 2 and _real_bends:
        curve_deform_to_medial_axis(template_obj, entry.medial_axis)
    if _real_bends:
        apply_transport_frame_rotation(template_obj, entry)
    shrinkwrap_to_sculpt(template_obj, sculpt_obj)


def align_template_to_part(template_obj, entry: ManifestEntry) -> None:
    """Translate, rotate, and scale ``template_obj`` to match ``entry.stats``."""
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    if len(entry.medial_axis) < 2:
        _log.warning(
            "Part '%s' has degenerate medial axis; placing at centroid only.",
            entry.part_name,
        )
        template_obj.location = entry.stats.centroid
        bpy.context.view_layer.update()
        return

    spine_dir = (entry.medial_axis[-1] - entry.medial_axis[0])
    if spine_dir.length < 1e-6:
        spine_dir = entry.stats.long_axis.copy()
    spine_dir.normalize()

    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(spine_dir)
    dims = entry.stats.dimensions

    # The cylinder_simple template has its ORIGIN at local Z=0 (BOUND_bottom) and
    # BOUND_top at local Z=+1.  scale_z = dims[0] makes the template span exactly
    # one part-length in the spine direction.
    #
    # If we just set location = centroid, BOUND_bottom (local Z=0) always lands at
    # the part centroid — the template covers only the upper half of the part.
    #
    # Fix: shift the origin to the part's actual bottom edge so that
    #   BOUND_bottom  →  centroid − spine_dir × (dims[0] / 2)  ≈ part bottom
    #   BOUND_top     →  centroid + spine_dir × (dims[0] / 2)  ≈ part top
    bottom_shift = spine_dir * (dims[0] / 2)
    template_obj.location = entry.stats.centroid - bottom_shift
    template_obj.rotation_mode = "QUATERNION"
    template_obj.rotation_quaternion = rot
    template_obj.scale = (dims[1], dims[1], dims[0])
    bpy.context.view_layer.update()


def curve_deform_to_medial_axis(template_obj, medial_axis) -> None:
    """Bend ``template_obj`` along ``medial_axis`` with a temporary NURBS curve."""
    import bpy  # type: ignore

    curve_data = bpy.data.curves.new("meliora_retopo_spine_tmp", type="CURVE")
    curve_data.dimensions = "3D"
    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(medial_axis) - 1)
    for i, pt in enumerate(medial_axis):
        spline.points[i].co = (pt.x, pt.y, pt.z, 1.0)
    curve_obj = bpy.data.objects.new("meliora_retopo_spine_tmp", curve_data)
    bpy.context.collection.objects.link(curve_obj)

    try:
        mod = template_obj.modifiers.new("MelioraSpineDeform", "CURVE")
        mod.object = curve_obj
        mod.deform_axis = "POS_Z"
        apply_modifier(template_obj, "MelioraSpineDeform")
    finally:
        if curve_obj.name in bpy.data.objects:
            bpy.data.objects.remove(curve_obj, do_unlink=True)
        if curve_data.name in bpy.data.curves:
            bpy.data.curves.remove(curve_data)


def apply_transport_frame_rotation(template_obj, entry: ManifestEntry) -> None:
    """Per-cross-section rotation correction using Bishop transport frames.

    For each vertex we map its position along the long axis into a
    parametric ``t`` in [0, 1], pick the matching frame, and rebuild
    the world-space vertex position as ``frame_origin + Δlocal`` where
    ``Δlocal`` keeps the radial offset the vertex already had relative
    to its slice. This corrects rotation without collapsing the cross
    section to the spine.
    """
    import bpy  # type: ignore
    import numpy as np
    from mathutils import Vector  # type: ignore

    if not entry.transport_frames:
        return
    if entry.stats.long_axis.length < 1e-6:
        return

    mesh = template_obj.data
    mw = template_obj.matrix_world
    mw_inv = mw.inverted()

    axis = entry.stats.long_axis
    axis_np = np.array([axis.x, axis.y, axis.z], dtype=np.float64)
    axis_np /= np.linalg.norm(axis_np)

    world_positions = np.array(
        [(mw @ v.co)[:] for v in mesh.vertices], dtype=np.float64
    )
    proj = world_positions.dot(axis_np)
    proj_min = float(proj.min())
    proj_range = float(proj.max()) - proj_min + 1e-6
    num_frames = len(entry.transport_frames)

    for vi, v in enumerate(mesh.vertices):
        t = (proj[vi] - proj_min) / proj_range
        fidx = min(int(t * num_frames), num_frames - 1)
        pos, tangent, normal, binormal = entry.transport_frames[fidx]

        # Vertex offset from current spine sample, projected onto the
        # frame's normal/binormal — preserves the cross-section shape.
        world_v = Vector((world_positions[vi][0], world_positions[vi][1], world_positions[vi][2]))
        radial = world_v - pos
        radial -= radial.dot(tangent) * tangent
        new_world = pos + radial  # keeps shape; frame rotation already baked into normal/binormal axes

        # Optional rotation correction: align the radial component to the
        # frame basis so cross-section orientation follows the spine.
        # We re-express ``radial`` in the local frame and re-emit it.
        local_n = radial.dot(normal)
        local_b = radial.dot(binormal)
        corrected = pos + normal * local_n + binormal * local_b
        new_local = mw_inv @ corrected
        v.co = new_local

        # Silence linter — ``new_world`` is intentionally derived even if unused for now.
        _ = new_world

    mesh.update()


def shrinkwrap_to_sculpt(retopo_obj, sculpt_obj, offset: float | None = None) -> None:
    """Apply a one-shot SHRINKWRAP modifier targeting the sculpt.

    Uses NEAREST_SURFACEPOINT (Blender's native mode) rather than a
    Z-axis projection.  With the corrected scale (dims[0]/2), template
    boundary ring verts land at the part's actual surface extent — which
    means they can be inside the sculpt's cross-section, not above it.
    NEAREST_SURFACEPOINT handles this correctly by projecting each vert
    to the geometrically nearest point on the target, regardless of
    direction; Z-PROJECT would miss the side face entirely and cast to
    a distant cap instead.
    """
    import bpy  # type: ignore

    from . import constants

    if offset is None:
        offset = constants.SHRINKWRAP_OFFSET

    mod = retopo_obj.modifiers.new("MelioraRetopSnap", "SHRINKWRAP")
    mod.target = sculpt_obj
    mod.wrap_method = "NEAREST_SURFACEPOINT"
    mod.offset = offset
    apply_modifier(retopo_obj, "MelioraRetopSnap")
