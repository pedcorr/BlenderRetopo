"""Step 5 — Field computations.

This is the math core of the v2 hybrid pipeline. Four functions, each
solving a problem the template layer alone cannot:

* ``parallel_transport_frames`` — loop rotation on twisted/curved limbs
* ``local_cross_field``         — patch orientation in gap regions
* ``principal_curvature_direction`` — grid alignment on open surfaces
* ``sharp_edge_flow_directions``    — topology flow near hard edges

All math here is *local*: each call operates only on the region it is
handed. There is no global solve, which keeps the pipeline parallel-
friendly and lets each part be reprocessed without disturbing others.

Module discipline: the math itself (transport frames, cross-field
weighting, SVD direction extraction) does not import ``bpy``. Only
the helpers that walk a real Blender mesh do. This is what makes the
module unit-testable from plain CPython.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from . import constants
from .logging_setup import get_logger

_log = get_logger("field")


# ---------------------------------------------------------------------------
# 5a. Parallel transport frames
# ---------------------------------------------------------------------------


def parallel_transport_frames(medial_axis: Sequence, initial_normal):
    """Propagate an orientation frame along ``medial_axis`` without twist.

    Returns a list of ``(position, tangent, normal, binormal)`` tuples,
    one per medial-axis vertex. Each frame is the correct cross-section
    orientation at that point along the spine.

    The classical Bishop-style construction is used: at each step the
    incremental rotation needed to align the previous tangent with the
    next one is applied to the carried normal. When two consecutive
    tangents are colinear the rotation is the identity, so the frame
    transports unchanged — straight axes accumulate zero twist.
    """
    import mathutils  # type: ignore — provided by Blender, but also pure python

    n = len(medial_axis)
    if n < 2:
        return []

    initial = _coerce_vec(initial_normal)
    tangent = _safe_normalize(medial_axis[1] - medial_axis[0])

    normal = initial - initial.dot(tangent) * tangent
    if normal.length < constants.EPSILON:
        normal = tangent.orthogonal()
    normal = _safe_normalize(normal)

    frames: list = []
    for i in range(n - 1):
        binormal = _safe_normalize(tangent.cross(normal))
        frames.append((_coerce_vec(medial_axis[i]), tangent.copy(), normal.copy(), binormal.copy()))

        if i + 1 < n - 1:
            next_tangent = _safe_normalize(medial_axis[i + 2] - medial_axis[i + 1])
        else:
            next_tangent = tangent

        axis = tangent.cross(next_tangent)
        if axis.length > constants.EPSILON:
            angle = tangent.angle(next_tangent, 0.0)
            if angle > constants.EPSILON:
                q = mathutils.Quaternion(_safe_normalize(axis), angle)
                normal = _safe_normalize(q @ normal)
        tangent = next_tangent

    frames.append(
        (
            _coerce_vec(medial_axis[-1]),
            tangent,
            normal,
            _safe_normalize(tangent.cross(normal)),
        )
    )
    return frames


# ---------------------------------------------------------------------------
# 5b. Local cross-field for patch orientation
# ---------------------------------------------------------------------------


def local_cross_field(gap_samples: Sequence, boundary_constraints: Sequence):
    """Interpolate dominant flow direction across a gap region.

    Each gap sample is influenced by every boundary edge direction with
    inverse-square distance weighting. Per-sample directions are
    averaged into a single dominant flow vector that the patch placer
    uses to pre-rotate the patch before Shrinkwrap projection.
    """
    from mathutils import Vector  # type: ignore

    default = Vector((0.0, 0.0, 1.0))
    if not boundary_constraints or not gap_samples:
        return default

    power = constants.CROSS_FIELD_DIST_POWER
    weighted_dirs: list = []

    for sample in gap_samples:
        weight_sum = 0.0
        dir_sum = Vector((0.0, 0.0, 0.0))
        for pos, direction in boundary_constraints:
            dist = (sample.position - pos).length
            weight = 1.0 / ((dist ** power) + constants.EPSILON)
            dir_sum += direction * weight
            weight_sum += weight
        if weight_sum > 0.0:
            weighted_dirs.append(dir_sum / weight_sum)

    if not weighted_dirs:
        return default
    avg = Vector((0.0, 0.0, 0.0))
    for d in weighted_dirs:
        avg += d
    avg /= len(weighted_dirs)
    return _safe_normalize(avg) if avg.length > constants.EPSILON else default


def extract_boundary_edge_directions(obj, vg_name: str):
    """Return ``(midpoint, direction)`` for every edge inside a vertex group.

    Used to feed ``local_cross_field`` with constraints lifted from
    already-placed templates' boundary loops.
    """
    from mathutils import Vector  # type: ignore

    vg = obj.vertex_groups.get(vg_name) if obj is not None else None
    if vg is None:
        return []

    mesh = obj.data
    mw = obj.matrix_world

    vg_index = vg.index
    vg_verts = {
        v.index for v in mesh.vertices if any(g.group == vg_index for g in v.groups)
    }
    if not vg_verts:
        return []

    constraints: list = []
    for edge in mesh.edges:
        v0, v1 = edge.vertices
        if v0 in vg_verts and v1 in vg_verts:
            p0 = mw @ mesh.vertices[v0].co
            p1 = mw @ mesh.vertices[v1].co
            mid = (p0 + p1) / 2.0
            direction = _safe_normalize(p1 - p0)
            constraints.append((mid, direction))
    return constraints


# ---------------------------------------------------------------------------
# 5c. Principal curvature direction (via normal-variance SVD)
# ---------------------------------------------------------------------------


def principal_curvature_direction(samples: Sequence):
    """Direction of *least* normal variance = natural surface flow."""
    return _curvature_axis(samples, take_index=-1, fallback=(0.0, 1.0, 0.0))


def secondary_curvature_direction(samples: Sequence):
    """Direction of *greatest* normal variance = cross-loop axis."""
    return _curvature_axis(samples, take_index=0, fallback=(1.0, 0.0, 0.0))


def _curvature_axis(samples: Sequence, take_index: int, fallback: tuple[float, float, float]):
    import numpy as np
    from mathutils import Vector  # type: ignore

    if len(samples) < 3:
        return Vector(fallback)

    normals = np.array(
        [[s.normal.x, s.normal.y, s.normal.z] for s in samples],
        dtype=np.float64,
    )
    centered = normals - normals.mean(axis=0)
    try:
        _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        _log.warning("SVD failed in curvature direction: %s", exc)
        return Vector(fallback)
    axis = vh[take_index]
    v = Vector((float(axis[0]), float(axis[1]), float(axis[2])))
    return _safe_normalize(v) if v.length > constants.EPSILON else Vector(fallback)


# ---------------------------------------------------------------------------
# 5d. Sharp edge flow constraints (hard surface)
# ---------------------------------------------------------------------------


def sharp_edge_flow_directions(obj, angle_threshold: float = constants.SHARP_EDGE_ANGLE):
    """Return ``(midpoint, direction)`` for every sharp edge on ``obj``.

    A sharp edge is one whose two incident faces have an angle between
    their normals greater than ``angle_threshold`` radians. The result
    is fed into ``local_cross_field`` as hard topology constraints.
    """
    if obj is None:
        return []
    mesh = obj.data
    mw = obj.matrix_world
    mw3 = mw.to_3x3().normalized()

    edge_faces: dict[tuple[int, int], list] = {}
    for face in mesh.polygons:
        for ek in face.edge_keys:
            key = ek if ek[0] < ek[1] else (ek[1], ek[0])
            edge_faces.setdefault(key, []).append(face)

    constraints: list = []
    for edge in mesh.edges:
        ek = (edge.vertices[0], edge.vertices[1])
        key = ek if ek[0] < ek[1] else (ek[1], ek[0])
        faces = edge_faces.get(key, [])
        if len(faces) != 2:
            continue
        n1 = (mw3 @ faces[0].normal).normalized()
        n2 = (mw3 @ faces[1].normal).normalized()
        try:
            ang = n1.angle(n2)
        except ValueError:
            continue
        if ang > angle_threshold:
            p0 = mw @ mesh.vertices[edge.vertices[0]].co
            p1 = mw @ mesh.vertices[edge.vertices[1]].co
            mid = (p0 + p1) / 2.0
            direction = _safe_normalize(p1 - p0)
            constraints.append((mid, direction))
    return constraints


def is_hard_surface(curvature_variance: float, thickness_variance: float) -> bool:
    """Heuristic — low curvature AND low thickness variance imply hard surface."""
    return (
        curvature_variance < constants.HARD_SURFACE_CV_MAX
        and thickness_variance < constants.HARD_SURFACE_TV_MAX
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _safe_normalize(v):
    """Normalize ``v``; return a zero-length vector unchanged.

    Avoids the silent NaN-explosion that happens when callers normalize
    a degenerate cross-product or a zero-length difference vector.
    """
    if v.length < constants.EPSILON:
        return v.copy()
    return v.normalized()


def _coerce_vec(value):
    """Ensure ``value`` is a fresh ``Vector`` we can mutate without aliasing."""
    from mathutils import Vector  # type: ignore

    if isinstance(value, Vector):
        return value.copy()
    return Vector(value)
