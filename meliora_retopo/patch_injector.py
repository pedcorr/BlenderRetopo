"""Step 16 — Topology patch injection at semantic zone boundaries.

Three injection strategies, one per zone_type:

  joint      → edges that straddle the joint plane within ``zone.radius`` are
               marked with ``crease_edge=1``.  No new vertices or faces are
               added, so the mesh stays 100% quads.  The crease ring is
               visible in the viewport and respected by Catmull-Clark subdiv.

  eye_socket → faces within zone.radius are deleted, leaving a clean hole.
               Boundary verts of the hole are collected before deletion so
               they can be used as anchor points for the patch inlet ring.
               If the library contains a "patches/eyes" entry it is appended,
               the inlet ring is aligned and welded to the hole boundary, and
               merge_by_distance in a subsequent finalize pass closes the seam.
               Without a library entry the hole is left open.

  limb_cap   → open boundary edges near the zone are located.  If a
               "patches/caps" entry exists in the library it is appended
               and positioned at the open boundary centroid.  The seam is
               closed by the existing finalize path.
"""

from __future__ import annotations

from typing import Optional

from .logging_setup import get_logger
from .semantic_detector import SemanticZone

_log = get_logger("patch_injector")


def inject_at_zone(
    retopo_obj,
    zone: SemanticZone,
    loop_edges: Optional[list],
    library: dict,
    sandbox_root: str,
    sculpt_obj,
    inject_concavities: bool = False,
) -> bool:
    """Inject a topology patch at ``zone`` in ``retopo_obj``.

    ``inject_concavities`` must be True to run eye_socket/mouth hole injection.
    It defaults to False because concavity detection has no anatomical context —
    on non-humanoid meshes it finds body hollows, not facial features.  Pass
    True only when the user has vertex-group hints confirming the region.

    Returns True when the mesh was modified.
    """
    if zone.zone_type == "joint":
        return _inject_joint_bisect(retopo_obj, zone)
    if zone.zone_type == "limb_cap":
        return _inject_limb_cap(retopo_obj, zone, library, sandbox_root, sculpt_obj)
    if zone.zone_type in ("eye_socket", "mouth"):
        if not inject_concavities:
            _log.debug(
                "Skipping concavity injection for '%s' (inject_concavities=False).",
                zone.label,
            )
            return False
        patch_cat = "patches/mouth" if zone.zone_type == "mouth" else "patches/eyes"
        return _inject_eye_hole(retopo_obj, zone, library, sandbox_root, sculpt_obj, patch_cat)
    _log.debug("No injection handler for zone_type '%s'.", zone.zone_type)
    return False


# ---------------------------------------------------------------------------
# Joint ring — crease marking
# ---------------------------------------------------------------------------

def _inject_joint_bisect(retopo_obj, zone: SemanticZone) -> bool:
    """Mark the existing edge loop nearest the joint plane as a seam/crease.

    Rather than bisecting the mesh (which creates tris and n-gons wherever the
    cutting plane crosses a quad at an angle), we find the edges that already
    straddle the zone plane and flag them with a crease value of 1.  This
    preserves 100% quad topology while still giving the deformation rig a
    topologically meaningful crease ring at every joint.

    The crease is visible in the viewport as a pink ring and is respected by
    the Catmull-Clark subdiv modifier — the standard way to harden a joint
    boundary in Blender without adding extra edge loops.
    """
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    mw_inv = retopo_obj.matrix_world.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    normal_ls = mw_inv.to_3x3().transposed() @ Vector(zone.normal.tolist())
    normal_ls.normalize()

    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    import numpy as np
    c = np.array(center_ls[:])
    n = np.array(normal_ls[:])

    crease_layer = bm.edges.layers.float.get("crease_edge") or \
                   bm.edges.layers.float.new("crease_edge")

    n_marked = 0
    for edge in bm.edges:
        v0 = np.array(edge.verts[0].co[:])
        v1 = np.array(edge.verts[1].co[:])
        d0 = float(np.dot(v0 - c, n))
        d1 = float(np.dot(v1 - c, n))
        if d0 * d1 >= 0:
            continue  # same side — does not straddle the plane
        t = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
        crossing = v0 + t * (v1 - v0)
        if np.linalg.norm(crossing - c) > radius_ls:
            continue
        edge[crease_layer] = 1.0
        n_marked += 1

    if n_marked == 0:
        _log.debug("Joint ring '%s': no straddling edges found.", zone.label)
        bm.free()
        return False

    bm.to_mesh(retopo_obj.data)
    bm.free()
    retopo_obj.data.update()
    _log.info("Joint ring creased at '%s': %d edges marked.", zone.label, n_marked)
    return True


# ---------------------------------------------------------------------------
# Eye socket — hole creation + aligned patch weld
# ---------------------------------------------------------------------------

def _inject_eye_hole(
    retopo_obj,
    zone: SemanticZone,
    library: dict,
    sandbox_root: str,
    sculpt_obj,
    patch_category: str = "patches/eyes",
) -> bool:
    """Delete eye socket / mouth faces, collect boundary ring, append and weld patch."""
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    patch_desc = _find_patch(library, patch_category)

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw_inv = retopo_obj.matrix_world.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    # The zone radius is derived from the dense sculpt mesh; the retopo mesh is
    # much coarser (each face can be wider than the raw zone radius).  Floor the
    # deletion radius at 2× the retopo mean edge length so we always capture at
    # least a few faces around the feature.
    bm.edges.ensure_lookup_table()
    sample_edges = bm.edges[:min(200, len(bm.edges))]
    if sample_edges:
        import numpy as _np
        mean_edge_ls = float(_np.mean([e.calc_length() for e in sample_edges]))
        radius_ls = max(radius_ls, 2.0 * mean_edge_ls)

    zone_faces = [
        f for f in bm.faces
        if (
            Vector([sum(v.co[i] for v in f.verts) / len(f.verts) for i in range(3)])
            - center_ls
        ).length < radius_ls
    ]

    if not zone_faces:
        _log.debug("No faces within zone '%s' radius.", zone.label)
        bm.free()
        return False

    # Safety guard: never delete more than 5% of the mesh in one zone.
    # A larger fraction almost always means the zone radius is miscalibrated.
    max_deletable = max(1, int(len(bm.faces) * 0.05))
    if len(zone_faces) > max_deletable:
        _log.warning(
            "Zone '%s' would delete %d/%d faces (>5%%); skipping — tune "
            "SEMANTIC_CONCAVITY_MIN_CLUSTER or zone radius.",
            zone.label, len(zone_faces), len(bm.faces),
        )
        bm.free()
        return False

    # Boundary verts: zone-face verts that also touch non-zone faces.
    # Collected BEFORE deletion so they survive as the hole boundary ring.
    zone_face_set = {f.index for f in zone_faces}
    boundary_vert_indices = set()
    for f in zone_faces:
        for v in f.verts:
            if any(lf.index not in zone_face_set for lf in v.link_faces):
                boundary_vert_indices.add(v.index)

    mw = retopo_obj.matrix_world
    boundary_verts_ws = [mw @ bm.verts[vi].co for vi in sorted(boundary_vert_indices)]

    n_deleted = len(zone_faces)
    bmesh.ops.delete(bm, geom=zone_faces, context="FACES")
    bm.to_mesh(retopo_obj.data)
    bm.free()
    retopo_obj.data.update()
    _log.info(
        "Concavity hole at zone '%s' (%s): %d faces removed, %d boundary verts.",
        zone.label, zone.zone_type, n_deleted, len(boundary_verts_ws),
    )

    if patch_desc is not None and boundary_verts_ws:
        _append_and_weld_patch(retopo_obj, zone, patch_desc, sandbox_root, boundary_verts_ws)

    return True


# ---------------------------------------------------------------------------
# Limb cap — boundary detection + optional cap patch
# ---------------------------------------------------------------------------

def _inject_limb_cap(
    retopo_obj,
    zone: SemanticZone,
    library: dict,
    sandbox_root: str,
    sculpt_obj,
) -> bool:
    """Locate open boundary edges near the zone and append a cap patch."""
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    patch_desc = _find_patch(library, "patches/caps")
    if patch_desc is None:
        _log.info("No 'patches/caps' in library for zone '%s'; skipping.", zone.label)
        return False

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    mw_inv = retopo_obj.matrix_world.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    boundary_verts = [
        v for v in bm.verts
        if any(len(e.link_faces) < 2 for e in v.link_edges)
        and (v.co - center_ls).length < radius_ls
    ]
    bm.free()

    if not boundary_verts:
        _log.debug("No boundary verts near zone '%s'.", zone.label)
        return False

    _log.info(
        "Limb cap zone '%s': %d boundary verts found; appending cap patch.",
        zone.label, len(boundary_verts),
    )
    _append_patch_at_center(retopo_obj, zone, patch_desc, sandbox_root)
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_patch(library: dict, category_prefix: str):
    """Return the first library entry whose category starts with ``category_prefix``."""
    for _tid, desc in library.items():
        if desc.get("category", "").startswith(category_prefix):
            return desc
    return None


def _append_and_weld_patch(
    retopo_obj,
    zone: SemanticZone,
    patch_desc: dict,
    sandbox_root: str,
    boundary_verts_ws: list,
) -> None:
    """Append a library patch, align its inlet ring, and weld it to the hole boundary.

    Uses the same align → weld sequence as ``stitcher.place_patch_chain`` so
    that the subsequent ``finalize_retopo`` merge_by_distance pass closes the
    seam at zero gap.
    """
    from .library import append_template  # type: ignore
    from .stitcher import (  # type: ignore
        _align_patch_inlet_to_boundary,
        _weld_patch_inlet_to_boundary,
    )
    from mathutils import Vector  # type: ignore

    blend_path = patch_desc.get("_blend_path")
    patch_id   = patch_desc.get("id") or "patch"
    if not blend_path:
        _log.warning("Patch '%s' has no '_blend_path'; cannot append.", patch_id)
        return

    try:
        patch_obj = append_template(blend_path, patch_id, sandbox_root)
    except Exception as exc:
        _log.error("Failed to append patch '%s': %s", patch_id, exc)
        return

    # Centre the patch at the zone, then align and snap the inlet ring.
    patch_obj.location = Vector(zone.center.tolist())
    _align_patch_inlet_to_boundary(patch_obj, patch_desc, boundary_verts_ws)
    _weld_patch_inlet_to_boundary(patch_obj, patch_desc, boundary_verts_ws)
    _log.info("Patch '%s' appended and welded at zone '%s'.", patch_id, zone.label)


def _append_patch_at_center(retopo_obj, zone: SemanticZone, patch_desc: dict, sandbox_root: str) -> None:
    """Append a library patch at the zone center (no weld — used for caps)."""
    from .library import append_template  # type: ignore
    from mathutils import Vector  # type: ignore

    blend_path = patch_desc.get("_blend_path")
    patch_id   = patch_desc.get("id") or "patch"
    if not blend_path:
        _log.warning("Patch '%s' has no '_blend_path'; cannot append.", patch_id)
        return

    try:
        patch_obj = append_template(blend_path, patch_id, sandbox_root)
    except Exception as exc:
        _log.error("Failed to append patch '%s': %s", patch_id, exc)
        return

    patch_obj.location = Vector(zone.center.tolist())
    _log.info("Patch '%s' appended at zone '%s'.", patch_id, zone.label)
