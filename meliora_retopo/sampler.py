"""Step 3 — extract one FaceSample per polygon.

The mesh is treated as its own sensor array. We pull position, outward
normal, and inward thickness directly from face data, then attribute
each sample to its vertex group via per-face majority vote.

Pre-building a ``vertex -> [group names]`` lookup turns the per-face
voting loop from O(faces * verts * groups) into O(faces * verts) on
the inner pass, which matters for million-polygon sculpts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import constants
from .logging_setup import get_logger
from .security import SecurityError, safe_part_name

_log = get_logger("sampler")


@dataclass
class FaceSample:
    """A single per-polygon observation of the sculpt surface."""

    face_index: int
    position: "Vector"  # type: ignore[name-defined]
    normal: "Vector"  # type: ignore[name-defined]
    thickness: Optional[float]
    part_name: Optional[str]
    occluded: bool


def sample_from_face_normals(obj) -> list[FaceSample]:
    """Build a FaceSample per polygon on ``obj``.

    A small offset along the normal is used to start the inward raycast
    so the BVH does not immediately hit the originating face.
    Thickness measurement caps at a generous 100 world units, which
    is well past any sane character scale but prevents an infinite-cost
    ray on broken geometry.
    """
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore
    from mathutils.bvhtree import BVHTree  # type: ignore

    if obj is None or obj.type != "MESH":
        raise ValueError("sample_from_face_normals requires a mesh object.")

    mesh = obj.data
    face_count = len(mesh.polygons)
    if face_count == 0:
        _log.warning("Mesh '%s' has no polygons; no samples produced.", obj.name)
        return []
    if face_count > constants.MAX_PIPELINE_SAMPLES:
        raise SecurityError(
            f"Mesh has {face_count} polygons; refusing to exceed "
            f"MAX_PIPELINE_SAMPLES={constants.MAX_PIPELINE_SAMPLES}. "
            "Decimate before retopo."
        )

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, depsgraph)

    mw = obj.matrix_world
    mw3 = mw.to_3x3().normalized()

    samples: list[FaceSample] = []
    for face in mesh.polygons:
        center = mw @ face.center
        normal = (mw3 @ face.normal).normalized()
        origin = center + normal * 0.001
        hit_loc, _hit_normal, _hit_index, _hit_dist = bvh.ray_cast(origin, -normal, 100.0)
        if hit_loc is not None:
            thickness: Optional[float] = (Vector(hit_loc) - center).length
        else:
            thickness = None
        samples.append(
            FaceSample(
                face_index=face.index,
                position=center,
                normal=normal,
                thickness=thickness,
                part_name=None,
                occluded=False,
            )
        )

    _log.info("Sampled %d faces from '%s'.", len(samples), obj.name)
    return samples


def assign_parts_to_samples(obj, samples: list[FaceSample]) -> None:
    """Tag each sample with the dominant vertex group of its face.

    A face's part is decided by majority vote across its vertices.
    Ties are broken by Python's ``max``, which picks the last-inserted
    key — deterministic for a given Blender version but not necessarily
    reproducible across machines, so prefer disjoint vertex groups.
    """
    mesh = obj.data

    vg_lookup = obj.vertex_groups
    vert_groups: dict[int, list[str]] = {}
    for v in mesh.vertices:
        if not v.groups:
            continue
        names: list[str] = []
        for g in v.groups:
            vg_name = vg_lookup[g.group].name
            if vg_name.startswith("LM_") or vg_name.startswith("BOUND_"):
                # Reserved namespaces — not anatomical parts.
                continue
            names.append(vg_name)
        if names:
            vert_groups[v.index] = names

    assigned = 0
    skipped = 0
    for sample in samples:
        face = mesh.polygons[sample.face_index]
        votes: dict[str, int] = {}
        for vi in face.vertices:
            for gname in vert_groups.get(vi, []):
                votes[gname] = votes.get(gname, 0) + 1
        if not votes:
            skipped += 1
            continue
        winner = max(votes, key=votes.get)
        try:
            sample.part_name = safe_part_name(winner)
            assigned += 1
        except SecurityError as exc:
            _log.warning("Skipping unsafe vertex-group name '%s': %s", winner, exc)
            skipped += 1

    _log.info(
        "Assigned parts: %d samples tagged, %d unassigned.", assigned, skipped
    )

    if assigned == 0:
        _log.info(
            "No vertex groups produced part assignments. "
            "Running auto-segmentation fallback."
        )
        _auto_segment_samples(obj, samples)


def _auto_segment_samples(obj, samples: list[FaceSample]) -> None:
    """Auto-segment a mesh without vertex groups into body-part-like regions.

    Strategy per connected component:

    1. Flood-fill to find mesh islands (separate objects get separate parts).
    2. For each large component:
       a. Find the primary PCA axis (longest extent).
       b. Slice into N cross-sections along that axis.
       c. At each slice, run *two complementary checks*:
          - RADIUS BOTTLENECK: mean perpendicular radius drops sharply → a
            narrow "neck" between two parts (e.g. head-to-torso).
          - BIMODALITY TRANSITION: the 1D distribution along the secondary
            axis flips from bimodal (two separate limbs) to unimodal (one
            torso) or vice versa → a limb-root junction (e.g. hip).
          Mean-radius alone fails for bilateral structures (two legs look
          *wider* than the torso in mean radius because the centroid sits
          between them rather than inside either limb).
       d. Combine detected transitions into segment boundaries.
    3. Bilateral detection within each segment to produce left/right parts.
    """
    import numpy as np

    mesh = obj.data
    if not samples:
        return

    # --- Phase 1: flood-fill connected components --------------------------
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for face in mesh.polygons:
        for ek in face.edge_keys:
            key = (min(ek), max(ek))
            edge_to_faces.setdefault(key, []).append(face.index)

    adjacency: dict[int, list[int]] = {f.index: [] for f in mesh.polygons}
    for neighbours in edge_to_faces.values():
        for i, fi in enumerate(neighbours):
            for fj in neighbours[i + 1:]:
                adjacency[fi].append(fj)
                adjacency[fj].append(fi)

    visited: set[int] = set()
    components: list[list[int]] = []
    for face_idx in range(len(mesh.polygons)):
        if face_idx in visited:
            continue
        comp: list[int] = []
        queue = [face_idx]
        while queue:
            fi = queue.pop()
            if fi in visited:
                continue
            visited.add(fi)
            comp.append(fi)
            queue.extend(f for f in adjacency[fi] if f not in visited)
        components.append(comp)

    face_to_sample = {s.face_index: s for s in samples}

    # --- Phase 2: cross-section analysis for each component ----------------
    # Thresholds (tuned for humanoids; tune via constants if needed):
    _N = 50            # cross-section slices along primary axis
    # Bottleneck: a slice whose radius < this × local-window-max is a neck.
    _NECK_RATIO = 0.78
    # Bimodality: a cross-section is bimodal when the largest gap in the 1D
    # secondary-axis distribution exceeds this fraction of the total spread.
    # Bimodal→unimodal transitions mark limb-root junctions (hips, shoulders).
    _BIMODAL_GAP = 0.28
    _BIMODAL_MIN_SAMPLES = 8   # need at least this many samples to test bimodality
    # Bilateral final check: a segment splits into L/R only when its secondary
    # spread is large enough AND a clear gap exists.
    _BILAT_GAP    = 0.32
    _BILAT_SPREAD = 0.25   # fraction of body_length per segment

    part_counter = 0

    for comp in components:
        comp_samples = [face_to_sample[fi] for fi in comp if fi in face_to_sample]
        if not comp_samples:
            continue

        if len(comp_samples) < 12:
            name = safe_part_name(f"auto_part_{part_counter}")
            for s in comp_samples:
                s.part_name = name
            part_counter += 1
            continue

        positions = np.array(
            [[s.position.x, s.position.y, s.position.z] for s in comp_samples],
            dtype=np.float64,
        )

        # Primary axis: bounding-box axis with largest extent, refined by PCA.
        extents = positions.max(axis=0) - positions.min(axis=0)
        bb_primary_idx = int(np.argmax(extents))
        primary = np.zeros(3); primary[bb_primary_idx] = 1.0

        n_pca = min(len(positions), 3000)
        rng_idx = np.random.default_rng(seed=42).choice(len(positions), n_pca, replace=False)
        centered = positions[rng_idx] - positions[rng_idx].mean(axis=0)
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            if abs(float(vh[0, bb_primary_idx])) > 0.65:
                primary = vh[0]
        except Exception:
            pass

        proj = positions.dot(primary)
        p_min, p_max = float(proj.min()), float(proj.max())
        body_length = p_max - p_min
        if body_length < 1e-6:
            name = safe_part_name(f"auto_part_{part_counter}")
            for s in comp_samples:
                s.part_name = name
            part_counter += 1
            continue

        sw = body_length / _N

        # Secondary axis: pick the non-primary world axis with most variance
        # in the perpendicular plane — most likely to show bilateral symmetry.
        diff_all = positions - positions.mean(axis=0)
        perp_all = diff_all - np.outer(diff_all.dot(primary), primary)
        sec_var = np.var(perp_all, axis=0)
        sec_var_copy = sec_var.copy(); sec_var_copy[bb_primary_idx] = -1
        sec_idx = int(np.argmax(sec_var_copy))

        # Per-slice: compute radius AND bimodality along secondary axis.
        slice_radii = np.full(_N, np.inf)
        slice_bimodal = np.zeros(_N, dtype=bool)

        for i in range(_N):
            lo = p_min + i * sw
            hi = lo + sw
            mask = (proj >= lo) & (proj <= hi + 1e-9) if i == _N - 1 else (proj >= lo) & (proj < hi)
            n_in = int(mask.sum())
            if n_in < 3:
                continue
            pts = positions[mask]
            ctr = pts.mean(axis=0)
            diff_i = pts - ctr
            perp_i = diff_i - np.outer(diff_i.dot(primary), primary)
            slice_radii[i] = float(np.linalg.norm(perp_i, axis=1).mean())

            if n_in >= _BIMODAL_MIN_SAMPLES:
                sec_1d = perp_i[:, sec_idx]
                sorted_1d = np.sort(sec_1d)
                spread_1d = float(sorted_1d[-1] - sorted_1d[0])
                if spread_1d > 1e-4:
                    max_gap = float(np.diff(sorted_1d).max())
                    if max_gap > _BIMODAL_GAP * spread_1d:
                        slice_bimodal[i] = True

        # Smooth bimodal signal (majority vote in window of 3) to reduce noise.
        bimodal_smooth = slice_bimodal.copy()
        for i in range(1, _N - 1):
            votes = int(slice_bimodal[i - 1]) + int(slice_bimodal[i]) + int(slice_bimodal[i + 1])
            bimodal_smooth[i] = votes >= 2

        # --- Split criteria ------------------------------------------------
        # (A) BIMODALITY TRANSITIONS: bimodal↔unimodal slice boundary.
        bio_splits: list[int] = []
        for i in range(1, _N):
            if bimodal_smooth[i - 1] != bimodal_smooth[i]:
                bio_splits.append(i)

        # (B) RADIUS BOTTLENECKS: local minimum below window-local max * _NECK_RATIO.
        neck_splits: list[int] = []
        WINDOW = 6
        valid_r = slice_radii < np.inf
        if valid_r.sum() >= 4:
            for i in range(1, _N - 1):
                r = slice_radii[i]
                if r >= np.inf:
                    continue
                lo_w = max(0, i - WINDOW)
                hi_w = min(_N, i + WINDOW + 1)
                local_max = float(slice_radii[lo_w:hi_w][slice_radii[lo_w:hi_w] < np.inf].max()) \
                    if (slice_radii[lo_w:hi_w] < np.inf).any() else r
                if r < _NECK_RATIO * local_max:
                    prev_r = next((slice_radii[j] for j in range(i - 1, -1, -1)
                                   if slice_radii[j] < np.inf), np.inf)
                    next_r = next((slice_radii[j] for j in range(i + 1, _N)
                                   if slice_radii[j] < np.inf), np.inf)
                    if r <= prev_r and r <= next_r:
                        neck_splits.append(i)

        # Merge all split indices, deduplicate within 3 slices (keep first).
        all_splits = sorted(set(bio_splits + neck_splits))
        merged_splits: list[int] = []
        for sp in all_splits:
            if not merged_splits or sp - merged_splits[-1] > 3:
                merged_splits.append(sp)

        # Assign samples to segments between split boundaries.
        boundaries = [0] + merged_splits + [_N]
        n_segs = len(boundaries) - 1

        seg_of_sample = np.zeros(len(comp_samples), dtype=int)
        for si in range(len(comp_samples)):
            p = float(np.dot(positions[si], primary))
            sl = min(int((p - p_min) / sw), _N - 1)
            for seg_i in range(n_segs):
                if boundaries[seg_i] <= sl < boundaries[seg_i + 1]:
                    seg_of_sample[si] = seg_i
                    break

        seg_mean_proj = [
            float(proj[seg_of_sample == si].mean()) if (seg_of_sample == si).any() else 0.0
            for si in range(n_segs)
        ]
        seg_order = sorted(range(n_segs), key=lambda i: seg_mean_proj[i])

        # --- Phase 3: bilateral detection within each segment --------------
        final_names: list[str] = [""] * len(comp_samples)

        for seg_i in seg_order:
            seg_mask = seg_of_sample == seg_i
            seg_pos = positions[seg_mask]

            if len(seg_pos) < 6:
                name = safe_part_name(f"auto_part_{part_counter}")
                for idx in np.where(seg_mask)[0]:
                    final_names[idx] = name
                part_counter += 1
                continue

            diff_s = seg_pos - seg_pos.mean(axis=0)
            perp_s = diff_s - np.outer(diff_s.dot(primary), primary)
            sv = np.var(perp_s, axis=0); sv[bb_primary_idx] = -1
            sec_s = int(np.argmax(sv))
            sec_1d = perp_s[:, sec_s]
            spread = float(sec_1d.max() - sec_1d.min())

            seg_len = body_length / max(n_segs, 1)
            bilateral = False
            if spread > _BILAT_SPREAD * seg_len and len(sec_1d) >= _BIMODAL_MIN_SAMPLES:
                sorted_1d = np.sort(sec_1d)
                gi = int(np.argmax(np.diff(sorted_1d)))
                if float(np.diff(sorted_1d)[gi]) > _BILAT_GAP * spread:
                    split_val = float((sorted_1d[gi] + sorted_1d[gi + 1]) / 2)
                    bilateral = True
                    nl = safe_part_name(f"auto_part_{part_counter}")
                    nr = safe_part_name(f"auto_part_{part_counter + 1}")
                    part_counter += 2
                    for li, gi2 in enumerate(np.where(seg_mask)[0]):
                        final_names[gi2] = nl if sec_1d[li] < split_val else nr

            if not bilateral:
                name = safe_part_name(f"auto_part_{part_counter}")
                for idx in np.where(seg_mask)[0]:
                    final_names[idx] = name
                part_counter += 1

        for si, s in enumerate(comp_samples):
            if final_names[si]:
                s.part_name = final_names[si]

    assigned = sum(1 for s in samples if s.part_name is not None)
    n_parts = len({s.part_name for s in samples if s.part_name})
    _log.info(
        "Auto-segmentation: %d part(s) detected (%d samples).",
        n_parts, assigned,
    )
