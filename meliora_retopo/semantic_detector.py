"""Step 14 — Semantic zone detection for patch injection.

Identifies where topology-aware patches should be injected on top of
the QuadriFlow base mesh.  Two strategies are combined:

  joint rings     — bottleneck and bimodality transitions along the primary
                    axis (neck, shoulder, hip, wrist, ankle).
  concavity zones — clusters of concave-surface vertices for eye sockets,
                    mouth corners, ear canals.  Only on meshes >= MIN_VERTS.

All coordinates returned in world space.

This module is pure NumPy — no mathutils or bpy imports — so it can be
unit-tested outside Blender.  The sculpt object is accessed only through
its .data.vertices, .data.polygons, and .matrix_world attributes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants
from .logging_setup import get_logger

_log = get_logger("semantic_detector")


@dataclass
class SemanticZone:
    """One detected semantic boundary zone (world space)."""

    zone_type: str      # "joint" | "eye_socket" | "mouth" | "limb_cap"
    label: str          # human-readable, e.g. "neck", "concavity_0"
    center: np.ndarray  # (3,) world-space centroid
    normal: np.ndarray  # (3,) unit plane normal
    radius: float       # influence sphere radius


def detect_semantic_zones(sculpt_obj) -> list[SemanticZone]:
    """Return all detected SemanticZones for ``sculpt_obj``."""
    zones: list[SemanticZone] = []

    try:
        joints = _detect_joint_planes(sculpt_obj)
        _log.info("Joint planes detected: %d", len(joints))
        zones.extend(joints)
    except Exception as exc:
        _log.warning("Joint plane detection failed: %s", exc)

    try:
        concavities = _detect_concavity_zones(sculpt_obj)
        _log.info("Concavity zones detected: %d", len(concavities))
        zones.extend(concavities)
    except Exception as exc:
        _log.warning("Concavity detection failed: %s", exc)

    _log.info("Total semantic zones: %d", len(zones))
    return zones


# ---------------------------------------------------------------------------
# Joint plane detection
# ---------------------------------------------------------------------------

def _detect_joint_planes(sculpt_obj) -> list[SemanticZone]:
    """Detect joint ring planes from cross-section analysis.

    Uses the same bottleneck (radius minimum) and bimodality-transition
    logic as sampler._auto_segment_samples, but returns SemanticZone
    objects instead of part-name assignments.
    """
    M = np.array(sculpt_obj.matrix_world, dtype=np.float64).reshape(4, 4)
    verts_ls = np.array([v.co[:] for v in sculpt_obj.data.vertices], dtype=np.float64)
    if len(verts_ls) < 12:
        return []

    # World-space positions
    verts_ws = verts_ls @ M[:3, :3].T + M[:3, 3]

    primary, p_min, p_max = _primary_axis(verts_ws)
    body_length = p_max - p_min
    if body_length < 1e-6:
        return []

    N = constants.SEMANTIC_N_SLICES
    sw = body_length / N
    proj = verts_ws.dot(primary)

    # Secondary axis for bimodality (axis with most perpendicular variance)
    diff = verts_ws - verts_ws.mean(axis=0)
    perp = diff - np.outer(diff.dot(primary), primary)
    sec_var = np.var(perp, axis=0)
    primary_idx = int(np.argmax(np.abs(primary)))
    sec_var[primary_idx] = -1
    sec_idx = int(np.argmax(sec_var))

    slice_radii = np.full(N, np.inf)
    slice_bimodal = np.zeros(N, dtype=bool)

    for i in range(N):
        lo = p_min + i * sw
        hi = lo + sw
        mask = (proj >= lo) & (proj < hi) if i < N - 1 else (proj >= lo) & (proj <= hi + 1e-9)
        n_in = int(mask.sum())
        if n_in < 3:
            continue
        pts = verts_ws[mask]
        ctr = pts.mean(axis=0)
        di = pts - ctr
        pi = di - np.outer(di.dot(primary), primary)
        slice_radii[i] = float(np.linalg.norm(pi, axis=1).mean())

        if n_in >= constants.SEMANTIC_BIMODAL_MIN_SAMPLES:
            sec_1d = pi[:, sec_idx]
            s1d = np.sort(sec_1d)
            spread = float(s1d[-1] - s1d[0])
            if spread > 1e-4 and float(np.diff(s1d).max()) > constants.SEMANTIC_BIMODAL_GAP * spread:
                slice_bimodal[i] = True

    # Smooth bimodal signal (majority vote in window of 3)
    bsmooth = slice_bimodal.copy()
    for i in range(1, N - 1):
        votes = int(slice_bimodal[i - 1]) + int(slice_bimodal[i]) + int(slice_bimodal[i + 1])
        bsmooth[i] = votes >= 2

    # Bottleneck splits: slice radius well below local max
    neck_splits: list[int] = []
    WINDOW = 6
    valid = slice_radii < np.inf
    if valid.sum() >= 4:
        for i in range(1, N - 1):
            r = slice_radii[i]
            if r >= np.inf:
                continue
            lo_w = max(0, i - WINDOW)
            hi_w = min(N, i + WINDOW + 1)
            win = slice_radii[lo_w:hi_w]
            local_max = float(win[win < np.inf].max()) if (win < np.inf).any() else r
            if r < constants.SEMANTIC_NECK_RATIO * local_max:
                prev = next((slice_radii[j] for j in range(i - 1, -1, -1) if slice_radii[j] < np.inf), np.inf)
                nxt  = next((slice_radii[j] for j in range(i + 1, N)         if slice_radii[j] < np.inf), np.inf)
                if r <= prev and r <= nxt:
                    neck_splits.append(i)

    # Bimodality transitions: unimodal <-> bimodal flip
    bio_splits = [i for i in range(1, N) if bsmooth[i - 1] != bsmooth[i]]

    # Merge splits that are within MERGE_WINDOW slices of each other
    all_splits = sorted(set(bio_splits + neck_splits))
    merged: list[int] = []
    for sp in all_splits:
        if not merged or sp - merged[-1] > constants.SEMANTIC_MERGE_WINDOW:
            merged.append(sp)

    valid_r = slice_radii[slice_radii < np.inf]
    mean_r = float(valid_r.mean()) if len(valid_r) > 0 else body_length * 0.1
    global_centroid = verts_ws.mean(axis=0)

    zones: list[SemanticZone] = []
    for sp in merged:
        t = p_min + sp * sw
        frac = (t - p_min) / body_length
        # Plane center: project global centroid onto the slice plane
        center = global_centroid - (float(global_centroid.dot(primary)) - t) * primary
        r = float(slice_radii[min(sp, N - 1)])
        influence = (r if r < np.inf else mean_r) * 2.5

        if frac < 0.12 or frac > 0.88:
            zone_type, label = "limb_cap", f"cap_{frac:.2f}"
        elif frac < 0.30 or frac > 0.70:
            zone_type, label = "joint", f"distal_joint_{frac:.2f}"
        elif frac < 0.45 or frac > 0.55:
            zone_type, label = "joint", f"mid_joint_{frac:.2f}"
        else:
            zone_type, label = "joint", f"central_joint_{frac:.2f}"

        zones.append(SemanticZone(
            zone_type=zone_type,
            label=label,
            center=center,
            normal=primary.copy(),
            radius=influence,
        ))

    return zones


def _primary_axis(verts_ws: np.ndarray):
    """Return (primary_unit_vec, proj_min, proj_max)."""
    extents = verts_ws.max(axis=0) - verts_ws.min(axis=0)
    primary_idx = int(np.argmax(extents))
    primary = np.zeros(3)
    primary[primary_idx] = 1.0

    n_pca = min(len(verts_ws), 3000)
    rng = np.random.default_rng(seed=42)
    idx = rng.choice(len(verts_ws), n_pca, replace=False)
    centered = verts_ws[idx] - verts_ws[idx].mean(axis=0)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        if abs(float(vh[0, primary_idx])) > 0.65:
            primary = vh[0]
    except Exception:
        pass

    proj = verts_ws.dot(primary)
    return primary, float(proj.min()), float(proj.max())


# ---------------------------------------------------------------------------
# Concavity zone detection
# ---------------------------------------------------------------------------

def _detect_concavity_zones(sculpt_obj) -> list[SemanticZone]:
    """Detect clusters of highly concave surface vertices.

    Approximates mean curvature via the dot product of edge direction and
    normal difference (Cohen-Steiner / Rusinkiewicz-style).  Negative
    values indicate concavity.  Clusters of the most concave vertices
    are candidates for eye-loop or mouth-loop injection.

    Skips meshes with fewer than SEMANTIC_CONCAVITY_MIN_VERTS vertices
    to avoid noise on coarse meshes.
    """
    mesh = sculpt_obj.data
    if len(mesh.vertices) < constants.SEMANTIC_CONCAVITY_MIN_VERTS:
        return []

    M = np.array(sculpt_obj.matrix_world, dtype=np.float64).reshape(4, 4)
    verts_ls   = np.array([v.co[:]     for v in mesh.vertices], dtype=np.float64)
    normals_ls = np.array([v.normal[:] for v in mesh.vertices], dtype=np.float64)

    verts_ws   = verts_ls   @ M[:3, :3].T + M[:3, 3]
    normals_ws = normals_ls @ M[:3, :3].T
    norms = np.linalg.norm(normals_ws, axis=1, keepdims=True)
    normals_ws /= np.maximum(norms, 1e-10)

    # Build edge arrays from polygon connectivity
    edges_set: set[tuple[int, int]] = set()
    for poly in mesh.polygons:
        vids = list(poly.vertices)
        for k in range(len(vids)):
            a, b = vids[k], vids[(k + 1) % len(vids)]
            edges_set.add((min(a, b), max(a, b)))

    if not edges_set:
        return []

    ea = np.array([e[0] for e in edges_set], dtype=np.int32)
    eb = np.array([e[1] for e in edges_set], dtype=np.int32)

    edge_vec = verts_ws[eb] - verts_ws[ea]
    dn       = normals_ws[eb] - normals_ws[ea]
    kn = np.einsum("ij,ij->i", edge_vec, dn) / (
        np.einsum("ij,ij->i", edge_vec, edge_vec) + 1e-12
    )

    n_v  = len(verts_ws)
    curv = np.zeros(n_v)
    cnt  = np.zeros(n_v)
    np.add.at(curv, ea, kn)
    np.add.at(curv, eb, kn)
    np.add.at(cnt,  ea, 1)
    np.add.at(cnt,  eb, 1)
    curv /= np.maximum(cnt, 1)

    # Compute threshold from negative-curvature verts only.
    # Using a global percentile fails on mostly-convex meshes (e.g. a sphere
    # with eye-socket dents): p10 of the full distribution is positive, so the
    # old "if thresh >= 0: return []" guard fired even when deep concavities
    # existed.  Fix: restrict to the negative half and use its mean as the
    # threshold, which keeps the above-average-concavity verts — the eye socket
    # and mouth clusters — while still excluding the shallow-concavity noise near
    # pole seams.
    neg_mask = curv < 0
    if neg_mask.sum() < constants.SEMANTIC_CONCAVITY_MIN_CLUSTER:
        return []
    neg_curv = curv[neg_mask]
    thresh = float(neg_curv.mean())  # keep verts more concave than the neg average

    concave = curv < thresh

    # BFS adjacency from edges
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for a, b in zip(ea.tolist(), eb.tolist()):
        adj[a].append(b)
        adj[b].append(a)

    visited = np.zeros(n_v, bool)
    clusters: list[list[int]] = []
    for vi in range(n_v):
        if not concave[vi] or visited[vi]:
            continue
        cluster: list[int] = []
        queue = [vi]
        while queue:
            v = queue.pop()
            if visited[v]:
                continue
            visited[v] = True
            if concave[v]:
                cluster.append(v)
                queue.extend(nb for nb in adj[v] if not visited[nb])
        if len(cluster) >= constants.SEMANTIC_CONCAVITY_MIN_CLUSTER:
            clusters.append(cluster)

    clusters.sort(key=len, reverse=True)

    # Body diagonal — used to cap concavity radii so they can't swallow large
    # fractions of the mesh.  5% of body diagonal is a reasonable upper bound
    # for a facial feature (eye socket, mouth corner) on any humanoid scale.
    body_diag = float(np.linalg.norm(verts_ws.max(axis=0) - verts_ws.min(axis=0)))
    max_radius = body_diag * 0.05

    # Vertical mid-point (Z axis = up in Blender).  Clusters below this are
    # labelled "mouth"; clusters above are "eye_socket".
    z_mid = float(verts_ws[:, 2].mean())

    zones: list[SemanticZone] = []
    for cluster in clusters[:constants.SEMANTIC_CONCAVITY_MAX_ZONES]:
        pts    = verts_ws[cluster]
        center = pts.mean(axis=0)
        avg_n  = normals_ws[cluster].mean(axis=0)
        nn     = float(np.linalg.norm(avg_n))
        normal = avg_n / max(nn, 1e-10)
        # Use mean + 1σ of cluster distances instead of the max, then hard-cap.
        dists  = np.linalg.norm(pts - center, axis=1)
        radius = min(float(dists.mean() + dists.std()), max_radius)
        zone_type = "mouth" if float(center[2]) < z_mid else "eye_socket"
        zones.append(SemanticZone(
            zone_type=zone_type,
            label=f"{zone_type}_{len(zones)}",
            center=center,
            normal=normal,
            radius=radius,
        ))

    return zones
