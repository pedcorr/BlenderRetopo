"""Step 6 — primitive shape classifier and per-part statistics.

For each part (group of FaceSamples sharing a part_name) we compute:

* principal axes (SVD on centered positions)
* length-to-width and taper ratios
* cross-section roundness
* curvature variance and thickness variance
* topology intent (organic / mechanical / static)
* primitive type (cylinder, cone, sphere, box, torus, capsule)

These statistics drive both the geometry-based library match and the
field algorithms downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import constants
from .logging_setup import get_logger
from .field import (
    is_hard_surface,
    principal_curvature_direction,
    secondary_curvature_direction,
)

_log = get_logger("classifier")


@dataclass
class PartStats:
    """Geometric and topological summary of one named part."""

    part_name: str
    samples: list
    centroid: "Vector"  # type: ignore[name-defined]
    dimensions: tuple[float, float, float]
    length_to_width: float
    taper_ratio: float
    cross_section_roundness: float
    curvature_variance: float
    thickness_variance: float
    long_axis: "Vector"  # type: ignore[name-defined]
    mid_axis: "Vector"  # type: ignore[name-defined]
    short_axis: "Vector"  # type: ignore[name-defined]
    primitive_type: str = ""
    topology_intent: str = "organic"
    pose_confidence: str = "low"
    hard_surface: bool = False
    flow_direction: "Vector" = None  # type: ignore[name-defined]
    cross_direction: "Vector" = None  # type: ignore[name-defined]
    sharp_constraints: list = field(default_factory=list)


def compute_part_stats(part_name: str, samples: Sequence) -> PartStats:
    """Build a PartStats for one named region.

    Requires at least 3 samples to compute a meaningful principal axis;
    smaller groups fall back to identity axes and the lowest pose
    confidence bucket so the manifest can flag them for the artist.
    """
    import numpy as np
    from mathutils import Vector  # type: ignore

    if len(samples) < 3:
        _log.warning(
            "Part '%s' has only %d samples; emitting degenerate stats.",
            part_name,
            len(samples),
        )
        zero = Vector((0.0, 0.0, 0.0))
        return PartStats(
            part_name=part_name,
            samples=list(samples),
            centroid=zero,
            dimensions=(0.0, 0.0, 0.0),
            length_to_width=1.0,
            taper_ratio=0.0,
            cross_section_roundness=0.5,
            curvature_variance=0.0,
            thickness_variance=0.0,
            long_axis=Vector((1.0, 0.0, 0.0)),
            mid_axis=Vector((0.0, 1.0, 0.0)),
            short_axis=Vector((0.0, 0.0, 1.0)),
            primitive_type="box",
            topology_intent="organic",
            pose_confidence="low",
            flow_direction=Vector((0.0, 1.0, 0.0)),
            cross_direction=Vector((1.0, 0.0, 0.0)),
        )

    positions = np.array(
        [[s.position.x, s.position.y, s.position.z] for s in samples],
        dtype=np.float64,
    )
    normals = np.array(
        [[s.normal.x, s.normal.y, s.normal.z] for s in samples],
        dtype=np.float64,
    )

    centroid = positions.mean(axis=0)
    centered = positions - centroid

    _u, eigenvalues, vh = np.linalg.svd(centered, full_matrices=False)

    # PCA on face-center positions is unreliable when samples form a ring
    # (e.g. a cylinder: all 16 side-face centres lie on the same Z plane, giving
    # more XY variance than Z variance even when Z is the true long axis).
    # Correct this by comparing PCA's first axis against the bounding-box dominant
    # axis; if they disagree by more than 15 ° we rebuild vh from world axes.
    bbox_extents = np.array([
        float(positions[:, i].max() - positions[:, i].min())
        for i in range(3)
    ])
    # Sort world-axis indices by extent descending; prefer Z as a tiebreaker.
    bb_order = sorted(range(3), key=lambda i: (bbox_extents[i], i == 2), reverse=True)
    bbox_long = np.zeros(3); bbox_long[bb_order[0]] = 1.0
    pca_bbox_alignment = abs(float(vh[0].dot(bbox_long)))

    if pca_bbox_alignment < 0.85:
        # PCA disagrees with bounding box — rebuild principal axes from world axes
        # sorted by bounding-box extent. This is robust for ring/cylinder geometry.
        vh = np.eye(3)[[bb_order[0], bb_order[1], bb_order[2]]].astype(np.float64)
        _log.debug(
            "Part '%s': PCA-bbox alignment %.2f < 0.85, switching to bbox axes.",
            part_name, pca_bbox_alignment,
        )

    proj = [centered.dot(vh[i]) for i in range(3)]
    dims_unsorted = [float(p.max() - p.min()) for p in proj]
    dims = tuple(sorted(dims_unsorted, reverse=True))
    length_to_width = dims[0] / (dims[1] + constants.EPSILON)

    # Pose confidence from actual shape elongation, not raw SVD eigenvalue ratio.
    # This is more meaningful after the bbox correction above.
    ratio = length_to_width
    if ratio > constants.POSE_CONFIDENCE_HIGH:
        pose_confidence = "high"
    elif ratio > constants.POSE_CONFIDENCE_MEDIUM:
        pose_confidence = "medium"
    else:
        pose_confidence = "low"

    q1_mask = proj[0] < np.percentile(proj[0], 25)
    q3_mask = proj[0] > np.percentile(proj[0], 75)
    q1 = positions[q1_mask]
    q3 = positions[q3_mask]
    taper = 0.0
    if len(q1) > 0 and len(q3) > 0:
        # std across all axes — a single scalar that captures cross-section spread.
        s1 = float(np.linalg.norm(q1 - q1.mean(axis=0), axis=1).std())
        s3 = float(np.linalg.norm(q3 - q3.mean(axis=0), axis=1).std())
        taper = abs(s1 - s3) / (max(s1, s3) + constants.EPSILON)

    mid_mask = (proj[0] > np.percentile(proj[0], 40)) & (
        proj[0] < np.percentile(proj[0], 60)
    )
    mid_pts = centered[mid_mask]
    roundness = 0.5
    if len(mid_pts) > 0:
        dists = np.sqrt(mid_pts.dot(vh[1]) ** 2 + mid_pts.dot(vh[2]) ** 2)
        mean_d = float(np.mean(dists))
        if mean_d > constants.EPSILON:
            roundness = float(np.clip(1.0 - np.std(dists) / mean_d, 0.0, 1.0))

    curvature_variance = float(
        np.linalg.norm(normals - normals.mean(axis=0), axis=1).mean()
    )

    thicknesses = [s.thickness for s in samples if s.thickness is not None]
    thickness_variance = float(np.std(thicknesses)) if thicknesses else 0.0

    hard = is_hard_surface(curvature_variance, thickness_variance)
    if hard and length_to_width > 2.0:
        intent = "mechanical"
    elif hard:
        intent = "static"
    else:
        intent = "organic"

    flow = principal_curvature_direction(samples)
    cross = secondary_curvature_direction(samples)

    stats = PartStats(
        part_name=part_name,
        samples=list(samples),
        centroid=Vector((float(centroid[0]), float(centroid[1]), float(centroid[2]))),
        dimensions=dims,
        length_to_width=float(length_to_width),
        taper_ratio=float(taper),
        cross_section_roundness=roundness,
        curvature_variance=curvature_variance,
        thickness_variance=thickness_variance,
        long_axis=Vector((float(vh[0, 0]), float(vh[0, 1]), float(vh[0, 2]))),
        mid_axis=Vector((float(vh[1, 0]), float(vh[1, 1]), float(vh[1, 2]))),
        short_axis=Vector((float(vh[2, 0]), float(vh[2, 1]), float(vh[2, 2]))),
        topology_intent=intent,
        pose_confidence=pose_confidence,
        hard_surface=hard,
        flow_direction=flow,
        cross_direction=cross,
    )
    stats.primitive_type = classify_primitive(stats)
    return stats


def classify_primitive(stats: PartStats) -> str:
    """Decision tree mapping PartStats to one of six primitive types."""
    r = stats.length_to_width
    ro = stats.cross_section_roundness
    t = stats.taper_ratio
    tv = stats.thickness_variance

    if r > constants.LENGTH_TO_WIDTH_LIMB and ro > constants.ROUNDNESS_CYLINDER and t < 0.3:
        return "cylinder"
    if r > 2.0 and t > constants.TAPER_CONE:
        return "cone"
    if r < 1.3 and ro > constants.ROUNDNESS_SPHERE:
        return "sphere"
    if r < constants.LENGTH_TO_WIDTH_BOXY and ro < 0.5:
        return "box"
    if tv > constants.THICKNESS_VARIANCE_TORUS:
        return "torus"
    return "capsule"


PRIMITIVE_TEMPLATE_MAP: dict[str, str] = {
    "cylinder": "primitives/cylinder_simple",
    "sphere":   "primitives/sphere_simple",
    "box":      "primitives/box_simple",
    "cone":     "primitives/cone_simple",
    "torus":    "primitives/torus_simple",
    "capsule":  "primitives/capsule_simple",
}
