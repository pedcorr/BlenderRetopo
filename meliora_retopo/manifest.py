"""Step 8 — part manifest builder.

The manifest is the bridge between raw geometry analysis and template
selection. For every named part on the sculpt we record which template
was matched, why (name vs geometry vs primitive fallback), how
confident the match is, and whether the part is flagged for artist
review. Mirror candidates are detected but never auto-applied — the
artist enables mirroring per-part when the pose is genuinely symmetric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from . import constants
from .classifier import PRIMITIVE_TEMPLATE_MAP, PartStats, compute_part_stats
from .field import sharp_edge_flow_directions
from .library import iter_library_entries
from .logging_setup import get_logger
from .medial import (
    compute_transport_frames,
    detect_bend_points,
    extract_medial_axis,
)

_log = get_logger("manifest")


NAME_ALIASES: dict[str, list[str]] = {
    "arm_upper":    ["arm_upper", "upper_arm", "upperarm", "humerus", "arm_u"],
    "arm_lower":    ["arm_lower", "lower_arm", "forearm", "lowerarm", "arm_l"],
    "hand":         ["hand", "palm", "mano"],
    "head":         ["head", "skull", "cranium", "noggin"],
    "torso":        ["torso", "chest", "trunk", "body", "abdomen"],
    "leg_upper":    ["leg_upper", "upper_leg", "thigh", "femur"],
    "leg_lower":    ["leg_lower", "lower_leg", "shin", "calf", "tibia"],
    "foot":         ["foot", "feet", "hoof", "paw"],
    "barrel":       ["barrel", "gun_barrel", "tube"],
    "flat_panel":   ["panel", "plate", "slab", "armor_plate"],
    "magazine_box": ["magazine", "mag", "clip"],
}

# Maps the canonical body-part name (key of NAME_ALIASES) to the library
# template ID that best represents it.  When a named template (e.g.
# "arm_upper") exists in the library it is preferred; otherwise we fall
# back to the generic primitive.  Entries map to None when no suitable
# template exists yet.
_BODY_PART_TO_TEMPLATE: dict[str, str | None] = {
    "arm_upper":    "arm_upper",
    "arm_lower":    "arm_lower",
    "leg_upper":    "leg_upper",
    "leg_lower":    "leg_lower",
    "hand":         "arm_lower",       # closest generic fallback
    "foot":         "arm_lower",
    "torso":        "torso",
    "head":         "head",
    "barrel":       "primitives/cylinder_simple",
    "flat_panel":   None,
    "magazine_box": None,
}

# Primitive fallbacks used when the canonical named template is absent.
_PRIMITIVE_FALLBACK: dict[str, str] = {
    "arm_upper":    "primitives/cylinder_simple",
    "arm_lower":    "primitives/cylinder_simple",
    "leg_upper":    "primitives/cylinder_simple",
    "leg_lower":    "primitives/cylinder_simple",
    "hand":         "primitives/cylinder_simple",
    "foot":         "primitives/cylinder_simple",
    "torso":        "primitives/cylinder_simple",
    "head":         "primitives/sphere_simple",
    "barrel":       "primitives/cylinder_simple",
    "flat_panel":   "primitives/cylinder_simple",
    "magazine_box": "primitives/cylinder_simple",
}

_SIDE_SUFFIXES = ("_l", "_r", "_left", "_right", ".l", ".r", "_lft", "_rgt")
_MIRROR_PAIRS = (
    ("_l", "_r"),
    (".l", ".r"),
    ("_left", "_right"),
    ("left_", "right_"),
    ("_lft", "_rgt"),
)


@dataclass
class ManifestEntry:
    """One row in the part manifest."""

    part_name: str
    stats: PartStats
    medial_axis: list
    transport_frames: list
    bend_points: list
    template_id: Optional[str]
    primitive_type: str
    match_type: str          # "name" | "geometry" | "primitive"
    confidence: str          # "high" | "medium" | "low"
    pose_confidence: str
    mirror_candidate: Optional[str]
    use_mirror: bool = False  # always False by default — opt-in
    flagged: bool = False
    flag_reason: str = ""


def build_manifest(obj, samples, library: dict) -> dict[str, ManifestEntry]:
    """Group samples by part_name and build a ManifestEntry per group."""
    part_samples: dict[str, list] = {}
    for s in samples:
        if s.part_name:
            part_samples.setdefault(s.part_name, []).append(s)

    if not part_samples:
        _log.warning(
            "No samples had a part_name assigned; manifest will be empty. "
            "Did the sculpt have vertex groups?"
        )

    sharp_constraints = []
    # Compute hard surface sharp edges once across the whole mesh; per-part
    # entries filter by proximity rather than re-walking edges each time.
    try:
        sharp_constraints = sharp_edge_flow_directions(obj)
    except Exception as exc:  # pragma: no cover — defensive
        _log.warning("sharp_edge_flow_directions failed: %s", exc)

    manifest: dict[str, ManifestEntry] = {}
    for part_name, p_samples in part_samples.items():
        stats = compute_part_stats(part_name, p_samples)
        if stats.hard_surface:
            stats.sharp_constraints = sharp_constraints

        medial = extract_medial_axis(stats)
        frames = compute_transport_frames(stats, medial)
        bends = detect_bend_points(stats, medial)

        template_id, match_type, confidence = _resolve_template(stats, library, part_name)
        mirror = detect_mirror_candidate(part_name, part_samples.keys())
        # Only flag when BOTH match confidence AND pose confidence are uncertain.
        # A name match (high confidence) with medium pose is fine — the artist
        # chose the vertex group name deliberately.
        flagged = confidence == "low" or (
            confidence == "medium" and stats.pose_confidence == "low"
        )

        manifest[part_name] = ManifestEntry(
            part_name=part_name,
            stats=stats,
            medial_axis=medial,
            transport_frames=frames,
            bend_points=bends,
            template_id=template_id,
            primitive_type=stats.primitive_type,
            match_type=match_type,
            confidence=confidence,
            pose_confidence=stats.pose_confidence,
            mirror_candidate=mirror,
            use_mirror=False,
            flagged=flagged,
            flag_reason=build_flag_reason(
                confidence, stats.pose_confidence, stats.hard_surface
            ),
        )

    _log.info("Built manifest with %d parts.", len(manifest))
    return manifest


def _resolve_template(stats: PartStats, library: dict, part_name: str) -> tuple[Optional[str], str, str]:
    """Cascading match: name → geometry → primitive fallback."""
    template_id, match_type = name_match(part_name, library)
    confidence = "high" if match_type == "name" else "low"

    if not template_id:
        template_id, score = geometry_match(stats, library)
        if template_id:
            match_type = "geometry"
            confidence = "medium" if score > constants.GEOMETRY_MATCH_MEDIUM_CONFIDENCE else "low"

    if not template_id:
        template_id = PRIMITIVE_TEMPLATE_MAP.get(stats.primitive_type)
        match_type = "primitive"
        confidence = "low"

    if template_id and template_id not in library:
        # Primitive map points at a template the user did not ship.
        _log.warning(
            "Template '%s' not present in library; part '%s' will be unresolved.",
            template_id,
            part_name,
        )
        return None, match_type, confidence

    return template_id, match_type, confidence


def name_match(part_name: str, library: dict) -> tuple[Optional[str], str]:
    """Resolve a part name to a library template id by alias matching.

    Cascade: named template → primitive fallback → not found.
    The old code used the canonical name (e.g. "arm_upper") directly as
    a library key; that only works when a template with that exact id
    exists.  We now resolve through _BODY_PART_TO_TEMPLATE first and
    fall back to _PRIMITIVE_FALLBACK so the match succeeds even when the
    full named-template library hasn't been built yet.
    """
    normalized = part_name.lower()
    for suffix in _SIDE_SUFFIXES:
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
            break
    normalized = normalized.strip("_")

    for canonical, aliases in NAME_ALIASES.items():
        if not any(alias in normalized for alias in aliases):
            continue
        # Preferred: named template exists in the library.
        preferred = _BODY_PART_TO_TEMPLATE.get(canonical)
        if preferred and preferred in library:
            return preferred, "name"
        # Fallback: use the matching primitive.
        fallback = _PRIMITIVE_FALLBACK.get(canonical)
        if fallback and fallback in library:
            return fallback, "name"

    return None, ""


def geometry_match(stats: PartStats, library: dict) -> tuple[Optional[str], float]:
    """Find best library entry by ratio/curvature/intent score."""
    best_id: Optional[str] = None
    best_score = 0.0

    for tid, desc in iter_library_entries(library):
        if "patches" in desc.get("category", ""):
            continue
        score = 0.0
        ratios = desc.get("expected_ratios") or {}
        expected_ratio = ratios.get("length_to_width")
        if expected_ratio is not None:
            ratio_diff = abs(float(expected_ratio) - stats.length_to_width)
            score += max(0.0, 30.0 - ratio_diff * 15.0)
        cv = desc.get("curvature_variance", "medium")
        if cv == "low" and stats.curvature_variance < constants.CURVATURE_LOW_THRESHOLD:
            score += 15.0
        elif cv == "high" and stats.curvature_variance > constants.CURVATURE_HIGH_THRESHOLD:
            score += 15.0
        else:
            score += 7.0
        if desc.get("primitive_type") == stats.primitive_type:
            score += 20.0
        if desc.get("topology_intent", "organic") == stats.topology_intent:
            score += 15.0
        if score > best_score:
            best_score = score
            best_id = tid

    if best_score >= constants.GEOMETRY_MATCH_THRESHOLD:
        return best_id, best_score
    return None, 0.0


def detect_mirror_candidate(part_name: str, all_names: Iterable[str]) -> Optional[str]:
    """Find the opposite-side counterpart of ``part_name`` by suffix swap."""
    lower = part_name.lower()
    all_names_set = set(all_names)
    for a, b in _MIRROR_PAIRS:
        if lower.endswith(a):
            candidate = part_name[: -len(a)] + b
            if candidate in all_names_set:
                return candidate
        if lower.endswith(b):
            candidate = part_name[: -len(b)] + a
            if candidate in all_names_set:
                return candidate
    return None


def build_flag_reason(confidence: str, pose_confidence: str, hard_surface: bool) -> str:
    reasons: list[str] = []
    if confidence in ("medium", "low"):
        reasons.append(f"match confidence: {confidence}")
    if pose_confidence in ("medium", "low"):
        reasons.append(f"pose confidence: {pose_confidence}")
    if hard_surface:
        reasons.append("hard surface — field constraints active")
    return "; ".join(reasons)
