"""Step 1 — normal correction and transform apply.

Every downstream stage assumes outward face normals and an identity
matrix on rotation/scale. Failing to normalize here causes silent
correctness regressions deep in the pipeline (inverted patches,
miscomputed medial axes, broken raycasts), so this step is mandatory
and is the first thing the operators run.

All ``bpy.ops`` calls go through ``compat`` so the active-object and
context requirements work uniformly on Blender 4.x and 5.x.
"""

from __future__ import annotations

from .compat import ensure_consistent_normals_on, transform_apply_on
from .logging_setup import get_logger

_log = get_logger("normalize")


def ensure_correct_normals(obj) -> None:
    """Recompute consistent outward-facing normals on ``obj``."""
    if obj is None or obj.type != "MESH":
        raise ValueError("ensure_correct_normals requires a mesh object.")
    ensure_consistent_normals_on(obj)
    _log.info("Normals recomputed for '%s'.", obj.name)


def apply_transform(obj) -> None:
    """Bake rotation and scale into the mesh data.

    Location is intentionally preserved so the sculpt does not jump
    in the viewport when the artist runs the analyzer.
    """
    if obj is None or obj.type != "MESH":
        raise ValueError("apply_transform requires a mesh object.")
    transform_apply_on(obj, location=False, rotation=True, scale=True)
    _log.info("Transform applied to '%s'.", obj.name)
