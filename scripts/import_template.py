"""Library import processor — run inside Blender to convert a source
mesh into a Meliora Retopo library entry.

Workflow:
    1. Import the source mesh (OBJ/FBX/GLB/native .blend).
    2. Edit the configuration block below to match the part.
    3. Open Blender > Scripting > New, paste, Run Script.
    4. Inspect the generated ``<part>.blend`` and ``<part>.json``.

The generated descriptor passes ``meliora_retopo.security.validate_descriptor``
without modification.
"""

from __future__ import annotations

import json
import os

import bpy  # type: ignore


# ---------------------------------------------------------------------------
# Configuration — edit per import.
# ---------------------------------------------------------------------------
PART_NAME = "arm_upper"
CATEGORY = "humanoid"
OUTPUT_DIR = bpy.path.abspath("//meliora_retopo/library/humanoid/")
PRIMITIVE_TYPE = "cylinder"
TOPOLOGY_INTENT = "organic"     # organic | mechanical | static | subd
LENGTH_TO_WIDTH = 3.2
CURVATURE_VARIANCE = "low"      # low | medium | high

STITCH_TARGETS: dict[str, list[str]] = {
    "top": ["shoulder", "torso_shoulder_socket"],
    "bottom": ["arm_lower", "elbow_patch"],
}

# Vertex indices to tag with each named landmark / boundary.
LANDMARK_VERTS: dict[str, list[int]] = {
    "LM_root": [42],
    "LM_tip":  [78],
}
BOUNDARY_VERTS: dict[str, list[int]] = {
    "BOUND_top":    [0, 1, 2, 3, 4, 5, 6, 7],
    "BOUND_bottom": [79, 80, 81, 82, 83, 84, 85, 86],
}
# ---------------------------------------------------------------------------


def _add_vertex_group(obj, name: str, indices: list[int]) -> None:
    vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    vg.add(indices, 1.0, "REPLACE")


def main() -> None:
    obj = bpy.context.active_object
    if obj is None or obj.type != "MESH":
        raise RuntimeError("Select the source mesh as the active object first.")

    obj.name = PART_NAME

    for name, indices in LANDMARK_VERTS.items():
        _add_vertex_group(obj, name, indices)
    for name, indices in BOUNDARY_VERTS.items():
        _add_vertex_group(obj, name, indices)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    blend_path = os.path.join(OUTPUT_DIR, f"{PART_NAME}.blend")
    json_path = os.path.join(OUTPUT_DIR, f"{PART_NAME}.json")

    bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)

    descriptor = {
        "id": PART_NAME,
        "category": CATEGORY,
        "primitive_type": PRIMITIVE_TYPE,
        "topology_intent": TOPOLOGY_INTENT,
        "tags": [PRIMITIVE_TYPE, TOPOLOGY_INTENT],
        "poly_count": len(obj.data.polygons),
        "landmarks": {key: key for key in LANDMARK_VERTS},
        "boundaries": {key: key for key in BOUNDARY_VERTS},
        "boundary_edge_counts": {key: len(v) for key, v in BOUNDARY_VERTS.items()},
        "expected_ratios": {"length_to_width": LENGTH_TO_WIDTH},
        "curvature_variance": CURVATURE_VARIANCE,
        "stitch_targets": STITCH_TARGETS,
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(descriptor, fh, indent=2)

    print(f"Wrote: {blend_path}")
    print(f"Wrote: {json_path}")


if __name__ == "__main__":
    main()
