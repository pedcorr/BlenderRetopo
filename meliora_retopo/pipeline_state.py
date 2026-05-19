"""Pipeline checkpointing — serialize intermediate results between steps.

The spec calls for the pipeline to be pausable between steps so the
artist can inspect, override, then resume without recomputing earlier
stages. This module stores a serializable summary on the scene under
``constants.PIPELINE_DATA_KEY`` and reconstructs it on demand.

Full FaceSample/PartStats objects contain ``mathutils.Vector`` which is
not JSON-serializable; we round-trip via plain tuples and rehydrate
into Vector on load.
"""

from __future__ import annotations

import json
from typing import Any

from . import constants
from .logging_setup import get_logger

_log = get_logger("state")


def _vector_to_list(v: Any) -> list[float] | None:
    if v is None:
        return None
    return [float(v.x), float(v.y), float(v.z)]


def _list_to_vector(values: list[float] | None):
    if values is None:
        return None
    from mathutils import Vector  # type: ignore

    return Vector(values)


def serialize_samples(samples: list) -> list[dict[str, Any]]:
    """Convert FaceSample list to a JSON-safe representation."""
    out: list[dict[str, Any]] = []
    for s in samples:
        out.append(
            {
                "face_index": int(s.face_index),
                "position": _vector_to_list(s.position),
                "normal": _vector_to_list(s.normal),
                "thickness": (None if s.thickness is None else float(s.thickness)),
                "part_name": s.part_name,
                "occluded": bool(s.occluded),
            }
        )
    return out


def deserialize_samples(payload: list[dict[str, Any]]) -> list:
    """Rebuild FaceSample objects from serialized form."""
    from .sampler import FaceSample

    out = []
    for entry in payload:
        out.append(
            FaceSample(
                face_index=int(entry["face_index"]),
                position=_list_to_vector(entry["position"]),
                normal=_list_to_vector(entry["normal"]),
                thickness=entry.get("thickness"),
                part_name=entry.get("part_name"),
                occluded=bool(entry.get("occluded", False)),
            )
        )
    return out


def save_checkpoint(scene: Any, stage: str, payload: dict[str, Any]) -> None:
    """Persist a stage payload on the scene's custom properties.

    All write operations are wrapped — corruption of the checkpoint
    must never block the user from re-running the pipeline.
    """
    try:
        existing_raw = scene.get(constants.PIPELINE_DATA_KEY, "{}")
        existing = json.loads(existing_raw) if isinstance(existing_raw, str) else {}
        if not isinstance(existing, dict):
            existing = {}
        existing[stage] = payload
        scene[constants.PIPELINE_DATA_KEY] = json.dumps(existing)
        _log.info("Saved checkpoint for stage '%s'.", stage)
    except Exception as exc:  # pragma: no cover — defensive
        _log.warning("Failed to save checkpoint for stage '%s': %s", stage, exc)


def load_checkpoint(scene: Any, stage: str) -> dict[str, Any] | None:
    """Return the payload for ``stage``, or None if absent/corrupt."""
    raw = scene.get(constants.PIPELINE_DATA_KEY)
    if not raw:
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else {}
        return data.get(stage)
    except Exception as exc:
        _log.warning("Checkpoint for stage '%s' is corrupt: %s", stage, exc)
        return None


def clear_checkpoint(scene: Any) -> None:
    """Drop the pipeline checkpoint blob entirely."""
    if constants.PIPELINE_DATA_KEY in scene.keys():
        del scene[constants.PIPELINE_DATA_KEY]
