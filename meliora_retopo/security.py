"""Security primitives for Meliora Retopo.

The addon loads ``.json`` descriptors and appends ``.blend`` files based
on configuration the user can edit at runtime. That input is *trusted*
in the sense that the user wrote it — but trust does not mean "skip
validation". A typo, a stale config, or a malicious template pack
should never:

* Read files outside the configured library root (path traversal).
* Cause ``bpy.data.libraries.load`` to open an attacker-controlled
  ``.blend`` file from outside the sandbox.
* Crash the pipeline with an unhandled exception because a descriptor
  field is missing or has the wrong type.
* Exhaust memory by ingesting an enormous descriptor.

This module is the single chokepoint for all that validation. Every
filesystem read and every ``.blend`` append in the codebase goes
through these helpers.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Iterable

from . import constants
from .logging_setup import get_logger

_log = get_logger("security")


class SecurityError(Exception):
    """Raised when input fails a security check.

    Operators catch this and surface the message via ``self.report``
    so the user understands *why* the load was refused.
    """


# ---------------------------------------------------------------------------
# Path sandboxing
# ---------------------------------------------------------------------------


def resolve_sandbox_root(library_path: str) -> str:
    """Resolve and validate the library root.

    ``library_path`` may be a Blender-style ``//relative`` path. The
    returned path is absolute, real (symlinks resolved), and verified
    to exist as a directory. Callers should cache the result and pass
    it to ``ensure_within_sandbox`` for every subsequent file lookup.
    """
    if not library_path or not isinstance(library_path, str):
        raise SecurityError("Library path is empty or not a string.")

    try:
        import bpy  # type: ignore

        abs_path = bpy.path.abspath(library_path)
    except Exception:
        abs_path = library_path

    abs_path = os.path.realpath(os.path.abspath(abs_path))

    if not os.path.isdir(abs_path):
        raise SecurityError(f"Library path is not a directory: {abs_path}")

    return abs_path


def ensure_within_sandbox(candidate_path: str, sandbox_root: str) -> str:
    """Return the realpath of ``candidate_path`` iff it stays inside the sandbox.

    Resolves symlinks before comparing — a symlink pointing outside the
    sandbox is rejected even if its lexical path looks fine.
    """
    if not candidate_path:
        raise SecurityError("Empty candidate path.")

    real_candidate = os.path.realpath(os.path.abspath(candidate_path))
    real_root = os.path.realpath(os.path.abspath(sandbox_root))

    try:
        common = os.path.commonpath([real_candidate, real_root])
    except ValueError:
        # Different drives on Windows — definitely outside sandbox.
        raise SecurityError(
            f"Path is on a different volume than the library root: {candidate_path}"
        )

    if common != real_root:
        raise SecurityError(
            f"Path escapes the library sandbox: {candidate_path} (root: {real_root})"
        )

    depth = real_candidate[len(real_root):].count(os.sep)
    if depth > constants.MAX_BLEND_PATH_DEPTH:
        raise SecurityError(
            f"Path exceeds maximum allowed depth ({constants.MAX_BLEND_PATH_DEPTH}): {candidate_path}"
        )

    return real_candidate


def safe_listdir(sandbox_root: str) -> Iterable[tuple[str, list[str], list[str]]]:
    """Walk the sandbox without following symlinks, capped by file count.

    Yields the same triples as ``os.walk`` but stops once the cumulative
    file count exceeds ``MAX_LIBRARY_FILES`` — a runaway library would
    otherwise pin Blender's main thread during the initial load.
    """
    seen_files = 0
    for root, dirs, files in os.walk(sandbox_root, followlinks=False):
        seen_files += len(files)
        if seen_files > constants.MAX_LIBRARY_FILES:
            _log.warning(
                "Library file count exceeded %d; halting walk early.",
                constants.MAX_LIBRARY_FILES,
            )
            return
        yield root, dirs, files


# ---------------------------------------------------------------------------
# JSON descriptor loading + schema validation
# ---------------------------------------------------------------------------


def safe_load_json(path: str, sandbox_root: str) -> dict[str, Any]:
    """Load and parse a ``.json`` descriptor file with strict limits.

    * Path must resolve inside the sandbox.
    * File extension must be ``.json``.
    * File size must be under ``MAX_DESCRIPTOR_BYTES``.
    * Top-level value must be an object (``dict``).
    """
    real_path = ensure_within_sandbox(path, sandbox_root)

    if not real_path.lower().endswith(constants.ALLOWED_DESCRIPTOR_EXT):
        raise SecurityError(f"Refusing to load non-json file as descriptor: {real_path}")

    try:
        stat = os.stat(real_path)
    except OSError as exc:
        raise SecurityError(f"Cannot stat descriptor: {exc}") from exc

    if stat.st_size > constants.MAX_DESCRIPTOR_BYTES:
        raise SecurityError(
            f"Descriptor exceeds maximum allowed size "
            f"({stat.st_size} > {constants.MAX_DESCRIPTOR_BYTES} bytes): {real_path}"
        )

    try:
        with open(real_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise SecurityError(f"Malformed JSON in descriptor {real_path}: {exc}") from exc
    except OSError as exc:
        raise SecurityError(f"Cannot read descriptor {real_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise SecurityError(
            f"Descriptor top-level must be a JSON object, got {type(data).__name__}: {real_path}"
        )

    return data


# ---------------------------------------------------------------------------
# .blend append guard
# ---------------------------------------------------------------------------


def validate_blend_path(blend_path: str, sandbox_root: str) -> str:
    """Validate a ``.blend`` path before it is passed to ``bpy.data.libraries.load``.

    Refuses anything that is not a real file with a ``.blend`` extension
    living inside the sandbox.
    """
    real_path = ensure_within_sandbox(blend_path, sandbox_root)

    if not real_path.lower().endswith(constants.ALLOWED_BLEND_EXT):
        raise SecurityError(f"Refusing to append non-blend file: {real_path}")

    if not os.path.isfile(real_path):
        raise SecurityError(f"Blend file does not exist: {real_path}")

    return real_path


# ---------------------------------------------------------------------------
# Descriptor schema validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """Descriptor field schema entry."""

    name: str
    types: tuple[type, ...]
    required: bool = True


_TEMPLATE_SCHEMA: tuple[FieldSpec, ...] = (
    FieldSpec("id", (str,)),
    FieldSpec("category", (str,)),
    FieldSpec("primitive_type", (str,)),
    FieldSpec("topology_intent", (str,)),
    FieldSpec("tags", (list,), required=False),
    FieldSpec("poly_count", (int,), required=False),
    FieldSpec("landmarks", (dict,), required=False),
    FieldSpec("boundaries", (dict,), required=False),
    FieldSpec("boundary_edge_counts", (dict,), required=False),
    FieldSpec("expected_ratios", (dict,), required=False),
    FieldSpec("curvature_variance", (str,), required=False),
    FieldSpec("stitch_targets", (dict,), required=False),
)

_PATCH_SCHEMA: tuple[FieldSpec, ...] = (
    FieldSpec("id", (str,)),
    FieldSpec("category", (str,)),
    FieldSpec("inlet", (dict, type(None)), required=False),
    FieldSpec("outlet", (dict, type(None)), required=False),
    FieldSpec("inlets", (list,), required=False),
    FieldSpec("outlets", (list,), required=False),
    FieldSpec("directional", (bool,), required=False),
    FieldSpec("joint", (bool,), required=False),
    FieldSpec("tags", (list,), required=False),
    FieldSpec("boundaries", (dict,), required=False),
    FieldSpec("placement_hint", (dict,), required=False),
)

_VALID_TOPOLOGY_INTENTS = {"organic", "mechanical", "static", "subd"}
_VALID_CURVATURE_BUCKETS = {"low", "medium", "high"}


def validate_descriptor(desc: dict[str, Any], source_path: str) -> None:
    """Run schema validation on a loaded descriptor.

    Raises ``SecurityError`` on the first failure so the loader can
    skip the entry and continue without silently propagating bad data.
    """
    if not isinstance(desc, dict):
        raise SecurityError(f"Descriptor not a dict: {source_path}")

    category = desc.get("category", "")
    if not isinstance(category, str):
        raise SecurityError(f"category must be a string: {source_path}")

    schema = _PATCH_SCHEMA if category.startswith("patches") else _TEMPLATE_SCHEMA
    _validate_against_schema(desc, schema, source_path)

    intent = desc.get("topology_intent")
    if intent is not None and intent not in _VALID_TOPOLOGY_INTENTS:
        raise SecurityError(
            f"Invalid topology_intent '{intent}' in {source_path}; "
            f"expected one of {sorted(_VALID_TOPOLOGY_INTENTS)}."
        )

    cv = desc.get("curvature_variance")
    if cv is not None and cv not in _VALID_CURVATURE_BUCKETS:
        raise SecurityError(
            f"Invalid curvature_variance '{cv}' in {source_path}; "
            f"expected one of {sorted(_VALID_CURVATURE_BUCKETS)}."
        )

    tid = desc.get("id", "")
    if not _is_safe_identifier(tid):
        raise SecurityError(
            f"Descriptor id '{tid}' must be a non-empty safe identifier (alnum/_/-/./): {source_path}"
        )


def _validate_against_schema(
    desc: dict[str, Any], schema: tuple[FieldSpec, ...], source_path: str
) -> None:
    for spec in schema:
        if spec.name not in desc:
            if spec.required:
                raise SecurityError(
                    f"Missing required field '{spec.name}' in {source_path}"
                )
            continue
        value = desc[spec.name]
        if not isinstance(value, spec.types):
            allowed = "|".join(t.__name__ for t in spec.types)
            raise SecurityError(
                f"Field '{spec.name}' must be {allowed} in {source_path}, "
                f"got {type(value).__name__}."
            )


def _is_safe_identifier(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    if len(value) > constants.MAX_PART_NAME_LENGTH:
        return False
    # Patch ids legitimately use ``/`` (e.g. ``patches/transition/8_to_8``)
    # and ``.`` (rare), but never ``..`` — that's a path-traversal smell
    # regardless of how the id is later joined with a filesystem path.
    if ".." in value:
        return False
    if value.startswith("/") or value.startswith("\\"):
        return False
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-./")
    return all(c in allowed for c in value)


def safe_part_name(name: str) -> str:
    """Trim and validate a part name pulled from a vertex group.

    Vertex groups are user-controlled; treat their names as untrusted
    text destined for dict keys and log messages.
    """
    if not isinstance(name, str):
        raise SecurityError(f"Part name must be a string, got {type(name).__name__}.")
    trimmed = name.strip()
    if not trimmed:
        raise SecurityError("Part name is empty.")
    if len(trimmed) > constants.MAX_PART_NAME_LENGTH:
        raise SecurityError(
            f"Part name exceeds {constants.MAX_PART_NAME_LENGTH} characters."
        )
    return trimmed
