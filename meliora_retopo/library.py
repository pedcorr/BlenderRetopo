"""Step 9 — sandboxed template library loader.

Walks the library root collecting ``.json`` descriptors and pairing
each with its sibling ``.blend`` file. Every filesystem operation is
gated by ``security`` so a misconfigured ``library_path`` cannot pull
files from outside the sandbox.

The ``append_template`` helper is the single place in the codebase
that calls ``bpy.data.libraries.load``. Centralizing this means the
path guard cannot be bypassed by a caller wiring up Blender directly.
"""

from __future__ import annotations

import os
from typing import Any

from . import constants
from .logging_setup import get_logger
from .security import (
    SecurityError,
    resolve_sandbox_root,
    safe_listdir,
    safe_load_json,
    validate_blend_path,
    validate_descriptor,
)

_log = get_logger("library")


def load_library(library_path: str) -> dict[str, dict[str, Any]]:
    """Resolve, sandbox, walk, and schema-validate every descriptor.

    Files that fail validation are logged and skipped — one bad
    descriptor does not poison the whole library. The returned dict
    maps ``descriptor.id`` → descriptor, with the sandbox-resolved
    ``.blend`` path injected as ``_blend_path``.

    The sandbox root is stored under the synthetic key ``_sandbox_root``
    so downstream code (``append_template``, validators) can pass it
    back into ``validate_blend_path`` without re-resolving.
    """
    sandbox_root = resolve_sandbox_root(library_path)
    library: dict[str, dict[str, Any]] = {"_sandbox_root": {"path": sandbox_root}}

    descriptors_loaded = 0
    descriptors_skipped = 0

    for root, _dirs, files in safe_listdir(sandbox_root):
        for fname in files:
            if not fname.lower().endswith(constants.ALLOWED_DESCRIPTOR_EXT):
                continue
            fpath = os.path.join(root, fname)
            try:
                desc = safe_load_json(fpath, sandbox_root)
                validate_descriptor(desc, fpath)
            except SecurityError as exc:
                _log.warning("Skipped descriptor %s: %s", fpath, exc)
                descriptors_skipped += 1
                continue

            tid = desc["id"]
            if tid in library:
                _log.warning(
                    "Duplicate descriptor id '%s' (already from %s); ignoring %s.",
                    tid,
                    library[tid].get("_source_path", "?"),
                    fpath,
                )
                descriptors_skipped += 1
                continue

            blend_candidate = fpath[: -len(constants.ALLOWED_DESCRIPTOR_EXT)] + constants.ALLOWED_BLEND_EXT
            try:
                blend_resolved = validate_blend_path(blend_candidate, sandbox_root)
            except SecurityError as exc:
                _log.warning(
                    "Descriptor '%s' has no valid sibling .blend: %s", tid, exc
                )
                descriptors_skipped += 1
                continue

            desc["_blend_path"] = blend_resolved
            desc["_source_path"] = fpath
            library[tid] = desc
            descriptors_loaded += 1

    _log.info(
        "Library loaded from %s: %d ok, %d skipped.",
        sandbox_root,
        descriptors_loaded,
        descriptors_skipped,
    )
    return library


def append_template(blend_path: str, object_name: str, sandbox_root: str):
    """Safely append a named object from a sandboxed ``.blend`` file.

    Returns the appended object — guaranteed to be the one we just
    pulled in, not a same-named pre-existing object. Blender renames
    the new datablock with a numeric suffix when a collision occurs,
    so we snapshot the pre-load object set and pick the new addition.

    ``object_name`` may be the descriptor ``id`` ("primitives/cylinder_simple"),
    a bare object name ("cylinder_simple"), or anything in between.
    We try each plausible spelling against the blend's catalog and
    raise with the available object list if nothing matches.
    """
    import bpy  # type: ignore

    blend_path = validate_blend_path(blend_path, sandbox_root)

    pre_load_objects = set(bpy.data.objects.keys())
    with bpy.data.libraries.load(blend_path, link=False) as (src, dst):
        candidates: list[str] = []
        if object_name in src.objects:
            candidates.append(object_name)
        # Try basename (after last '/'), e.g. "primitives/cylinder_simple"
        # → "cylinder_simple".
        base = object_name.rsplit("/", 1)[-1]
        if base != object_name and base in src.objects:
            candidates.append(base)
        # If the blend has exactly one object, accept it as a last resort.
        if not candidates and len(src.objects) == 1:
            candidates.append(src.objects[0])

        if not candidates:
            raise ValueError(
                f"Template '{object_name}' not present in {blend_path}; "
                f"available: {list(src.objects)}"
            )
        chosen = candidates[0]
        dst.objects = [chosen]

    post_load_objects = set(bpy.data.objects.keys())
    added = post_load_objects - pre_load_objects
    if not added:
        raise RuntimeError(
            f"append_template loaded {object_name} from {blend_path} but no new "
            "datablock appeared in bpy.data.objects."
        )
    new_name = next(iter(added))
    obj = bpy.data.objects[new_name]
    if obj.name not in bpy.context.collection.objects:
        bpy.context.collection.objects.link(obj)
    _log.info(
        "Appended '%s' (resolved to '%s') from %s as '%s'.",
        object_name, chosen, blend_path, new_name,
    )
    return obj


def library_sandbox_root(library: dict[str, dict[str, Any]]) -> str:
    """Pull the cached sandbox root from a loaded library dict."""
    sentinel = library.get("_sandbox_root")
    if not isinstance(sentinel, dict) or "path" not in sentinel:
        raise SecurityError(
            "Library was not loaded through load_library; sandbox root missing."
        )
    return sentinel["path"]


def iter_library_entries(library: dict[str, dict[str, Any]]):
    """Iterate real entries, skipping internal sentinel keys."""
    for tid, desc in library.items():
        if tid.startswith("_"):
            continue
        yield tid, desc
