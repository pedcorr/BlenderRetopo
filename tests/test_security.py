"""Unit tests for ``meliora_retopo.security`` — sandboxing + validation."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from meliora_retopo import security


# ---------------------------------------------------------------------------
# Sandbox path resolution
# ---------------------------------------------------------------------------


def test_resolve_sandbox_root_rejects_empty():
    with pytest.raises(security.SecurityError):
        security.resolve_sandbox_root("")


def test_resolve_sandbox_root_rejects_missing_dir(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(security.SecurityError):
        security.resolve_sandbox_root(str(missing))


def test_resolve_sandbox_root_accepts_real_dir(tmp_path):
    result = security.resolve_sandbox_root(str(tmp_path))
    assert os.path.isdir(result)


# ---------------------------------------------------------------------------
# ensure_within_sandbox — path traversal must be blocked
# ---------------------------------------------------------------------------


def test_ensure_within_sandbox_accepts_child(tmp_path):
    sub = tmp_path / "child"
    sub.mkdir()
    sub_file = sub / "ok.json"
    sub_file.write_text("{}", encoding="utf-8")
    assert security.ensure_within_sandbox(str(sub_file), str(tmp_path)) == os.path.realpath(str(sub_file))


def test_ensure_within_sandbox_rejects_parent_traversal(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    elsewhere = tmp_path / "outside.json"
    elsewhere.write_text("{}", encoding="utf-8")
    with pytest.raises(security.SecurityError):
        security.ensure_within_sandbox(str(elsewhere), str(root))


def test_ensure_within_sandbox_rejects_dotdot(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    target = os.path.join(str(root), "..", "secret.txt")
    with pytest.raises(security.SecurityError):
        security.ensure_within_sandbox(target, str(root))


# ---------------------------------------------------------------------------
# safe_load_json
# ---------------------------------------------------------------------------


def test_safe_load_json_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(security.constants, "MAX_DESCRIPTOR_BYTES", 16)
    f = tmp_path / "big.json"
    f.write_text('{"x":"' + "y" * 1000 + '"}', encoding="utf-8")
    with pytest.raises(security.SecurityError):
        security.safe_load_json(str(f), str(tmp_path))


def test_safe_load_json_rejects_non_object(tmp_path):
    f = tmp_path / "arr.json"
    f.write_text("[]", encoding="utf-8")
    with pytest.raises(security.SecurityError):
        security.safe_load_json(str(f), str(tmp_path))


def test_safe_load_json_rejects_bad_extension(tmp_path):
    f = tmp_path / "evil.txt"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(security.SecurityError):
        security.safe_load_json(str(f), str(tmp_path))


def test_safe_load_json_happy_path(tmp_path):
    payload = {"id": "ok", "category": "humanoid", "primitive_type": "cylinder", "topology_intent": "organic"}
    f = tmp_path / "good.json"
    f.write_text(json.dumps(payload), encoding="utf-8")
    loaded = security.safe_load_json(str(f), str(tmp_path))
    assert loaded == payload


# ---------------------------------------------------------------------------
# validate_descriptor
# ---------------------------------------------------------------------------


def test_validate_descriptor_template_happy():
    desc = {
        "id": "arm_upper",
        "category": "humanoid",
        "primitive_type": "cylinder",
        "topology_intent": "organic",
        "curvature_variance": "low",
    }
    security.validate_descriptor(desc, "test.json")  # no raise


def test_validate_descriptor_rejects_bad_intent():
    desc = {
        "id": "x",
        "category": "humanoid",
        "primitive_type": "cylinder",
        "topology_intent": "shouted",  # not a valid bucket
    }
    with pytest.raises(security.SecurityError):
        security.validate_descriptor(desc, "test.json")


def test_validate_descriptor_rejects_bad_id_chars():
    desc = {
        "id": "../escape",
        "category": "humanoid",
        "primitive_type": "cylinder",
        "topology_intent": "organic",
    }
    with pytest.raises(security.SecurityError):
        security.validate_descriptor(desc, "test.json")


def test_validate_descriptor_patch_happy():
    desc = {
        "id": "patches/transition/8_to_12",
        "category": "patches/transition",
        "inlet": {"boundary": "BOUND_inlet", "edge_count": 8},
        "outlet": {"boundary": "BOUND_outlet", "edge_count": 12},
    }
    security.validate_descriptor(desc, "test.json")  # no raise


# ---------------------------------------------------------------------------
# safe_part_name
# ---------------------------------------------------------------------------


def test_safe_part_name_strips_and_returns():
    assert security.safe_part_name("  arm_upper_L  ") == "arm_upper_L"


def test_safe_part_name_rejects_empty():
    with pytest.raises(security.SecurityError):
        security.safe_part_name("")


def test_safe_part_name_rejects_overlong():
    with pytest.raises(security.SecurityError):
        security.safe_part_name("a" * (security.constants.MAX_PART_NAME_LENGTH + 1))
