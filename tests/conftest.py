"""Pytest setup — provide a minimal ``mathutils`` shim when running
tests outside Blender.

The shim implements just the surface area that ``field.py`` and
``patch_solver.py`` touch: ``Vector`` (3D, with the operators they
use) and ``Quaternion`` (axis-angle rotation applied to a Vector via
``@``). That keeps the test environment dependency-free while
exercising the same code paths the addon runs inside Blender.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Iterable

# Make the addon package importable as ``meliora_retopo`` for tests.
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Inject a minimal mathutils shim if Blender's isn't available.
# ---------------------------------------------------------------------------


def _install_mathutils_shim() -> None:
    if "mathutils" in sys.modules:
        return

    class Vector:
        __slots__ = ("x", "y", "z")

        def __init__(self, values: Iterable[float] = (0.0, 0.0, 0.0)) -> None:
            x, y, z = (list(values) + [0.0, 0.0, 0.0])[:3]
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

        # ---- arithmetic ------------------------------------------------
        def __add__(self, other):
            return Vector((self.x + other.x, self.y + other.y, self.z + other.z))

        def __sub__(self, other):
            return Vector((self.x - other.x, self.y - other.y, self.z - other.z))

        def __neg__(self):
            return Vector((-self.x, -self.y, -self.z))

        def __mul__(self, scalar):
            s = float(scalar)
            return Vector((self.x * s, self.y * s, self.z * s))

        __rmul__ = __mul__

        def __truediv__(self, scalar):
            s = float(scalar)
            return Vector((self.x / s, self.y / s, self.z / s))

        def __iadd__(self, other):
            self.x += other.x
            self.y += other.y
            self.z += other.z
            return self

        def __getitem__(self, idx):
            return (self.x, self.y, self.z)[idx]

        def __iter__(self):
            yield self.x
            yield self.y
            yield self.z

        def __len__(self):
            return 3

        def __repr__(self):
            return f"Vector(({self.x}, {self.y}, {self.z}))"

        def __eq__(self, other):
            if not isinstance(other, Vector):
                return NotImplemented
            return (
                abs(self.x - other.x) < 1e-9
                and abs(self.y - other.y) < 1e-9
                and abs(self.z - other.z) < 1e-9
            )

        def __hash__(self):
            return hash((round(self.x, 9), round(self.y, 9), round(self.z, 9)))

        # ---- geometry --------------------------------------------------
        def copy(self):
            return Vector((self.x, self.y, self.z))

        def dot(self, other):
            return self.x * other.x + self.y * other.y + self.z * other.z

        def cross(self, other):
            return Vector(
                (
                    self.y * other.z - self.z * other.y,
                    self.z * other.x - self.x * other.z,
                    self.x * other.y - self.y * other.x,
                )
            )

        @property
        def length(self):
            return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

        def normalize(self):
            l = self.length
            if l > 0.0:
                self.x /= l
                self.y /= l
                self.z /= l

        def normalized(self):
            v = self.copy()
            v.normalize()
            return v

        def orthogonal(self):
            # Pick the smallest-magnitude axis to avoid degeneracy.
            ax, ay, az = abs(self.x), abs(self.y), abs(self.z)
            if ax <= ay and ax <= az:
                other = Vector((1.0, 0.0, 0.0))
            elif ay <= az:
                other = Vector((0.0, 1.0, 0.0))
            else:
                other = Vector((0.0, 0.0, 1.0))
            return self.cross(other).normalized()

        def angle(self, other, fallback: float = 0.0):
            la, lb = self.length, other.length
            if la == 0.0 or lb == 0.0:
                return fallback
            c = max(-1.0, min(1.0, self.dot(other) / (la * lb)))
            return math.acos(c)

        def rotation_difference(self, other):
            # axis-angle rotation that takes self → other
            n1 = self.normalized()
            n2 = other.normalized()
            axis = n1.cross(n2)
            if axis.length < 1e-9:
                return Quaternion(Vector((0.0, 0.0, 1.0)), 0.0)
            angle = n1.angle(n2)
            return Quaternion(axis.normalized(), angle)

    class Quaternion:
        def __init__(self, axis, angle):
            self.axis = axis.normalized() if axis.length > 0.0 else Vector((0.0, 0.0, 1.0))
            self.angle = float(angle)

        def __matmul__(self, v):
            # Rodrigues rotation
            k = self.axis
            cos_t = math.cos(self.angle)
            sin_t = math.sin(self.angle)
            term1 = Vector((v.x * cos_t, v.y * cos_t, v.z * cos_t))
            term2 = k.cross(v) * sin_t
            term3 = k * (k.dot(v) * (1 - cos_t))
            return term1 + term2 + term3

    mod = type(sys)("mathutils")
    mod.Vector = Vector
    mod.Quaternion = Quaternion
    sys.modules["mathutils"] = mod

    # bvhtree submodule is referenced only at function-call time, so a
    # bare placeholder is enough; tests that need it can monkeypatch.
    sub = type(sys)("mathutils.bvhtree")
    class _BVHTree:
        @staticmethod
        def FromObject(*_args, **_kwargs):
            raise RuntimeError("BVHTree not available outside Blender.")
    sub.BVHTree = _BVHTree
    sys.modules["mathutils.bvhtree"] = sub


_install_mathutils_shim()
