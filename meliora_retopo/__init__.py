"""Meliora Retopo — Blender addon entry point.

bpy and the UI subpackage are imported lazily inside ``register`` so
the pure-Python modules (``field``, ``security``, ``patch_solver``,
etc.) can be unit-tested outside Blender without dragging in the
addon registration machinery.

Registration order: PropertyGroup → operators → panel → overlays.
Unregister reverses that exactly. Every register/unregister is
idempotent so reload-while-developing does not leak handlers.

NOTE: do NOT add ``from __future__ import annotations`` here. Blender's
PropertyGroup metaclass evaluates ``bpy.props.*`` annotations at
class-body time; with deferred evaluation they're stringified and
``PointerProperty(...)`` etc. become unresolved names.
"""

bl_info = {
    "name":        "Meliora Retopo",
    "author":      "Meliora Group",
    "version":     (2, 1, 2),
    "blender":     (4, 0, 0),
    "location":    "View3D > N-Panel > Meliora Retopo",
    "description": "Hybrid semantic+field automatic retopology from sculpts.",
    "category":    "Mesh",
    "doc_url":     "",
    "tracker_url": "",
    "support":     "COMMUNITY",
}

import os


def _default_library_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "library")


def _build_property_group():
    """Construct the PropertyGroup class lazily — needs bpy at class-body time."""
    import bpy  # type: ignore
    from bpy.props import (  # type: ignore
        BoolProperty,
        EnumProperty,
        FloatProperty,
        IntProperty,
        PointerProperty,
        StringProperty,
    )
    from bpy.types import PropertyGroup  # type: ignore

    from . import constants

    class MelioraRetopProperties(PropertyGroup):
        """Scene-level addon properties.

        All user-tunable values live here so they are auto-saved with
        the .blend and surface in the N-panel. Defaults pull from
        ``constants`` so the magic numbers stay in one file.
        """

        sculpt_object: PointerProperty(  # type: ignore[valid-type]
            name="Sculpt", type=bpy.types.Object,
            description="High-density sculpt to retopologise.",
        )

        retopo_mode: EnumProperty(  # type: ignore[valid-type]
            name="Mode",
            description=(
                "QuadriFlow: field-guided quad remesher, works on any mesh. "
                "Template: body-part templates, needs vertex groups. "
                "Auto: QuadriFlow when no VGs, Templates when VGs present."
            ),
            items=[
                ("QUADRIFLOW", "QuadriFlow", "Field-guided remesh — works on any mesh, no VGs needed", "MOD_REMESH", 0),
                ("TEMPLATE",   "Template",   "Body-part template pipeline — needs named vertex groups", "MESH_GRID",  1),
                ("AUTO",       "Auto",       "QuadriFlow without VGs, Templates with VGs",              "AUTO",       2),
            ],
            default="AUTO",
        )

        # --- QuadriFlow mode settings ----------------------------------------
        target_faces: IntProperty(  # type: ignore[valid-type]
            name="Target Faces",
            description="Approximate number of quads in the output mesh.",
            default=2000, min=100, max=100000, step=100,
        )
        subdivisions: IntProperty(  # type: ignore[valid-type]
            name="Subdivisions",
            description="Catmull-Clark subdivisions applied after remesh (0 = none).",
            default=0, min=0, max=4,
        )
        use_symmetry: BoolProperty(  # type: ignore[valid-type]
            name="Symmetry",
            description="Exploit mesh symmetry for cleaner topology (QuadriFlow).",
            default=True,
        )
        use_preserve_sharp: BoolProperty(  # type: ignore[valid-type]
            name="Preserve Sharp",
            description="Align edge loops to sharp edges and hard-surface features.",
            default=True,
        )
        inject_concavities: BoolProperty(  # type: ignore[valid-type]
            name="Eye/Mouth",
            description=(
                "Inject eye socket and mouth hole patches during semantic injection. "
                "Enable only for humanoid meshes — concavity detection has no anatomical "
                "context on non-humanoid geometry."
            ),
            default=False,
        )
        bridge_threshold: FloatProperty(  # type: ignore[valid-type]
            name="Bridge Dist",
            description=(
                "Maximum centroid distance between two matching open boundary loops "
                "for them to be considered a bridge pair."
            ),
            default=1.0, min=0.01, max=10.0, precision=2, step=10, unit="LENGTH",
        )

        # --- Flow guide settings ----------------------------------------------
        guide_radius: FloatProperty(  # type: ignore[valid-type]
            name="Guide Radius",
            description=(
                "Influence radius of flow guide strokes on the orientation field. "
                "0 = automatic (1.5× the expected quad edge length)."
            ),
            default=0.0, min=0.0, max=10.0, precision=3, step=1, unit="LENGTH",
        )
        show_guides: BoolProperty(  # type: ignore[valid-type]
            name="Show Guides",
            description="Draw flow guide strokes in the viewport.",
            default=True,
        )
        snap_to_guides: BoolProperty(  # type: ignore[valid-type]
            name="Exact Snap",
            description=(
                "After guided remesh, snap the nearest edge loop exactly onto "
                "each guide stroke (and relax the surrounding quads). "
                "Disable for a softer, flow-only influence."
            ),
            default=True,
        )
        guide_strokes_json: StringProperty(  # type: ignore[valid-type]
            name="Guide Strokes",
            description="Serialized flow guide strokes (internal).",
            default="[]",
            options={"HIDDEN"},
        )

        library_path: StringProperty(  # type: ignore[valid-type]
            name="Library", subtype="DIR_PATH",
            default=_default_library_path(),
            description="Sandboxed root directory of template + patch .blend files.",
        )
        confidence_threshold: FloatProperty(  # type: ignore[valid-type]
            name="Confidence",
            description="Minimum geometry-match score required.",
            default=20.0, min=0.0, max=100.0,
        )
        raycast_positions: IntProperty(  # type: ignore[valid-type]
            name="Scanners",
            description="Fibonacci sphere positions used for coverage scan.",
            default=constants.FIBONACCI_BASE_POSITIONS, min=8, max=128,
        )
        shrinkwrap_offset: FloatProperty(  # type: ignore[valid-type]
            name="Snap Offset",
            description="Shrinkwrap offset above the sculpt surface.",
            default=constants.SHRINKWRAP_OFFSET,
            precision=4, step=1, unit="LENGTH",
        )
        merge_distance: FloatProperty(  # type: ignore[valid-type]
            name="Merge Dist",
            description="Merge-by-distance threshold for stitched seams.",
            default=constants.MERGE_DISTANCE,
            precision=4, step=1, unit="LENGTH",
        )
        medial_slices: IntProperty(  # type: ignore[valid-type]
            name="Slices",
            description="Medial-axis slice count per part.",
            default=constants.MEDIAL_AXIS_SLICES, min=8, max=64,
        )
        show_overlays: BoolProperty(  # type: ignore[valid-type]
            name="Show Overlays", default=True,
        )
        use_field_orientation: BoolProperty(  # type: ignore[valid-type]
            name="Use Field Orientation", default=True,
        )
        field_weight: FloatProperty(  # type: ignore[valid-type]
            name="Field Weight", default=1.0, min=0.0, max=1.0,
            subtype="FACTOR", precision=2,
        )

    return MelioraRetopProperties


_PROPERTY_GROUP = None


def register() -> None:
    import bpy  # type: ignore
    from bpy.props import PointerProperty  # type: ignore

    from . import constants
    from .logging_setup import get_logger
    from .ui import operators as ui_operators
    from .ui import overlays as ui_overlays
    from .ui import panel as ui_panel

    log = get_logger("addon")
    log.info("Registering Meliora Retopo %s.", ".".join(str(x) for x in constants.ADDON_VERSION))

    global _PROPERTY_GROUP
    _PROPERTY_GROUP = _build_property_group()
    bpy.utils.register_class(_PROPERTY_GROUP)
    bpy.types.Scene.meliora_retopo = PointerProperty(type=_PROPERTY_GROUP)
    ui_operators.register()
    ui_panel.register()
    ui_overlays.register()


def unregister() -> None:
    import bpy  # type: ignore

    from .logging_setup import get_logger
    from .ui import operators as ui_operators
    from .ui import overlays as ui_overlays
    from .ui import panel as ui_panel

    log = get_logger("addon")
    log.info("Unregistering Meliora Retopo.")

    ui_overlays.unregister()
    ui_panel.unregister()
    ui_operators.unregister()
    if hasattr(bpy.types.Scene, "meliora_retopo"):
        del bpy.types.Scene.meliora_retopo
    global _PROPERTY_GROUP
    if _PROPERTY_GROUP is not None:
        try:
            bpy.utils.unregister_class(_PROPERTY_GROUP)
        except Exception:
            pass
        _PROPERTY_GROUP = None
