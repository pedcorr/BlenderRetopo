"""Centralized thresholds, enums, and defaults for the Meliora Retopo pipeline.

Every magic number used by the algorithm lives here so that tuning is a
single-file operation and nothing inside the pipeline silently depends on
hard-coded values that drift across modules.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Addon identity
# ---------------------------------------------------------------------------
ADDON_NAME = "meliora_retopo"
ADDON_VERSION = (2, 0, 0)
PIPELINE_DATA_KEY = "meliora_pipeline_data"

# ---------------------------------------------------------------------------
# Curvature thresholds
# ---------------------------------------------------------------------------
CURVATURE_LOW_THRESHOLD = 0.15
CURVATURE_HIGH_THRESHOLD = 0.35
HARD_SURFACE_CV_MAX = 0.05
HARD_SURFACE_TV_MAX = 0.05

# ---------------------------------------------------------------------------
# Shape classification
# ---------------------------------------------------------------------------
LENGTH_TO_WIDTH_LIMB = 2.5
LENGTH_TO_WIDTH_BOXY = 1.5
ROUNDNESS_SPHERE = 0.75
ROUNDNESS_CYLINDER = 0.65
TAPER_CONE = 0.35
THICKNESS_VARIANCE_TORUS = 0.6

# ---------------------------------------------------------------------------
# Pose confidence (eigenvalue ratio of principal components)
# ---------------------------------------------------------------------------
POSE_CONFIDENCE_HIGH = 3.0
POSE_CONFIDENCE_MEDIUM = 1.5

# ---------------------------------------------------------------------------
# Medial axis
# ---------------------------------------------------------------------------
MEDIAL_AXIS_SLICES = 20
BEND_POINT_THRESHOLD = 0.3  # radians

# ---------------------------------------------------------------------------
# Coverage scanning
# ---------------------------------------------------------------------------
FIBONACCI_BASE_POSITIONS = 26
BLIND_SPOT_MIN_DIST_RATIO = 0.2
SCANNER_VISIBILITY_DOT = 0.1
SCANNER_RADIUS_MULTIPLIER = 1.5

# ---------------------------------------------------------------------------
# Library matching
# ---------------------------------------------------------------------------
GEOMETRY_MATCH_THRESHOLD = 15.0          # minimum score to accept a geometry match
GEOMETRY_MATCH_MEDIUM_CONFIDENCE = 35.0  # score above which match is "medium" (not flagged)

# ---------------------------------------------------------------------------
# Hard surface
# ---------------------------------------------------------------------------
SHARP_EDGE_ANGLE = 1.2  # radians (~70 degrees)

# ---------------------------------------------------------------------------
# Finalize
# ---------------------------------------------------------------------------
SHRINKWRAP_OFFSET = 0.005   # offset must be > MERGE_DISTANCE so adjacent templates
MERGE_DISTANCE    = 0.002   # don't accidentally merge at the seam closure threshold
# Cap rings larger than this radius suggest the template covers the whole body
# rather than one part.  Skip cap placement in that case to avoid large planes.
MAX_CAP_RING_RADIUS = 1.5

# ---------------------------------------------------------------------------
# Field algorithms
# ---------------------------------------------------------------------------
FIELD_MIN_CONSTRAINTS = 2
CROSS_FIELD_DIST_POWER = 2.0
EPSILON = 1e-6

# ---------------------------------------------------------------------------
# Flow guide strokes
# ---------------------------------------------------------------------------
GUIDE_RADIUS_QUAD_FACTOR = 1.5     # auto influence radius = factor × quad edge length
GUIDE_RESAMPLE_FACTOR = 0.5        # stroke resample spacing = factor × influence radius
GUIDE_FIELD_ITERATIONS = 60        # Jacobi passes for guided remesh (propagates strokes)
MAX_GUIDE_STROKES = 256            # serialization cap (scene property is user data)
MAX_GUIDE_POINTS_PER_STROKE = 4096
# Exact loop snapping — pull the nearest extracted edge chain onto each stroke.
GUIDE_SNAP_EDGE_FACTOR = 0.7       # snap band radius = factor × mean quad edge length
GUIDE_SNAP_RELAX_ITERATIONS = 2    # Laplacian passes on the snapped chain's 1-ring
GUIDE_SNAP_RELAX_FACTOR = 0.5      # per-pass relax strength toward neighbour centroid

# ---------------------------------------------------------------------------
# Semantic patch injection
# ---------------------------------------------------------------------------
SEMANTIC_N_SLICES             = 50
SEMANTIC_NECK_RATIO           = 0.78
SEMANTIC_BIMODAL_GAP          = 0.28
SEMANTIC_BIMODAL_MIN_SAMPLES  = 8
SEMANTIC_MERGE_WINDOW         = 3
SEMANTIC_CONCAVITY_MIN_VERTS   = 2000
SEMANTIC_CONCAVITY_MIN_CLUSTER = 8    # min verts to form a valid concavity cluster
SEMANTIC_CONCAVITY_MAX_ZONES   = 4

# ---------------------------------------------------------------------------
# Security limits — caps on user-supplied data to prevent resource exhaustion
# ---------------------------------------------------------------------------
MAX_LIBRARY_FILES = 4096
MAX_DESCRIPTOR_BYTES = 64 * 1024          # 64 KiB per .json descriptor
MAX_BLEND_PATH_DEPTH = 12                 # max directory depth under library root
MAX_PIPELINE_SAMPLES = 5_000_000          # face-sample hard ceiling
MAX_PART_NAME_LENGTH = 128
ALLOWED_DESCRIPTOR_EXT = ".json"
ALLOWED_BLEND_EXT = ".blend"
