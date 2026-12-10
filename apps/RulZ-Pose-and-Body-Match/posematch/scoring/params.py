"""Tunable numbers of the scoring rules (see docs/scoring.md). The bake-off tunes these."""

# A limb scores 100 at 0 degrees difference and 0 at this angle or more.
LIMB_CUTOFF_DEG: float = 90.0
# The facing score is 100 at 0 degrees and 0 at this angle or more.
FACING_CUTOFF_DEG: float = 120.0
# Fewer compared limbs than this gives "not enough body".
MIN_LIMBS: int = 3
# A mirrored match must beat the normal one by more than this many points.
MIRROR_MARGIN: float = 0.5
# Base weight of the head limb; all other limbs have base weight 1.0.
HEAD_WEIGHT: float = 0.5
# Confidence above which a face joint counts as clearly visible.
FACE_HIGH_CONF: float = 0.6
# The chest counts as pointing away from the camera when forward.z is above this.
AWAY_Z: float = 0.3

# Fixed numerical limits (not tuned): shortest vector that may be normalised.
MIN_NORM: float = 1e-6
# Shortest limb segment that is compared.
MIN_SEGMENT: float = 1e-9
