"""The names of the search options (query_options, library.view). Plain Python only: the settings
file is checked against them, and reading it must not need numpy."""

from __future__ import annotations

PARTS: tuple[str, ...] = ("arms", "legs", "head")
# The facings to choose from, as yaw in degrees the way facing_of measures it: 0 toward the
# camera, +90 toward the image's right.
FACINGS: dict[str, float] = {
    "front": 0.0,
    "three_quarter_left": -45.0,
    "three_quarter_right": 45.0,
    "profile_left": -90.0,
    "profile_right": 90.0,
    "back_three_quarter_left": -135.0,
    "back_three_quarter_right": 135.0,
    "back": 180.0,
}
FACING_GROUPS: tuple[str, ...] = ("front", "three_quarter", "profile", "back")
