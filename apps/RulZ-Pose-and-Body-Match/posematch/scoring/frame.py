"""The torso frame of one person: right, forward and up axes from the shoulders and hips."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX

from .params import MIN_NORM

_LS, _RS = JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]
_LH, _RH = JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]

FULL = "full"
UPPER = "upper"


@dataclass(frozen=True)
class TorsoFrame:
    """Orthonormal torso axes plus the raw shoulder and hip line directions.

    `h` is None in `upper` mode (no hips).
    """

    mode: str
    right: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    s: np.ndarray
    h: np.ndarray | None

    @property
    def matrix(self) -> np.ndarray:
        """R = [right, forward, up] as columns; a proper rotation (determinant +1)."""
        return np.stack([self.right, self.forward, self.up], axis=1)


def visible_mask(joints: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Joints that may be read: confidence at or above the threshold and finite coordinates."""
    with np.errstate(invalid="ignore"):
        ok = np.asarray(conf) >= CONF_THRESHOLD
    return ok & np.all(np.isfinite(np.where(ok[:, None], joints, 0.0)), axis=1)


def unit(v: np.ndarray, min_norm: float = MIN_NORM) -> np.ndarray | None:
    """`v` divided by its length, or None when the length is below `min_norm`."""
    n = float(np.linalg.norm(v))
    if not n >= min_norm:
        return None
    return v / n


def own_torso_mode(vis: np.ndarray) -> str | None:
    """The torso mode one person supports on their own (None when a shoulder is missing)."""
    if not (vis[_LS] and vis[_RS]):
        return None
    return FULL if (vis[_LH] and vis[_RH]) else UPPER


def torso_frame(joints: np.ndarray, vis: np.ndarray, mode: str) -> TorsoFrame | None:
    """Build the torso frame in the given mode, or None when it is degenerate.

    The caller guarantees the needed joints are visible. `joints` is float64 (17, 3).
    """
    s = unit(joints[_RS] - joints[_LS])
    if s is None:
        return None
    h: np.ndarray | None = None
    if mode == FULL:
        h = unit(joints[_RH] - joints[_LH])
        if h is None:
            return None
        neck = (joints[_LS] + joints[_RS]) / 2.0
        pelvis = (joints[_LH] + joints[_RH]) / 2.0
        up = unit(neck - pelvis)
        if up is None:
            return None
        r0 = unit(s + h)
        if r0 is None:
            r0 = s
        right = unit(r0 - np.dot(r0, up) * up)
        if right is None:
            return None
    else:
        right = s
        u0 = np.array([0.0, -1.0, 0.0])
        up = unit(u0 - np.dot(u0, right) * right)
        if up is None:
            return None
    forward = np.cross(up, right)
    return TorsoFrame(mode=mode, right=right, forward=forward, up=up, s=s, h=h)
