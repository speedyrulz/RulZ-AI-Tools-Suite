"""Which way a body faces: yaw, pitch, a plain-words label and the front/back sanity check."""

from __future__ import annotations

import numpy as np

from posematch.contract import JOINT_INDEX, Facing, Person

from . import params
from .frame import TorsoFrame, own_torso_mode, torso_frame, visible_mask

_FACE = [JOINT_INDEX[n] for n in ("nose", "left_eye", "right_eye")]


def front_back_fails(frame: TorsoFrame, conf: np.ndarray, has_joint_conf: bool = True) -> bool:
    """True when the chest points away while the nose and both eyes are clearly visible.

    Always False when `has_joint_conf` is False: such an engine gives no evidence that the face
    is visible, so the check is not run.
    """
    if not has_joint_conf:
        return False
    # The tuned numbers are read at call time, as in pair.py and batch.py, so patching `params`
    # (the bake-off tunes them) reaches both implementations.
    face_clear = bool(np.all(np.asarray(conf)[_FACE] >= params.FACE_HIGH_CONF))
    return bool(frame.forward[2] > params.AWAY_Z) and face_clear


def facing_label(yaw_deg: float) -> str:
    """Plain-words label for a yaw angle."""
    a = abs(yaw_deg)
    if a < 22.5:
        return "facing camera"
    if a >= 157.5:
        return "facing away"
    if a < 67.5:
        name = "three-quarter"
    elif a < 112.5:
        name = "profile"
    else:
        name = "back three-quarter"
    return name + (", toward image right" if yaw_deg > 0 else ", toward image left")


def facing_of(person: Person, *, has_joint_conf: bool = True) -> Facing | None:
    """Yaw, pitch, label and uncertainty of one person; None when the torso is unusable."""
    joints = np.asarray(person.joints3d, dtype=np.float64)
    vis = visible_mask(joints, person.conf)
    mode = own_torso_mode(vis)
    if mode is None:
        return None
    frame = torso_frame(joints, vis, mode)
    if frame is None:
        return None
    fx, fy, fz = (float(v) for v in frame.forward)
    yaw = float(np.degrees(np.arctan2(fx, -fz)))
    pitch = float(np.degrees(np.arcsin(np.clip(-fy, -1.0, 1.0))))
    return Facing(
        yaw_deg=yaw,
        pitch_deg=pitch,
        label=facing_label(yaw),
        uncertain=front_back_fails(frame, person.conf, has_joint_conf),
    )
