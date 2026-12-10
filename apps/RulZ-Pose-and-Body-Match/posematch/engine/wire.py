"""The worker's wire format: frames, and how a Person travels. See docs/worker.md.

A frame is a 4-byte little-endian unsigned length, then that many bytes of UTF-8 JSON (an
object). At most 64 MiB. Arrays travel as base64 of little-endian float32 bytes, which is exact
and keeps NaN. No pickle anywhere. Streams must be binary.
"""

from __future__ import annotations

import base64
import json
import struct
from typing import Any, BinaryIO

import numpy as np

from posematch.contract import NUM_JOINTS, Person

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 64 * 1024 * 1024
_HEADER = struct.Struct("<I")


class ProtocolError(Exception):
    """A frame is oversized, cut short, or not a JSON object."""


def encode_frame(obj: dict[str, Any]) -> bytes:
    payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {len(payload)} bytes is over the {MAX_FRAME_BYTES} cap")
    return _HEADER.pack(len(payload)) + payload


def write_frame(stream: BinaryIO, obj: dict[str, Any]) -> None:
    """Write one frame and flush."""
    stream.write(encode_frame(obj))
    stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    """Exactly n bytes, or fewer only at the end of the stream."""
    chunks: list[bytes] = []
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            break
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def read_frame(stream: BinaryIO) -> dict[str, Any] | None:
    """The next frame, or None when the stream ends cleanly between frames.

    A stream that ends inside a frame, a length over the cap, or a payload that is not a JSON
    object raises ProtocolError.
    """
    head = _read_exact(stream, _HEADER.size)
    if not head:
        return None
    if len(head) < _HEADER.size:
        raise ProtocolError("the stream ended inside a frame header")
    (length,) = _HEADER.unpack(head)
    if length > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame of {length} bytes is over the {MAX_FRAME_BYTES} cap")
    payload = _read_exact(stream, length)
    if len(payload) < length:
        raise ProtocolError(f"the stream ended inside a frame ({len(payload)} of {length} bytes)")
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError(f"a frame is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("a frame must be a JSON object")
    return obj


# --------------------------------------------------------------------------------------------
# Arrays, bytes and people
# --------------------------------------------------------------------------------------------


def array_to_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def array_from_b64(text: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(text.encode("ascii"), validate=True)
    expected = int(np.prod(shape)) * 4
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes for shape {shape}, got {len(raw)}")
    return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(shape)


def bytes_to_b64(data: bytes | None) -> str | None:
    return None if data is None else base64.b64encode(data).decode("ascii")


def bytes_from_b64(text: str | None) -> bytes | None:
    return None if text is None else base64.b64decode(text.encode("ascii"), validate=True)


def person_to_wire(person: Person) -> dict[str, Any]:
    return {
        "joints3d": array_to_b64(person.joints3d),
        "conf": array_to_b64(person.conf),
        "joints2d": array_to_b64(person.joints2d),
        "bbox": [float(v) for v in person.bbox],
        "det_score": float(person.det_score),
    }


def person_from_wire(data: dict[str, Any]) -> Person:
    bbox = data["bbox"]
    if len(bbox) != 4:
        raise ValueError(f"a bbox has 4 numbers, got {len(bbox)}")
    return Person(
        joints3d=array_from_b64(data["joints3d"], (NUM_JOINTS, 3)),
        conf=array_from_b64(data["conf"], (NUM_JOINTS,)),
        joints2d=array_from_b64(data["joints2d"], (NUM_JOINTS, 2)),
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        det_score=float(data["det_score"]),
    )
