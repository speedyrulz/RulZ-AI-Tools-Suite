"""The JSON answer of every /api/v1 route: starlette's, but text that UTF-8 cannot hold does not fail it."""
from __future__ import annotations

import json

from starlette.responses import JSONResponse as _JSONResponse


class JSONResponse(_JSONResponse):
    """Half of a surrogate pair (from an instance's status, or a Linux file name that is not UTF-8) is sent as "?", so
    one bad run or picture never takes the whole list down. Any other answer is starlette's, byte for byte."""

    def render(self, content) -> bytes:
        try:
            return super().render(content)
        except UnicodeEncodeError:
            return json.dumps(content, ensure_ascii=False, allow_nan=False, indent=None,
                              separators=(",", ":")).encode("utf-8", "replace")
