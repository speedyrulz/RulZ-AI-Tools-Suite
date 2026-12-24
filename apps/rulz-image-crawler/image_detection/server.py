"""FastAPI app: POST /classify, POST /expand_tag, GET /health. Bind to 127.0.0.1 only."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Iterable, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from .config import Settings
from .llm import ModelError, ModelServerDown
from .rubrics import TAG_ID_RE
from .service import DetectionService, ImageInput, Tag, b64_limit

log = logging.getLogger("image_detection.server")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _host_name(host_header: str) -> str:
    try:
        return (urlsplit("//" + host_header).hostname or "").lower()
    except ValueError:
        return ""


def _origin_host(origin: str) -> str:
    """The host[:port] of an Origin header; "" (which matches no Host) for one that cannot be read."""
    try:
        return urlsplit(origin).netloc.lower()
    except ValueError:
        return ""


class ImageIn(BaseModel):
    id: str = Field(min_length=1, max_length=512)
    data_b64: Optional[str] = None
    url: Optional[str] = None
    mime: Optional[str] = None

    @model_validator(mode="after")
    def _one_source(self):
        if not self.data_b64 and not self.url:
            raise ValueError("each image needs data_b64 or url")
        return self


class TagIn(BaseModel):
    id: str
    rubric: str = Field(min_length=1, max_length=2000)

    @field_validator("id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        if not TAG_ID_RE.fullmatch(v):
            raise ValueError("tag id must be snake_case: lowercase letters, digits, underscores (max 64)")
        return v


class ClassifyIn(BaseModel):
    images: list[ImageIn]
    tags: list[TagIn] = Field(min_length=1)
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _unique(self):
        if len({i.id for i in self.images}) != len(self.images):
            raise ValueError("image ids must be unique within a request")
        if len({t.id for t in self.tags}) != len(self.tags):
            raise ValueError("tag ids must be unique within a request")
        return self


class ExpandIn(BaseModel):
    text: str = Field(min_length=1, max_length=300)


def create_app(
    settings: Settings | None = None,
    service: DetectionService | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> FastAPI:
    """`allowed_hosts`: host names the app answers to besides this PC's own (127.0.0.1, localhost, ::1);
    "*" allows any. Default: IMAGE_DETECTION_ALLOWED_HOSTS, comma-separated."""
    settings = settings or Settings()
    if allowed_hosts is None:
        allowed_hosts = os.environ.get("IMAGE_DETECTION_ALLOWED_HOSTS", "").split(",")
    hosts = LOOPBACK_HOSTS | {h.strip().lower() for h in allowed_hosts if h.strip()}
    # the largest honest body: every image at the size cap in base64, plus 1 MB for the JSON around it
    max_body = settings.max_images_per_call * b64_limit(settings.max_image_bytes) + 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or DetectionService(settings)
        try:
            yield
        finally:
            await app.state.service.aclose()

    app = FastAPI(title="Qwen3-VL Image Tag Matching", lifespan=lifespan)

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        """Host check (stops DNS rebinding), Origin check (stops other sites' pages from POSTing here)
        and a body size cap that is applied before the body is read."""
        host = request.headers.get("host", "")
        if "*" not in hosts and _host_name(host) not in hosts:
            return JSONResponse(status_code=403, content={"error": "unknown host"})
        # Also with "*" (any host): another site's page must never POST here.
        origin = request.headers.get("origin")
        if origin is not None and request.method not in ("GET", "HEAD", "OPTIONS"):
            if _origin_host(origin) != host.lower():
                return JSONResponse(status_code=403, content={"error": "cross-site request refused"})
        if request.method == "POST":
            # A body without a Content-Length (chunked) would be read in full before any check: refused.
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse(status_code=411, content={"error": "Content-Length required"})
            if int(length) > max_body:
                return JSONResponse(status_code=413, content={"error": "request too large"})
        return await call_next(request)

    @app.exception_handler(ModelServerDown)
    async def _down(_: Request, exc: ModelServerDown):
        log.warning("model server down: %s", exc)
        return JSONResponse(status_code=503, content={"error": "model server down"})

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError):
        """FastAPI's own answer repeats the refused value, which cannot be sent when it is NaN or half an emoji: that
        would be a bare 500. json.dumps writes every other character as an ASCII escape."""
        detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return Response(json.dumps({"detail": detail}), status_code=422, media_type="application/json")

    @app.post("/classify")
    async def classify(body: ClassifyIn, request: Request):
        if len(body.images) > settings.max_images_per_call:
            raise HTTPException(422, f"at most {settings.max_images_per_call} images per call")
        svc: DetectionService = request.app.state.service
        results = await svc.classify(
            [ImageInput(i.id, i.data_b64, i.url, i.mime) for i in body.images],
            [Tag(t.id, t.rubric) for t in body.tags],
            body.threshold,
        )
        return {"results": results}

    @app.post("/expand_tag")
    async def expand_tag(body: ExpandIn, request: Request):
        svc: DetectionService = request.app.state.service
        try:
            return await svc.expand_tag(body.text)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except ModelError as e:
            raise HTTPException(502, str(e))

    @app.get("/health")
    async def health(request: Request):
        return await request.app.state.service.health()

    return app


def main() -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(description="Qwen3-VL image tag matching service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--log-level", default="info")
    args = p.parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Listening on another address means the person wants to reach it by that name (or, for 0.0.0.0,
    # from anywhere on the network): let those requests through the host check.
    extra = os.environ.get("IMAGE_DETECTION_ALLOWED_HOSTS", "").split(",")
    if args.host not in LOOPBACK_HOSTS:
        extra.append("*" if args.host in ("0.0.0.0", "::") else args.host)
    uvicorn.run(create_app(allowed_hosts=extra), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
