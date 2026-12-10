"""Engine names to factories. A later task adds the real adapters here."""

from __future__ import annotations

import importlib
import os
from typing import Callable

from posematch.contract import PoseEngine


def _make_fake() -> PoseEngine:
    from posematch.engine.fake import FakeEngine

    return FakeEngine()


def _make_rtmw3d() -> PoseEngine:
    from posematch.engine.rtmw3d import Rtmw3dEngine

    return Rtmw3dEngine(flip=False)


def _make_rtmw3d_flip() -> PoseEngine:
    from posematch.engine.rtmw3d import Rtmw3dEngine

    return Rtmw3dEngine(flip=True)


def _make_nlf() -> PoseEngine:
    from posematch.engine.nlf import NlfEngine

    return NlfEngine(num_aug=1)


def _make_nlf_aug5() -> PoseEngine:
    from posematch.engine.nlf import NlfEngine

    return NlfEngine(num_aug=5)


# Extension point: add "name": factory here. A factory takes no arguments and returns an
# engine that is not loaded yet. Import heavy packages inside the factory, not at module level.
ENGINE_FACTORIES: dict[str, Callable[[], PoseEngine]] = {
    "fake": _make_fake,
    "rtmw3d-x": _make_rtmw3d,
    "rtmw3d-x-flip": _make_rtmw3d_flip,
    "nlf-l": _make_nlf,
    "nlf-l-aug5": _make_nlf_aug5,
}


EXTRA_ENGINES_ENV = "POSEMATCH_EXTRA_ENGINES"


def _extra_factories() -> dict[str, Callable[[], PoseEngine]]:
    """Factories from the modules named in POSEMATCH_EXTRA_ENGINES (comma-separated module
    names, each with an `ENGINE_FACTORIES` dict). Tests use it to run misbehaving engines in
    the worker process, which reads the same variable. Read on every call: nothing is cached."""
    found: dict[str, Callable[[], PoseEngine]] = {}
    for module in os.environ.get(EXTRA_ENGINES_ENV, "").split(","):
        module = module.strip()
        if module:
            found.update(importlib.import_module(module).ENGINE_FACTORIES)
    return found


def engine_names() -> list[str]:
    """Registered engine names, sorted."""
    return sorted(set(ENGINE_FACTORIES) | set(_extra_factories()))


def create_engine(name: str) -> PoseEngine:
    """A new, unloaded engine by name. Unknown names raise ValueError listing the known ones."""
    factory = ENGINE_FACTORIES.get(name) or _extra_factories().get(name)
    if factory is None:
        raise ValueError(
            f"unknown engine {name!r}; known engines: {', '.join(engine_names())}"
        )
    return factory()
