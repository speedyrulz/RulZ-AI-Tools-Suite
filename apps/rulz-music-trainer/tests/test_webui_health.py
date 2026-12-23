"""The Dataset page's Health check card, in NiceGUI's user simulation (no browser, no GPU)."""
from __future__ import annotations

import pytest

pytest.importorskip("nicegui.testing.user_simulation")

from test_audit_webui import anyio_backend, env, make_dataset, simulate, wait_until  # noqa: E402,F401

pytestmark = pytest.mark.anyio


async def test_check_songs_lists_the_problems(env):
    ds = make_dataset(env["tmp"] / "ds", names=("one", "two"))
    (ds / "two.wav").write_bytes(b"RIFF0000WAVEjunk")
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        user.find(marker="health-check").click()
        await user.should_see("2 songs checked", retries=100)
        await user.should_see("Does not decode", retries=50)
        assert (ds / ".rulz_health.json").is_file()
