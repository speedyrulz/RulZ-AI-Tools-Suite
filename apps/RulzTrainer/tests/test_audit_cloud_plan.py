"""What a send changes in the settings for the instance's GPUs (scripts/vast/rulz_plan.py), and what the relay keeps of an
instance's status: bugs found by the audit of 2026-12-22."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_plan  # noqa: E402


def sent(tmp_path, gpus, **config):
    ds = tmp_path / "datasets" / "anna"
    ds.mkdir(parents=True)
    (ds / "a.png").write_bytes(b"x")
    row = {"dataset_dir": str(ds), **config}
    plan = rulz_plan.plan_send(row, tmp_path, gpus)
    out = dict(row)
    for c in plan.changes:
        if len(c["path"]) == 1:
            out[c["key"]] = c["new"]
    return out


@pytest.mark.parametrize("mode", ["data_parallel", "model_split"])
@pytest.mark.parametrize("gpus, devices, want", [
    (2, "cuda:0,cuda:2", "cuda:0,cuda:1"), (2, "cuda:2,cuda:3", "cuda:0,cuda:1"),
    (2, "cuda:1,cuda:2", "cuda:1,cuda:0"), (2, "cuda:0,cuda:1,cuda:2", "cuda:0,cuda:1"),
    (4, "cuda:0,cuda:2", "cuda:0,cuda:2")])
def test_a_multi_gpu_run_gets_different_gpus_of_the_instance(tmp_path, mode, gpus, devices, want):
    assert sent(tmp_path, gpus, multi_gpu=mode, devices=devices)["devices"] == want


def test_a_split_plan_follows_its_devices(tmp_path):
    out = sent(tmp_path, 2, multi_gpu="model_split", devices="cuda:0,cuda:2", split_plan="cuda:0=0-20;cuda:2=21-41")
    assert (out["devices"], out["split_plan"]) == ("cuda:0,cuda:1", "cuda:0=0-20;cuda:1=21-41")


def test_the_relay_keeps_the_newest_rates_of_a_long_run():
    """The trainer keeps up to RATE_POINTS rows of adapted rates; the page reads the rate now from the last one."""
    from rulztrainer.app import remoterun
    from rulztrainer.trainer import RATE_POINTS

    rows = [[20 * (i + 1), 1e-4, 2e-4] for i in range(RATE_POINTS)]
    status = {"step": rows[-1][0], "lr_pools": {"labels": ["a", "b"], "shares": [0.5, 0.5], "rows": rows}}
    assert remoterun.clean(remoterun._cap_lists(status), "job")["lr_pools"]["rows"] == rows
