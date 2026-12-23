"""Bugs of RulZ AI Trainer 4.169.1 that this app's copies had too. Each test fails on the code before its fix. No ssh, no
vast.ai, no GPU."""
from __future__ import annotations

import os
import sys
import urllib.error
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
import test_vast_files as tf  # noqa: E402
from test_vast_send import World  # noqa: E402

import rulz_files as files  # noqa: E402
import rulz_remote  # noqa: E402

from rulzmusic.common.lora import attach_extra_lora, inject_lora, load_lora_weights, set_extras_enabled  # noqa: E402


# ---------------------------------------------------------------- scripts/vast


@pytest.mark.parametrize("gone", [False, True])
def test_a_retry_forgets_the_name_beside_the_old_dataset(tmp_path, gone):
    """An upload of a changed dataset (it goes beside the old one) fails. Then the folder is put back as it was, or the
    old one is removed from the instance: the run has to read datasets/anna, not the name of the failed try."""
    w = World(tmp_path)
    m, folder = w.machines["1"], w.dataset()
    before, times = (folder / "0.flac").read_bytes(), (folder / "0.flac").stat()
    m.datasets, m.marks = ["anna"], {"anna": rulz_remote.dataset_digest(folder)}
    (folder / "0.flac").write_bytes(b"changed")
    real = w.fleet.send

    def dropped(*args, **kw):
        raise SystemExit("the copy dropped")

    w.fleet.send = dropped
    send = w.create(after="leave")
    w.until(lambda: w.view(send["id"])["state"] == "failed")
    assert w.view(send["id"])["step"] == "datasets" and w.mgr._raw(send["id"])["renames"]["anna"].startswith("anna_")
    w.fleet.send = real
    if gone:
        m.datasets, m.marks = [], {}
    else:
        (folder / "0.flac").write_bytes(before)
        os.utime(folder / "0.flac", ns=(times.st_atime_ns, times.st_mtime_ns))  # the digest has the time, in seconds
    w.mgr.retry(send["id"])
    assert w.run_to_end(send["id"])["state"] == "done"
    assert m.datasets == ["anna"] and m.configs["t1"]["dataset"] == "datasets/anna"


def redirect(request, timeout=30):
    raise urllib.error.HTTPError(request.full_url, 302, "Found", {"Location": "https://a.hf.co/1?sig=A"}, None)


def fetch(states):
    return files.fetch_from_bucket(tf.ScriptedRemote(states), "me/b", "p", "models/sent/0123456789ab/x.bin", 100,
                                   "b" * 64, token="t", opener=redirect, sleep=tf.Sleeps())


def test_drops_with_good_answers_between_them_do_not_end_a_bucket_download():
    states = [{"state": "running", "done": 1}]
    for i in range(files.MAX_FAILURES + 5):
        states += ["drop", {"state": "running", "done": i + 2}]
    assert fetch(states + [{"state": "done", "done": 100}])["size"] == 100


def test_drops_in_a_row_still_end_it():
    with pytest.raises(files.FilesError) as e:
        fetch([{"state": "running", "done": 1}] + ["drop"] * (files.MAX_FAILURES + 1))
    assert e.value.kind == "ssh"


# ---------------------------------------------------------------- common/lora.py


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(8, 8)


def file_with(path, **tensors):
    save_file({f"diffusion_model.q.{k}": v.contiguous() for k, v in tensors.items()}, str(path))
    return str(path)


@pytest.mark.parametrize("alpha", [None, 2.0])
@pytest.mark.parametrize("names", [("lora_down", "lora_up"), ("lora_A", "lora_B")])
def test_a_lora_loads_at_the_strength_its_file_has(tmp_path, names, alpha):
    down, up = torch.randn(4, 8), torch.randn(8, 4)
    extra = {} if alpha is None else {"alpha": torch.tensor(alpha)}
    path = file_with(tmp_path / "l.safetensors", **{f"{names[0]}.weight": down, f"{names[1]}.weight": up}, **extra)
    injected = inject_lora(Net(), 4, 1.0, [], names=["q"])
    assert load_lora_weights(injected, path) == 1
    want = up @ down * (1.0 if alpha is None else alpha / 4)
    assert torch.allclose(injected["q"].delta_weight(), want, atol=1e-5)


def test_a_lokr_with_a_low_rank_second_factor_is_refused_in_words(tmp_path):
    path = file_with(tmp_path / "k.safetensors", lokr_w1=torch.randn(2, 2), lokr_w2_a=torch.randn(4, 2),
                     lokr_w2_b=torch.randn(2, 4))
    with pytest.raises(ValueError, match="no full lokr_w2"):
        load_lora_weights(inject_lora(Net(), 4, 1.0, [], names=["q"], kind="lokr", factor=2), path)


@pytest.mark.parametrize("width, matched", [(6, 0), (8, 1)])
def test_a_sampling_lora_of_another_width_is_left_out(tmp_path, width, matched):
    path = file_with(tmp_path / "s.safetensors", **{"lora_down.weight": torch.randn(4, width),
                                                  "lora_up.weight": torch.randn(width, 4), "diff_b": torch.randn(width)})
    net = Net()
    assert attach_extra_lora(net, path) == matched
    set_extras_enabled(net, True)
    assert net.q(torch.randn(1, 3, 8)).shape == (1, 3, 8)
