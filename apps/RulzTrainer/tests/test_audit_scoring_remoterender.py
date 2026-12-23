"""Remote render bugs found by the audit: Wan 2.2 A14B."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_remoterender import Clock, _open, _trainer  # noqa: E402

from rulztrainer import archs  # noqa: E402
from rulztrainer import remoterender as RR  # noqa: E402


def test_the_render_hash_covers_every_family_s_code():
    """A helper with other model code reads "versions differ"; a family without its folder passed any code."""
    assert [n for n in archs._ARCHS if not (RR.PACKAGE / RR.family_dir(n)).is_dir()] == []
    five, a14b = (set(RR.render_sources(n)) for n in ("wan22_5b", "wan22_14b"))
    assert five == a14b == set(RR.render_sources("wan22_14b_i2v"))


def test_the_low_noise_expert_s_files_are_named_for_the_helper(tmp_path, monkeypatch):
    """Without them the helper loads the instance's own Linux paths and fails every Wan 2.2 A14B run."""
    _T, tr, _ = _trainer(tmp_path)
    for field in ("transformer_file", "transformer_file_2", "turbo_lora", "turbo_lora_2"):
        (tmp_path / f"{field}.safetensors").write_bytes(b"x")
        setattr(tr.cfg, field, str(tmp_path / f"{field}.safetensors"))
    rr, _h = _open(tr, tmp_path, Clock(), monkeypatch)
    prep = json.loads((rr.root / "prepare" / "prepare.json").read_text())
    assert {f: v["name"] for f, v in prep["files"].items()} == {
        f: f"{f}.safetensors" for f in ("transformer_file", "transformer_file_2", "turbo_lora", "turbo_lora_2")}
