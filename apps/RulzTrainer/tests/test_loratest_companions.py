"""Test LoRAs "Also load" (loratest companions): up to four other LoRAs at fixed strengths, on in every picture. The
spec's refusals, attaching them to a tiny model as sampling-only extras, the run with a fake renderer (reports,
warnings, refusals, keep), and what the forms, the routes and the exports show. No model is loaded, no GPU is used."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rulztrainer import lora as L
from rulztrainer import loratest as T
from rulztrainer import loratest_export as X
from rulztrainer.app import testroutes as R
from test_loratest import IN, OUT, FakeRunner, FakeScorer, hooks, lora_file, make_spec, make_test, results_of, status_of

TABLE = {(c, s): 50.0 for c in ("c1", "c2") for s in ("0.00", "0.80", "1.00", "1.20")}


def with_extra(tmp_path: Path, *items, **over) -> dict:
    """make_spec with Also load files extra/<name>.safetensors made: items (name, strength)."""
    spec = make_spec(tmp_path, **{"strengths": [1.0], "prompts": ["a face"], "prompt_kinds": ["face"], "seeds": [1], **over})
    spec["companions"] = []
    for i, (name, strength) in enumerate(items):
        lora_file(tmp_path / "extra" / f"{name}.safetensors", seed=20 + i)
        spec["companions"].append({"path": f"extra/{name}.safetensors", "strength": strength})
    return spec


# ---------------------------------------------------------------- the spec


def test_companions_are_resolved_and_an_old_spec_has_none(tmp_path):
    plan = T.validate(with_extra(tmp_path, ("detail", 0.6), ("style", 0)), tmp_path)
    assert [(c["name"], c["strength"]) for c in plan.companions] == [("detail.safetensors", 0.6),
                                                                    ("style.safetensors", 0.0)]
    assert plan.companions[0]["path"] == tmp_path / "extra" / "detail.safetensors"
    spec = with_extra(tmp_path / "b")
    del spec["companions"]
    assert T.validate(spec, tmp_path / "b").companions == []


@pytest.mark.parametrize("change,match", [
    (lambda s: s["companions"][0].update(path="extra/gone.safetensors"), "gone.safetensors does not exist"),
    (lambda s: s["companions"][0].update(path="../x.safetensors"), "climbs out"),
    (lambda s: s["companions"][0].update(path=""), "path is needed"),
    (lambda s: s["companions"][0].update(strength=2.5), "from 0 to 2"),
    (lambda s: s["companions"][0].update(strength=float("nan")), "from 0 to 2"),
    (lambda s: s["companions"][0].update(strength="1"), "from 0 to 2"),
    (lambda s: s["companions"].append(dict(s["companions"][0])), "listed twice"),
    (lambda s: s["companions"][0].update(path=s["contestants"][0]["lora"]), "one of the tested LoRAs"),
    (lambda s: s.update(companions=s["companions"] * 5), "at most 4"),
    (lambda s: s.update(companions="detail"), "must be a list"),
    (lambda s: s.update(devices=["cuda:0", "cuda:1"]), "one GPU for now"),
])
def test_each_companion_refusal(tmp_path, change, match):
    spec = with_extra(tmp_path, ("detail", 0.6))
    change(spec)
    with pytest.raises(T.SpecError, match=match):
        T.validate(spec, tmp_path)


@pytest.mark.parametrize("key,what", [("lora_unet_a.dora_scale", "DoRA"), ("lora_unet_a.oft_blocks", "OFT"),
                                      ("lora_unet_a.a1.weight", "GLoRA"),
                                      ("base_model.model.layers.0.attn.q.lora_magnitude_vector", "DoRA")])
def test_kinds_that_cannot_stack_are_refused(tmp_path, key, what):
    spec = with_extra(tmp_path, ("detail", 0.6))
    keys = {key: torch.ones(2, 2)}
    if what == "GLoRA":
        keys.update({f"lora_unet_a.{k}.weight": torch.ones(2, 2) for k in ("a2", "b1", "b2")})
    save_file(keys, str(tmp_path / "extra" / "detail.safetensors"))
    with pytest.raises(T.SpecError, match=what):
        T.validate(spec, tmp_path)


def test_a_file_that_is_no_safetensors_is_refused(tmp_path):
    spec = with_extra(tmp_path, ("detail", 0.6))
    (tmp_path / "extra" / "detail.safetensors").write_bytes(b"not a tensor file")
    with pytest.raises(T.SpecError, match="cannot be read"):
        T.validate(spec, tmp_path)


# ---------------------------------------------------------------- attaching to a model


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k = nn.Linear(IN, OUT), nn.Linear(IN, OUT)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attn()

    def forward(self, x):
        return self.attn.q(x) + self.attn.k(x)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([Block()])

    def forward(self, x):
        return self.layers[0](x)


def runner_on(model, turbo="", sample=""):
    """LocalRunner with a tiny model in place of the loaded renderer."""
    arch = SimpleNamespace(label="Tiny", check_lora_file=lambda path, model=None: None)
    run = object.__new__(T.LocalRunner)
    run.renderer = SimpleNamespace(slot=SimpleNamespace(model=model),
                                   tr=SimpleNamespace(arch=arch, cfg=SimpleNamespace(turbo_lora=turbo,
                                                                                     sample_lora=sample)))
    return run


def item(path: Path, strength: float) -> dict:
    return {"name": path.name, "path": path, "strength": strength}


def test_companions_stack_on_the_model_and_the_tested_strength_leaves_them_alone(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    lora_file(a, seed=3)
    lora_file(b, seed=4)
    model, x = Tiny(), torch.ones(1, IN)
    injected = L.inject_lora(model, 4, 4.0, targets=["q", "k"])
    with torch.no_grad():
        bare = model(x)
        rows = runner_on(model).load_companions([item(a, 0.5)])
        assert rows == [{"matched": 2, "missed": 0, "unread": 0, "warning": None}]
        one = model(x)
        assert not torch.allclose(one, bare)  # switched on, whatever the renderer's set_extras did
        for strength in (0.0, 1.0, 0.0):  # the tested LoRA's strength never turns a companion off
            L.set_multiplier(injected, strength)
            assert torch.allclose(model(x), one)
        runner_on(model).load_companions([item(b, 1.0)])  # a second one adds to the first
        assert not torch.allclose(model(x), one)


def test_a_partial_match_warns_and_no_match_stops(tmp_path, caplog):
    partial, other = tmp_path / "partial.safetensors", tmp_path / "other.safetensors"
    lora_file(partial, names=("layers.0.attn.q", "layers.9.attn.q"))
    lora_file(other, names=("blocks.7.ffn",))
    (row,) = runner_on(Tiny()).load_companions([item(partial, 1.0)])
    assert row["matched"] == 1 and row["missed"] == 1 and "1 of 2 layers" in row["warning"]
    with pytest.raises(T.SpecError, match="other.safetensors matches no layer"):
        runner_on(Tiny()).load_companions([item(other, 1.0)])


def test_entries_of_an_unread_kind_and_a_distill_file_listed_again_warn(tmp_path):
    path = tmp_path / "turbo.safetensors"
    lora_file(path)
    state = load_file(str(path))
    state["diffusion_model.layers.0.attn.q.reshape_weight"] = torch.ones(2)
    save_file(state, str(path))
    (row,) = runner_on(Tiny(), turbo=str(tmp_path / "x" / "turbo.safetensors")).load_companions([item(path, 1.0)])
    assert row["matched"] == 2 and row["unread"] == 1
    assert "were ignored" in row["warning"] and "applied twice" in row["warning"]


def test_a_file_the_model_refuses_is_named(tmp_path):
    path = tmp_path / "a.safetensors"
    lora_file(path)
    run = runner_on(Tiny())

    def refuse(p, model=None):
        raise ValueError("made for another block count")

    run.renderer.tr.arch.check_lora_file = refuse
    with pytest.raises(T.SpecError, match="a.safetensors could not be loaded: made for another block count"):
        run.load_companions([item(path, 1.0)])


# ---------------------------------------------------------------- the run


class ExtraRunner(FakeRunner):
    def __init__(self, row=None, fail=None):
        super().__init__()
        self.row, self.fail, self.loaded = row or {"matched": 2, "missed": 0, "unread": 0, "warning": None}, fail, []

    def load_companions(self, companions):
        if self.fail:
            raise T.SpecError(self.fail)
        assert not self.rendered  # before the first picture
        self.loaded.append([(c["name"], c["strength"]) for c in companions])
        return [dict(self.row) for _ in companions]


def run_test(tmp_path, spec, runner, d=None, **kw):
    d = d or make_test(tmp_path, spec)
    code = T.run(d, tmp_path, hooks(runner, FakeScorer(TABLE)), **kw)
    return d, code


def test_the_run_attaches_before_rendering_and_records_the_match(tmp_path):
    warn = "Partial match: 1 of 3 layers in this file match no layer of this model and were left out."
    runner = ExtraRunner({"matched": 2, "missed": 1, "unread": 0, "warning": warn})
    d, code = run_test(tmp_path, with_extra(tmp_path, ("detail", 0.6)), runner)
    assert code == 0 and runner.loaded == [[("detail.safetensors", 0.6)]] and len(runner.rendered) == 2
    (row,) = results_of(d)["companions"]
    assert row["sha256"] == T.sha256_of(tmp_path / "extra" / "detail.safetensors")
    assert (row["name"], row["strength"], row["matched"], row["missed"]) == ("detail.safetensors", 0.6, 2, 1)
    assert status_of(d)["notes"] == [f"detail.safetensors: {warn}"]
    assert str(tmp_path) not in json.dumps(results_of(d)["companions"])


def test_a_companion_that_matches_nothing_refuses_the_test(tmp_path):
    runner = ExtraRunner(fail="Also load: detail.safetensors matches no layer of this Tiny model.")
    d, code = run_test(tmp_path, with_extra(tmp_path, ("detail", 0.6)), runner)
    assert code == 1 and not runner.rendered and runner.closed
    assert status_of(d)["state"] == "refused" and "matches no layer" in status_of(d)["reason"]


def test_a_runner_that_cannot_attach_never_renders_without_them(tmp_path):
    runner = FakeRunner()
    d, code = run_test(tmp_path, with_extra(tmp_path, ("detail", 0.6)), runner)
    assert code == 1 and not runner.rendered and runner.closed and status_of(d)["state"] == "refused"


def test_a_test_without_companions_is_as_before(tmp_path):
    spec = with_extra(tmp_path)
    d, code = run_test(tmp_path, spec, FakeRunner())
    assert code == 0 and "companions" not in results_of(d)


def test_keep_renders_again_when_a_companion_changes(tmp_path):
    spec = with_extra(tmp_path, ("detail", 0.6))
    d, code = run_test(tmp_path, spec, ExtraRunner(), keep=True)
    assert code == 0
    first = results_of(d)["companions"]
    again = ExtraRunner()
    run_test(tmp_path, spec, again, d=d, keep=True)
    assert not again.rendered and not again.loaded and results_of(d)["companions"] == first
    spec["companions"][0]["strength"] = 0.9
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    changed = ExtraRunner()
    run_test(tmp_path, spec, changed, d=d, keep=True)
    assert len(changed.rendered) == 2 and changed.loaded == [[("detail.safetensors", 0.9)]]
    del spec["companions"]  # without them: none of the pictures made with them count
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    bare = FakeRunner()
    run_test(tmp_path, spec, bare, d=d, keep=True)
    assert len(bare.rendered) == 2


# ---------------------------------------------------------------- the forms, the routes, the exports


def test_the_form_builds_the_spec_and_an_instance_is_refused(tmp_path):
    import webui

    with_extra(tmp_path, ("detail", 0.6))
    picks = [{"path": tmp_path / "output/elena/elena.safetensors", "config": tmp_path / "output/elena/config.yaml",
              "label": "final", "run_id": None}]
    prompts = [{"text": "a face", "kind": "face"}]
    full = str(tmp_path / "extra" / "detail.safetensors")

    def form(companions, devices=("cuda:0",)):
        return webui.lt_form_spec("n", picks, prompts, "1", "1", [], list(devices), base=tmp_path,
                                  companions=companions)

    spec, why, _ = form([{"path": f'"{full}"', "strength": 0.6}, {"path": "  ", "strength": None}])
    assert why == "" and spec["companions"] == [{"path": "extra/detail.safetensors", "strength": 0.6}]
    assert webui.lt_validate(spec, tmp_path) is None
    assert "this PC only" in webui.lt_remote_precheck(spec)
    assert "one GPU" in webui.lt_validate(form([{"path": full, "strength": 1}], ("cuda:0", "cuda:1"))[0], tmp_path)
    assert "from 0 to 2" in form([{"path": full, "strength": None}])[1]
    assert "companions" not in form([])[0]


def test_column_and_winner_names_say_the_tested_lora_only(tmp_path):
    import webui

    results = {"companions": [{"name": "a"}], "winner": {"contestant": "c1", "strength": 0.0, "combined": 60},
               "best_strength": {"c1": 0.0}}
    assert webui.lt_column_name("x", 0.0, True) == "No tested LoRA" and webui.lt_column_name("x", 1.0, True) == "x"
    assert "no tested LoRA (strength 0)" in webui.lt_winner_line(results, {})
    assert "no tested LoRA scored highest" in webui.lt_best_line(results, {})


def test_the_answers_carry_names_and_counts_never_paths():
    spec = R.clean_spec({"companions": [{"path": "C:\\Users\\someone\\loras\\detail.safetensors", "strength": 0.6},
                                        {"path": "/home/someone/style.safetensors", "strength": 9},
                                        {"strength": 1}, "x"]})
    assert spec["companions"] == [{"name": "detail.safetensors", "strength": 0.6}]
    res = R.clean_results({"companions": [{"name": "/x/y/detail.safetensors", "sha256": "a" * 64, "strength": 0.6,
                                           "matched": 2, "missed": -1, "unread": "3",
                                           "warning": "see /home/someone/file"}]}, spec)
    (row,) = res["companions"]
    assert row == {"name": "detail.safetensors", "strength": 0.6, "matched": 2, "missed": None, "unread": None,
                   "warning": "see <path>"}


def test_exports_list_the_companions(tmp_path):
    import openpyxl

    runner = ExtraRunner({"matched": 2, "missed": 1, "unread": 0, "warning": "Partial match."})
    d, code = run_test(tmp_path, with_extra(tmp_path, ("detail", 0.6), strengths=[0.0, 1.0]), runner)
    assert code == 0
    line = "detail.safetensors at strength 0.60: 2 of 3 layers matched."
    book = openpyxl.load_workbook(X.export_xlsx(d))
    cells = [str(c.value) for ws in book.worksheets for r in ws.iter_rows() for c in r if c.value is not None]
    assert f"{line} Warning: Partial match." in cells and X.COMPANION_NOTE in cells and "No tested LoRA" in cells
    from PIL import Image

    with_band = Image.open(X.export_grid(d, cell=256)).size
    assert X.export_pdf(d).stat().st_size > 0
    results = results_of(d)
    del results["companions"]
    (d / "results.json").write_text(json.dumps(results), encoding="utf-8")
    plain = Image.open(X.export_grid(d, cell=256)).size
    assert with_band[0] == plain[0] and with_band[1] > plain[1]


def test_a_kept_run_never_takes_another_companions_pictures_for_its_own(tmp_path):
    spec = with_extra(tmp_path, ("detail", 0.6))  # two pictures: c1 and c2
    d, code = run_test(tmp_path, spec, ExtraRunner(), keep=True)
    assert code == 0 and (d / "results.json").is_file()

    class Dies(ExtraRunner):  # renders one picture with the new strength, then fails
        def render(self, jobs, strength):
            if self.rendered:
                raise RuntimeError("out of memory")
            return super().render(jobs, strength)

    spec["companions"][0]["strength"] = 0.9
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    _, code = run_test(tmp_path, spec, Dies(), d=d, keep=True)
    assert code == 1 and not (d / "results.json").exists()
    spec["companions"][0]["strength"] = 0.6  # back: the picture overwritten at 0.9 must not count
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    back = ExtraRunner()
    _, code = run_test(tmp_path, spec, back, d=d, keep=True)
    assert code == 0 and len(back.rendered) == 2


def test_the_suggestion_texts_say_the_tested_lora_with_companions(tmp_path):
    from rulztrainer import testmeasures as M

    def column(cid, strength, combined):
        return {"contestant": cid, "strength": strength, "combined": combined}

    cells = [{"contestant": "c1", "strength": s} for s in (0.0, 1.0)]
    lost = [column("c1", 0.0, 60.0), column("c1", 1.0, 50.0)]
    won = [column("c1", 0.0, 40.0), column("c1", 1.0, 50.0)]
    for companions, zero in ((True, "the model without the tested LoRA"), (False, "the model without a LoRA")):
        assert zero in M.suggest(cells, lost, ["c1"], 1, companions=companions)["why"]
        assert zero in M.suggest(cells, lost, ["c1"], 1, complete=False, companions=companions)["why"]
        unseen = M.suggest(cells[1:], won[1:], ["c1"], 1, companions=companions)
        assert f"whether it beats {zero}" in unseen["not_checked"]
        missed = [{**won[1], "framing": {"kept": 1, "counted": 1, "base_miss": 1}}]
        assert f"{zero} missed it too" in M.suggest(cells, [won[0], *missed], ["c1"], 1, companions=companions)["why"]
    d, code = run_test(tmp_path, with_extra(tmp_path, ("detail", 0.6), strengths=[0.0, 1.0]), ExtraRunner())
    assert code == 0 and "without a LoRA" not in json.dumps(results_of(d)["suggested"])
    assert "the tested LoRA" in json.dumps(results_of(d)["suggested"])


def test_the_command_line_refuses_companions_for_an_instance(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))
    import rulz_remote

    calls = []
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"companions": [{"path": "a.safetensors", "strength": 1}]}), encoding="utf-8")
    args = SimpleNamespace(spec=str(spec), remote=SimpleNamespace(agent=lambda *a, **k: calls.append(a)))
    assert rulz_remote.cmd_test_start(args) == 1 and not calls
    assert "this PC only" in capsys.readouterr().err


# ---------------------------------------------------------------- a separate sampling model


class Sampled(nn.Module):
    """Tiny with what the Renderer asks of a sampling model."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([Block()])

    def forward(self, x):
        return self.layers[0](x)


def test_a_separate_sampling_model_renders_with_its_turbo_lora_with_or_without_also_load(tmp_path, monkeypatch):
    """sample_model_path: the Renderer attached the turbo LoRA but never switched it on, and Also load's switch did."""
    from rulztrainer import archs, attention, int8_attention, lora_merge, multigpu
    from rulztrainer import probeworker as PW

    turbo, extra = tmp_path / "turbo.safetensors", tmp_path / "extra.safetensors"
    lora_file(turbo, seed=3)
    lora_file(extra, seed=4)
    model = Sampled()
    with torch.no_grad():
        bare = model(torch.ones(1, IN))
    arch = SimpleNamespace(label="Tiny", name="tiny", check_lora_file=lambda path, model=None: None,
                           get_vae=lambda cfg, mdir: None,
                           lora_module_names=lambda m, targets, blocks, te: ["layers.0.attn.q", "layers.0.attn.k"])
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(archs, "detect_arch", lambda cfg, mdir=None: arch)
    monkeypatch.setattr(attention, "set_backend", lambda *a: None)
    monkeypatch.setattr(int8_attention, "configure", lambda *a: None)
    monkeypatch.setattr(lora_merge, "load_sample", lambda *a: model)
    monkeypatch.setattr(lora_merge, "require_merged", lambda *a: None)
    monkeypatch.setattr(multigpu, "gpu_memory_summary", lambda devices: "")
    cfg = {"sample_model_path": "other.safetensors", "turbo_lora": str(turbo), "lora_targets": ["q", "k"],
           "lora_rank": 4, "lora_alpha": 4.0, "lora_blocks": "", "network_type": "lora"}
    renderer = PW.Renderer(cfg, None, "cpu")
    assert not renderer.shared
    with torch.no_grad():
        alone = model(torch.ones(1, IN))
        assert not torch.allclose(alone, bare)  # the turbo LoRA is on without any companion
        run = object.__new__(T.LocalRunner)
        run.renderer = renderer
        run.load_companions([item(extra, 0.0)])  # a companion at strength 0 changes nothing else
        assert torch.allclose(model(torch.ones(1, IN)), alone)
