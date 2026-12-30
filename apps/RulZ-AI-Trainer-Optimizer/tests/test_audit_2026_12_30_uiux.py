"""UI and UX audit of 30 December 2026: names and headings for a screen reader, plain words for symptoms, fixes and
scores, printed help instead of long labels, and what opens where."""

from types import SimpleNamespace

import pytest
from nicegui import ui

from rulz_optimizer import dataset_scan, readiness
from rulz_optimizer.ui import common, runs_page
from rulz_optimizer.ui.new import style
from test_audit_2026_12_ui import env, recommend_ready, settle  # noqa: F401


def test_a_fix_is_written_in_words():
    assert common.change_words("learning_rate", "mul", 0.5) == "learning_rate × 0.5"
    assert common.change_words("steps", "add", 500) == "steps + 500"
    assert common.change_words("steps", "add", -500) == "steps - 500"
    assert common.change_words("steps", "min", 1500) == "steps at most 1500"  # min keeps the smaller value
    assert common.change_words("likeness_patience", "max", 5) == "likeness_patience at least 5"
    assert common.change_words("rank", None, 32) == "rank = 32"
    # the export log keeps its own form; only the page words it
    assert runs_page.applied_words("learning_rate", "mul 0.5") == "learning_rate × 0.5"
    assert runs_page.applied_words("rank", "= 32") == "rank = 32"
    assert runs_page.applied_words("rank", 32) == "rank 32"


@pytest.mark.parametrize("value, scale, text", [
    (75.0, "norm", "75.0"), (0.6, "norm", "0.6"), (0.7512, "raw", "0.751"), (75.04, "", "75.0"), (0.7512, "", "0.751"),
    (None, "norm", "-")])
def test_a_score_has_the_digits_its_scale_needs(value, scale, text):
    assert common.fmt_score(value, scale) == text


def test_a_symptom_has_a_name():
    known = SimpleNamespace(symptoms={"memorized": SimpleNamespace(label="Copies training photos")})
    assert common.symptom_name(known, "memorized") == "Copies training photos"
    assert common.symptom_name(known, "peaked_early") == "Peaked early"
    assert common.symptom_name(None, "peaked_early") == "Peaked early"


def test_one_photo_is_not_one_images():
    assert dataset_scan.small_line(1) == "1 image has a side below 512 pixels."
    assert dataset_scan.small_line(2) == "2 images have a side below 512 pixels."
    assert dataset_scan.duplicates_line(1) == "1 possible duplicate pair found."
    assert common.plural(1, "run folder") == "1 run folder" and common.plural(0, "run folder") == "0 run folders"
    # the readiness summary must still know these lines as the scan's own, not as files it could not read
    for n in (1, 2):
        scan = SimpleNamespace(images=[1], videos=[], image_count=0, warnings=[dataset_scan.small_line(n),
                               dataset_scan.duplicates_line(n)], captioned=1, small=[], duplicates=[], folders=["a"],
                               median_mp=1.0, captions_ok=lambda **_: True)
        said = []
        readiness._from_scan(scan, None, "", [], lambda level, text, *a, **k: said.append(text))
        assert not [t for t in said if "could not read" in t]


def test_dialogs_and_sections_can_be_named(env):  # noqa: F811
    async def scenario(h):
        with h.user.client:
            dialog = common.named_dialog('Replace a "b".yaml?')
        assert dialog.props["aria-label"] == 'Replace a "b".yaml?'
        titles = h.els(ui.label, lambda e: "rz-title" in e.classes)
        assert len(titles) > 5
        assert all(t.props.get("role") == "heading" and str(t.props.get("aria-level")) == "2" for t in titles)
    env(scenario)


def test_long_help_stands_under_the_field(env):  # noqa: F811
    async def scenario(h):
        for label, tab, words in (("Base config (optional)", "recommend", "config.yaml"),
                                  ("Another folder to search", "runs", "a folder of runs"),
                                  ("Export folder", "settings", "Leave it empty")):
            field = h.field(label, ui.input, tab)
            hint = [e for e in h.els(ui.label) if e.html_id == field.props["aria-describedby"]]
            assert len(hint) == 1 and words in hint[0].text
    env(scenario)


def test_knowledge_opens_on_the_model_of_recommend(env):  # noqa: F811
    async def scenario(h):
        model = h.field("Model", ui.select, "recommend")
        ids = list(model.options)
        model.set_value(ids[3])
        h.state.goto("knowledge")
        await settle(0.3)
        pick = h.field("Model", ui.select, "knowledge")
        assert pick.value == ids[3]
        pick.set_value(ids[5])  # a model picked here stays while Recommend's stays
        h.state.goto("recommend")
        h.state.goto("knowledge")
        assert pick.value == ids[5]
        h.state.goto("recommend")
        model.set_value(ids[1])
        h.state.goto("knowledge")
        assert pick.value == ids[1]
        assert set(common.CONF_HELP.values()) <= set(h.labels("knowledge"))  # printed, not only in a tooltip
    env(scenario)


def test_the_chart_in_the_new_look():
    run = SimpleNamespace(probes=[], race=None)
    old, new = runs_page.chart_options(run), runs_page.chart_options(run, new=True)
    assert "fontSize" not in old["xAxis"]["axisLabel"] and old["textStyle"]["fontSize"] == 13
    assert {new[a]["axisLabel"]["fontSize"] for a in ("xAxis", "yAxis")} == {14}
    assert new["textStyle"]["color"] == style.variables("dark")["muted"]


def test_the_question_comes_before_its_suggestions(env):  # noqa: F811
    async def scenario(h):
        field = h.field("Your question", ui.textarea, "advisor")
        lead = next(e for e in h.els(ui.label) if e.text == "Questions to start from:")
        assert field.id < lead.id and field.props["placeholder"].endswith("pick one below.")
    env(scenario)
