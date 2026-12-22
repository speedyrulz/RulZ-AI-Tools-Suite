"""Run report bugs found by the audit."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytest.importorskip("matplotlib")

from test_runreport import _job  # noqa: E402

from rulztrainer import runreport as R  # noqa: E402


@pytest.mark.parametrize("caption", [r"tok $\foo$ x", "tok $#%$ x", "tok a$b_{c$"])
def test_dollar_signs_in_a_caption_do_not_stop_the_report(tmp_path, caption):
    job = _job(tmp_path, maps=False)
    for f in (tmp_path / "install" / "datasets" / "people").glob("*.txt"):
        f.write_text(caption, encoding="utf-8")
    assert all(path.is_file() for path in R.generate(job).values())


def test_every_probe_is_listed_on_as_many_pages_as_it_takes(tmp_path, monkeypatch):
    job = _job(tmp_path, maps=False, dataset=False)
    rows = [{"step": s, "face": 1.0, "body": 1.0, "combined": 1.0, "combined_ema": 1.0, "best": 1.0, "best_step": 7590}
            for s in range(7000, 7600, 10)]
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    drawn, text = {}, R.Page.text

    def spy(self, x, y, s, *a, **kw):
        if str(s).isdigit() and 7000 <= int(s) < 7600:
            drawn[int(s)] = y / self.h
        return text(self, x, y, s, *a, **kw)

    monkeypatch.setattr(R.Page, "text", spy)
    R.generate(job)
    assert sorted(drawn) == [r["step"] for r in rows] and max(drawn.values()) < 0.95


def test_a_step_probed_again_after_a_resume_shows_the_later_scores(tmp_path):
    job = _job(tmp_path, maps=False, dataset=False)  # the later run wrote its pictures over the earlier ones
    with open(job / "likeness.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 40, "face_norm": 77.0, "people": {"ann": {"face_norm": 66.0}}}) + "\n")
    with open(job / "likeness.jsonl", "r+", encoding="utf-8") as f:
        old = f.read().replace('"step": 10,', '"step": 40, "people": {"ann": {"face_norm": 1.0}},')
        f.seek(0)
        f.write(old)
    run = R.load(job)
    assert R.record_at(run, 40)["face_norm"] == 77.0
    assert R.person_record(run, 40, "ann")["face_norm"] == 66.0


def test_the_render_scores_are_the_face_that_judges():
    rec = {"gold_norm_seeds": [90.0, 10.0], "face_norm_seeds": [20.0, 60.0]}
    assert R.seed_scores(rec, "face") == [20.0, 60.0]  # AdaFace / FaceNet only logged (face_gold_select off)
    assert R.seed_scores({**rec, "gold_select": True}, "face") == [90.0, 10.0]


def test_the_likeness_chart_of_a_race_is_the_winner_s_line(tmp_path):
    run = R.load(_job(tmp_path, maps=False, dataset=False, racer="tiny"))
    plt = R._mpl()
    fig, ax = plt.subplots()
    R.likeness_chart(ax, run)
    lines = {line.get_label(): list(line.get_ydata()) for line in ax.get_lines()}
    plt.close(fig)
    assert lines["Combined"] == [28.0, 32.0, 36.0, 40.0, 35.0]  # not the other configuration's 22 in between
