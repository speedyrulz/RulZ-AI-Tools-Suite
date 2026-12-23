"""Score sample folders: a typed path whose name is too long for the disk is a folder that is not there, not a 500."""
from test_app_runs_api import isolated_home, post, world  # noqa: F401 (fixtures)


def test_a_path_too_long_for_the_disk_is_not_there(world, tmp_path):
    long = str(tmp_path / ("a" * 300))
    r = post(world, "/compare/score-folders/check", {"folders": [{"path": long}], "refs": {"face": [long]}})
    assert r.status_code == 200, r.text
    got = r.json()
    assert got["ok"] is False and got["runs"][0]["reason"] == "Not a folder on this PC."
    assert got["refs"]["missing"] == [f"{long}: not on this PC"]


def test_two_names_that_differ_only_in_case_are_numbered(world, tmp_path):
    """The scorer refuses such a pair: the page's own numbering must not hand it one."""
    paths = [tmp_path / "x" / "Anna", tmp_path / "y" / "anna"]
    for p in paths:
        p.mkdir(parents=True)
    r = post(world, "/compare/score-folders/check", {"folders": [{"path": str(p)} for p in paths]})
    assert [x["name"] for x in r.json()["runs"]] == ["Anna", "anna (2)"], r.text
