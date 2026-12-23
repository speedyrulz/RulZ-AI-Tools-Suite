"""Recipes: one file the app cannot read is listed as unreadable, whatever is wrong in it."""
from test_test_routes import get, isolated_home, world  # noqa: F401 (fixtures)

from rulztrainer.app import recipes


def test_a_recipe_with_a_date_that_does_not_exist_is_listed_as_unreadable(world):
    folder = recipes.recipes_dir()
    folder.mkdir(parents=True, exist_ok=True)
    good = f"version: {recipes.VERSION}\nname: Good\ncreated: '2026-12-01'\nsettings: {{steps: 100}}\n"
    (folder / "good.yaml").write_text(good, encoding="utf-8")
    (folder / "bad.yaml").write_text(good.replace("'2026-12-01'", "2026-13-45"), encoding="utf-8")
    r = get(world, "/recipes")
    assert r.status_code == 200, r.text
    assert "Good" in [x["name"] for x in r.json()["recipes"]] and r.json()["unreadable"] == ["bad.yaml"]
