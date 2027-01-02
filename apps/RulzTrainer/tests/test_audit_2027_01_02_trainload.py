"""The 2 January 2027 audit: loading a config file that is not there says so in words (item 20)."""
import pytest

from test_app_train_routes import train  # noqa: F401 - the fixture


@pytest.mark.parametrize("name", ["nope.yaml", "no/such/folder/x.yaml"])
def test_a_missing_config_file_is_named_without_the_systems_error(train, name):  # noqa: F811
    r = train.post("/draft/load", path=name)
    assert r.status_code == 400 and r.json()["error"] == "config", r.text
    assert r.json()["message"] == f"There is no file {name}. Check the path, or pick one from the list."
