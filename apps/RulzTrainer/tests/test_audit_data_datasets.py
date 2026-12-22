"""Audit of the data area: a bulk caption change over two pictures that share one caption file."""
from test_app_datasets import img, w  # noqa: F401 - the World fixture


def test_a_caption_two_pictures_share_is_one_change(w):  # noqa: F811
    ds = w.root / "anna"
    img(ds / "a.png", "a red car")
    img(ds / "a.jpg")  # (the same photo in two formats: both read a.txt)
    route = f"/datasets/{w.ident(ds)}/captions/bulk"
    p = w.call("POST", route, {"find": "red", "replace": "blue"}).json()
    assert p["count"] == 1 and len(p["changes"]) == 1
    out = w.call("POST", route, {"find": "red", "replace": "blue", "apply": True, "token": p["token"]}).json()
    assert out["count"] == 1 and "skipped" not in out  # (nobody else changed a.txt meanwhile)
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a blue car"
    back = w.call("POST", f"/datasets/{w.ident(ds)}/captions/undo").json()
    assert back == {"restored": 1, "skipped": []}
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a red car"
