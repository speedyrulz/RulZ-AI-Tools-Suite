"""Audit of the data area: a notification channel whose URL cannot be read."""
import pytest

from rulztrainer import notify


@pytest.mark.parametrize("url", ["http://host:abc/secret-topic", "http://[half/secret-topic"])
def test_a_url_that_cannot_be_read_raises_nothing(url):
    assert "secret" not in notify.mask(url)  # (the settings page and the dialog show it)
    ok, why = notify.send({"kind": "ntfy", "url": url}, "t", "x", sleep=lambda s: None)
    assert not ok and why and "secret" not in why
