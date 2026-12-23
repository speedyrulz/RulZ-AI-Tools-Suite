import pytest


@pytest.fixture(autouse=True)
def _not_background(monkeypatch):
    """Claude's shell sets RULZ_BACKGROUND=1; the app's window tests expect the normal show/raise."""
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)
