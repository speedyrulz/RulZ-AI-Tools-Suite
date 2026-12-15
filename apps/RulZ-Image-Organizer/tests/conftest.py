"""Every test gets its own library folder (RULZ_DATA_DIR), so a real library is never touched."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Also outside the data_dir fixture (a test without it, or a scan thread still writing after its test ended and
# its RULZ_DATA_DIR was restored): never the real library in AppData.
os.environ["RULZ_DATA_DIR"] = tempfile.mkdtemp(prefix="rulz-tests-")
# Send to looks nowhere (never the real %APPDATA%\RulZ AI Tools Suite folder), job notes go nowhere, and no test can
# start explorer.exe, the launcher or an app: both Explorer starters are replaced for the whole run.
os.environ["RULZ_SEND_DIR"] = ""
os.environ["RULZ_EVENTS_DIR"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse(link, *args, **kwargs):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


from rulz import rulz_sendto  # noqa: E402
from rulz.ui import common  # noqa: E402

rulz_sendto._start_explorer = _refuse
common.start_explorer = _refuse


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setenv("RULZ_DATA_DIR", str(d))
    return d


@pytest.fixture
def db(data_dir):
    from rulz.db import Database

    database = Database()
    yield database
    database.close()


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
