import sys
from pathlib import Path
import pytest
from PIL import Image

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
collect_ignore = ['fixtures/tmp-pytest-2']


@pytest.fixture(autouse=True)
def no_real_rentals(tmp_path, monkeypatch):
    """Every test starts without vast.ai instances: the real list (~/.rulz_vast) of the PC that runs the tests would
    otherwise show up on the pages under test. A test that needs instances sets its own RULZ_VAST_HOME."""
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'no-vast-home'))


@pytest.fixture(autouse=True)
def fresh_cli_lookup():
    """advisor.available() remembers its answer for a while: no test sees what another one (or this PC) has installed."""
    from rulz_optimizer import advisor
    advisor.forget_available()
    yield
    advisor.forget_available()


@pytest.fixture
def knowledge():
    from rulz_optimizer.knowledge import load
    return load(APP / 'tests' / 'fixtures' / 'knowledge')


@pytest.fixture
def dataset(tmp_path):
    Image.new('RGB', (32, 40), 'red').save(tmp_path / 'one.png')
    (tmp_path / 'one.txt').write_text('person, portrait', encoding='utf-8')
    return tmp_path
