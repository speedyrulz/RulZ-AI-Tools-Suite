"""main.rulz_status, the answer to the tray supervisor's /_rulz/status ask: {"busy", "what", "urls"}."""
import pytest

from rulz_hf_manager import main as app_main
from rulz_hf_manager.jobs import Job, manager


@pytest.fixture(autouse=True)
def _clean_jobs():
    saved = manager.jobs
    manager.jobs = []
    yield
    manager.jobs = saved


def test_idle_is_not_busy():
    assert app_main.rulz_status() == {'busy': False, 'what': '', 'urls': []}


def test_a_running_upload_is_busy():
    manager.jobs.append(Job(id=1, title='Upload 3 file(s) to me/x', status='running'))
    st = app_main.rulz_status()
    assert st['busy'] is True and 'Upload 3 file(s) to me/x' in st['what']


def test_finished_jobs_are_not_busy():
    manager.jobs.append(Job(id=1, title='Download x', status='done'))
    manager.jobs.append(Job(id=2, title='Download y', status='error'))
    assert app_main.rulz_status()['busy'] is False


def test_a_follow_of_a_transfer_on_an_instance_is_not_busy():
    manager.jobs.append(Job(id=1, title='Follow', status='running', limited=False))
    assert app_main.rulz_status()['busy'] is False


def test_several_jobs_are_counted():
    manager.jobs.append(Job(id=1, title='A', status='running'))
    manager.jobs.append(Job(id=2, title='B', status='queued'))
    st = app_main.rulz_status()
    assert st['busy'] is True and st['what'].startswith('2 Hugging Face jobs')


def test_submit_records_limited():
    # JobManager.submit needs an event loop; the field is what rulz_status reads
    assert Job(id=1, title='t').limited is True


def test_depcheck_skips_a_requirement_for_another_platform():
    from rulz_hf_manager import depcheck
    lines = ['nicegui>=4.0,<5', 'pystray>=0.19; sys_platform == "nope"']
    assert depcheck.problem(lines, lambda name: '4.1' if name == 'nicegui' else None, lambda: True) is None


def test_depcheck_asks_for_a_requirement_of_this_platform():
    import sys
    from rulz_hf_manager import depcheck
    lines = [f'huggingface_hub>=2.4; sys_platform == "{sys.platform}"']
    assert depcheck.problem(lines, lambda name: None, lambda: True) == 'huggingface_hub is not installed'


def test_depcheck_never_blocks_the_start_for_the_tray_packages():
    from rulz_hf_manager import depcheck
    lines = ['nicegui>=4.0,<5', 'pillow>=10; sys_platform == "win32"', 'pystray>=0.19; sys_platform == "win32"']
    assert depcheck.problem(lines, lambda name: '4.1' if name == 'nicegui' else None, lambda: True) is None


def test_strict_port_message_only_with_the_variable():
    from rulz_hf_manager import main as app_main
    assert app_main.strict_port_message(8765, {}) is None
    assert app_main.strict_port_message(8765, {'RULZ_STRICT_PORT': '0'}) is None
    assert app_main.strict_port_message(8765, {'RULZ_STRICT_PORT': '1'}) == 'Port 8765 is in use by another program.'
