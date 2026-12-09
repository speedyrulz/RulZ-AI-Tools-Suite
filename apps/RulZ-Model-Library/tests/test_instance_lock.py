"""B5: a second copy of the app on the same data folder does nothing (no Library, no scan, no auto-empty)."""
import pytest

from rulz_model_library import config, instance, main as main_mod


class NoLibrary:
    """Stands in for service.Library: building one is the failure these tests look for."""

    def __init__(self, *a, **kw):
        raise AssertionError('a Library was built')


@pytest.fixture
def folder(tmp_path):
    return config.data_dir()  # conftest points RULZ_ML_HOME at a temp folder


@pytest.fixture(autouse=True)
def _release():
    yield
    instance.release()


def test_a_second_acquire_on_one_folder_is_refused_and_works_again_after_the_first_closes(folder):
    first = instance.acquire(folder)
    assert first is not None
    with pytest.raises(instance.AlreadyRunning):
        instance.acquire(folder)
    first.close()
    second = instance.acquire(folder)
    assert second is not None
    second.close()
    assert (folder / 'app.lock').exists()  # the file stays; only the lock on it counts


def test_a_lock_file_that_cannot_be_opened_means_no_lock(folder, monkeypatch):
    def refuse(*a, **kw):
        raise PermissionError('read-only folder')

    monkeypatch.setattr(instance.os, 'open', refuse)
    assert instance.acquire(folder) is None


def test_a_file_system_that_cannot_lock_means_no_lock_not_another_copy(folder, monkeypatch):
    import errno

    def cannot(*a, **kw):
        raise OSError(errno.ENOLCK if hasattr(errno, 'ENOLCK') else errno.EINVAL, 'no locks here')

    if instance.sys.platform.startswith('win'):
        monkeypatch.setattr(instance.msvcrt, 'locking', cannot)
    else:
        monkeypatch.setattr(instance.fcntl, 'flock', cannot)
    assert instance.acquire(folder) is None


@pytest.fixture
def listening(monkeypatch):
    """Which ports look taken (bind fails): the ones in the returned set."""
    taken: set[int] = {8785, 8786, 9100}
    monkeypatch.setattr(main_mod, '_port_free', lambda host, port: port not in taken)
    return taken


def test_the_search_asks_the_settings_port_again_each_round_even_when_asking_is_slow(monkeypatch, listening):
    """Every port is taken by something that answers slowly; the copy on the settings port answers only after a
    while (still starting). It is found before the wait runs out."""
    import time as _time

    listening.update(range(8785, 8815))
    start = _time.monotonic()

    def ask(port):
        _time.sleep(0.2)  # one sweep of all 30 ports takes 6 s, longer than the whole wait
        return port == 8785 and _time.monotonic() - start > 0.5

    monkeypatch.setattr(main_mod, '_already_running', ask)
    monkeypatch.setattr(main_mod, 'RUNNING_WAIT', 3.0)
    monkeypatch.setattr(main_mod, 'ROUND_TIME', 1.0)
    assert main_mod._find_running('127.0.0.1', 8785) == 8785
    assert _time.monotonic() - start < 3.5


def test_a_port_nobody_listens_on_is_not_asked_but_the_settings_port_always_is(monkeypatch, listening):
    listening.discard(8785)  # the settings port looks free (on Windows a copy on 0.0.0.0 can look like that)
    asked = []
    monkeypatch.setattr(main_mod, '_already_running', lambda port: asked.append(port) or False)
    monkeypatch.setattr(main_mod, 'RUNNING_WAIT', 0.2)
    assert main_mod._find_running('127.0.0.1', 8785) is None
    assert 8785 in asked
    assert set(asked) <= {8785, 8786}


def test_a_copy_on_all_interfaces_is_found_although_its_port_looks_free(monkeypatch, listening):
    listening.clear()  # every bind on 127.0.0.1 succeeds
    monkeypatch.setattr(main_mod, '_already_running', lambda port: port == 8785)
    monkeypatch.setattr(main_mod, 'RUNNING_WAIT', 0.2)
    assert main_mod._find_running('127.0.0.1', 8785) == 8785


def test_port_candidates_stop_at_65535():
    assert main_mod._port_candidates(65530) == [65530, 65531, 65532, 65533, 65534, 65535]
    assert main_mod._port_candidates(65535) == [65535]
    assert main_mod._port_candidates(8785) == list(range(8785, 8815))


def test_the_search_near_the_top_port_raises_nothing(monkeypatch):
    monkeypatch.setattr(main_mod, '_already_running', lambda port: False)
    monkeypatch.setattr(main_mod, 'RUNNING_WAIT', 0.2)
    monkeypatch.setattr(main_mod, 'ROUND_TIME', 0.1)
    assert main_mod._find_running('127.0.0.1', 65530) is None  # real binds on 65531-65535, none above


def test_main_with_the_lock_taken_builds_no_library_and_opens_the_running_copy(folder, monkeypatch, capsys,
                                                                             listening):
    held = instance.acquire(folder)
    assert held is not None
    monkeypatch.setattr(main_mod, 'Library', NoLibrary)
    asked = []
    monkeypatch.setattr(main_mod, '_already_running', lambda port: asked.append(port) or port == 8786)
    opened = []
    monkeypatch.setattr(main_mod, '_open_url', lambda url: opened.append(url))
    main_mod.main([])
    assert 8785 in asked and 8786 in asked
    assert opened == ['http://localhost:8786']
    assert 'already running' in capsys.readouterr().out
    held.close()


def test_main_with_the_lock_taken_and_no_answer_exits_with_1(folder, monkeypatch, capsys):
    held = instance.acquire(folder)
    monkeypatch.setattr(main_mod, 'Library', NoLibrary)
    monkeypatch.setattr(main_mod, '_already_running', lambda port: False)
    monkeypatch.setattr(main_mod, 'RUNNING_WAIT', 0.3)
    opened = []
    monkeypatch.setattr(main_mod, '_open_url', lambda url: opened.append(url))
    with pytest.raises(SystemExit) as e:
        main_mod.main(['--no-browser'])
    assert e.value.code == 1
    assert opened == []
    assert 'did not answer' in capsys.readouterr().out
    held.close()


def test_main_reads_the_port_of_the_running_copy_from_its_settings(folder, monkeypatch, listening):
    config.save_settings(config.Settings(port=9100), folder)
    held = instance.acquire(folder)
    monkeypatch.setattr(main_mod, 'Library', NoLibrary)
    asked = []
    monkeypatch.setattr(main_mod, '_already_running', lambda port: asked.append(port) or port == 9100)
    monkeypatch.setattr(main_mod, '_open_url', lambda url: None)
    main_mod.main(['--no-browser'])
    assert asked[0] == 9100
    held.close()


def test_main_checks_the_port_before_it_builds_the_library(folder, monkeypatch, capsys):
    """Lock obtained, but the port answers as this app (a copy with another data folder): no Library either."""
    monkeypatch.setattr(main_mod, 'Library', NoLibrary)
    monkeypatch.setattr(main_mod, '_port_free', lambda host, port: False)
    monkeypatch.setattr(main_mod, '_already_running', lambda port: True)
    monkeypatch.setattr(main_mod, '_open_url', lambda url: None)
    main_mod.main(['--no-browser'])
    assert 'already running' in capsys.readouterr().out
    # main kept its lock for the life of the process; release() lets the next test take it


def test_the_did_not_answer_text_at_the_top_port():
    top = main_mod._not_answering_text('/data', 65535)
    assert 'on port 65535.' in top and 'next' not in top
    assert 'on port 8785 or the next 29.' in main_mod._not_answering_text('/data', 8785)
