"""Start-up, settings save and local picker (1.8.2: B21, B26, B15, B27). No network, no web server, no pip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import config, depcheck, main as app_main  # noqa: E402
from rulz_hf_manager.ui import pickers  # noqa: E402


# ---- B21: choose the port ----------------------------------------------------------------------------------------

def _choose(busy: set[int], running: set[int], port: int = 8765):
    return app_main.choose_port(port, port_free=lambda p: p not in busy, already_running=lambda p: p in running)


def test_port_held_by_other_program_and_app_on_fallback_opens_the_running_copy():
    assert _choose({8765, 8766}, {8766}) == ('open', 8766)


def test_port_held_by_other_program_next_free_starts_there():
    assert _choose({8765}, set()) == ('start', 8766)


def test_app_on_configured_port_is_opened():
    assert _choose({8765}, {8765}) == ('open', 8765)


def test_running_copy_on_fallback_is_opened_even_when_the_configured_port_is_free_again():
    assert _choose({8766}, {8766}) == ('open', 8766)


def test_free_port_is_used():
    assert _choose(set(), set()) == ('start', 8765)


def test_nothing_free_keeps_the_configured_port():
    busy = set(range(8765, 8795))
    assert _choose(busy, set()) == ('start', 8765)


def test_the_scan_stops_at_the_highest_port():
    asked: list[int] = []

    def port_free(p: int) -> bool:
        assert p <= 65535, 'no port above 65535 exists (binding it raises OverflowError)'
        asked.append(p)
        return False

    assert app_main.choose_port(65530, port_free, lambda p: False) == ('start', 65530)
    assert asked == list(range(65530, 65536))


# ---- B26: settings save retries a briefly locked file --------------------------------------------------------------

@pytest.fixture
def settings_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, '_unread', False)
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(config, 'settings_path', lambda: path)
    monkeypatch.setattr(config.time, 'sleep', lambda s: None)
    return path


def test_save_retries_when_the_file_is_briefly_locked(settings_file, monkeypatch):
    real = config.os.replace
    calls = []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError(13, 'in use')
        return real(src, dst)

    monkeypatch.setattr(config.os, 'replace', flaky)
    config.get().page_size = 42
    config.save()
    assert len(calls) == 3
    assert '"page_size": 42' in settings_file.read_text(encoding='utf-8')


def test_save_still_raises_when_the_file_stays_locked(settings_file, monkeypatch):
    settings_file.write_text('{"page_size": 7}', encoding='utf-8')

    def locked(src, dst):
        raise PermissionError(13, 'in use')

    monkeypatch.setattr(config.os, 'replace', locked)
    config.get().page_size = 42
    with pytest.raises(PermissionError):
        config.save()
    assert settings_file.read_text(encoding='utf-8') == '{"page_size": 7}'


# ---- B15: the local picker drops a stale folder ---------------------------------------------------------------------

def test_latest_ticket_drops_a_result_that_arrives_late():
    latest = pickers.LatestOnly()
    a = latest.start()
    b = latest.start()
    assert not latest.is_current(a)
    assert latest.is_current(b)


# ---- B27: dependency check ---------------------------------------------------------------------------------------

def _check(reqs: list[str], installed: dict[str, str], imports_ok: bool = True) -> str | None:
    return depcheck.problem(reqs, lambda name: installed.get(name.lower().replace('_', '-')),
                            lambda: imports_ok)


@pytest.mark.parametrize('version,expected_ok', [
    ('2.4.0', True), ('2.6.0', True), ('2.99', True),  # inside, at the lower bound
    ('2.3.9', False),  # too old
    ('3.0.0', False),  # too new (upper bound is exclusive)
    ('2.5.0rc1', True),  # a pre-release of a higher number is inside
    ('2.4.0rc1', False), ('3.0.0rc1', False),  # a pre-release is below its own release
    ('2.4.0.dev3', False), ('2.4.0.post1', True), ('2.4.0+cpu', True), ('2.4.0.RC1', False), ('2.4.0-beta2', False),
])
def test_bounds(version, expected_ok):
    result = _check(['huggingface_hub>=2.4,<3'], {'huggingface-hub': version})
    assert (result is None) == expected_ok
    if not expected_ok:
        assert 'huggingface_hub' in result and version in result


def test_equal_to_each_operator_bound():
    assert depcheck.satisfies('2.4', '>=2.4') and depcheck.satisfies('2.4.0', '<=2.4')
    assert not depcheck.satisfies('2.4', '>2.4') and not depcheck.satisfies('2.4', '<2.4')
    assert depcheck.satisfies('2.4.0', '==2.4') and not depcheck.satisfies('2.4.1', '==2.4')
    assert depcheck.satisfies('2.4.1', '!=2.4') and not depcheck.satisfies('2.4', '!=2.4.0')
    assert depcheck.satisfies('10.0', '>9.9')  # numbers, not text


def test_missing_package():
    result = _check(['nicegui>=4.0,<5', 'huggingface_hub>=2.4,<3'], {'huggingface-hub': '2.6.0'})
    assert result is not None and 'nicegui' in result and 'not installed' in result


def test_unsupported_specifier_counts_as_not_satisfied():
    assert _check(['nicegui~=4.0'], {'nicegui': '4.1.0'}) is not None
    assert _check(['nicegui>=4.x'], {'nicegui': '4.1.0'}) is not None
    assert _check(['nicegui>=4.0'], {'nicegui': 'weird'}) is not None


def test_comments_and_blank_lines_are_skipped():
    assert _check(['# a comment', '', 'nicegui>=4.0  # trailing'], {'nicegui': '4.1.0'}) is None


def test_import_failure_is_reported():
    result = _check(['nicegui>=4.0'], {'nicegui': '4.1.0'}, imports_ok=False)
    assert result is not None and 'import' in result


def test_real_requirements_are_satisfied_here(capsys):
    assert depcheck.main() == 0
    assert capsys.readouterr().out == ''
