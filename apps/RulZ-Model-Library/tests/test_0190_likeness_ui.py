"""0.19.0 in the page: the likeness line, the "Highest likeness" badge and the help text on the Runs tab of both looks.
A fake Library; text from records and headers is shown as plain text."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui.runs_tab import LIKENESS_HELP, likeness_text
from test_060_ui import labels
from test_090_ui import Lib90, run_with
from test_ui_actions import _page
from test_ui_new_look import open_page

HOSTILE = '<img src=x onerror=alert(1)>'


def score(combined=72.3, face=70.1, body=76.0, step=2000, person='', note='') -> dict[str, Any]:
    return {'combined': combined, 'face': face, 'body': body, 'step': step, 'from': 'run', 'person': person,
            'note': note}


@pytest.mark.parametrize('given,want', [
    (score(), 'Likeness 72.3 (face 70.1, body 76.0) at step 2,000'),
    (score(face=None, body=None, step=None), 'Likeness 72.3'),
    (score(body=None), 'Likeness 72.3 (face 70.1) at step 2,000'),
    (score(combined=None, body=None), 'Face-only likeness 70.1 at step 2,000'),
    (score(combined=None, face=None), 'Body-only likeness 76.0 at step 2,000'),
    (score(face=None, body=None, person='alice'), 'Likeness of alice 72.3 at step 2,000'),
    (score(combined=None, body=None, person='alice'), 'Face-only likeness of alice 70.1 at step 2,000'),
])
def test_the_line(given, want) -> None:
    assert likeness_text(given) == want


def scored_run() -> dict[str, Any]:
    r = run_with(3)
    r['files'][0].update(likeness=score(40.0, 38.0, 45.0, 100, note="Weakest person's score."), likeness_top=False)
    r['files'][1].update(likeness=score(step=200, person=HOSTILE), likeness_top=True)
    return r


def having(tab: Any, cls: str) -> list[str]:
    return [e.text for e in tab._box.descendants() if isinstance(e, ui.label) and cls in e.classes]


@pytest.mark.parametrize('look', ['old', 'new'])
def test_scores_and_the_badge(look: str) -> None:
    async def _run() -> None:
        lib = Lib90()
        lib._settings.ui = look
        lib.runs = [scored_run()]
        async with user_simulation() as user:
            h = await (_page(user, lib) if look == 'old' else open_page(user, lib))
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            assert having(tab, 'likeness-line') == [
                'Likeness 40.0 (face 38.0, body 45.0) at step 100',
                f'Likeness of {HOSTILE} 72.3 (face 70.1, body 76.0) at step 200']
            assert having(tab, 'likeness-top') == ['Highest likeness']
            assert having(tab, 'likeness-note') == ["Weakest person's score."]
            assert having(tab, 'likeness-help') == [LIKENESS_HELP]
            assert not any(isinstance(e, ui.html) for e in tab._box.descendants())
            boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox)]
            assert [b.value for b in boxes] == [True, True, True]  # nothing is unticked because of a score
            drawn = list(tab._box.descendants())
            await tab.refresh_async(False)
            assert list(tab._box.descendants()) == drawn  # the same answer is not drawn again
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_run_without_scores_looks_as_before() -> None:
    async def _run() -> None:
        lib = Lib90()
        lib.runs = [run_with(3)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            assert not any('ikeness' in text for text in labels(tab._box))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
