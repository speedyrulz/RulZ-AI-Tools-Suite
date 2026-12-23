from pathlib import Path

from rulz_hf_manager.ui import browser, vast_page


def test_shell_batch_keeps_only_latest_lines():
    out = vast_page.ShellOutput(2)
    assert out.take() == ([], None, False)
    for x in 'abc':
        out.put('line', x)
    assert out.take() == (['b', 'c'], '', False)
    out.put('line', 'a')
    out.put('cr', '50%')
    out.put('done', '')
    assert out.take() == (['a'], '50%', True)
    assert out.take() == ([], None, False)


def test_download_sweep_respects_six_hour_age(monkeypatch):
    old, recent = Path('old'), Path('recent')
    entries = [(old, 0), (recent, 1)]
    removed = []
    monkeypatch.setattr(browser, '_temp_downloads', entries)
    monkeypatch.setattr(browser.hub, 'cleanup_temp', removed.append)
    browser._sweep_downloads(6 * 60 * 60)
    assert removed == [old]
    assert entries == [(recent, 1)]


def test_markdown_limit_counts_utf8_bytes():
    assert browser._render_markdown('a' * (200 * 1024))
    assert not browser._render_markdown('a' * (200 * 1024 + 1))
    assert not browser._render_markdown('é' * (100 * 1024 + 1))


def test_markdown_warm_up_fills_the_cache_ui_markdown_reads():
    # Through the real ui.markdown: NiceGUI 4.2 changed how it calls prepare_content, and a warm-up that no longer
    # matched converted every README twice (once on the event loop) and kept both.
    from nicegui import Client, ui
    from nicegui.elements.markdown import prepare_content
    text = '# audit warm-up check\n\n```py\nx = 1\n```\n'
    browser._warm_markdown(text)
    before = prepare_content.cache_info()
    with Client(ui.page('/t-markdown-warm')) as client:
        shown = ui.markdown(text, extras=browser.MARKDOWN_EXTRAS)
    client.delete()
    after = prepare_content.cache_info()
    assert (after.hits, after.misses) == (before.hits + 1, before.misses)
    assert 'audit warm-up check</h1>' in shown.props['innerHTML']


def test_only_a_few_markdown_texts_are_kept():
    from nicegui.elements.markdown import prepare_content
    assert prepare_content.cache_info().maxsize == 8
