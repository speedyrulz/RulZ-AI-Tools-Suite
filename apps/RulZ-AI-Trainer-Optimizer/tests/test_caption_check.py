from pathlib import Path

import pytest
from PIL import Image

from rulz_optimizer.caption_check import LONG_WORDS, SHORT_WORDS, check_captions
from rulz_optimizer.dataset_scan import DatasetScan, ImageInfo, scan

OK = 'elena, a portrait of a woman outdoors'  # 8 words, has the trigger elena


def make_scan(captions, trigger_found=None):
    images = [ImageInfo(Path(f'img{i:02d}.png'), 512, 512, 0.26, caption) for i, caption in enumerate(captions)]
    captioned = sum(caption is not None for caption in captions)
    return DatasetScan([], images, [], captioned, 0.26, 512, {}, [], [], trigger_found, [])


def by_kind(issues):
    return {issue.kind: issue for issue in issues}


def test_no_captions_gives_no_issues():
    assert check_captions(make_scan([None, None]), 'elena') == []
    assert check_captions(make_scan([])) == []


def test_clean_captions_give_no_issues():
    assert check_captions(make_scan([OK, OK, OK]), 'elena') == []


def test_no_trigger_plural_and_singular():
    scan_result = make_scan(['a portrait of a woman', 'a portrait of a man', OK])
    issue = by_kind(check_captions(scan_result, 'elena'))['no_trigger']
    assert issue.files == [Path('img00.png'), Path('img01.png')]
    assert issue.detail == "2 captions do not contain the trigger word 'elena'."
    single = by_kind(check_captions(make_scan(['a portrait of a woman', OK]), 'elena'))['no_trigger']
    assert single.detail == "1 caption does not contain the trigger word 'elena'."


def test_trigger_argument_beats_scan_trigger_and_none_skips_check():
    scan_result = make_scan(['elena, a portrait of a woman outdoors'], trigger_found='person')
    assert 'no_trigger' not in by_kind(check_captions(scan_result, 'woman'))
    issue = by_kind(check_captions(scan_result))['no_trigger']
    assert issue.detail == "1 caption does not contain the trigger word 'person'."
    assert 'no_trigger' not in by_kind(check_captions(make_scan(['a portrait of a woman'])))


@pytest.mark.parametrize('caption, flagged', [
    ('elena, a portrait of a woman', False),
    ('Elena, a portrait of a woman', False),
    ('ELENA a portrait of a woman', False),
    ('elenas are a portrait of a woman', True),
    ('the elenas, a portrait of a woman', True),
])
def test_trigger_is_whole_word_and_case_insensitive(caption, flagged):
    issues = by_kind(check_captions(make_scan([caption]), 'elena'))
    assert ('no_trigger' in issues) is flagged


def test_too_short_and_splitting_on_commas():
    scan_result = make_scan(['elena big smile', 'elena', 'elena,,', ''])
    issue = by_kind(check_captions(scan_result, 'elena'))['too_short']
    assert issue.files == [Path('img01.png'), Path('img02.png'), Path('img03.png')]
    assert issue.detail == f'3 captions are too short (fewer than {SHORT_WORDS} words).'
    assert SHORT_WORDS == 3
    assert 'too_short' not in by_kind(check_captions(make_scan(['elena,a,b']), 'elena'))


def test_too_long_boundary():
    at_limit = ' '.join(['elena'] + ['w'] * (LONG_WORDS - 1))
    over = ' '.join(['elena'] + ['w'] * LONG_WORDS)
    issues = by_kind(check_captions(make_scan([at_limit, over]), 'elena'))
    assert issues['too_long'].files == [Path('img01.png')]
    assert issues['too_long'].detail.startswith('1 caption is too long (more than 200 words).')


def test_fixed_trait_top_three_phrases_in_order():
    captions = ['elena, blue eyes, blonde hair, freckles', 'elena, blue eyes', 'elena, green eyes, freckles',
                'elena, freckles']
    issue = by_kind(check_captions(make_scan(captions), 'elena'))['fixed_trait']
    assert issue.files == [Path('img00.png'), Path('img01.png'), Path('img02.png'), Path('img03.png')]
    assert issue.detail.startswith('4 captions describe fixed traits (freckles, blue eyes, blonde hair). ')


def test_fixed_trait_singular_detail():
    issue = by_kind(check_captions(make_scan(['elena, blue eyes, portrait']), 'elena'))['fixed_trait']
    assert issue.detail.startswith('1 caption describes fixed traits (blue eyes). ')


@pytest.mark.parametrize('caption, expected', [
    ('elena, Blonde woman', 'blonde'),
    ('elena, black hair and grey eyes', 'black hair, grey eyes'),
    ('elena, blonde hair', 'blonde hair'),
    ('elena, Dark Eyes, Freckles', 'dark eyes, freckles'),
    ('elena, freckled skin, a portrait', None),
])
def test_fixed_trait_phrases(caption, expected):
    issues = by_kind(check_captions(make_scan([caption]), 'elena'))
    if expected is None:
        assert 'fixed_trait' not in issues
    else:
        assert f'({expected})' in issues['fixed_trait'].detail


def test_issue_order_and_empty_kinds_left_out():
    captions = ['blue eyes', ' '.join(['elena'] + ['w'] * LONG_WORDS), OK]
    kinds = [issue.kind for issue in check_captions(make_scan(captions), 'elena')]
    assert kinds == ['no_trigger', 'too_short', 'too_long', 'fixed_trait']
    assert [i.kind for i in check_captions(make_scan([OK]), 'elena')] == []


def test_images_without_captions_are_ignored():
    issues = check_captions(make_scan([None, 'x', None]), 'elena')
    assert [issue.kind for issue in issues] == ['no_trigger', 'too_short']
    assert issues[0].files == [Path('img01.png')]


def test_odd_captions_do_not_raise():
    issues = by_kind(check_captions(make_scan([',,,', '', '   ']), 'elena'))
    assert issues['too_short'].files == [Path('img00.png'), Path('img01.png'), Path('img02.png')]


def test_scan_integration(tmp_path):
    for name in ('a', 'b', 'c'):
        Image.new('RGB', (600, 600), 'red').save(tmp_path / f'{name}.png')
    (tmp_path / 'a.txt').write_text('elena, blue eyes, portrait', encoding='utf-8')
    (tmp_path / 'c.txt').write_text('elena, ginger hair, portrait', encoding='utf-8')
    result = scan([tmp_path])
    assert result.trigger_found == 'elena'
    issues = by_kind(check_captions(result))
    assert set(issues) == {'fixed_trait'}
    assert issues['fixed_trait'].files == [tmp_path / 'a.png', tmp_path / 'c.png']
    assert issues['fixed_trait'].detail.startswith('2 captions describe fixed traits (blue eyes, ginger). ')
