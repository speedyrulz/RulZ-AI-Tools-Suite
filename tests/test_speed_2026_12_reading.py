"""Speed and duplicate-code fixes of the modules that read runs and configs: one fast YAML loader (knowledge.load_yaml),
fewer parses and path look-ups when a parent run is located, one speed-cache entry per run, the vast roots resolved
once per run_speeds call."""
import json
import os
import pytest
import yaml
from rulz_optimizer import estimate, knowledge, lineage, marks, runs
from rulz_optimizer.export import load_trainer_config
from rulz_optimizer.recommend import Goals, recommend

needs_c_loader = pytest.mark.skipif(not hasattr(yaml, 'CSafeLoader'), reason='PyYAML was built without libyaml')

REALISTIC = {'job_name': 'anna_v1', 'model_arch': 'krea2', 'lora_rank': 16, 'learning_rate': 0.0001, 'steps': 1500,
             'log_every': 10, 'sample_prompts': ['a photo of anna', 'ünïcode: "quoted"'], 'flag': True, 'nothing': None,
             'datasets': [{'path': 'C:/data/anna', 'repeats': 2, 'resolutions': [0.5, 1.0]}]}


def write_config(folder, text):
    folder.mkdir(parents=True, exist_ok=True)
    data = text if isinstance(text, bytes) else text.encode('utf-8')
    (folder / 'config.yaml').write_bytes(data)
    return folder


def count_parses(monkeypatch):
    """Every YAML parse (yaml.safe_load and yaml.load both end in yaml.load) is counted."""
    calls = []
    real = yaml.load

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(yaml, 'load', counting)
    return calls


def break_safe_loader(monkeypatch):
    """The pure Python loader raises: a reader that still uses it (yaml.safe_load) fails."""
    def boom(*args, **kwargs):
        raise AssertionError('the slow SafeLoader was used')
    monkeypatch.setattr(yaml.SafeLoader, '__init__', boom)


# ----------------------------------------------------------------------------------------------- the fast loader

def test_load_yaml_gives_the_data_of_safe_load():
    text = yaml.safe_dump(REALISTIC, allow_unicode=True, sort_keys=False)
    assert knowledge.load_yaml(text) == yaml.safe_load(text) == REALISTIC


def test_load_yaml_reads_the_loader_name_when_called(monkeypatch):
    seen = []

    class Recording(yaml.SafeLoader):
        def __init__(self, stream):
            seen.append(1)
            super().__init__(stream)
    monkeypatch.setattr(knowledge, '_YAML_LOADER', Recording)
    assert knowledge.load_yaml('a: 1') == {'a': 1} and seen


@needs_c_loader
def test_every_reader_uses_the_fast_loader(tmp_path, monkeypatch):
    run_folder = write_config(tmp_path / 'run', yaml.safe_dump(REALISTIC))
    base = tmp_path / 'base.yaml'
    base.write_text('lora_rank: 8\n', encoding='utf-8')
    break_safe_loader(monkeypatch)
    monkeypatch.setattr(yaml, 'safe_load', lambda *a, **k: (_ for _ in ()).throw(AssertionError('safe_load used')))
    assert load_trainer_config(run_folder / 'config.yaml') == REALISTIC
    assert runs.load_run(run_folder).config == REALISTIC
    assert lineage._config_job(run_folder) == 'anna_v1'
    root = tmp_path / 'know'
    root.mkdir()
    (root / 'one.yaml').write_text('a: 1\n', encoding='utf-8')
    assert knowledge._read(root / 'one.yaml') == {'a': 1}
    rec = recommend(knowledge.load(os.path.join(os.path.dirname(__file__), 'fixtures', 'knowledge')), 'krea2', None,
                    Goals(base_config=base))
    assert not any('Could not read base config' in w for w in rec.warnings)
    assert 'lora_rank' in rec.config()


DAMAGED = {
    'odd bytes': b'job_name: \xff\xfe bad \x80\n',
    'a NUL': b'job_name: a\x00b\n',
    'empty': b'',
    'a list': b'- job_name\n- other\n',
    'cut off': b'job_name: "abc\nlora_rank: [1, 2',
}


@pytest.mark.parametrize('name', sorted(DAMAGED))
def test_a_damaged_config_gives_an_empty_result_and_never_raises(tmp_path, name):
    folder = write_config(tmp_path / 'run', DAMAGED[name])
    assert load_trainer_config(folder / 'config.yaml') == {}
    if name == 'odd bytes':  # both read the text with replacement characters, so the line still parses
        assert isinstance(runs.load_run(folder).config, dict)
        return
    assert runs.load_run(folder).config == {}
    assert lineage._config_job(folder) is None
    assert lineage._config_job(folder, 'job_name') is None


@pytest.mark.parametrize('name', sorted(DAMAGED))
def test_a_damaged_base_config_is_a_warning_or_ignored(tmp_path, knowledge, name):
    base = tmp_path / 'base.yaml'
    base.write_bytes(DAMAGED[name])
    rec = recommend(knowledge, 'krea2', None, Goals(base_config=base))
    if name == 'empty':
        assert not any('base config' in w for w in rec.warnings)
    else:
        assert any('Could not read base config' in w for w in rec.warnings)


# ----------------------------------------------------------------------------------------------- locating the parent

def test_locate_finds_the_folder_by_name_and_by_config_job(tmp_path):
    by_name = tmp_path / 'target_job'
    by_name.mkdir()
    by_config = write_config(tmp_path / 'other', 'job_name: target_job\n')
    miss = write_config(tmp_path / 'miss', 'job_name: something_else\n')
    rec = lineage.ExportRecord('c', '', 'target_job', [], 'x', 't')
    assert lineage.locate_parent_run(rec, [miss, by_name]) == by_name
    assert lineage.locate_parent_run(rec, [miss, by_config]) == by_config


def test_the_first_match_wins_whichever_way_it_matches(tmp_path):
    by_name = tmp_path / 'target_job'
    by_name.mkdir()
    by_config = write_config(tmp_path / 'other', 'job_name: target_job\n')
    rec = lineage.ExportRecord('c', '', 'target_job', [], 'x', 't')
    assert lineage.locate_parent_run(rec, [by_config, by_name]) == by_config
    assert lineage.locate_parent_run(rec, [by_name, by_config]) == by_name


def test_the_excluded_folder_is_never_returned_and_a_later_match_is_found(tmp_path):
    child = write_config(tmp_path / 'child', 'job_name: target_job\n')
    named = tmp_path / 'target_job'
    named.mkdir()
    later = write_config(tmp_path / 'later', 'job_name: target_job\n')
    rec = lineage.ExportRecord('c', '', 'target_job', [], 'x', 't')
    assert lineage.locate_parent_run(rec, [child, later], exclude=child) == later
    assert lineage.locate_parent_run(rec, [named, child], exclude=named) == child
    assert lineage.locate_parent_run(rec, [child], exclude=child) is None


@pytest.mark.parametrize('job', ['my job', "it's mine", 'say "hi"', 'Müller_v2', 'a: b', '#hash', 'null', '123', 'true',
                                 'word ' * 30])
@pytest.mark.parametrize('unicode_kept', [True, False])
def test_a_job_name_in_any_yaml_spelling_is_found(tmp_path, job, unicode_kept):
    text = yaml.safe_dump({'job_name': job.strip(), 'lr': 1}, allow_unicode=unicode_kept)
    folder = write_config(tmp_path / 'candidate', text)
    rec = lineage.ExportRecord('c', '', job.strip(), [], 'x', 't')
    assert lineage.locate_parent_run(rec, [folder]) == (folder if str(yaml.safe_load(text)['job_name']) == job.strip()
                                                         else None)


def test_a_broken_config_is_skipped(tmp_path):
    broken = write_config(tmp_path / 'broken', b'job_name: [unclosed\n\xff')
    good = write_config(tmp_path / 'good', 'job_name: target_job\n')
    rec = lineage.ExportRecord('c', '', 'target_job', [], 'x', 't')
    assert lineage.locate_parent_run(rec, [broken, tmp_path / 'missing', good]) == good


def test_non_matching_candidates_are_neither_parsed_nor_resolved(tmp_path, monkeypatch):
    candidates = [write_config(tmp_path / f'run{i}', f'job_name: job_{i}\nlora_rank: 16\n') for i in range(30)]
    rec = lineage.ExportRecord('c', '', 'target_job', [], 'x', 't')
    parses = count_parses(monkeypatch)
    resolved = []
    real = lineage._same_folder
    monkeypatch.setattr(lineage, '_same_folder', lambda a, b: resolved.append(1) or real(a, b))
    assert lineage.locate_parent_run(rec, candidates, exclude=tmp_path / 'child') is None
    assert not parses and not resolved
    candidates.append(write_config(tmp_path / 'hit', 'job_name: target_job\n'))
    assert lineage.locate_parent_run(rec, candidates, exclude=tmp_path / 'child') == candidates[-1]
    assert len(parses) == 1 and len(resolved) == 1


# ----------------------------------------------------------------------------------------------- the speed cache

def make_speed_run(root, name='run', per_step=2.0, arch='zimage'):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump({'model_arch': arch, 'resolution': 1024, 'batch_size': 1}),
                                        encoding='utf-8')
    rows = [[0, 0, 0.0], [10, 8, 10 * per_step], [110, 90, 110 * per_step]]
    clock = {'v': 1, 'rows': rows, 'every': 1, 'partial': False, 'shared': False}
    (folder / 'status.json').write_text(json.dumps({'clock': clock}), encoding='utf-8')
    return folder


@pytest.fixture
def fresh_cache():
    estimate.SPEED_CACHE.clear()
    yield
    estimate.SPEED_CACHE.clear()


def counted_reads(monkeypatch):
    calls = []
    real = estimate._read_speed
    monkeypatch.setattr(estimate, '_read_speed', lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_many_changes_of_one_run_leave_one_cache_entry(tmp_path, fresh_cache):
    for i in range(1, 8):
        folder = make_speed_run(tmp_path, per_step=float(i))
        os.utime(folder / 'config.yaml', ns=(10**18, 10**18))
        os.utime(folder / 'status.json', ns=(10**18 + i * 10**9,) * 2)  # whole seconds: NTFS keeps steps of 100 ns
        [speed] = estimate.run_speeds([tmp_path])
        assert speed.seconds_per_step == pytest.approx(float(i))
    assert len(estimate.SPEED_CACHE) == 1


def test_an_unchanged_run_is_not_read_again_but_a_changed_config_is(tmp_path, fresh_cache, monkeypatch):
    folder = make_speed_run(tmp_path)
    reads = counted_reads(monkeypatch)
    estimate.run_speeds([tmp_path])
    estimate.run_speeds([tmp_path])
    assert len(reads) == 1
    (folder / 'config.yaml').write_text(yaml.safe_dump({'model_arch': 'krea2', 'resolution': 512, 'batch_size': 2}),
                                        encoding='utf-8')
    [speed] = estimate.run_speeds([tmp_path])
    assert len(reads) == 2 and speed.arch == 'krea2' and speed.resolution == 512 and speed.batch_size == 2
    assert len(estimate.SPEED_CACHE) == 1


def test_a_run_without_a_speed_is_remembered_too(tmp_path, fresh_cache, monkeypatch):
    folder = make_speed_run(tmp_path)
    (folder / 'status.json').write_text(json.dumps({'clock': {'v': 2}}), encoding='utf-8')
    reads = counted_reads(monkeypatch)
    assert estimate.run_speeds([tmp_path]) == [] and estimate.run_speeds([tmp_path]) == []
    assert len(reads) == 1 and len(estimate.SPEED_CACHE) == 1


# ----------------------------------------------------------------------------------------------- the vast flag

def test_the_vast_roots_are_resolved_once_per_call(tmp_path, monkeypatch, fresh_cache):
    home = tmp_path / 'vasthome'
    chosen = tmp_path / 'downloads'
    (home / 'fleet').mkdir(parents=True)
    (home / 'fleet' / 'state.json').write_text(json.dumps({'settings': {'pulls_dir': str(chosen)}}), encoding='utf-8')
    monkeypatch.setenv('RULZ_VAST_HOME', str(home))
    make_speed_run(tmp_path / 'local', 'a')
    make_speed_run(tmp_path / 'local', 'b')
    make_speed_run(chosen / '1', 'c')
    make_speed_run(home / 'runs' / '2', 'd')
    calls = []
    real = runs.pull_folders
    monkeypatch.setattr(runs, 'pull_folders', lambda: calls.append(1) or real())
    found = {s.path.name: s.vast for s in estimate.run_speeds([tmp_path / 'local', chosen / '1', home / 'runs' / '2'])}
    assert found == {'a': False, 'b': False, 'c': True, 'd': True}
    assert len(calls) <= 2  # once by run_speeds, at most once more by find_runs' own default roots


def test_is_vast_works_with_one_argument_and_gives_false_for_an_unresolvable_path(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'vast'))
    assert estimate._is_vast(tmp_path / 'vast' / 'runs' / 'x')
    assert not estimate._is_vast(tmp_path / 'elsewhere')
    assert not estimate._is_vast('bad\x00path')
    assert estimate._is_vast(tmp_path / 'vast' / 'x', []) is False


# ----------------------------------------------------------------------------------------------- small cleanups

def test_vast_home_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'v'))
    assert runs.vast_home() == tmp_path / 'v'


@pytest.mark.parametrize('status,expected', [
    ({'run_id': 'abc'}, 'abc'), ({'run_id': 42}, '42'), ({'run_id': True}, None), ({'run_id': False}, None),
    ({'run_id': '  '}, None), ({'run_id': ''}, None), ({'run_id': 1.5}, None), ({'run_id': None}, None), ({}, None),
    ([], None), (None, None), ('run_id', None)])
def test_status_run_id(status, expected):
    assert marks.status_run_id(status) == expected


def test_run_id_of_reads_the_file(tmp_path):
    (tmp_path / 'status.json').write_text(json.dumps({'run_id': 7}), encoding='utf-8')
    assert marks.run_id_of(tmp_path) == '7'
    (tmp_path / 'status.json').write_text('[1]', encoding='utf-8')
    assert marks.run_id_of(tmp_path) is None
    assert marks.run_id_of(tmp_path / 'nothing') is None


def test_a_run_speed_keeps_its_run_id(tmp_path, fresh_cache):
    folder = make_speed_run(tmp_path, arch='auto')
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    status['run_id'] = 99
    (folder / 'status.json').write_text(json.dumps(status), encoding='utf-8')
    [speed] = estimate.run_speeds([tmp_path], {'99': 'krea2'})
    assert speed.arch == 'krea2' and speed.run_id == '99'


# ----------------------------------------------------------------------------------------------- what the fast loader refuses

@pytest.mark.parametrize('text', [
    '{"job_name": "anna \\ud83d\\ude00"}',              # JSON as json.dumps writes an emoji
    'datasets: [{path: C:/data/a, caption_ext:}]\n'])
def test_text_only_the_slow_loader_reads_is_still_read(text):
    assert knowledge.load_yaml(text) == yaml.safe_load(text)


def test_the_error_of_a_bad_config_names_the_faulty_line():
    with pytest.raises(yaml.YAMLError, match='trigger_word: ohwx: woman'):
        knowledge.load_yaml('steps: 1\ntrigger_word: ohwx: woman\n')


def test_an_escaped_plain_job_name_is_found(tmp_path):
    folder = write_config(tmp_path / 'candidate', 'job_name: "elena\\x5fkrea2"\n')
    rec = lineage.ExportRecord('c', '', 'elena_krea2', [], 'x', 't')
    assert lineage.locate_parent_run(rec, [folder]) == folder
