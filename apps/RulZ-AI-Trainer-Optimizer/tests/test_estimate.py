import json
import os
import pytest
import yaml
from rulz_optimizer import estimate as est
from rulz_optimizer.estimate import RunSpeed, estimate, format_duration, run_speeds


@pytest.fixture(autouse=True)
def vast_home(tmp_path, monkeypatch):
    home = tmp_path / 'vasthome'
    home.mkdir()
    monkeypatch.setenv('RULZ_VAST_HOME', str(home))
    est.SPEED_CACHE.clear()
    return home


def clock(rows, **extra):
    return {'v': 1, 'rows': rows, 'every': 1, 'partial': False, 'shared': False, **extra}


def make_run(root, name, cfg=None, status=None, clk=None):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    config = {'model_arch': 'zimage', 'steps': 1000, 'resolution': 1024, 'batch_size': 1}
    config.update(cfg or {})
    (folder / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    data = dict(status or {})
    if clk is not None:
        data['clock'] = clk
    (folder / 'status.json').write_text(json.dumps(data), encoding='utf-8')
    return folder


GOOD = [[0, 0, 0.0], [10, 8, 20.0], [110, 90, 220.0]]  # 2 s per step


def test_speed_math(tmp_path):
    make_run(tmp_path, 'a', clk=clock([[100, 0, 50.0], [200, 80, 150.0]]))
    [speed] = run_speeds([tmp_path])
    assert speed.seconds_per_step == pytest.approx(1.0)
    assert speed.arch == 'zimage' and speed.resolution == 1024 and speed.batch_size == 1 and not speed.vast


def test_defaults_for_missing_config_values(tmp_path):
    folder = make_run(tmp_path, 'a', clk=clock(GOOD))
    (folder / 'config.yaml').write_text(yaml.safe_dump({'model_arch': 'zimage'}), encoding='utf-8')
    [speed] = run_speeds([tmp_path])
    assert speed.resolution == 1024 and speed.batch_size == 1


@pytest.mark.parametrize('bad', [
    clock(GOOD, partial=True),
    clock(GOOD, shared=True),
    clock(GOOD, v=2),
    clock([[0, 0, 0.0]]),
    clock([[0, 0, 0.0], [10, 8, 20.0], [5, 9, 25.0]]),
    clock([[0, 0, 0.0], [10, 8, 20.0], [20, 9, 10.0]]),
    clock([[0, 0, 5.0], [10, 8, 5.0]]),
    clock([[0, 0, 'x'], [10, 8, 5.0]]),
    'broken',
])
def test_skipped_clocks(tmp_path, bad):
    make_run(tmp_path, 'a', clk=bad)
    assert run_speeds([tmp_path]) == []


def test_skipped_race_and_damaged(tmp_path):
    make_run(tmp_path, 'race_cfg', cfg={'race': True}, clk=clock(GOOD))
    make_run(tmp_path, 'racers', status={'clock_racers': {'a': 1}}, clk=clock(GOOD))
    make_run(tmp_path, 'noclock')
    broken = make_run(tmp_path, 'broken', clk=clock(GOOD))
    (broken / 'status.json').write_text('{not json', encoding='utf-8')
    bad_cfg = make_run(tmp_path, 'badcfg', clk=clock(GOOD))
    (bad_cfg / 'config.yaml').write_text(': : :\n\t[', encoding='utf-8')
    make_run(tmp_path, 'ok', clk=clock(GOOD))
    assert [s.path.name for s in run_speeds([tmp_path, tmp_path / 'missing'])] == ['ok']


def test_vast_flag(tmp_path, vast_home):
    make_run(tmp_path / 'local', 'a', clk=clock(GOOD))
    make_run(vast_home / 'runs', 'b', clk=clock(GOOD))
    found = {s.path.name: s.vast for s in run_speeds([tmp_path / 'local', vast_home / 'runs'])}
    assert found == {'a': False, 'b': True}


def sp(spp, vast=False, arch='zimage', res=1024, bs=1):
    return RunSpeed(None, arch, spp, res, bs, vast)


def test_local_selection_and_fallback():
    result = estimate('zimage', 100, 1024, 1, 'local', [sp(2.0), sp(9.0, vast=True)])
    assert result.seconds == 200 and result.runs_used == 1 and result.matched
    assert not any('rented' in n for n in result.notes)
    result = estimate('zimage', 100, 1024, 1, 'local', [sp(3.0, vast=True)])
    assert result.seconds == 300
    assert 'Measured on rented GPUs; your own GPU may be slower or faster.' in result.notes


def test_vast_selection_and_fallback():
    result = estimate('zimage', 100, 1024, 1, 'vast', [sp(2.0), sp(1.0, vast=True)])
    assert result.seconds == 100
    result = estimate('zimage', 100, 1024, 1, 'vast', [sp(2.0)])
    assert result.seconds == 200
    assert 'Measured on your own GPU; a rented GPU may be slower or faster.' in result.notes


def test_other_arch_ignored_and_no_runs():
    result = estimate('zimage', 100, 1024, 1, 'local', [sp(2.0, arch='flux')], model_name='Z-Image')
    assert result.seconds is None and result.runs_used == 0 and result.cost_low is None
    assert result.text == 'No estimate yet: no earlier run of Z-Image found.'
    assert estimate('zimage', 1, None, None, 'local', []).text == 'No estimate yet: no earlier run of zimage found.'


def test_matched_and_unmatched():
    runs = [sp(2.0, res=512), sp(4.0, res=1024, bs=2), sp(6.0)]
    result = estimate('zimage', 10, 1024, 1, 'local', runs)
    assert result.matched and result.seconds == 60 and result.runs_used == 1
    assert 'Earlier runs used a different resolution or batch size, so this is rough.' not in result.notes
    result = estimate('zimage', 10, 768, 1, 'local', runs)
    assert not result.matched and result.runs_used == 3 and result.seconds == 40
    assert 'Earlier runs used a different resolution or batch size, so this is rough.' in result.notes
    assert 'Model download and loading are not counted.' in result.notes


def test_none_resolution_uses_defaults():
    assert estimate('zimage', 10, None, None, 'local', [sp(2.0)]).matched


def test_median_of_several():
    result = estimate('zimage', 100, 1024, 1, 'local', [sp(1.0), sp(5.0), sp(2.0)])
    assert result.seconds == 200 and result.runs_used == 3
    assert result.text == 'about 3 min of training (from 3 earlier runs)'
    result = estimate('zimage', 100, 1024, 1, 'local', [sp(1.0), sp(3.0)])
    assert result.seconds == 200


def test_cost_range_and_single_value():
    instances = [{'dph': 0.6, 'enabled': True, 'gone': False}, {'dph': 1.2}, {'dph': None},
                 {'dph': 9.0, 'gone': True}, {'dph': 9.0, 'enabled': False}, {'dph': 0}, {'dph': 'x'}, {}]
    result = estimate('zimage', 3600, 1024, 1, 'vast', [sp(1.0, vast=True)], instances)
    assert result.cost_low == pytest.approx(0.6) and result.cost_high == pytest.approx(1.2)
    assert result.text == 'about 1 h of training, about $0.60-$1.20 (from 1 earlier run)'
    result = estimate('zimage', 3600, 1024, 1, 'vast', [sp(1.0, vast=True)], [{'dph': 1.2}, {'dph': 1.2}])
    assert 'about $1.20 ' in result.text and result.cost_low == result.cost_high
    local = estimate('zimage', 3600, 1024, 1, 'local', [sp(1.0)], instances)
    assert local.cost_low is None and '$' not in local.text


def test_no_priced_instance():
    for instances in (None, [], [{'dph': None}, {'dph': 2.0, 'gone': True}]):
        result = estimate('zimage', 100, 1024, 1, 'vast', [sp(1.0, vast=True)], instances)
        assert result.cost_low is None and result.cost_high is None and '$' not in result.text
        assert 'No vast.ai instance with a known price; add one to the fleet to see a cost.' in result.notes


@pytest.mark.parametrize('seconds,text', [
    (0, 'about 1 min'), (5, 'about 1 min'), (59, 'about 1 min'), (180, 'about 3 min'), (45 * 60, 'about 45 min'),
    (60 * 60, 'about 1 h'), (125 * 60, 'about 2 h 5 min'), (130 * 60, 'about 2 h 10 min'),
])
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


def test_cache_reuse_and_reread(tmp_path, monkeypatch):
    folder = make_run(tmp_path, 'a', clk=clock([[0, 0, 0.0], [10, 8, 10.0]]))
    calls = []
    real = est._read_speed
    monkeypatch.setattr(est, '_read_speed', lambda *a: calls.append(a) or real(*a))
    assert run_speeds([tmp_path])[0].seconds_per_step == pytest.approx(1.0)
    run_speeds([tmp_path])
    assert len(calls) == 1
    status = folder / 'status.json'
    status.write_text(json.dumps({'clock': clock([[0, 0, 0.0], [10, 8, 30.0]]), 'pad': 'more'}), encoding='utf-8')
    os.utime(status, ns=(1, 2_000_000_000))
    assert run_speeds([tmp_path])[0].seconds_per_step == pytest.approx(3.0)
    assert len(calls) == 2


def test_cache_rereads_when_only_the_config_changes(tmp_path, monkeypatch):
    folder = make_run(tmp_path, 'a', clk=clock([[0, 0, 0.0], [10, 8, 10.0]]))
    assert run_speeds([tmp_path])[0].arch == 'zimage'
    cfg = folder / 'config.yaml'
    cfg.write_text(cfg.read_text(encoding='utf-8').replace('model_arch: zimage', 'model_arch: krea2')
                   + '# changed\n', encoding='utf-8')
    os.utime(cfg, ns=(1, 3_000_000_000))
    assert run_speeds([tmp_path])[0].arch == 'krea2'


# ---- Auto-family runs: the arch comes from the trainer's history (yourruns.arch_map)

@pytest.mark.parametrize('cfg', [{'model_arch': 'auto'}, {'model_arch': None}])
def test_auto_arch_resolved_by_run_id(tmp_path, cfg):
    make_run(tmp_path, 'a', cfg=cfg, status={'run_id': 'elena-1'}, clk=clock(GOOD))
    assert run_speeds([tmp_path]) == []  # skipped without the mapping
    assert run_speeds([tmp_path], arch_of={'other': 'krea2'}) == []
    [speed] = run_speeds([tmp_path], arch_of={'elena-1': 'krea2'})
    assert speed.arch == 'krea2' and speed.seconds_per_step == pytest.approx(2.0)
    assert estimate('krea2', 100, 1024, 1, 'local', [speed]).seconds == pytest.approx(200.0)


def test_auto_arch_cache_follows_the_mapping(tmp_path, monkeypatch):
    make_run(tmp_path, 'a', cfg={'model_arch': 'auto'}, status={'run_id': 'r1'}, clk=clock(GOOD))
    calls = []
    real = est._read_speed
    monkeypatch.setattr(est, '_read_speed', lambda *a: calls.append(a) or real(*a))
    assert run_speeds([tmp_path], arch_of={'r1': 'krea2'})[0].arch == 'krea2'
    assert run_speeds([tmp_path], arch_of={'r1': 'zimage'})[0].arch == 'zimage'  # the mapping decides, not the cache
    assert run_speeds([tmp_path]) == []
    assert len(calls) == 1  # the files were read once


def test_auto_arch_without_run_id_skipped(tmp_path):
    make_run(tmp_path, 'a', cfg={'model_arch': 'auto'}, clk=clock(GOOD))
    assert run_speeds([tmp_path], arch_of={'': 'krea2', 'None': 'krea2'}) == []


def test_named_arch_ignores_the_mapping(tmp_path):
    make_run(tmp_path, 'a', status={'run_id': 'r1'}, clk=clock(GOOD))
    assert run_speeds([tmp_path], arch_of={'r1': 'krea2'})[0].arch == 'zimage'


@pytest.mark.parametrize('rid', [True, False])
def test_a_true_or_false_run_id_is_no_id(tmp_path, rid):
    make_run(tmp_path, 'a', cfg={'model_arch': 'auto'}, status={'run_id': rid}, clk=clock(GOOD))
    assert run_speeds([tmp_path], arch_of={'True': 'krea2', 'False': 'krea2', '1': 'krea2', '0': 'krea2'}) == []
