from pathlib import Path
from rulz_optimizer.runs import load_run, best_points


def test_run():
    run = load_run(Path(__file__).parent / 'fixtures' / 'run')
    assert len(run.probes) == 2 and run.finished
    assert best_points(run)['face'].step == 100
    assert run.lr_series == [(100, 0.000001)]


def test_missing(tmp_path):
    assert not load_run(tmp_path / 'missing').probes


def test_corrupt_files(tmp_path):
    (tmp_path / 'likeness.jsonl').write_text('garbage\n{"step": 2, "combined_norm": 30}\n{}\n', encoding='utf-8')
    (tmp_path / 'train.log').write_text('step 1/3 loss garbage avg 1 lr wat\nstep 2/3 loss 0.5 avg 1 lr 1e-4\n', encoding='utf-8')
    run = load_run(tmp_path)
    assert run.status == {} and len(run.probes) == 1 and run.probes[0].scale == 'norm'
    assert run.lr_series == [(2, 0.0001)]


def test_pulled_vast_runs_are_found_in_their_instance_folder(tmp_path, monkeypatch):
    from rulz_optimizer import runs
    monkeypatch.delenv('RULZ_VAST_HOME', raising=False)
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    run = tmp_path / '.rulz_vast' / 'runs' / '65872711' / 'my_race'
    run.mkdir(parents=True)
    (run / 'config.yaml').write_text('job_name: my_race\n', encoding='utf-8')
    (run / 'status.json').write_text('{}', encoding='utf-8')
    assert run in runs.find_runs(runs.default_roots(None))


def test_runs_in_the_fleets_chosen_download_folder_are_found(tmp_path, monkeypatch):
    import json
    from rulz_optimizer import runs
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'vast'))
    chosen = tmp_path / 'fleet-downloads'
    run = chosen / '65872711' / 'my_race'
    run.mkdir(parents=True)
    (run / 'config.yaml').write_text('job_name: my_race\n', encoding='utf-8')
    (run / 'status.json').write_text('{}', encoding='utf-8')
    state = tmp_path / 'vast' / 'fleet' / 'state.json'
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({'settings': {'pulls_dir': str(chosen)}}), encoding='utf-8')
    assert run in runs.find_runs(runs.default_roots(None))


def test_a_broken_fleet_state_still_gives_the_built_in_folder(tmp_path, monkeypatch):
    from rulz_optimizer import runs
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'vast'))
    state = tmp_path / 'vast' / 'fleet' / 'state.json'
    state.parent.mkdir(parents=True)
    state.write_text('[1, 2', encoding='utf-8')
    assert tmp_path / 'vast' / 'runs' in runs.default_roots(None)


def test_runs_in_the_fleets_download_folder_count_as_vast_runs(tmp_path, monkeypatch):
    import json
    from rulz_optimizer import estimate
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'vast'))
    chosen = tmp_path / 'fleet-downloads'
    (chosen / '1' / 'run').mkdir(parents=True)
    state = tmp_path / 'vast' / 'fleet' / 'state.json'
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({'settings': {'pulls_dir': str(chosen)}}), encoding='utf-8')
    assert estimate._is_vast(chosen / '1' / 'run')
    assert not estimate._is_vast(tmp_path / 'RulzTrainer' / 'output' / 'run')
