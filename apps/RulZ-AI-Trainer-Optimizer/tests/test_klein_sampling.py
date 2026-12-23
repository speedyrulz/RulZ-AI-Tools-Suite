"""FLUX.2 Klein 9B: the sampling model, the sample steps / CFG and the probe steps / CFG always belong together."""
import sys
from pathlib import Path

import pytest
import yaml

from rulz_optimizer.diagnose import next_config, propose
from rulz_optimizer.export import build_config
from rulz_optimizer.knowledge import load
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.runs import load_run
from rulz_optimizer.trainer_keys import ARCH_FULL_SAMPLE

APP = Path(__file__).resolve().parents[1]
K = load(APP / 'knowledge')
DISTILLED = ('black-forest-labs/FLUX.2-klein-9b-fp8', 4, 1.0, 4, 1.0)
BASE = ('', 40, 4.5, 40, 4.5)


def sampling(cfg):
    return tuple(cfg[k] for k in ('sample_model_path', 'sample_steps', 'sample_cfg', 'probe_steps', 'probe_cfg'))


@pytest.mark.parametrize('goal', ['likeness', 'balanced', 'quick'])
@pytest.mark.parametrize('vram', [None, 12, 24, 48])
def test_every_export_samples_and_probes_on_the_distilled_model(goal, vram):
    cfg = build_config(recommend(K, 'flux2_klein', None, Goals(goal, vram_gb=vram)), 'job')
    assert sampling(cfg) == DISTILLED and cfg['turbo_lora'] == ''


def test_the_values_are_the_trainers():
    sys.path.insert(0, str(APP.parent / 'RulzTrainer'))
    try:
        from rulztrainer import config
    except ImportError as exc:
        pytest.skip(f'Trainer config unavailable: {exc}')
    model = config.ARCH_SAMPLE_MODEL['flux2_klein']
    assert (model['path'], model['steps'], model['cfg']) == DISTILLED[:3]
    assert config.ARCH_FULL_SAMPLE['flux2_klein'] == ARCH_FULL_SAMPLE['flux2_klein'] == BASE[1:3]


@pytest.mark.parametrize(('path', 'kept'), [
    ('', False),
    ('black-forest-labs/FLUX.2-klein-base-9B', False),
    ('D:\\models\\flux-2-klein-base-9b-fp8.safetensors', False),
    ('D:\\base models\\flux-2-klein-9b-fp8.safetensors', True),  # the file's name counts, not its folder's
])
def test_a_base_config_keeps_only_a_distilled_preview_model(tmp_path, path, kept):
    base = {'model_arch': 'flux2_klein', 'sample_model_path': path, 'sample_steps': 20, 'sample_cfg': 3.5}
    file = tmp_path / 'base.yaml'
    file.write_text(yaml.safe_dump(base), encoding='utf-8')
    rec = recommend(K, 'flux2_klein', None, Goals(base_config=file))
    assert sampling(build_config(rec, 'job', base)) == ((path if kept else DISTILLED[0]), *DISTILLED[1:])


@pytest.mark.parametrize('symptom', ['no_likeness', 'plastic_skin'])
def test_the_base_fix_moves_everything_to_base(symptom):
    proposals = propose(K, 'flux2_klein', [symptom])
    index = next(i for i, p in enumerate(proposals) if 'sample_model_path' in p.fix.set)
    run = load_run(APP / 'tests' / 'fixtures' / 'run')
    run.config.update(build_config(recommend(K, 'flux2_klein', None, Goals()), 'job'))
    assert sampling(next_config(run, proposals, [index])) == BASE
