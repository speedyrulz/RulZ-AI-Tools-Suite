"""Fizgig's preview recipe (preview_recipe): what a new setup is written with, and what a trainer without it gets."""
import sys
from pathlib import Path

import pytest
import yaml

from rulz_optimizer import bridge, trainer_keys
from rulz_optimizer.diagnose import next_config, propose
from rulz_optimizer.export import build_config
from rulz_optimizer.knowledge import load
from rulz_optimizer.recommend import Goals, fizgig_previews, recommend
from rulz_optimizer.runs import load_run

APP = Path(__file__).resolve().parents[1]
K = load(APP / 'knowledge')
CASES = [(m, v) for m, model in K.models.items() for v in [None, *(x['id'] for x in model.variants)]]
PREVIEW_KEYS = ('sample_model_path', 'sample_steps', 'sample_cfg', 'probe_steps', 'probe_cfg', 'probe_size',
                'turbo_lora', 'turbo_lora_strength', 'sample_lora', 'sample_lora_strength')


def config(model, variant=None, **goals):
    return build_config(recommend(K, model, None, Goals(variant=variant, **goals)), 'job')


def previews(cfg):
    return {k: cfg[k] for k in PREVIEW_KEYS if k in cfg}


@pytest.mark.parametrize(('model', 'variant'), CASES)
def test_no_knowledge_rule_overrides_the_recipe(model, variant):
    chosen = next((x.get('base', {}) for x in K.models[model].variants if x['id'] == variant), {})
    wanted = fizgig_previews(model, variant, chosen)
    for goal in ('likeness', 'balanced', 'quick'):
        for vram in (None, 12, 48):
            cfg = config(model, variant, goal=goal, vram_gb=vram)
            assert cfg['preview_recipe'] == 'fizgig'
            assert {k: cfg[k] for k in wanted} == wanted


@pytest.mark.parametrize(('model', 'variant', 'sampling_model', 'steps', 'cfg', 'size'), [
    ('moss_image', None, None, 8, 2.0, 1024),
    ('krea2', None, None, 10, 1.0, 1024),
    ('qwen_image21', None, None, 8, 1.0, 1024),
    ('minimax_h3', 'fl2va', None, 6, 1.0, 768),
    ('sdxl', None, None, 30, 3.0, 1024),
    ('anima', 'base', 'circlestone-labs/Anima-Turbo', 10, 1.0, 1024),
    ('anima', 'base_previews', '', 20, 4.5, 1024),
    ('anima', 'anima_29b', '', 20, 4.5, 1024),
    ('zimage', 'base', 'Tongyi-MAI/Z-Image-Turbo', 8, 1.0, 1024),
    ('zimage', 'turbo', None, 8, 1.0, 1024),
    ('flux3_klein', None, 'black-forest-labs/flux-3-image-klein', 16, 1.0, 1024),
    ('flux2_klein', None, 'black-forest-labs/FLUX.2-klein-9b-fp8', 4, 1.0, 768),
    ('fibo2', None, None, 4, 1.0, 1024),
    ('ideogram46', None, None, 12, 1.0, 1024),
    ('minimax_h3_image', None, None, 6, 1.0, 2048),
])
def test_the_recipes_values(model, variant, sampling_model, steps, cfg, size):
    out = config(model, variant)
    assert out.get('sample_model_path') == sampling_model
    assert (out['sample_steps'], out['sample_cfg'], out['probe_steps'], out['probe_cfg']) == (steps, cfg, steps, cfg)
    assert out['probe_size'] == size
    assert 'sample_negative' not in out  # the recipe's negative is the trainer's, at run time


def test_the_recipes_loras():
    moss, krea, sdxl = config('moss_image'), config('krea2'), config('sdxl')
    assert (moss['turbo_lora'], moss['turbo_lora_strength']) == ('auto', 0.6)
    assert (moss['sample_lora'], moss['sample_lora_strength']) == ('auto', 1.0)
    assert (krea['turbo_lora'], krea['turbo_lora_strength']) == ('auto', 0.7)
    assert sdxl['turbo_lora'] == ''
    h3 = config('minimax_h3', 'fl2va')
    assert (h3['turbo_lora'], h3['turbo_lora_strength']) == ('auto', 0.75)
    assert config('fibo2')['turbo_lora'] == config('qwen_image21')['turbo_lora'] == 'auto'


def test_sample_sizes_are_left_alone():
    for model in K.models:
        new = config(model)
        old = config(model, preview_recipe='')
        for key in ('sample_width', 'sample_height', 'sample_mp', 'sample_downscale'):
            assert new.get(key) == old.get(key)


@pytest.mark.parametrize(('model', 'expected'), [
    ('moss_image', {'turbo_lora': '', 'sample_lora': '', 'sample_steps': 25, 'sample_cfg': 3.5}),
    ('krea2', {'turbo_lora_strength': 0.6, 'sample_steps': 12, 'sample_cfg': 1.0}),
    ('sdxl', {'turbo_lora': '', 'sample_steps': 30, 'sample_cfg': 6.0}),
    ('flux3_klein', {'probe_steps': 28, 'probe_cfg': 3.5}),
    ('zimage', {'sample_steps': 30, 'sample_cfg': 4.0}),
])
def test_a_trainer_without_the_setting_gets_the_values_from_before(model, expected):
    out = config(model, preview_recipe='')
    assert 'preview_recipe' not in out and {k: out[k] for k in expected} == expected
    if model in ('flux3_klein', 'zimage'):
        assert 'sample_model_path' not in out


@pytest.mark.parametrize(('text', 'recipe'), [
    ('    sample_skip_layer: int = 22\n', ''),
    ('    preview_recipe: str = ""  # comment\n', 'fizgig'),
])
def test_the_installed_trainer_decides(tmp_path, text, recipe):
    (tmp_path / 'rulztrainer').mkdir()
    (tmp_path / 'rulztrainer' / 'config.py').write_text('class TrainConfig:\n' + text, encoding='utf-8')
    inst = bridge.TrainerInstall(root=tmp_path, python=Path(sys.executable), version=None)
    assert bridge.preview_recipe_for(inst) == recipe


def test_no_trainer_gets_the_recipe():
    assert bridge.preview_recipe_for(None) == 'fizgig'


def test_the_snapshot_is_the_trainers():
    sys.path.insert(0, str(APP.parent / 'RulzTrainer'))
    try:
        from rulztrainer import config as trainer
    except ImportError as exc:
        pytest.skip(f'Trainer config unavailable: {exc}')
    assert trainer_keys.FIZGIG_PREVIEWS == trainer.FIZGIG_PREVIEWS
    assert trainer_keys.ARCH_SAMPLE_MODEL == trainer.ARCH_SAMPLE_MODEL
    assert trainer_keys.DEFAULTS['preview_recipe'] == ''


@pytest.mark.parametrize(('model', 'kept'), [
    ('zimage', 'D:\\models\\z_image_bf16.safetensors'),
    ('flux3_klein', 'black-forest-labs/flux-3-image-klein-base'),
])
def test_a_base_checkpoint_is_not_kept_as_the_preview_model(tmp_path, model, kept):
    base = {'model_arch': model, 'sample_model_path': kept}
    file = tmp_path / 'base.yaml'
    file.write_text(yaml.safe_dump(base), encoding='utf-8')
    rec = recommend(K, model, None, Goals(base_config=file))
    assert build_config(rec, 'job', base)['sample_model_path'] == config(model)['sample_model_path']


def test_a_runs_next_config_keeps_how_it_renders():
    """A run saved without the key (before the recipe) comes out without it and with its own preview values."""
    run = load_run(APP / 'tests' / 'fixtures' / 'run')
    run.config.update(config('krea2', preview_recipe=''))
    proposals = propose(K, 'krea2', ['no_likeness'])
    after = next_config(run, proposals, [0])
    assert 'preview_recipe' not in after and previews(after) == previews(run.config)


def test_the_moss_turbo_fix_brings_the_full_steps_with_it():
    proposals = propose(K, 'moss_image', ['plastic_skin'])
    index = next(i for i, p in enumerate(proposals) if 'turbo_lora' in p.fix.set)
    run = load_run(APP / 'tests' / 'fixtures' / 'run')
    run.config.update(config('moss_image'))
    after = next_config(run, proposals, [index])
    assert after['turbo_lora'] == ''
    assert (after['sample_steps'], after['sample_cfg'], after['probe_steps'], after['probe_cfg']) == (30, 4.0, 30, 4.0)
