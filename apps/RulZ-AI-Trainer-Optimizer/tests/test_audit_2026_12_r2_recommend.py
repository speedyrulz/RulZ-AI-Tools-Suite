"""Regression tests for the second 2026-12 audit: the recommendation, its export and the time estimate (recommend-1 to
recommend-12)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rulz_optimizer import race_keys, trainer_keys
from rulz_optimizer.dataset_scan import DatasetScan, ImageInfo
from rulz_optimizer.diagnose import next_config, propose
from rulz_optimizer.estimate import SPEED_CACHE, estimate, run_speeds, training_sizes
from rulz_optimizer.export import build_config
from rulz_optimizer.knowledge import load
from rulz_optimizer.recommend import Goals, coerce, recommend

K = load()
FOLDER = Path('data') / 'anna'
CLIP_MODEL = 'minimax_h3'


def scan_of(images=25, videos=0, mp=1.0):
    infos = [ImageInfo(FOLDER / f'{i}.png', 1000, 1000, mp, 'anna, a photo') for i in range(images)]
    return DatasetScan([FOLDER], infos, [FOLDER / f'{i}.mp4' for i in range(videos)], images, mp if images else 0.0,
                       1000, {}, [], [], None, [])


@pytest.fixture
def with_base(tmp_path):
    """(recommendation, exported config) of a model with these values as the base config."""
    def make(model_id, base, variant=None):
        path = tmp_path / 'base.yaml'
        path.write_text(yaml.safe_dump(base), encoding='utf-8')
        rec = recommend(K, model_id, scan_of(), Goals(variant=variant, base_config=path))
        return rec, build_config(rec, 'job', base)
    return make


def new_warnings(rec, model_id, variant=None):
    """The warnings a base config added."""
    return set(rec.warnings) - set(recommend(K, model_id, scan_of(), Goals(variant=variant)).warnings)


# ---------------------------------------------------------------- 1: clips and LoRA Isolation

@pytest.mark.parametrize('variant', [None] + [v['id'] for v in K.models[CLIP_MODEL].variants])
@pytest.mark.parametrize('goal', ['likeness', 'balanced', 'quick'])
def test_1_no_isolation_in_a_recipe_that_trains_clips(variant, goal):
    for focus in ('face', 'face_body'):
        for vram in (None, 16, 24):
            for images in (0, 25):
                cfg = recommend(K, CLIP_MODEL, scan_of(images, 8), Goals(goal, focus, vram_gb=vram, variant=variant)).config()
                assert cfg['train_frames'] > 1 and cfg['isolation'] is False
    assert recommend(K, CLIP_MODEL, scan_of(), Goals(goal, variant=variant)).config()['isolation'] is True  # photos only


# ---------------------------------------------------------------- 2: compile_model is auto, true or false

@pytest.mark.parametrize('value', [True, False, 'auto'])
def test_2_compile_model_of_a_base_config_is_exported(with_base, value):
    exported = with_base('krea2', {'model_arch': 'krea2', 'compile_model': value})[1]['compile_model']
    assert exported == value and type(exported) is type(value)


def test_2_every_fix_of_every_model_makes_a_next_config():
    for model_id, model in K.models.items():
        base = recommend(K, model_id, scan_of(), Goals()).config()
        symptoms = sorted({f.symptom for f in model.flaws + K.general_flaws})
        proposals = propose(K, model_id, symptoms)
        for i, proposal in enumerate(proposals):
            cfg = next_config(SimpleNamespace(config=dict(base), job='a'), proposals, [i])
            for key in proposal.fix.set:
                coerce(key, cfg[key])


# ---------------------------------------------------------------- 3: the model settings of a base config

@pytest.mark.parametrize(('model_id', 'values'), [
    ('wan22_14b', {'transformer_file': '/m/high.safetensors', 'transformer_file_2': '/m/low.safetensors'}),
    ('wan22_14b_i2v', {'transformer_file': '/m/high.safetensors', 'transformer_file_2': '/m/low.safetensors'}),
    ('krea2', {'transformer_link': 'https://example.com/models/123', 'ffn_chunk_rows': 4096, 'fused_lora': True}),
    ('sdxl', {'sdxl_prediction': 'v', 'sdxl_zero_terminal_snr': True}),
    ('zimage', {'zimage_variant': 'base'}),
])
def test_3_all_model_settings_of_a_base_config_are_kept(with_base, model_id, values):
    rec, cfg = with_base(model_id, {'model_arch': model_id, 'model_source': 'files', **values})
    assert {key: cfg.get(key) for key in values} == values
    assert {key: rec.config().get(key) for key in values} == values


# ---------------------------------------------------------------- 4: the base config's model against the variant

@pytest.mark.parametrize(('variant', 'base', 'conflict'), [
    ('base', {'model_path': 'Tongyi-MAI/Z-Image-Turbo'}, True),
    ('base', {'model_source': 'files', 'transformer_file': r'D:\models\z_image_turbo_bf16.safetensors'}, True),
    ('turbo', {'model_path': 'Tongyi-MAI/Z-Image'}, True),
    ('base', {'model_path': 'Tongyi-MAI/Z-Image'}, False),
    ('turbo', {'model_path': 'Tongyi-MAI/Z-Image-Turbo'}, False),
])
def test_4_a_base_config_of_another_variant_is_warned_about(with_base, variant, base, conflict):
    rec, cfg = with_base('zimage', {'model_arch': 'zimage', **base}, variant)
    assert all(cfg[key] == value for key, value in base.items())  # the user's model stays
    assert bool(new_warnings(rec, 'zimage', variant)) is conflict


@pytest.mark.parametrize(('variant', 'kept'), [('base', ''), ('base_previews', 'circlestone-labs/Anima-Turbo')])
def test_4_the_preview_model_matches_the_preview_steps(with_base, variant, kept):
    recipe = recommend(K, 'anima', scan_of(), Goals(variant=variant)).config()
    base = {'model_arch': 'anima', 'model_path': 'circlestone-labs/Anima', 'sample_model_path': kept}
    rec, cfg = with_base('anima', base, variant)
    for config in (cfg, rec.config()):
        assert all(config[key] == recipe[key] for key in ('sample_model_path', 'sample_steps', 'sample_cfg',
                                                          'probe_steps', 'probe_cfg'))


# ---------------------------------------------------------------- 5: a base config with the family on Auto

@pytest.mark.parametrize('base', [
    {'model_arch': 'auto', 'model_path': 'krea/Krea-2-Raw'},
    {'model_path': 'krea/Krea-2-Raw'},
    {'model_arch': 'auto', 'model_path': '', 'transformer_file': '/m/krea2_raw.safetensors'},
    {'model_arch': 'auto', 'model_path': trainer_keys.DEFAULTS['model_path']},
])
def test_5_an_auto_base_config_of_another_family_is_not_copied(with_base, base):
    rec, cfg = with_base('sdxl', {**base, 'block_swap': 7})
    assert cfg['model_path'] == K.models['sdxl'].model_path
    assert not cfg.get('transformer_file') and cfg.get('block_swap') != 7
    assert new_warnings(rec, 'sdxl')


@pytest.mark.parametrize('base', [
    {'model_arch': 'auto', 'model_path': 'stabilityai/stable-diffusion-xl-base-1.0'},
    {'model_arch': 'auto', 'model_path': '/m/juggernaut.safetensors'},  # names no family
    {'block_swap': 0},
])
def test_5_an_auto_base_config_of_the_same_or_no_family_is_kept(with_base, base):
    rec, cfg = with_base('sdxl', base)
    assert all(cfg[key] == value for key, value in base.items() if key != 'model_arch')
    assert not new_warnings(rec, 'sdxl')


# ---------------------------------------------------------------- 6: videos in a photo recipe

def test_6_videos_count_only_when_the_recipe_trains_them():
    for model_id in K.models:
        photos, mixed = (recommend(K, model_id, s, Goals()) for s in (scan_of(8), scan_of(8, 20)))
        if model_id == CLIP_MODEL:
            assert mixed.steps > photos.steps
        else:
            assert mixed.steps == photos.steps, model_id
            assert set(mixed.warnings) - set(photos.warnings), model_id


def test_6_a_folder_with_only_videos_is_warned_about():
    empty = set(recommend(K, 'krea2', scan_of(0), Goals()).warnings)
    assert set(recommend(K, 'krea2', scan_of(0, 5), Goals()).warnings) - empty
    assert not set(recommend(K, CLIP_MODEL, scan_of(0, 5), Goals()).warnings) - empty


# ---------------------------------------------------------------- 7: the sizes a run trains at

def test_7_the_estimate_matches_the_real_training_sizes(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'none'))
    SPEED_CACHE.clear()
    runs = {'small': ({'resolutions': [0.25]}, 1.0), 'three': ({'resolutions': [1.0, 0.25, 0.5]}, 3.0),
            'same': ({'resolutions': [0.25, 0.5, 1.0]}, 5.0), 'one': ({'resolutions': [1.0]}, 7.0),
            'old': ({'resolution': 1024}, 7.0)}
    for name, (sizes, seconds) in runs.items():
        folder = tmp_path / 'runs' / name
        folder.mkdir(parents=True)
        cfg = {'model_arch': 'krea2', 'resolution': 1024, 'batch_size': 1, **sizes}
        (folder / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
        clock = {'v': 1, 'partial': False, 'shared': False, 'rows': [[0, 0, 0.0], [100, 90, 100 * seconds]]}
        (folder / 'status.json').write_text(json.dumps({'clock': clock}), encoding='utf-8')
    try:
        speeds = {s.path.name: s for s in run_speeds([tmp_path / 'runs'])}
    finally:
        SPEED_CACHE.clear()
    sizes = {name: s.resolution for name, s in speeds.items()}
    assert sizes['three'] == sizes['same'] and sizes['one'] == sizes['old']
    assert len({sizes['small'], sizes['three'], sizes['one']}) == 3
    result = estimate('krea2', 100, sizes['small'], 1, 'local', list(speeds.values()))
    assert result.matched and result.seconds == pytest.approx(100)
    others = [s for name, s in speeds.items() if name != 'small']
    assert not estimate('krea2', 100, sizes['small'], 1, 'local', others).matched


# ---------------------------------------------------------------- 8: fixes the model or the run refuses

NO_SWAP, NO_ISOLATION = ('sdxl', 'wan22_14b', 'wan22_14b_i2v'), ('wan22_14b', 'wan22_14b_i2v', 'ostris_mgit')


def turns_on(model_id, key, *config):
    symptoms = sorted({f.symptom for f in K.models[model_id].flaws + K.general_flaws})
    return any(p.fix.set[key].value for p in propose(K, model_id, symptoms, *config) if key in p.fix.set)


def test_8_no_fix_turns_on_what_the_model_refuses():
    assert [m for m in NO_SWAP if turns_on(m, 'block_swap')] == []
    assert [m for m in NO_ISOLATION if turns_on(m, 'isolation')] == []
    assert turns_on('krea2', 'block_swap') and turns_on('krea2', 'isolation')


def test_8_no_isolation_fix_for_a_run_with_clips():
    assert not turns_on(CLIP_MODEL, 'isolation', {'train_frames': 73})
    assert turns_on(CLIP_MODEL, 'isolation', {'train_frames': 1})


# ---------------------------------------------------------------- 9, 10: the order of the size rules

@pytest.mark.parametrize('vram', [None, 24, 32])
def test_9_the_h3_quick_test_stays_small(vram):
    for focus in ('face', 'face_body'):
        assert max(recommend(K, CLIP_MODEL, scan_of(), Goals('quick', focus, vram_gb=vram)).config()['resolutions']) <= 0.5
    assert max(recommend(K, CLIP_MODEL, scan_of(), Goals('balanced', vram_gb=vram)).config()['resolutions']) > 0.5


def test_10_a_smaller_card_never_trains_small_photos_larger():
    for model_id in K.models:
        for goal in ('likeness', 'balanced', 'quick'):
            largest = [max(recommend(K, model_id, scan_of(mp=0.3), Goals(goal, vram_gb=vram)).config()['resolutions'])
                       for vram in (None, 24, 16, 8)]
            assert max(largest) == largest[0], (model_id, goal, largest)


# ---------------------------------------------------------------- 11: empty values in a base config

def test_11_empty_values_count_as_not_set(with_base):
    plain = build_config(recommend(K, 'sdxl', scan_of(), Goals()), 'job')
    for base in ({'model_arch': 'sdxl', 'vae_file': None, 'block_swap': None}, {'model_arch': None, 'model_path': None}):
        rec, cfg = with_base('sdxl', base)
        assert cfg == plain and not new_warnings(rec, 'sdxl')


def test_11_a_value_of_a_wrong_type_is_a_warning_not_a_failed_export(with_base):
    rec, cfg = with_base('sdxl', {'model_arch': 'sdxl', 'block_swap': 'many', 'vae_file': '/m/vae.safetensors'})
    assert cfg.get('block_swap') != 'many' and cfg['vae_file'] == '/m/vae.safetensors'
    assert any('block_swap' in w for w in new_warnings(rec, 'sdxl'))


# ---------------------------------------------------------------- 12: the trainer's current settings

def test_12_the_snapshots_know_the_trainers_current_settings(with_base):
    values = {'nvfp4_stabilizer_rank': 16, 'nvfp4_fused_lora': True}
    cfg = with_base('krea2', {'model_arch': 'krea2', **values})[1]
    assert {key: cfg.get(key) for key in values} == values
    rec = with_base('krea2', {'model_arch': 'krea2'})[0]  # (5.21.0: written to a config, off by default)
    assert build_config(rec, 'job', None, {'signal_correction_noise': 0.1})['signal_correction_noise'] == 0.1
    assert trainer_keys.DEFAULTS['signal_correction_noise'] == 0.0
    assert {'module_dropout', 'automagic_taper', 'keel_history', 'signal_correction_noise'} <= set(race_keys.ALLOWED)
    removed = {'automagic_vote', 'automagic_max_lr_change', 'automagic_sensitivity_quantile'}
    assert not removed & (set(race_keys.ALLOWED) | set(trainer_keys.KEYS))
    assert {'automagic5', 'keel5', 'keel5_fb'} <= set(trainer_keys.OPTIMIZERS)
    assert set(race_keys.ALLOWED) <= set(trainer_keys.KEYS)  # both from one trainer version


# ---------------------------------------------------------------- review of the fixes

def test_an_anima_29b_base_config_previews_on_itself(with_base):
    base = {'model_arch': 'anima', 'model_path': 'Gazingstars123/Anima-2.9B', 'sample_model_path': ''}
    rec, cfg = with_base('anima', base)
    assert cfg['model_path'].endswith('2.9B') and cfg['sample_model_path'] == '' and cfg['sample_steps'] == 20
    assert new_warnings(rec, 'anima')


def test_zimage_base_previews_on_turbo_at_turbos_steps(with_base):
    cfg = with_base('zimage', {'model_arch': 'zimage', 'model_path': 'Tongyi-MAI/Z-Image',
                               'sample_model_path': 'Tongyi-MAI/Z-Image-Turbo'}, 'base')[1]
    assert cfg['sample_model_path'] == 'Tongyi-MAI/Z-Image-Turbo' and cfg['sample_steps'] == 8  # the recipe's own


@pytest.mark.parametrize('base, turbo', [
    ({'model_source': 'hf', 'model_path': 'Tongyi-MAI/Z-Image', 'transformer_file': 'z_image_turbo_bf16.safetensors'}, False),
    ({'model_source': 'hf', 'model_path': 'Tongyi-MAI/Z-Image-Turbo', 'transformer_file': 'z_image_bf16.safetensors'}, True),
    ({'model_source': 'files', 'transformer_file': 'mytune_turbo.safetensors'}, True),
    ({'model_source': 'files', 'transformer_file': 'z_image_de_turbo_v1_bf16.safetensors'}, False),
])
def test_the_variant_is_read_as_the_trainer_reads_it(with_base, base, turbo):
    rec, _ = with_base('zimage', {'model_arch': 'zimage', **base}, 'base')
    assert bool(new_warnings(rec, 'zimage', 'base')) is turbo


@pytest.mark.parametrize('value', [float('inf'), float('nan')])
def test_a_number_that_is_not_finite_is_only_a_warning(with_base, value):
    rec, cfg = with_base('krea2', {'model_arch': 'krea2', 'block_swap': value})
    assert any('block_swap' in w for w in rec.warnings) and cfg.get('block_swap') != value


def test_training_sizes_count_a_datasets_own_resolutions():
    own = {'path': 'a', 'resolutions': [0.25]}
    assert training_sizes({'resolutions': [1.0], 'datasets': [own]}) == 512
    assert training_sizes({'resolutions': [1.0], 'datasets': [own, {'path': 'b'}, 'c']}) == (512, 1024)
    assert training_sizes({'resolution': 768, 'datasets': []}) == 768
