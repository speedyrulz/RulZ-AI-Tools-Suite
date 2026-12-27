from rulz_optimizer.dataset_scan import scan
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.recommend import _matches, apply_operation
import pytest


def test_recommend(knowledge, dataset):
    rec = recommend(knowledge, 'krea2', scan([dataset]), Goals())
    assert rec.config()['lora_rank'] == 8
    assert rec.config()['steps'] == 1000
    assert rec.config()['datasets'][0]['trigger'] == dataset.name  # the folder name, not the captions' first word


def test_flux2_klein4b():
    from rulz_optimizer.knowledge import load
    knowledge = load()
    model = knowledge.models['flux2_klein4b']
    rec = recommend(knowledge, model.id, None, Goals())
    assert rec.config()['model_arch'] == 'flux2_klein4b'
    assert rec.config()['model_path'] == 'black-forest-labs/FLUX.2-klein-base-4B'
    assert rec.config()['lora_rank'] == 16
    assert rec.config()['timestep_sampling'] == 'reference'
    assert rec.config()['turbo_lora'] == ''


def test_zimage_base_and_turbo():
    from rulz_optimizer.knowledge import load
    knowledge = load()
    model = knowledge.models['zimage']
    assert [v['id'] for v in model.variants] == ['base', 'turbo']
    base = recommend(knowledge, model.id, None, Goals()).config()
    assert base['model_arch'] == 'zimage'
    assert base['model_path'] == 'Tongyi-MAI/Z-Image'
    assert base['lora_rank'] == 16 and base['lora_alpha'] == 16.0
    assert base['learning_rate'] == 2e-4  # Base trains at 2e-4 (RulZ AI Trainer 4.147.0); Turbo keeps 1e-4
    assert base['timestep_sampling'] == 'reference'
    assert (base['sample_steps'], base['sample_cfg']) == (8, 1.0)  # previews on Turbo, as Fizgig's
    assert base['sample_model_path'] == 'Tongyi-MAI/Z-Image-Turbo'
    assert base['training_adapter'] == ''
    turbo = recommend(knowledge, model.id, None, Goals(variant='turbo')).config()
    assert turbo['model_path'] == 'Tongyi-MAI/Z-Image-Turbo'
    assert turbo['training_adapter'] == 'auto'
    assert (turbo['sample_steps'], turbo['sample_cfg']) == (8, 1.0)
    assert (turbo['probe_steps'], turbo['probe_cfg']) == (8, 1.0)
    assert turbo['learning_rate'] == 1e-4


def test_anima_variants():
    from rulz_optimizer.knowledge import load
    knowledge = load()
    model = knowledge.models['anima']
    assert [v['id'] for v in model.variants] == ['base', 'base_previews', 'anima_29b']
    base = recommend(knowledge, model.id, None, Goals()).config()
    assert base['model_arch'] == 'anima' and base['model_path'] == 'circlestone-labs/Anima'
    assert (base['optimizer'], base['learning_rate'], base['lora_rank'], base['lora_alpha']) == ('muon', 1e-4, 16, 16.0)
    assert base['timestep_sampling'] == 'reference' and base['resolutions'] == [1.0]
    assert base['sample_model_path'] == 'circlestone-labs/Anima-Turbo'  # previews on Turbo
    assert (base['sample_steps'], base['sample_cfg']) == (10, 1.0)
    assert base['training_adapter'] == '' and base['turbo_lora'] == ''
    on_base = recommend(knowledge, model.id, None, Goals(variant='base_previews')).config()
    assert on_base['sample_model_path'] == '' and (on_base['sample_steps'], on_base['sample_cfg']) == (20, 4.5)
    big = recommend(knowledge, model.id, None, Goals(variant='anima_29b')).config()
    assert big['model_path'] == 'Gazingstars123/Anima-2.9B' and big['sample_model_path'] == ''
    assert (big['sample_steps'], big['sample_cfg']) == (20, 4.5)


def test_ostris_mgit():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import ARCH_NAMES, KEYS, MODEL_PRESETS
    knowledge = load()
    model = knowledge.models['ostris_mgit']
    assert 'ostris_mgit' in ARCH_NAMES and MODEL_PRESETS[model.model_preset] == model.model_path
    assert not validate(knowledge, set(KEYS))
    config = recommend(knowledge, model.id, None, Goals()).config()
    assert config['model_arch'] == 'ostris_mgit' and config['model_path'] == 'ostris/ostris_mgit_preview'
    assert (config['optimizer'], config['learning_rate'], config['lora_rank'], config['lora_alpha']) == ('adamw8bit', 1e-4, 16, 16.0)
    assert config['timestep_sampling'] == 'reference' and config['isolation'] is False
    assert (config['sample_steps'], config['sample_cfg']) == (30, 3.5)
    assert (config['probe_steps'], config['probe_cfg']) == (30, 3.5)
    assert config['turbo_lora'] == '' and config['training_adapter'] == ''


def test_wan22_5b():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import KEYS
    knowledge = load()
    model = knowledge.models['wan22_5b']
    assert model.kind == 'video' and model.model_preset == 'Wan 2.2 TI2V-5B'
    assert not validate(knowledge, set(KEYS))
    rec = recommend(knowledge, model.id, None, Goals())
    config = rec.config()
    assert config['model_arch'] == model.id
    assert config['model_path'] == 'Wan-AI/Wan2.2-TI2V-5B-Diffusers'
    assert (config['lora_rank'], config['lora_alpha'], config['learning_rate']) == (32, 32.0, 1e-4)
    assert config['optimizer'] == 'adamw8bit' and config['timestep_sampling'] == 'reference'
    assert config['resolutions'] == [0.4096] and config['train_frames'] == 1  # photos as one-frame videos
    assert config['sample_frames'] == 49 and config['training_adapter'] == ''
    assert all(rec.choices[key].confidence == 'GUESS' for key in
               ('lora_rank', 'lora_alpha', 'learning_rate', 'optimizer', 'timestep_sampling', 'resolutions', 'train_frames'))
    assert all(fact['confidence'] != 'MEAS' for fact in model.facts)


def test_ltx2():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import ARCH_NAMES, KEYS
    knowledge = load()
    model = knowledge.models['ltx2']
    assert model.kind == 'video' and model.model_preset == 'LTX-2.3'
    errors = validate(knowledge, set(KEYS))
    if 'ltx2' in ARCH_NAMES:
        assert not errors
    else:
        assert errors == ['ltx2: unknown arch id']
    rec = recommend(knowledge, model.id, None, Goals())
    config = rec.config()
    assert config['model_arch'] == model.id
    assert config['model_path'] == 'Lightricks/LTX-2.3'
    assert (config['lora_rank'], config['lora_alpha'], config['learning_rate']) == (32, 32.0, 1e-4)
    assert config['optimizer'] == 'adamw8bit' and config['timestep_sampling'] == 'reference'
    assert config['resolutions'] == [0.25] and config['train_frames'] == 1
    assert config['sample_frames'] == 49 and config['training_adapter'] == ''
    assert config['region_weights'] is False
    assert config['turbo_lora'] == 'auto'
    assert (config['sample_steps'], config['sample_cfg']) == (8, 1.0)
    assert (config['probe_steps'], config['probe_cfg']) == (8, 1.0)
    assert all(rec.choices[key].confidence == 'DOC' for key in ('lora_rank', 'learning_rate', 'timestep_sampling', 'region_weights'))
    assert all(rec.choices[key].confidence == 'GUESS' for key in ('lora_alpha', 'optimizer', 'resolutions', 'train_frames'))
    assert all(fact['confidence'] != 'MEAS' for fact in model.facts)
    assert all(choice.confidence != 'MEAS' for choice in rec.choices.values())


def test_ltx25():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import ARCH_NAMES, KEYS
    knowledge = load()
    model = knowledge.models['ltx25']
    assert model.kind == 'video' and model.model_preset == 'LTX-2.5'
    errors = validate(knowledge, set(KEYS))
    if 'ltx25' in ARCH_NAMES:
        assert not errors
    else:
        assert errors == ['ltx25: unknown arch id']
    rec = recommend(knowledge, model.id, None, Goals())
    config = rec.config()
    assert config['model_arch'] == model.id
    assert config['model_path'] == 'Lightricks/LTX-2.5-Diffusers'
    assert config['model_source'] == 'hf'
    assert (config['lora_rank'], config['lora_alpha'], config['learning_rate']) == (32, 32.0, 1e-4)
    assert config['optimizer'] == 'adamw8bit' and config['timestep_sampling'] == 'reference'
    assert config['resolutions'] == [0.25] and config['train_frames'] == 1
    assert config['sample_frames'] == 49 and config['training_adapter'] == ''
    assert config['region_weights'] is False
    assert config['turbo_lora'] == 'auto'
    assert (config['sample_steps'], config['sample_cfg']) == (8, 1.0)
    assert (config['probe_steps'], config['probe_cfg']) == (8, 1.0)
    assert all(rec.choices[key].confidence == 'DOC' for key in ('model_source', 'lora_rank', 'learning_rate', 'timestep_sampling', 'region_weights'))
    assert all(rec.choices[key].confidence == 'GUESS' for key in ('lora_alpha', 'optimizer', 'resolutions', 'train_frames'))
    assert all(fact['confidence'] != 'MEAS' for fact in model.facts)
    assert all(choice.confidence != 'MEAS' for choice in rec.choices.values())


def test_wan22_14b():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import ARCH_NAMES, KEYS
    knowledge = load()
    model = knowledge.models['wan22_14b']
    assert model.kind == 'video' and model.model_preset == 'Wan 2.2 T2V-A14B'
    assert 'wan22_14b' in ARCH_NAMES
    assert not validate(knowledge, set(KEYS))
    rec = recommend(knowledge, model.id, None, Goals())
    config = rec.config()
    assert config['model_arch'] == model.id
    assert config['model_path'] == 'Wan-AI/Wan2.2-T2V-A14B-Diffusers'
    assert (config['lora_rank'], config['lora_alpha'], config['learning_rate']) == (32, 32.0, 1e-4)
    assert config['optimizer'] == 'adamw8bit' and 'timestep_sampling' not in config
    assert config['wan_experts'] == 'both' and config['expert_switch_every'] == 10
    assert config['resolutions'] == [0.25] and config['train_frames'] == 1
    assert config['sample_frames'] == 33 and config['training_adapter'] == ''
    assert config['region_weights'] is False and config['lora_ema'] == 0.0
    assert config['turbo_lora'] == 'auto' and config['turbo_lora_2'] == 'auto'
    assert (config['sample_steps'], config['sample_cfg']) == (4, 1.0)
    assert (config['probe_steps'], config['probe_cfg']) == (4, 1.0)
    assert all(rec.choices[key].confidence == 'DOC' for key in ('lora_rank', 'lora_alpha', 'learning_rate', 'wan_experts', 'expert_switch_every', 'region_weights', 'lora_ema', 'turbo_lora', 'turbo_lora_2'))
    assert all(rec.choices[key].confidence == 'GUESS' for key in ('optimizer', 'train_frames'))
    assert 'timestep_sampling' not in rec.choices and 'Keel' in rec.choices['optimizer'].why
    assert all(fact['confidence'] != 'MEAS' for fact in model.facts)
    assert all(choice.confidence != 'MEAS' for choice in rec.choices.values())


def test_wan22_14b_i2v():
    from rulz_optimizer.knowledge import load, validate
    from rulz_optimizer.trainer_keys import ARCH_NAMES, KEYS
    knowledge = load()
    model = knowledge.models['wan22_14b_i2v']
    assert model.kind == 'video' and model.model_preset == 'Wan 2.2 I2V-A14B'
    assert 'wan22_14b_i2v' in ARCH_NAMES
    assert not validate(knowledge, set(KEYS))
    rec = recommend(knowledge, model.id, None, Goals())
    config = rec.config()
    assert config['model_arch'] == model.id
    assert config['model_path'] == 'Wan-AI/Wan2.2-I2V-A14B-Diffusers'
    assert (config['lora_rank'], config['lora_alpha'], config['learning_rate']) == (32, 32.0, 1e-4)
    assert config['optimizer'] == 'adamw8bit' and 'timestep_sampling' not in config
    assert config['wan_experts'] == 'both' and config['expert_switch_every'] == 10
    assert config['resolutions'] == [0.25] and config['train_frames'] == 1
    assert config['sample_frames'] == 33 and config['training_adapter'] == ''
    assert config['region_weights'] is False and config['lora_ema'] == 0.0
    assert config['turbo_lora'] == 'auto' and config['turbo_lora_2'] == 'auto'
    assert (config['sample_steps'], config['sample_cfg']) == (4, 1.0)
    assert (config['probe_steps'], config['probe_cfg']) == (4, 1.0)
    assert all(rec.choices[key].confidence == 'DOC' for key in ('lora_rank', 'lora_alpha', 'learning_rate', 'wan_experts', 'expert_switch_every', 'region_weights', 'lora_ema', 'turbo_lora', 'turbo_lora_2'))
    assert all(rec.choices[key].confidence == 'GUESS' for key in ('optimizer', 'train_frames'))
    assert 'timestep_sampling' not in rec.choices and 'Keel' in rec.choices['optimizer'].why
    assert all(fact['confidence'] != 'MEAS' for fact in model.facts)
    assert all(choice.confidence != 'MEAS' for choice in rec.choices.values())


def test_minimax_h3_clips(dataset):
    from pathlib import Path
    from rulz_optimizer.knowledge import load
    knowledge = load()
    stills = scan([dataset])
    mixed = scan([dataset])
    mixed.videos = [Path('clip.mp4')]

    def clip_settings(data, vram=None):
        config = recommend(knowledge, 'minimax_h3', data, Goals(vram_gb=vram)).config()
        return config.get('train_frames', 1), config.get('video_resolution')

    assert clip_settings(stills)[0] == 1  # no clips in the set: stills only
    assert clip_settings(mixed) == (73, 512)
    assert clip_settings(mixed, 32) == (73, 512)
    assert clip_settings(mixed, 24) == (39, 384)
    for frames in (73, 39):
        assert frames % 17 == 5  # a length H3 takes as it is


def test_variant(knowledge):
    rec = recommend(knowledge, 'minimax_h3', None, Goals(variant='ref2va'))
    assert rec.config()['model_path'].endswith('#ref2va')
    assert rec.config()['lora_rank'] == 8


@pytest.mark.parametrize('condition', [
    {'images_min': 1}, {'images_max': 1}, {'videos_min': 0}, {'videos_max': 0},
    {'goal': ['balanced']}, {'focus': 'face_body'}, {'vram_min_gb': 12}, {'vram_max_gb': 12},
    {'target': 'local'}, {'has_captions': True}, {'variant': ['test']},
    {'median_mp_min': 0.001}, {'median_mp_max': 0.002},
])
def test_conditions(dataset, condition):
    assert _matches(condition, scan([dataset]), Goals(vram_gb=12, variant='test'))


@pytest.mark.parametrize('op,value,expected', [('mul', 2, 20), ('add', 2, 12), ('min', 2, 2), ('max', 12, 12)])
def test_operations(op, value, expected):
    assert apply_operation(10, value, op) == expected


def test_steps_and_base(knowledge, dataset, tmp_path):
    data = scan([dataset])
    spec = knowledge.models['krea2'].steps
    spec.update(epochs=1025, min=1000, max=4000, round_to=50)
    base = tmp_path / 'base.yaml'
    base.write_text('model_path: custom\nblock_swap: 3\nlora_rank: 99\n', encoding='utf-8')
    rec = recommend(knowledge, 'krea2', data, Goals(base_config=base))
    assert rec.steps == 1050 and rec.config()['model_path'] == 'custom'
    assert rec.config()['block_swap'] == 3 and rec.config()['lora_rank'] == 8
    spec['epochs'] = 9000
    assert recommend(knowledge, 'krea2', data, Goals()).steps == 4000
    spec['epochs'] = 2
    assert recommend(knowledge, 'krea2', data, Goals()).steps == 1000
    assert rec.config()['probe_every'] and rec.config()['face_refs'] and rec.config()['body_refs']


def test_ideogram46_character_recipe_follows_the_trainers_wizard():
    """Ideogram 4.6 (knowledge 2026-12-19): RulZ AI Trainer 4.147.0's character set-up from the community's runs."""
    from rulz_optimizer.knowledge import load
    knowledge = load()
    model = knowledge.models['ideogram46']
    assert model.model_path == 'ideogram-ai/Ideogram-4.6-dev'
    config = recommend(knowledge, 'ideogram46', None, Goals(vram_gb=24)).config()
    assert config['model_arch'] == 'ideogram46'
    assert (config['lora_rank'], config['lora_alpha']) == (128, 128.0)
    assert (config['optimizer'], config['learning_rate']) == ('adamw', 1e-5)
    assert config['resolutions'] == [1.0] and config['timestep_sampling'] == 'reference'
    assert (config['sample_steps'], config['sample_cfg']) == (12, 1.0)
    small = recommend(knowledge, 'ideogram46', None, Goals(vram_gb=16)).config()
    assert small['optimizer'] == 'adamw8bit' and small['learning_rate'] == 1e-5
