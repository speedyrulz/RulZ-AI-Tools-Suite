"""0.40.1 fixes: false "memorized", the empty GPU memory warning, the variant remembered per model, and Ask AI without
folder paths and names."""
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui

from rulz_optimizer import advisor, diagnose, recommend, settings
from rulz_optimizer.dataset_scan import DatasetScan
from rulz_optimizer.knowledge import load
from rulz_optimizer.runs import ProbePoint, load_run
from rulz_optimizer.ui import common
from test_audit_2026_12_ui import env, recommend_ready, settle, wait_for  # noqa: F401 (env is a fixture)
from test_wave_d_ui import pick_model

FIXTURE = Path(__file__).parent / 'fixtures' / 'run'


# ---------------------------------------------------------------------------------------------------------------------
# memorized
# ---------------------------------------------------------------------------------------------------------------------

def probe_run(config=None, **values):
    run = load_run(FIXTURE)
    run.config.update(config or {})
    base = replace(run.probes[0], copy=None, face_over=None, body_over=None, copy_baseline=None)
    run.probes = [replace(base, **{'step': 100, **values})]
    return run


def memorized(run):
    return next((f for f in diagnose.detect(run) if f.symptom == 'memorized'), None)


def test_copy_baseline_is_read(tmp_path):
    (tmp_path / 'config.yaml').write_text('job_name: j\n', encoding='utf-8')
    (tmp_path / 'likeness.jsonl').write_text(json.dumps({'step': 10, 'copy': 0.7, 'copy_baseline': 0.65}) + '\n',
                                             encoding='utf-8')
    point = load_run(tmp_path).probes[0]
    assert point.copy_baseline == 0.65
    assert memorized(load_run(tmp_path)) is None


@pytest.mark.parametrize('config,values,found', [
    ({}, {'copy': 0.6}, True),
    ({}, {'copy': 0.59}, False),
    ({}, {'copy': 0.7, 'copy_baseline': 0.65}, False),
    ({}, {'copy': 0.76, 'copy_baseline': 0.65}, True),
    ({'copy_max': 0.8}, {'copy': 0.75}, False),
    ({'copy_max': 0.8}, {'copy': 0.81}, True),
    ({'copy_max': 0.3}, {'copy': 0.5}, False),  # never below the app's own floor
    ({'copy_max': True}, {'copy': 0.65}, True),  # no number
    ({'copy_max': 'x'}, {'copy': 0.65}, True),
    ({}, {'copy': 0.9, 'step': 0}, False),
    ({}, {'face_over': 1.5, 'step': 0}, False),
    ({}, {'body_over': 1.5}, True),
])
def test_memorized_limit(config, values, found):
    assert (memorized(probe_run(config, **values)) is not None) is found


def test_memorized_names_score_and_limit():
    finding = memorized(probe_run(copy=0.82, copy_baseline=0.65))
    assert '0.82' in finding.detail and '0.75' in finding.detail and 'step 100' in finding.detail
    assert '1.50' in memorized(probe_run(face_over=1.5)).detail


# ---------------------------------------------------------------------------------------------------------------------
# GPU memory
# ---------------------------------------------------------------------------------------------------------------------

def test_empty_gpu_memory_is_said():
    k = load()
    warn = recommend.NO_VRAM_WARNING
    assert warn in recommend.recommend(k, 'flux2_klein', None, recommend.Goals()).warnings
    assert warn not in recommend.recommend(k, 'flux2_klein', None, recommend.Goals(vram_gb=24)).warnings
    # also on a model without memory rules: the resolution goes by it
    assert warn in recommend.recommend(k, 'anima', None, recommend.Goals()).warnings


@pytest.mark.parametrize('target,buttons', [('local', 2), ('vast', 1)])
def test_gpu_warning_has_a_detect_button_once(env, target, buttons):
    env.monkeypatch.setattr(common, 'detect_vram_gb', lambda: 16.0)
    settings.get().last['target'] = target

    async def scenario(h):
        await pick_model(h, 'flux2_klein')
        await recommend_ready(h)
        assert h.labels('recommend').count(recommend.NO_VRAM_WARNING) == 1
        found = h.els(ui.button, lambda e: e.text == 'Detect', 'recommend')
        assert len(found) == buttons
        if target == 'local':
            h.click(found[-1])
            vram = h.field('GPU memory (GB)', ui.number, 'recommend')
            await wait_for(lambda: vram.value == 16.0, what='the detected memory')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# variant
# ---------------------------------------------------------------------------------------------------------------------

def two_variant_models():
    models = [m for m in load().models.values() if len(m.variants) > 1]
    return models[0]


def test_variants_setting_keeps_strings_only(env):
    path = settings.settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'last': {'variants': {'a': 'x', 'b': 3, 'c': None}}}), encoding='utf-8')
    settings.reset()
    assert settings.get().last['variants'] == {'a': 'x'}
    path.write_text(json.dumps({'last': {'variants': ['x']}}), encoding='utf-8')
    settings.reset()
    assert 'variants' not in settings.get().last


def test_variant_is_remembered_per_model(env):
    model = two_variant_models()
    first, second = model.variants[0]['id'], model.variants[1]['id']
    other = 'krea2' if model.id != 'krea2' else 'flux2_klein'

    async def scenario(h):
        await pick_model(h, model.id)
        select = h.field('Variant', ui.select, 'recommend')
        assert select.value == first
        select.set_value(second)
        assert settings.get().last['variants'][model.id] == second
        await pick_model(h, other)
        await pick_model(h, model.id)
        await settle(0.1)
        assert select.value == second
        assert json.loads(settings.settings_path().read_text(encoding='utf-8'))['last']['variants'][model.id] == second
    env(scenario)


def test_a_remembered_variant_that_is_gone_falls_back_to_the_first(env):
    model = two_variant_models()
    settings.get().last.update({'model': model.id, 'variants': {model.id: 'gone'}})

    async def scenario(h):
        assert h.field('Variant', ui.select, 'recommend').value == model.variants[0]['id']
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Ask AI
# ---------------------------------------------------------------------------------------------------------------------

def dataset(tmp_path, name='Jane_Doe'):
    folder = tmp_path / name
    folder.mkdir()
    return DatasetScan([folder], [], [], 0, 0.0, 0, {}, [], [], 'jane_doe',
                       [f'{folder / "Jane 1.png"}: cannot identify image file', f'{folder}: [WinError 3]'])


@pytest.mark.parametrize('trigger', [None, 'ohwx'])
def test_context_has_no_name_and_no_folder(tmp_path, trigger):
    k = load()
    scan = dataset(tmp_path)
    goals = recommend.Goals(trigger=trigger, vram_gb=24)
    rec = recommend.recommend(k, 'krea2', scan, goals)
    rec.choices['learning_rate'] = NS(value=1e-4, why='From your run jane_doe_krea2 (marked good).', confidence=None,
                                      sources=[], origin='your_run', run_job='jane_doe_krea2')
    run = load_run(FIXTURE)
    run.job = 'Jane-Doe_krea2_v2'
    run.config.update(trigger_word=trigger or 'janedoe', datasets=[{'path': '/data/people/Jane_Doe', 'repeats': 1}])
    findings = [NS(severity='warn', symptom='memorized', detail='/data/people/Jane_Doe/jane.png copied by jane doe')]
    text = advisor.build_context(k, 'krea2', scan=scan, rec=rec, run=run, findings=findings,
                                 question='Is Jane ok?')
    body, question = text.split('## Question')
    assert 'jane' not in body.lower()
    assert str(tmp_path) not in body and '/data/people' not in body
    assert 'ohwx' not in body
    assert question.strip() == 'Is Jane ok?'
    assert '<trigger> stands for' in body
    assert "| face_refs | ['(local folder)'] |" in body and '(local folder)' in body.split('| datasets |')[1].split('|')[0]
    assert 'your run <trigger>_krea2' in body and '- job: <trigger>_krea2_v2' in body
    assert 'portrait photo of <trigger>' in body
    assert 'krea/Krea-2' in body  # model ids stay


def test_local_model_paths_become_a_file_name_and_common_words_stay():
    k = load()
    rec = recommend.recommend(k, 'krea2', None, recommend.Goals(trigger='woman'))
    rec.choices['model_path'] = NS(value='D:\\models\\mine.safetensors', why='', confidence='DOC', sources=[],
                                   origin='base_config')
    text = advisor.build_context(k, 'krea2', rec=rec)
    assert '| model_path | mine.safetensors |' in text and 'models' not in text.split('| model_path |')[1].split('|')[0]
    # the knowledge part is what it is without any user data
    def knowledge_part(context):
        return context.split('\n## Model')[1].split('\n## Recommendation')[0].split('\n## Question')[0].strip()
    assert knowledge_part(text) == knowledge_part(advisor.build_context(k, 'krea2'))


def test_a_generic_folder_name_takes_the_parents(tmp_path):
    scan = DatasetScan([Path('/srv/Jane Doe/10_images')], [], [], 0, 0.0, 0, {}, [], [], None,
                       ['/srv/Jane Doe/10_images/a.png: bad', 'jane: broken'])
    text = advisor.build_context(None, 'krea2', scan=scan)
    assert 'jane' not in text.lower() and 'a.png: bad' in text and 'Dataset' in text


@pytest.mark.parametrize('folder', ['D:\\x\\Zelda\\train\\images', 'D:\\x\\Zelda\\v2', '/data/zelda/1024px', '/data/Zelda/outdoors'])
def test_the_name_is_found_above_folders_that_name_nobody(folder):
    scan = DatasetScan([folder], [], [], 0, 0.0, 0, {}, [], [], None, ['zelda_001.png: cannot read'])
    run = load_run(FIXTURE)
    run.job = 'zelda_v1'
    run.config.update(trigger_word='sks', datasets=[])
    assert 'zelda' not in advisor.build_context(None, 'krea2', scan=scan, run=run).lower()


def test_advice_and_model_ids_keep_their_words(tmp_path):
    folder = tmp_path / 'Krea Noise Rate'
    folder.mkdir()
    scan = DatasetScan([folder], [], [], 0, 0.0, 0, {}, [], [], 'learning', [])
    k = load()
    rec = recommend.recommend(k, 'krea2', scan, recommend.Goals(vram_gb=24))
    rec.choices['vae_file'] = NS(value='models/jane/v.safetensors', why='', confidence='DOC', sources=[], origin='base_config')
    text = advisor.build_context(k, 'krea2', rec=rec, scan=scan)
    assert '| model_path | krea/Krea-2-Raw |' in text and '| vae_file | v.safetensors |' in text and 'jane' not in text.lower()
    for choice in rec.choices.values():
        assert (choice.why or '').replace('|', '/').replace('\n', ' ') in text
