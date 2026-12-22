"""Second audit 2026-12, Recommend tab and dataset scan (findings ui-recommend-1 to 13).

The page tests drive the real page through NiceGUI's user simulation as in test_audit_2026_12_ui.py (no browser, no
trainer, no GPU).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml
from nicegui import ui
from PIL import Image

from rulz_optimizer import bridge, dataset_scan, estimate as est, export, recommend, runs, settings
from rulz_optimizer.ui import recommend_page
from test_audit_2026_12_ui import (env, recommend_ready, settle, wait_for, with_trainer)  # noqa: F401 (env is a fixture)
from test_wave_c_ui import Slow, history, past
from test_wave_d_ui import FakeRun, dialog_boxes, export_file, open_race, pick_model, recommend_klein


def photo(path, size=(64, 80), color='red', caption=None):
    Image.new('RGB', size, color).save(path)
    if caption is not None:
        path.with_suffix('.txt').write_text(caption, encoding='utf-8')
    return path


async def recommend_again(h):
    old = h.state.rec
    h.click(h.button('Recommend settings', 'recommend'))
    await wait_for(lambda: h.state.rec is not None and h.state.rec is not old, what='the new recommendation')
    await settle(0.1)


async def save(h, name):
    h.click(h.button('Save YAML', 'recommend'))
    await wait_for(lambda: export_file(h, name).exists(), what=f'{name}.yaml')
    await wait_for(lambda: h.button('Save YAML', 'recommend').enabled, what='the end of the export')


def trigger_field(h):
    return h.field('Trigger word', ui.input, 'recommend')


def job_field(h):
    return h.field('Job name', ui.input, 'recommend')


def names_the_wrong_trigger(texts):
    return [t for t in texts if 'trigger appears' in t]


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-1, 12: the job name and the export result follow the recommendation
# ---------------------------------------------------------------------------------------------------------------------

def test_1_auto_job_name_follows_the_model_and_the_first_config_survives(env):
    async def scenario(h):
        await pick_model(h, 'krea2')
        await recommend_ready(h)
        assert job_field(h).value == 'myphotos_krea2'
        await save(h, 'myphotos_krea2')
        before = export_file(h, 'myphotos_krea2').read_text(encoding='utf-8')
        await pick_model(h, 'flux2_klein')
        await recommend_again(h)
        assert job_field(h).value == 'myphotos_flux2_klein'
        await save(h, 'myphotos_flux2_klein')
        assert export_file(h, 'myphotos_krea2').read_text(encoding='utf-8') == before
        trigger_field(h).set_value('zoe')
        await recommend_again(h)
        assert job_field(h).value == 'zoe_flux2_klein'
    env(scenario)


def test_1_a_typed_job_name_stays_but_another_models_file_is_not_replaced_silently(env):
    async def scenario(h):
        await pick_model(h, 'krea2')
        await recommend_ready(h)
        job_field(h).set_value('mine')
        await save(h, 'mine')
        before = export_file(h, 'mine').read_text(encoding='utf-8')
        await pick_model(h, 'flux2_klein')
        await recommend_again(h)
        assert job_field(h).value == 'mine'
        h.click(h.button('Save YAML', 'recommend'))
        await wait_for(lambda: h.open_dialogs() or export_file(h, 'mine').read_text(encoding='utf-8') != before,
                       what='the question')
        h.click(h.dialog_button('Cancel'))
        await settle(0.1)
        assert export_file(h, 'mine').read_text(encoding='utf-8') == before
    env(scenario)


def test_12_the_old_export_result_goes_with_a_new_recommendation(env):
    async def scenario(h):
        await pick_model(h, 'krea2')
        await recommend_ready(h)
        await save(h, 'myphotos_krea2')
        await wait_for(lambda: any('myphotos_krea2.yaml' in t for t in h.labels('recommend')), what='the result')
        await pick_model(h, 'flux2_klein')
        await recommend_again(h)
        assert not any('myphotos_krea2.yaml' in t for t in h.labels('recommend'))
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-2, 7, 9, 10: the scan reads what the trainer reads
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('codec', ['utf-8', 'utf-8-sig', 'utf-16', 'utf-32', 'cp1252'])
def test_2_captions_are_read_in_every_encoding_the_trainer_reads(tmp_path, codec):
    photo(tmp_path / 'a.png')
    (tmp_path / 'a.txt').write_bytes('ohwx, a caf\u00e9'.encode(codec))
    sc = dataset_scan.scan([tmp_path], 'ohwx')
    assert sc.images[0].caption == 'ohwx, a caf\u00e9'
    assert sc.trigger_found == 'ohwx'


def test_2_a_caption_file_with_only_a_byte_order_mark_is_no_caption(tmp_path):
    photo(tmp_path / 'a.png')
    (tmp_path / 'a.txt').write_bytes(b'\xef\xbb\xbf')
    assert dataset_scan.scan([tmp_path]).captioned == 0


def test_7_every_file_type_the_trainer_trains_is_counted(tmp_path):
    for name in ('a.avi', 'b.m4v', 'c.mp4'):
        (tmp_path / name).write_bytes(b'x')
    expected = 0
    if '.avif' in Image.registered_extensions():
        photo(tmp_path / 'd.avif')
        (tmp_path / 'broken.avif').write_bytes((tmp_path / 'd.avif').read_bytes()[:-40])  # must not stop the scan
        expected = 1
    sc = dataset_scan.scan([tmp_path])
    assert len(sc.videos) == 3
    assert sc.image_count == expected


def test_7_a_decoder_runtime_error_does_not_stop_the_scan(tmp_path, monkeypatch):
    good, bad = photo(tmp_path / 'a.png'), photo(tmp_path / 'b.png')
    real = Image.open

    def broken(path, *args, **kwargs):
        if Path(path) == bad:
            raise RuntimeError('Failed to decode image')
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Image, 'open', broken)
    assert [i.path for i in dataset_scan.scan([tmp_path]).images] == [good]


def no_captions_fires(knowledge_model, sc):
    from rulz_optimizer.ui import common
    knowledge, _ = common.get_knowledge()
    rec = recommend.recommend(knowledge, knowledge_model, sc, recommend.Goals(trigger='ohwx'))
    (rule,) = [r for r in knowledge.models[knowledge_model].adjust if r.id == 'no_captions']
    return rule.note in rec.notes


def test_9_captioned_clips_count_as_captioned(tmp_path):
    for i in range(3):
        (tmp_path / f'{i}.mp4').write_bytes(b'x')
    assert not dataset_scan.scan([tmp_path]).has_captions
    assert no_captions_fires('minimax_h3', dataset_scan.scan([tmp_path]))
    for i in range(3):
        (tmp_path / f'{i}.txt').write_text('ohwx, walking', encoding='utf-8')
    sc = dataset_scan.scan([tmp_path])
    assert sc.has_captions
    assert not no_captions_fires('minimax_h3', sc)


@pytest.mark.parametrize('model, reads_json', [('ideogram4', True), ('fibo2', True), ('krea2', False)])
def test_9_json_captions_count_for_the_models_that_read_them(tmp_path, model, reads_json):
    for i, color in enumerate(('red', 'green', 'blue')):
        photo(tmp_path / f'{i}.png', color=color)
        (tmp_path / f'{i}.json').write_text('{"high_level_description": "ohwx"}', encoding='utf-8')
    sc = dataset_scan.scan([tmp_path])
    from rulz_optimizer.ui import common
    if not any(r.id == 'no_captions' for r in common.get_knowledge()[0].models[model].adjust):
        pytest.skip(f'{model} has no caption rule')
    assert no_captions_fires(model, sc) is not reads_json


def test_10_a_sideways_phone_photo_is_portrait_and_matches_its_upright_copy(tmp_path):
    upright = Image.new('L', (800, 1200))
    upright.paste(255, (0, 0, 800, 300))
    exif = Image.Exif()
    exif[0x0112] = 6  # stored turned: show it rotated 90 degrees clockwise
    upright.transpose(Image.Transpose.ROTATE_90).save(tmp_path / 'phone.jpg', exif=exif)
    upright.save(tmp_path / 'resaved.jpg')
    sc = dataset_scan.scan([tmp_path])
    assert {(i.width, i.height) for i in sc.images} == {(800, 1200)}
    assert sc.aspect_buckets == {'portrait': 2}
    assert len(sc.duplicates) == 1


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-5, 6, 11: the trigger word
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('trigger, warns', [('ohwx woman', False), ('OHWX', False), ('ohwx.', False), ('zoe woman', True)])
def test_6_only_a_different_trigger_is_reported(tmp_path, knowledge, trigger, warns):
    for i, color in enumerate(('red', 'green', 'blue')):
        photo(tmp_path / f'{i}.png', color=color, caption='ohwx woman, standing')
    sc = dataset_scan.scan([tmp_path], trigger)
    model = next(iter(knowledge.models))
    rec = recommend.recommend(knowledge, model, sc, recommend.Goals(trigger=trigger))
    assert len(names_the_wrong_trigger(sc.warnings + rec.warnings)) == warns


def test_5_a_corrected_trigger_ends_the_warning(env):
    async def scenario(h):
        ds = h.tmp / 'photos_jane'
        ds.mkdir()
        photo(ds / 'one.png', caption='ohwx, portrait')
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: names_the_wrong_trigger(h.labels('recommend')), what='the warning')
        await settle(0.1)
        assert len(names_the_wrong_trigger(h.labels('recommend'))) == 1
        trigger_field(h).set_value('ohwx')
        await wait_for(lambda: not names_the_wrong_trigger(h.labels('recommend')), what='no warning')
        await recommend_again(h)
        assert not names_the_wrong_trigger(h.state.rec.warnings + h.labels('recommend'))
    env(scenario)


def test_11_a_trigger_changed_after_the_scan_is_remembered(env):
    async def scenario(h):
        await recommend_ready(h)
        trigger_field(h).set_value('ohwx')
        await recommend_again(h)
        settings.reset()  # a restart: read from the file again
        assert settings.get().last['trigger'] == 'ohwx'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-3: the dialog stays when the run history arrives
# ---------------------------------------------------------------------------------------------------------------------

def test_3_the_race_dialog_survives_the_run_history(env):
    with_trainer(env, env.tmp)
    slow = Slow()
    env.monkeypatch.setattr(bridge, 'history_runs', slow)

    async def scenario(h):
        await pick_model(h)
        slow.answers = [history(h, past('a', 70, job='elena_a'))]
        await recommend_ready(h)
        await open_race(h)
        dialog_boxes(h)['lr2e-5'].set_value(False)
        slow.gate.set()
        await wait_for(lambda: recommend_page.READING_LINE not in h.labels('recommend'), what='the history')
        await settle(0.2)
        assert h.open_dialogs(), 'the dialog is still open'
        assert dialog_boxes(h)['lr2e-5'].value is False
        await wait_for(lambda: h.dialog_button('Save race config').enabled, what='the new plan')
        h.click(h.dialog_button('Save race config'))
        name = 'myphotos_flux2_klein_race_learning_rate'
        await wait_for(lambda: export_file(h, name).exists(), what='the race config')
        rows = [r['name'] for r in export.load_trainer_config(export_file(h, name))['race_configs']]
        assert 'lr2e-5' not in rows and len(rows) > 1
        await wait_for(lambda: any('Saved ' in n for n in h.notices()), what='the notice')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-4: folders edited after the scan
# ---------------------------------------------------------------------------------------------------------------------

def test_4_no_recommendation_for_folders_that_were_not_scanned(env):
    async def scenario(h):
        ds = await recommend_ready(h)
        rec, folders = h.state.rec, h.field('Dataset folders', ui.textarea, 'recommend')
        other = h.tmp / 'photos_zoe'
        other.mkdir()
        photo(other / 'z.png')
        for text in (str(other), '', f'{ds}\n{other}'):
            folders.set_value(text)
            h.click(h.button('Recommend settings', 'recommend'))
            await settle(0.2)
            assert h.state.rec is rec, f'recommended for {text!r}'
        folders.set_value(f'"{ds}"\n\n')  # the same folder, written another way
        await recommend_again(h)
        folders.set_value(str(other))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.folders == [other], what='the scan')
        await wait_for(lambda: h.button('Recommend settings', 'recommend').enabled, what='the button')
        await recommend_again(h)
        assert [d['path'] for d in h.state.rec.config()['datasets']] == [str(other)]
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-8: the estimate compares the sizes that are trained
# ---------------------------------------------------------------------------------------------------------------------

def timed_run(root, name, seconds, **config):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump({'job_name': name, **config}), encoding='utf-8')
    clock = {'v': 1, 'rows': [[0, 0, 0.0], [100, 90, 100.0 * seconds]], 'every': 1, 'partial': False, 'shared': False}
    (folder / 'status.json').write_text(json.dumps({'clock': clock}), encoding='utf-8')


def test_8_the_estimate_uses_only_runs_of_the_same_training_size(env):
    root = env.tmp / 'earlier'
    env.monkeypatch.setattr(runs, 'default_roots', lambda trainer: [root])
    seen = []
    real = est.estimate
    env.monkeypatch.setattr(est, 'estimate', lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])

    async def scenario(h):
        await recommend_ready(h)
        cfg = h.state.rec.config()
        same = dict(model_arch=h.state.model_id, resolution=1024, batch_size=cfg.get('batch_size', 1))
        timed_run(root, 'small', 1.0, **same, resolutions=[0.1])
        seen.clear()
        await recommend_again(h)
        await wait_for(lambda: seen, what='the estimate')
        assert seen[0].runs_used == 1 and not seen[0].matched, 'another size is only a rough match'
        timed_run(root, 'equal', 3.0, **same, resolutions=list(reversed(cfg['resolutions'])))
        seen.clear()
        await recommend_again(h)
        await wait_for(lambda: seen, what='the estimate')
        assert seen[0].matched and seen[0].runs_used == 1
        assert seen[0].seconds == pytest.approx(3.0 * h.state.rec.steps)
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-recommend-13: a wrong-typed value in the base config
# ---------------------------------------------------------------------------------------------------------------------

def test_13_the_dataset_check_runs_with_a_broken_base_config(env):
    with_trainer(env, env.tmp)
    fake = FakeRun()
    fake.gate.set()
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        base = h.tmp / 'base.yaml'
        base.write_text('model_arch: flux2_klein\nblock_swap: auto\n', encoding='utf-8')
        next(e for e in h.els(ui.input, None, 'recommend') if 'Base config' in e.props.get('label', '')).set_value(str(base))
        await recommend_klein(h)
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in h.labels('recommend'), what='no check yet')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.calls, what='the check')
        assert fake.calls[0][1] == h.state.rec.choices['resolutions'].value
        assert any('block_swap' in w for w in h.state.rec.warnings)
        await save(h, 'myphotos_flux2_klein')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# review of the fixes
# ---------------------------------------------------------------------------------------------------------------------

def test_a_trigger_with_a_comma_is_compared_as_the_captions_are():
    assert dataset_scan.trigger_warning('ohwx', 'ohwx,woman') is None
    assert dataset_scan.trigger_warning('other', 'ohwx,woman')


def test_the_ai_context_counts_the_captions_the_model_reads(tmp_path):
    from rulz_optimizer import advisor
    from rulz_optimizer.knowledge import load
    photo(tmp_path / 'a.png')
    (tmp_path / 'a.json').write_text('{"caption": "x"}', encoding='utf-8')
    sc = dataset_scan.scan([tmp_path], 'ohwx')
    assert 'has captions: True' in advisor.build_context(load(), 'ideogram4', scan=sc)
    assert 'has captions: False' in advisor.build_context(load(), 'krea2', scan=sc)


def test_the_scan_panel_counts_captioned_clips(env):
    async def scenario(h):
        folder = env.tmp / 'clips'
        folder.mkdir()
        for name in ('a', 'b'):
            (folder / f'{name}.mp4').write_bytes(b'x')
        (folder / 'a.txt').write_text('ohwx, walks', encoding='utf-8')
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(folder))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: '1/2' in h.labels('recommend'), what='the captioned clips')
    env(scenario)
