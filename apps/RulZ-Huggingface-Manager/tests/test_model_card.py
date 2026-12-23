"""Tests for the RulZ AI Trainer model card upload helpers (hub.find_model_card / read_card_manifest /
card_upload_pairs). Pure file-system tests: no network, no UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import hub  # noqa: E402

LORA = 'my_run_002000.safetensors'
UPLOAD = ['README.md', 'my_lora.safetensors', 'images/sample_01.png', 'images/sample_02.png']
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def make_job(tmp_path: Path, upload=None, **manifest_over) -> Path:
    job = tmp_path / 'job'
    card = job / 'card'
    (card / 'images').mkdir(parents=True)
    (job / LORA).write_bytes(b'lora')
    for rel in UPLOAD:
        # sample images start like a real PNG: a file that does not is warned about (it cannot be checked)
        (card / rel).write_bytes(PNG_SIGNATURE if rel.endswith('.png') else b'x')
    (card / 'civitai.txt').write_text('fields', encoding='utf-8')
    manifest = {'format': 'rulz-model-card', 'version': 1, 'source_lora': LORA,
                'upload': UPLOAD if upload is None else upload, 'written': '2026-12-02T00:00:00Z',
                'trainer_version': '4.31.0'}
    manifest.update(manifest_over)
    (card / 'card.json').write_text(json.dumps(manifest), encoding='utf-8')
    return job


def card_of(job: Path) -> Path:
    return (job / 'card').resolve()


# ---------------------------------------------------------------- detection

def test_detects_card_folder(tmp_path):
    job = make_job(tmp_path)
    assert hub.find_model_card([job / 'card']) == card_of(job)


def test_detects_lora_next_to_card(tmp_path):
    job = make_job(tmp_path)
    assert hub.find_model_card([job / LORA]) == card_of(job)


def test_lora_with_other_source_is_not_a_card(tmp_path):
    job = make_job(tmp_path, source_lora='another.safetensors')
    assert hub.find_model_card([job / LORA]) is None


def test_other_file_in_job_is_not_a_card(tmp_path):
    job = make_job(tmp_path)
    (job / 'notes.txt').write_text('x', encoding='utf-8')
    assert hub.find_model_card([job / 'notes.txt']) is None


def test_detects_file_inside_card(tmp_path):
    job = make_job(tmp_path)
    assert hub.find_model_card([job / 'card' / 'README.md']) == card_of(job)
    assert hub.find_model_card([job / 'card' / 'images' / 'sample_01.png']) == card_of(job)
    assert hub.find_model_card([job / 'card' / 'card.json']) == card_of(job)


def test_several_files_of_one_card(tmp_path):
    job = make_job(tmp_path)
    assert hub.find_model_card([job / LORA, job / 'card' / 'README.md']) == card_of(job)


def test_mixed_pick_is_not_a_card(tmp_path):
    job = make_job(tmp_path)
    other = tmp_path / 'other.txt'
    other.write_text('x', encoding='utf-8')
    assert hub.find_model_card([job / 'card', other]) is None
    assert hub.find_model_card([other, job / LORA]) is None


def test_two_cards_is_not_one_card(tmp_path):
    a = make_job(tmp_path / 'a')
    b = make_job(tmp_path / 'b')
    assert hub.find_model_card([a / 'card', b / 'card']) is None


def test_plain_folder_and_empty_pick(tmp_path):
    (tmp_path / 'stuff').mkdir()
    assert hub.find_model_card([tmp_path / 'stuff']) is None
    assert hub.find_model_card([]) is None


def test_card_folder_without_manifest_is_not_detected(tmp_path):
    (tmp_path / 'card').mkdir()
    (tmp_path / 'card' / 'README.md').write_text('x', encoding='utf-8')
    assert hub.find_model_card([tmp_path / 'card']) is None


def test_unreadable_manifest_next_to_lora_is_not_detected(tmp_path):
    job = make_job(tmp_path)
    (job / 'card' / 'card.json').write_text('{not json', encoding='utf-8')
    assert hub.find_model_card([job / LORA]) is None


# ---------------------------------------------------------------- manifest refusals

def test_valid_manifest(tmp_path):
    job = make_job(tmp_path)
    assert hub.read_card_manifest(job / 'card')['upload'] == UPLOAD


def test_missing_manifest(tmp_path):
    job = make_job(tmp_path)
    (job / 'card' / 'card.json').unlink()
    with pytest.raises(ValueError, match='card.json'):
        hub.read_card_manifest(job / 'card')


def test_unreadable_manifest(tmp_path):
    job = make_job(tmp_path)
    (job / 'card' / 'card.json').write_text('{oops', encoding='utf-8')
    with pytest.raises(ValueError, match='card.json'):
        hub.read_card_manifest(job / 'card')


def test_manifest_not_an_object(tmp_path):
    job = make_job(tmp_path)
    (job / 'card' / 'card.json').write_text('[1]', encoding='utf-8')
    with pytest.raises(ValueError):
        hub.read_card_manifest(job / 'card')


def test_wrong_format(tmp_path):
    job = make_job(tmp_path, format='something-else')
    with pytest.raises(ValueError, match='format'):
        hub.read_card_manifest(job / 'card')


@pytest.mark.parametrize('version', [2, 0, '1', None, True])
def test_wrong_version(tmp_path, version):
    job = make_job(tmp_path, version=version)
    with pytest.raises(ValueError, match='version'):
        hub.read_card_manifest(job / 'card')


@pytest.mark.parametrize('bad', ['/etc/passwd', 'C:/x.txt', 'C:\\x.txt', '\\\\server\\share\\x', '../x.txt',
                                 'images/../../x.txt', 'images\\sample_01.png', './README.md', 'images//a.png',
                                 'images/', ''])
def test_bad_paths(tmp_path, bad):
    job = make_job(tmp_path, upload=['README.md', bad])
    with pytest.raises(ValueError):
        hub.read_card_manifest(job / 'card')


def test_listed_file_missing(tmp_path):
    job = make_job(tmp_path, upload=[*UPLOAD, 'images/sample_99.png'])
    with pytest.raises(ValueError, match='sample_99'):
        hub.read_card_manifest(job / 'card')


def test_empty_or_bad_upload_list(tmp_path):
    for n, bad in enumerate(([], 'README.md', None, [1])):
        job = make_job(tmp_path / str(n))
        card_json = job / 'card' / 'card.json'
        data = json.loads(card_json.read_text(encoding='utf-8'))
        data['upload'] = bad
        card_json.write_text(json.dumps(data), encoding='utf-8')
        with pytest.raises(ValueError):
            hub.read_card_manifest(job / 'card')


def test_symlink_outside_card_refused(tmp_path):
    job = make_job(tmp_path)
    secret = tmp_path / 'secret.txt'
    secret.write_text('secret', encoding='utf-8')
    link = job / 'card' / 'images' / 'sample_03.png'
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks are not available here')
    # an allowed name, so the outside-the-card check (not the name check) is what refuses it
    job2 = make_job(tmp_path / 'j2', upload=[*UPLOAD, 'images/sample_03.png'])
    try:
        (job2 / 'card' / 'images' / 'sample_03.png').symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks are not available here')
    with pytest.raises(ValueError, match='outside'):
        hub.read_card_manifest(job2 / 'card')


# ---------------------------------------------------------------- pairs

def test_pairs_go_to_repo_root(tmp_path):
    job = make_job(tmp_path)
    manifest = hub.read_card_manifest(job / 'card')
    pairs = hub.card_upload_pairs(job / 'card', manifest)
    assert [d for _, d in pairs] == UPLOAD
    for local, dest in pairs:
        assert local == job / 'card' / Path(*dest.split('/'))
        assert local.is_file()


@pytest.mark.parametrize('extra', ['civitai.txt', 'card.json', 'notes.txt', 'images/photo.jpg',
                                   'images/sample_1.png', 'images/sub/sample_01.png', 'other.safetensors.bak',
                                   'docs/README.md', 'readme.md'])
def test_manifest_lists_only_allowed_files(tmp_path, extra):
    job = make_job(tmp_path, upload=[*UPLOAD, extra])
    (job / 'card' / Path(*extra.split('/'))).parent.mkdir(parents=True, exist_ok=True)
    if extra != 'card.json':
        (job / 'card' / Path(*extra.split('/'))).write_bytes(b'x')
    with pytest.raises(ValueError, match='may contain'):
        hub.read_card_manifest(job / 'card')


def test_exactly_one_safetensors(tmp_path):
    job = make_job(tmp_path, upload=['README.md', 'images/sample_01.png'])
    with pytest.raises(ValueError, match='safetensors'):
        hub.read_card_manifest(job / 'card')
    two = make_job(tmp_path / 't', upload=[*UPLOAD, 'second.safetensors'])
    (two / 'card' / 'second.safetensors').write_bytes(b'x')
    with pytest.raises(ValueError, match='safetensors'):
        hub.read_card_manifest(two / 'card')


def test_sample_numbers_of_three_digits_are_fine(tmp_path):
    job = make_job(tmp_path, upload=[*UPLOAD, 'images/sample_100.png'])
    (job / 'card' / 'images' / 'sample_100.png').write_bytes(b'x')
    assert 'images/sample_100.png' in hub.read_card_manifest(job / 'card')['upload']


def test_pairs_never_include_civitai_or_card_json(tmp_path):
    job = make_job(tmp_path)
    manifest = {'upload': [*UPLOAD, 'civitai.txt', 'card.json']}  # a hand-made manifest, not a validated one
    dests = [d for _, d in hub.card_upload_pairs(job / 'card', manifest)]
    assert 'civitai.txt' not in dests and 'card.json' not in dests
    assert dests == UPLOAD


def test_pairs_drop_duplicates(tmp_path):
    job = make_job(tmp_path, upload=[*UPLOAD, 'README.md'])
    manifest = hub.read_card_manifest(job / 'card')
    assert [d for _, d in hub.card_upload_pairs(job / 'card', manifest)] == UPLOAD


# ---------------------------------------------------------------- content warnings

def png_bytes(*chunks: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, 'big') + kind + data + b'\0\0\0\0'  # CRC is not checked
    body = b''.join(chunk(k, d) for k, d in [(b'IHDR', b'\0' * 13), *[(c, b'k\0v') for c in chunks],
                                             (b'IDAT', b'\0'), (b'IEND', b'')])
    return b'\x89PNG\r\n\x1a\n' + body


def warnings_for(tmp_path, readme: str, png: bytes | None = None) -> list[str]:
    job = make_job(tmp_path)
    (job / 'card' / 'README.md').write_text(readme, encoding='utf-8')
    if png is not None:
        (job / 'card' / 'images' / 'sample_01.png').write_bytes(png)
    manifest = hub.read_card_manifest(job / 'card')
    return hub.card_warnings(job / 'card', manifest)


def test_clean_card_has_no_warnings(tmp_path):
    readme = '# Style LoRA\n\nSee https://huggingface.co/home/x and ![a](images/sample_01.png). 50/50 mix, a:b.\n'
    assert warnings_for(tmp_path, readme, png_bytes()) == []


@pytest.mark.parametrize('text', [
    r'trained in C:\Users\bob\run', 'at D:/data/set', r'share \\server\x', 'in /home/bob/run', 'at /Users/bob/x',
    'on /mnt/c/data', 'in /root/run', 'mail me: bob@example.com', 'token hf_abcdefghijklmnop1234',
    'https://x.co/file?token=hf_abcdefghijklmnop1234',
])
def test_readme_private_details_warn(tmp_path, text):
    found = warnings_for(tmp_path, f'# Card\n\n{text}\n')
    assert len(found) == 1 and found[0].startswith('README.md contains')
    assert 'hf_abcdefghijklmnop1234' not in found[0]


@pytest.mark.parametrize('chunk', [b'tEXt', b'iTXt', b'zTXt', b'eXIf'])
def test_png_metadata_warns(tmp_path, chunk):
    found = warnings_for(tmp_path, '# Card\n', png_bytes(chunk))
    assert len(found) == 1 and 'images/sample_01.png' in found[0] and chunk.decode() in found[0]


def test_non_png_image_does_not_crash(tmp_path):
    # 1.8.1: it no longer passes silently; its metadata cannot be checked, so the card says so
    assert hub.png_metadata_chunks(tmp_path / 'missing.png') == []
    found = warnings_for(tmp_path, '# Card\n', b'not a png')
    assert found == ['images/sample_01.png is not a real PNG file, so its hidden metadata could not be checked.']


# A README written by RulZ AI Trainer's own card writer (4.75.1): nothing in it may read as a private path.
TRAINER_README = '''---
tags:
- lora
- rulz-ai-trainer
- z-image
- text-to-image
pipeline_tag: text-to-image
base_model: Tongyi-MAI/Z-Image
base_model_relation: adapter
instance_prompt: ohwx
widget:
- text: ohwx
  output:
    url: images/sample_01.png
- text: ohwx
  output:
    url: images/sample_02.png
---

# Z-Image LoRA

A test card for the audit.

Base model: [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (Z-Image)

## Trigger word

`ohwx`

## How to use

- ComfyUI: put `z-image-lora.safetensors` in `models/loras`, add a LoRA loader node after the base model, and set \
the strength (1.0 is a good start).
- diffusers: `pipe.load_lora_weights("<this repo>", weight_name="z-image-lora.safetensors")`, then generate as you \
do with the base model.

Licence: follows the base model's licence.

## Training settings

| Setting | Value |
| --- | --- |
| Network | LoKr |
| Rank / factor | 16 |
| Alpha | 16 |
| Optimizer | adamw |
| Learning rate | 0.0001 |
| Scheduler | cosine |
| Steps (this file) | 1000 |
| Max steps | 3000 |
| Batch size | 1 |
| Resolution | (768, 768) |
| Seed | 42 |
| Weight average (EMA) | 0.98 |

## Likeness scores

Measured at step 1000 (the step of this file).

| Score | Value |
| --- | --- |
| face | 0.41 |
| body | 0.3 |
| combined | 0.36 |
| face_norm | 55 |

## Samples

![sample 1](images/sample_01.png)
![sample 2](images/sample_02.png)

Trained with RulZ AI Trainer 4.75.1.
'''


def test_trainer_written_readme_has_no_warnings(tmp_path):
    assert warnings_for(tmp_path, TRAINER_README, png_bytes()) == []


@pytest.mark.parametrize('url', ['https://huggingface.co/u/n/resolve/main/data/x.png',
                                 'https://huggingface.co/org/my-repo-/data/x.png'])
def test_hub_url_with_a_data_folder_does_not_warn(tmp_path, url):
    readme = f'# Card\n\n![x]({url})\n'
    assert warnings_for(tmp_path, readme) == []


@pytest.mark.parametrize('text', ['in /workspace/job/x', 'from /data/sets/y', 'at /tmp/run/a', '/srv/x/y',
                                  'on /Volumes/disk/a', 'see /content/drive/a', 'in /users/alice/run',
                                  'on /VOLUMES/x/y'])
def test_server_folder_paths_warn(tmp_path, text):
    found = warnings_for(tmp_path, f'# Card\n\n{text}\n')
    assert len(found) == 1 and 'folder path' in found[0]


# ---------------------------------------------------------------- unticked card folder

def test_normal_upload_of_card_folder_leaves_out_card_json_and_civitai(tmp_path):
    job = make_job(tmp_path)
    pairs = hub.local_items_to_uploads([job / 'card'], 'models')
    kept, dropped = hub.drop_card_helpers(pairs)
    dests = [d for _, d in kept]
    assert sorted(dropped) == ['models/card/card.json', 'models/card/civitai.txt']
    assert not any(d.endswith(('card.json', 'civitai.txt')) for d in dests)
    assert 'models/card/README.md' in dests and len(dests) == len(UPLOAD)


def test_drop_card_helpers_leaves_other_picks_alone(tmp_path):
    job = make_job(tmp_path)
    pairs = hub.local_items_to_uploads([job / LORA], '')
    assert hub.drop_card_helpers(pairs) == (pairs, [])
