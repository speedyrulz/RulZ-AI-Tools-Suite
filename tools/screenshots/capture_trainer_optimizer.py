"""Runs RulZ AI Trainer Optimizer on made-up data, for the README and catalog screenshots.

Everything it shows is made in --data (a new folder): drawn pictures with captions, made-up finished runs, a clean
copy of apps/RulzTrainer from git (no venv, outputs or configs), settings, an empty vast.ai home and an empty user
profile (USERPROFILE, APPDATA), so no real settings, runs or folders are read. The AI programs are not looked for (a
made-up path is shown) and the trainer's WebUI port is not asked. Nothing is queued, trained or sent.

    <venv>\\python.exe -B capture_trainer_optimizer.py --data R:\\optimizer\\demo --port 8741 [--new-look]

--new-look starts in the new look with a second, Z-Image, demo set. The venv needs the app's requirements (nicegui,
pyyaml, pillow). Stop it with Ctrl+C or taskkill, then drive the page with cdp_capture.mjs
(trainer-optimizer.plan.json, trainer-optimizer-new-look.plan.json).
The old-look plan types R:\\optimizer\\demo\\output on the Runs tab: use that --data for it.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE.parents[1]
APP = SUITE / 'apps' / 'RulZ-AI-Trainer-Optimizer'

CAPTIONS = ['a wide view of the hills in the morning, {t} walking along the path, soft light',
            '{t} standing by the water at sunset, seen from a distance, warm colors in the sky',
            'a photo of {t} on a ridge above the valley, clouds behind, late afternoon',
            '{t} sitting near the trees in a blue jacket, calm evening, gentle haze',
            'full body shot of {t} on an empty road, mountains far away, clear air',
            'close view of {t} under a pale sky, the horizon low, muted colors']


def make_dataset(folder: Path, count: int, trigger: str) -> None:
    """Drawings of shapes that differ enough for the duplicate check, each with a caption."""
    for i in range(count):
        image = folder / f'photo_{i + 1:03d}.png'
        draw_sample(image, 1000 + i, (1024, 1024))
        image.with_suffix('.txt').write_text(CAPTIONS[i % len(CAPTIONS)].format(t=trigger) + '\n', encoding='utf-8')


def draw_sample(path: Path, seed: int, size: tuple[int, int] = (512, 660)) -> None:
    """A flat drawing of shapes, standing in for a sample or probe render."""
    import random

    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    def color():
        return tuple(rng.randrange(40, 230) for _ in range(3))
    width, height = size
    image = Image.new('RGB', size, color())
    draw = ImageDraw.Draw(image)
    for i in range(9):
        x, y = rng.randrange(-60, width - 90), rng.randrange(-60, height - 100)
        box = (x, y, x + rng.randrange(width // 7, width // 2), y + rng.randrange(height // 11, height // 2))
        (draw.ellipse if i % 2 else draw.rectangle)(box, fill=color())
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def make_run(folder: Path, job: str, arch: str) -> None:
    """A finished run: likeness rises to step 1750 and eases off, with samples, probe images and a best LoRA."""
    folder.mkdir(parents=True, exist_ok=True)
    face = [65.4, 69.2, 71.8, 73.7, 75.0, 75.9, 76.5, 76.8, 76.6, 76.4, 76.1, 75.8]
    body = [45.0, 49.8, 53.1, 55.3, 56.8, 57.8, 57.8, 57.2, 56.4, 55.5, 54.5, 53.5]
    combined = [55.2, 59.5, 62.4, 64.5, 65.9, 66.8, 67.2, 67.0, 66.5, 65.9, 65.3, 64.6]
    rows, log = [], []
    for n, (f, b, c) in enumerate(zip(face, body, combined), start=1):
        step = n * 250
        rows.append(json.dumps({'step': step, 'face_norm_ema': f, 'body_norm_ema': b, 'combined_norm_ema': c,
                                'scale': {'face': 1, 'body': 1}, 'best_step': min(step, 1750)}))
        log.append(f'step {step}/3000 loss {0.42 - n * 0.018:.4f} avg 0.3000 lr 1.0e-04')
        for i in range(3):
            draw_sample(folder / 'samples' / f'step{step:06d}_{i}.png', step * 10 + i)
    for i, kind in enumerate(('face', 'body')):
        draw_sample(folder / 'probes' / f'step001750_{kind}_0.png', 40 + i)
    (folder / 'config.yaml').write_text(f'job_name: {job}\nmodel_arch: {arch}\nsteps: 3000\nlearning_rate: 0.0001\n'
                                        'rank: 32\nbatch_size: 1\nlikeness_every: 250\n', encoding='utf-8')
    (folder / 'likeness.jsonl').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    (folder / 'train.log').write_text('\n'.join(log) + '\n', encoding='utf-8')
    (folder / 'status.json').write_text(json.dumps({'done': True, 'stage': 'finished', 'step': 3000, 'total': 3000,
                                                    'likeness': {'best_step': 1750}}), encoding='utf-8')
    header = json.dumps({'__metadata__': {'ss_steps': '1750'}}).encode()
    (folder / f'{job}_best.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header)


def keep_drive_letter(drive: str) -> None:
    """The app shows resolved paths, and resolving a subst drive gives the folder behind it (with the Windows user
    name): map that folder back to the drive letter."""
    original = os.path.realpath
    behind = original(drive).rstrip('\\')
    if behind.lower() == drive.rstrip('\\').lower():
        return

    def realpath(path, *, strict=False):
        real = original(path, strict=strict)
        if real.lower().startswith(behind.lower()):
            return drive + real[len(behind):].lstrip('\\')
        return real

    os.path.realpath = realpath


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='A new folder for everything the app reads and writes')
    p.add_argument('--port', type=int, default=8741)
    p.add_argument('--new-look', action='store_true')
    a = p.parse_args()

    data = Path(a.data)
    keep_drive_letter(data.anchor)
    data.mkdir(parents=True)  # must be new, so that nothing from an earlier run shows
    suite = data / 'suite'
    archive = subprocess.run(['git', '-C', str(SUITE), 'archive', 'HEAD', 'apps/RulzTrainer'], check=True,
                             capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(suite, filter='data')
    trainer = suite / 'apps' / 'RulzTrainer'

    output = data / 'output'
    if a.new_look:
        trigger, model, count = 'demoperson', 'zimage', 24
        runs = [output / 'demoperson_v2', output / 'demoperson_v1']
        for folder in runs:
            make_run(folder, folder.name, 'krea2')
    else:
        trigger, model, count = 'mycharacter', 'krea2', 18
        runs = []
        make_run(output / 'mycharacter_krea2', 'mycharacter_krea2', 'krea2')
    photos = data / 'photos'
    make_dataset(photos, count, trigger)

    home = data / 'home'
    for var, folder in (('USERPROFILE', home), ('HOME', home), ('APPDATA', home / 'AppData' / 'Roaming'),
                        ('LOCALAPPDATA', home / 'AppData' / 'Local'), ('RULZ_VAST_HOME', data / 'vast-home'),
                        ('RULZ_OPT_CONFIG_DIR', data / 'config')):
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(folder)
    config = {'trainer_dir': str(trainer), 'advisor': 'claude', 'dark_mode': 'dark', 'look_chosen': True,
              'run_roots': [str(output)], 'port': a.port,
              'last': {'model': model, 'folders': [str(photos)], 'trigger': trigger, 'goal': 'likeness',
                       'target': 'local', 'vram_gb': 16 if a.new_look else 24}}
    if a.new_look:
        config.update(ui='new', recent_runs=[str(r) for r in reversed(runs)])
    (data / 'config' / 'settings.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    os.chdir(data)  # NiceGUI keeps its .nicegui storage folder in the working directory

    sys.path.insert(0, str(APP))
    from rulz_optimizer import advisor, bridge, main as app_main

    found = {name: None for name in advisor.PROVIDERS}
    found['claude'] = Path(r'C:\Users\you\AppData\Roaming\npm\claude.CMD')  # a made-up path, as on any PC
    advisor.available = lambda: dict(found)
    bridge.webui_running = lambda port=bridge.WEBUI_PORT: False  # never ask what listens on this PC
    app_main.main(['--port', str(a.port), '--no-browser'])


if __name__ == '__main__':
    main()
