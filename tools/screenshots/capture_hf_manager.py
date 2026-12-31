"""Runs RulZ Huggingface Manager on a made-up account, for the catalog screenshots.

Nothing reaches huggingface.co. Who the token belongs to, the namespace listing, repo summaries, branches, commit
history and the file listings are replaced with a fictional account ("demo-user", organization "demo-lab") and
its repos. Settings go to a fresh folder (--data, with a fake token), and HF_TOKEN and the hf CLI login are hidden,
so no real token or account is ever read.

    <venv>\\python.exe -B capture_hf_manager.py --app <suite>\\apps\\RulZ-Huggingface-Manager --data R:\\hf-data --port 8799

--choose-look starts as a first run (the "Choose your look" dialog shows); --light starts in the light look.
--new-look starts in the new look with a made-up upload running (nothing is uploaded).
The venv needs the app's requirements (nicegui, huggingface_hub). Stop it with Ctrl+C or taskkill.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

NOW = datetime.now(timezone.utc)
GB = 1024 ** 3
MB = 1024 ** 2
KB = 1024


def ago(**kw) -> datetime:
    return NOW - timedelta(**kw)


# kind, id, visibility, updated, size, downloads, likes, files
REPOS = [
    ('model', 'demo-user/watercolor-sdxl-lora', 'public', ago(hours=3), int(1.71 * GB), 1840, 42, None),
    ('model', 'demo-user/tiny-chat-3b-gguf', 'public', ago(days=2), int(9.84 * GB), 12503, 118, None),
    ('model', 'demo-user/ink-sketch-lora-v2', 'private', ago(days=5), int(436 * MB), None, None, None),
    ('model', 'demo-lab/caption-vlm-7b', 'private', ago(days=9), int(15.2 * GB), None, None, None),
    ('model', 'demo-user/pixel-art-lora', 'public', ago(days=31), int(218 * MB), 655, 17, None),
    ('dataset', 'demo-user/landscape-captions-10k', 'public', ago(days=1), int(2.37 * GB), 930, 21, None),
    ('dataset', 'demo-user/watercolor-training-set', 'private', ago(days=4), int(812 * MB), None, None, None),
    ('dataset', 'demo-lab/chat-eval-prompts', 'public', ago(days=18), int(36 * MB), 411, 8, None),
    ('space', 'demo-user/caption-playground', 'public', ago(days=6), int(4 * MB), None, 64, None),
    ('space', 'demo-user/lora-gallery', 'private', ago(days=22), int(2 * MB), None, 3, None),
    ('bucket', 'demo-user/training-runs', 'private', ago(hours=20), int(48.6 * GB), None, None, 1284),
    ('bucket', 'demo-lab/shared-checkpoints', 'private', ago(days=12), int(121.4 * GB), None, None, 312),
]

# folder -> [(name, is_dir, size, modified, storage)]   storage: '' | 'lfs' | 'xet'
MODEL_FILES = {
    '': [
        ('checkpoints', True, None, None, ''),
        ('samples', True, None, None, ''),
        ('.gitattributes', False, 1_570, ago(days=40), ''),
        ('README.md', False, 4_812, ago(hours=3), ''),
        ('training_config.yaml', False, 2_104, ago(days=2), ''),
        ('watercolor_sdxl_lora.safetensors', False, int(228.5 * MB), ago(hours=3), 'xet'),
        ('watercolor_sdxl_lora_r16.safetensors', False, int(114.3 * MB), ago(days=2), 'xet'),
        ('preview.png', False, int(1.9 * MB), ago(hours=3), 'xet'),
        ('trigger_words.txt', False, 64, ago(days=2), ''),
    ],
    'checkpoints': [
        ('step_01000.safetensors', False, int(228.5 * MB), ago(days=3), 'xet'),
        ('step_02000.safetensors', False, int(228.5 * MB), ago(days=3), 'xet'),
        ('step_03000.safetensors', False, int(228.5 * MB), ago(days=2), 'xet'),
        ('step_04000.safetensors', False, int(228.5 * MB), ago(days=2), 'xet'),
    ],
    'samples': [(f'sample_{i:02d}.png', False, int((1.2 + i / 10) * MB), ago(days=2), 'lfs') for i in range(1, 9)],
}

README = """---
license: openrail++
base_model: stabilityai/stable-diffusion-xl-base-1.0
tags: [lora, watercolor]
---

# Watercolor SDXL LoRA

Soft watercolor washes with visible paper texture. Trigger word: `wtrclr`.

| Setting | Value |
| --- | --- |
| Rank | 32 |
| Steps | 4000 |
| Images | 120 |
"""


def install_demo(hub) -> None:
    """Replace everything in hub that talks to the Hub with the demo account."""
    ident = hub.Identity(name='demo-user', fullname='Demo User', orgs=['demo-lab'], token_name='rulz-manager',
                         token_role='write', auth_type='access_token')
    hub.whoami = lambda force=False: ident
    hub.token_source = lambda: 'app'
    hub.external_token = lambda: None

    def list_namespace(namespace, kinds=hub.KINDS):
        return [hub.RepoRow(k, i, v, u, s, d, li, f) for k, i, v, u, s, d, li, f in REPOS
                if i.split('/')[0] == namespace and k in kinds]
    hub.list_namespace = list_namespace

    def repo_summary(kind, repo_id):
        row = next((r for r in REPOS if r[0] == kind and r[1] == repo_id), None)
        if not row:
            raise hub.hf_errors.RepositoryNotFoundError('not found', response=None)
        k, i, v, u, s, d, li, f = row
        out = {'private': v == 'private', 'size': s, 'updated': u}
        if kind == 'bucket':
            return {**out, 'files': f, 'created': u}
        return {**out, 'likes': li, 'downloads': d, 'sha': '3f9c2a7e', 'gated': None}
    hub.repo_summary = repo_summary

    class DemoFS(hub.RepoFS):
        def list_dir(self, folder, expand=False):
            entries = []
            for name, is_dir, size, modified, storage in MODEL_FILES.get(folder.strip('/'), []):
                entries.append(hub.Entry(hub.join(folder, name), is_dir, size, modified, lfs=storage == 'lfs',
                                         xet_hash='demo' if storage == 'xet' else None, raw=object()))
            return entries

        def last_commit_dates(self, folder, limit=hub.DATES_LIMIT, should_stop=None):
            return {e.path: e.modified for e in self.list_dir(folder) if e.modified}

        def list_files(self, folder=''):
            return [e for e in self.list_dir(folder) if not e.is_dir]

        def existing(self, paths):
            return set()

        def branches(self):
            return ['main', 'experiment-r16']

        def history(self, limit=200):
            titles = ['Upload watercolor_sdxl_lora.safetensors', 'Add samples', 'Update README.md',
                      'Upload checkpoints', 'Add training config', 'Initial commit']
            return [{'id': f'{n:x}' * 40, 'short': (f'{n:x}' * 8)[:8], 'title': t, 'authors': 'demo-user',
                     'date': ago(hours=3 + 30 * n)} for n, t in enumerate(titles, start=1)][:limit]

        def read_bytes(self, path):
            return README.encode() if path.lower().endswith('.md') else b'{}'

    hub.open_fs = lambda kind, repo_id, revision=None: DemoFS(kind, repo_id, revision)


DEMO_CONN = {'host': '203.0.113.24', 'port': 41022, 'user': 'root', 'route': 'direct', 'instance_id': 61204417,
             'label': 'trainer-5090'}  # 203.0.113.0/24 is a documentation-only address range
GiB = 1024 ** 3
NOW_TS = NOW.timestamp()
REMOTE_TREE = {
    '/workspace': (['ComfyUI', 'RulzTrainer', 'datasets', 'models'],
                   [('provision.log', 48_210), ('requirements.txt', 1_204)]),
    '/workspace/models': (['tiny-chat-3b-gguf'], [('watercolor_sdxl_lora.safetensors', int(228.5 * MB))]),
}
REMOTE_JOBS = [
    {'id': '20261113-1412-a1', 'title': 'demo-user/tiny-chat-3b-gguf', 'state': 'running', 'dest': '/workspace/models/tiny-chat-3b-gguf',
     'mode': 'repo', 'files_done': 3, 'files_total': 7, 'bytes_total': int(9.84 * GB), 'bytes_done': int(5.1 * GB),
     'speed': 412 * MB, 'started': NOW_TS - 14},
    {'id': '20261113-1405-b7', 'title': 'demo-user/watercolor-sdxl-lora: watercolor_sdxl_lora.safetensors', 'state': 'done',
     'dest': '/workspace/ComfyUI/models/loras', 'mode': 'files', 'files_done': 1, 'files_total': 1,
     'bytes_total': int(228.5 * MB), 'bytes_done': int(228.5 * MB), 'started': NOW_TS - 420, 'finished': NOW_TS - 418},
]


def install_vast_demo(vast) -> None:
    """A made-up attached vast.ai instance: nothing reaches vast.ai and no ssh is run."""
    vast.api_key = lambda: 'demo'
    vast.key_source = lambda: 'saved in this app'
    route = [{'route': 'direct', 'host': DEMO_CONN['host'], 'port': DEMO_CONN['port']}]
    vast.list_instances = lambda: [
        vast.Instance(61204417, 'trainer-5090', 'running', 'RTX 5090', 1, 0.90, 200.0, 'vastai/pytorch', route),
        vast.Instance(61207733, 'comfy-4090', 'running', 'RTX 4090', 1, 0.45, 120.0, 'vastai/comfy', route),
    ]
    vast.reachable = lambda conn: True
    vast.reconnect = lambda conn: conn

    def call(self, cmd, timeout=90, **args):
        disk = {'free': int(136 * GiB), 'total': int(200 * GiB)}
        if cmd == 'info':
            return {'hostname': 'C.61204417', 'home': '/root', 'python': '/venv/main/bin/python',
                    'python_version': '3.12.3', 'gpus': ['NVIDIA GeForce RTX 5090, 32607 MiB'], 'workspace': disk,
                    'home_disk': disk, 'hf_home': ['/workspace/.hf_home'],
                    'suggestions': [{'label': 'ComfyUI loras', 'path': '/workspace/ComfyUI/models/loras', 'kind': 'comfy'},
                                    {'label': 'ComfyUI checkpoints', 'path': '/workspace/ComfyUI/models/checkpoints', 'kind': 'comfy'},
                                    {'label': 'ComfyUI models', 'path': '/workspace/ComfyUI/models', 'kind': 'comfy'},
                                    {'label': 'workspace', 'path': '/workspace', 'kind': 'folder'}],
                    'running': 1}
        if cmd == 'ls':
            path = (args.get('path') or '/workspace').rstrip('/') or '/'
            dirs, files = REMOTE_TREE.get(path, ([], []))
            return {'path': path, 'parent': path.rsplit('/', 1)[0] or '/', 'exists': True,
                    'dirs': [{'name': d, 'mtime': NOW_TS - 3600} for d in dirs],
                    'files': [{'name': n, 'size': s, 'mtime': NOW_TS - 7200} for n, s in files], 'more': False, **disk}
        if cmd == 'df':
            return {'path': args.get('path') or '/workspace', 'exists': True, **disk}
        if cmd == 'jobs':
            return {'jobs': REMOTE_JOBS}
        return {}
    vast.Remote.call = call


def install_demo_upload(manager) -> None:
    """A made-up upload that stays at 38 percent, for the Activity card of the new look. Nothing is sent."""
    from nicegui import app

    def work(job):
        job.set(progress=0.38, message='1.4 GB of 3.7 GB', detail='watercolor_sdxl_lora.safetensors')
        time.sleep(3600)

    app.on_startup(lambda: manager.submit('Uploading 2 files to demo-user/watercolor-sdxl-lora', work, icon='upload'))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--app', required=True, help='The RulZ-Huggingface-Manager folder')
    p.add_argument('--data', required=True, help='Fresh folder for settings (and NiceGUI storage)')
    p.add_argument('--port', type=int, default=8799)
    p.add_argument('--light', action='store_true')
    p.add_argument('--choose-look', action='store_true')
    p.add_argument('--new-look', action='store_true')
    a = p.parse_args()

    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    for var in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_TOKEN_PATH'):
        os.environ.pop(var, None)
    os.environ['HF_HOME'] = str(data / 'hf-home')  # no hf CLI login here
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['RULZ_HF_CONFIG_DIR'] = str(data / 'config')
    (data / 'config').mkdir(exist_ok=True)
    (data / 'config' / 'settings.json').write_text(json.dumps({
        'token': 'hf_demoTokenForScreenshotsOnly0000000',
        'download_dir': r'R:\Downloads\HuggingFace',
        'dark_mode': 'light' if a.light else 'dark',
        'look_chosen': not a.choose_look,
        'ui': 'new' if a.new_look else 'old',
        'alerts': False,
        'keep_awake': False,
        'favorites': [{'kind': 'model', 'id': 'demo-user/watercolor-sdxl-lora'},
                      {'kind': 'bucket', 'id': 'demo-user/training-runs'}],
        'recent': [{'kind': 'dataset', 'id': 'demo-user/landscape-captions-10k'},
                   {'kind': 'model', 'id': 'demo-user/tiny-chat-3b-gguf'}],
        'vast_conn': DEMO_CONN,
    }, indent=2), encoding='utf-8')
    os.chdir(data)  # NiceGUI keeps its .nicegui storage folder in the working directory

    sys.path.insert(0, str(Path(a.app).resolve()))
    from rulz_hf_manager import hub, main as app_main, vast

    install_demo(hub)
    install_vast_demo(vast)
    if a.new_look:
        # one space less, so that the whole table fits the 1280x800 picture
        REPOS[:] = [r for r in REPOS if r[1] != 'demo-user/lora-gallery']
        from rulz_hf_manager.jobs import manager
        from rulz_hf_manager.ui.new import frame
        frame.download_space = lambda: (int(1.3 * 1024 * GiB), int(1.8 * 1024 * GiB))  # not this PC's drive
        install_demo_upload(manager)
    app_main.main(['--port', str(a.port), '--no-browser'])


if __name__ == '__main__':
    main()
