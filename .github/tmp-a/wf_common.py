"""a made-up ComfyUI folder with custom node packs, as a stand-in for a real install (16 packs, about 1,600 .py files)"""
import random, subprocess, sys
from pathlib import Path
def use(root):
    import atexit, os, shutil, tempfile
    os.environ['WF2BUCKET_CACHE'] = cache = tempfile.mkdtemp(prefix='wfcache-', dir=Path(__file__).resolve().parent)
    atexit.register(shutil.rmtree, cache, True)
    app = Path(root).resolve() / 'apps' / 'RulZ-Workflow-to-Bucket-Helper'
    sys.path.insert(0, str(app))
    import wf2bucket
    assert Path(wf2bucket.__file__).resolve().is_relative_to(app)
CLASS = '''
class {c}:
    @classmethod
    def INPUT_TYPES(s):
        return {{"required": {{"image": ("IMAGE",), "strength": ("FLOAT", {{"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}}),
                 "mode": (["a", "b", "c"], {{"default": "a"}}), "seed": ("INT", {{"default": 0, "min": 0, "max": 2 ** 64 - 1}})}}}}
    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "run"
    CATEGORY = "pack/{c}"

    def run(self, image, strength, mode, seed):
        out = []
        for i, frame in enumerate(image):
            x = frame * strength + (i % 3) - seed / 2 ** 64
            if mode == "a" and x.mean() > 0.5:
                out.append(x.clamp(0.0, 1.0).permute(2, 0, 1)[None])
            elif mode == "b":
                out.append((x - x.min()) / (x.max() - x.min() + 1e-6))
            else:
                out.append(self.other(x, [k ** 2 for k in range(4)], key=lambda t: t[0]))
        return (out, None)

    def other(self, x, values, key=None):
        best = sorted(((v, i) for i, v in enumerate(values)), key=key)
        return x * best[0][0] + sum(v for v, _ in best)
'''
def comfy(dest, packs=16, files=100, git=False):
    root = Path(dest) / 'ComfyUI'
    (root / 'comfy_extras').mkdir(parents=True); (root / 'models' / 'loras').mkdir(parents=True)
    (root / 'nodes.py').write_text('NODE_CLASS_MAPPINGS = {"KSampler": 1, "LoraLoader": 2, "VAELoader": 3, "UNETLoader": 4}\n')
    rng = random.Random(1)
    for p in range(packs):
        d = root / 'custom_nodes' / f'Pack-{p:02}'; (d / 'nodes').mkdir(parents=True); (d / 'lib' / 'deep').mkdir(parents=True)
        for f in range(files):
            has = f % 3 == 0   # a third of the files register nodes
            n = 6
            names = [f'P{p}F{f}N{k}' for k in range(n)]
            text = 'import torch\nimport numpy as np\n' + ''.join(CLASS.format(c=c) for c in names)
            if has:
                text += '\nNODE_CLASS_MAPPINGS = {\n' + ''.join(f'    "{c} (pack {p})": {c},\n' for c in names) + '}\nNODE_DISPLAY_NAME_MAPPINGS = {' + ', '.join(f'"{c}": "{c}"' for c in names) + '}\n'
            (d / ('nodes' if f % 2 else 'lib') / (f'deep/f{f}.py' if f % 5 == 2 and not f % 2 else f'f{f}.py')).write_text(text)
        if git:
            subprocess.run(['git', '-C', str(d), 'init', '-q'], check=True)
            subprocess.run(['git', '-C', str(d), 'remote', 'add', 'origin', f'https://github.com/me/Pack-{p:02}.git'], check=True)
    return root
def scratch():
    import tempfile
    return Path(tempfile.mkdtemp(prefix='wfbench-', dir=Path(__file__).resolve().parent))
