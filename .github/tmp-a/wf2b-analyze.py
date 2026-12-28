"""Workflow to Bucket: one Analyze of a workflow with 6 models and 15 custom node packs, against a pretend Hub and node
registry on this computer that wait as long as the real ones were measured to (0.23 s a search, 0.12 s a file, 0.06 s a
registry entry). usage: wf2b-analyze.py ROOT"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hashlib, json, shutil, statistics, time, threading
from types import SimpleNamespace as NS
from wf_common import *
use(sys.argv[1])
from wf2bucket import nodes, models, plan
tmp = scratch(); asked = []; now = [0, 0]; lock = threading.Lock()
def wait(s, what):
    with lock: asked.append(what); now[0] += 1; now[1] = max(now)
    time.sleep(s)
    with lock: now[0] -= 1
class Hub:
    def list_models(self, search=None, author=None, **k):
        wait(0.23, 'search')
        n = int(hashlib.sha256(search.encode()).hexdigest(), 16)
        return [NS(id=f'{author or "user" + str(i)}/{search}-{i}', downloads=(n >> i) % 1000, gated=False, siblings=[NS(rfilename=f'split/{s}') for s in FILES] + [NS(rfilename='README.md')]) for i in range(4)]
    def repo_info(self, repo, **k): wait(0.12, 'repo'); return NS(downloads=5, gated=False)
    def get_paths_info(self, repo, paths, **k):
        wait(0.12, 'file'); return [NS(path=p, size=len(repo) * 1000, lfs=NS(sha256='ab' * 32), xet_hash='h') for p in paths]
FILES = [f'model-number-{i}-of-some_family_fp8.safetensors' for i in range(6)]
def fetch(url, *a, **k):
    if 'api.comfy.org' in url: wait(0.06, 'registry'); return {'repository': 'https://github.com/me/' + url.rsplit('/', 1)[1]}
    wait(0.12, 'list'); return {}
try:
    root = str(comfy(tmp, files=6, git=True))
    wf = {'nodes': [{'id': i, 'type': 'UNETLoader', 'widgets_values': [f]} for i, f in enumerate(FILES)]
          + [{'id': 100 + p * 10 + k, 'type': f'P{p}F0N{k} (pack {p})', 'widgets_values': [], 'properties': {'cnr_id': f'pack-{p:02}'}} for p in range(15) for k in range(3)]}
    runs = []; cpu = []
    for i in range(6):
        asked.clear(); now[1] = 0
        t, c = time.perf_counter(), time.process_time()
        an = plan.analyze(wf, 'x.json', root, finder=models.CandidateFinder(Hub(), fetch=fetch), resolver=nodes.Resolver(root, fetch=fetch))
        runs.append(time.perf_counter() - t); cpu.append(time.process_time() - c)
    runs = runs[1:]
    an.pop('workflow_bytes')
    print(json.dumps({'id': 'wf2b-analyze', 'metric': 'wall s of one Analyze (6 models, 15 packs)', 'value': round(statistics.median(runs), 3), 'runs': [round(x, 3) for x in runs],
        'cpu': round(statistics.median(cpu), 3), 'requests': len(asked), 'most_at_once': now[1], 'check': hashlib.sha256(json.dumps(an, sort_keys=True).replace(json.dumps(str(tmp))[1:-1], '').replace(json.dumps(str(tmp.resolve()))[1:-1], '').encode()).hexdigest()[:16]}))
finally: shutil.rmtree(tmp)
