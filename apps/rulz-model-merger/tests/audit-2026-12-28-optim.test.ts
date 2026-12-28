import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_MEASURE, type QuantMeasureJob } from '@shared/quant'
import { readShaCacheText, shaCacheText } from '../src/main/quant/winEngine'
import { workflow } from './quant-vast-fakes'
import { engineRun, finishBuild, GUARD, lastJob, setupWin, SHA, until, type WinFake } from './quant-win-fakes'

// Speed audit of 2026-12-28: the app and the engine share the checksum of a model around a measurement, the scores of a
// sweep compute the reference once, and Compare models adds its sums on several cores with the same result.

const made: WinFake[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})

describe('the checksum of a measured model', () => {
  const REPORT = 'the report'
  const ENGINE_SHA = 'c'.repeat(64)
  const setup = (): WinFake => {
    const f = setupWin({
      files: ['text_encoders/enc.safetensors', 'vae/sub/vae.safetensors'],
      over: { readFileText: async () => JSON.stringify(workflow()), reports: { add: async () => ({ id: 'r1' }) } as never }
    })
    made.push(f)
    // The model was just written; a checksum is only kept for a file that has been left alone for a while.
    const real = Date.now
    vi.spyOn(Date, 'now').mockImplementation(() => real.call(Date) + 60_000)
    return f
  }
  const folder = (f: WinFake): string => f.measureJobs[f.measureJobs.length - 1].runDir as string
  const cacheFile = (f: WinFake): string => win32.join(folder(f), 'model.sha256.json')
  const text = (f: WinFake, sha: string, path = f.source): string => {
    const st = statSync(f.source, { bigint: true })
    // As the engine writes it: with line breaks.
    return `{\n  "path": ${JSON.stringify(path)},\n  "size": ${st.size},\n  "mtime_ns": ${st.mtimeNs},\n  "sha256": "${sha}"\n}\n`
  }
  const build = async (f: WinFake, name: string): Promise<void> => {
    const job = await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: name })
    f.runDir = job.runDir as string
    await until(() => engineRun(f, 'build')?.spec.cwd === job.runDir, 'build')
    finishBuild(f, engineRun(f, 'build')!, name)
    await until(() => lastJob(f).id === job.id && lastJob(f).status !== 'running' && !f.svc.isBusy(), 'end of the build')
    expect(lastJob(f).status).toBe('done')
  }
  /** Runs a measurement; `during` is what happens while the engine works. */
  const measure = async (f: WinFake, during: () => void = () => undefined, code = 0): Promise<QuantMeasureJob> => {
    const req = { ...DEFAULT_MEASURE, source: 'x.safetensors', workflowPath: 'C:\\w\\flow.json', prompts: ['a'], seeds: [1], device: { kind: 'cpu' as const } }
    const confirmed = (await f.svc.checkMeasure(req)).issues.filter((i) => i.level === 'confirm').map((i) => i.code)
    const job = await f.svc.startMeasure({ ...req, confirmed })
    await until(() => engineRun(f, 'run') !== null, 'measurement')
    during()
    writeFileSync(win32.join(folder(f), 'report.json'), REPORT)
    const h = engineRun(f, 'run')!
    h.err(`${GUARD}\n`)
    h.exit(code)
    await until(() => f.measureJobs[f.measureJobs.length - 1].status !== 'running' && !f.svc.isBusy(), 'end of the measurement')
    return f.measureJobs.filter((j) => j.id === job.id).at(-1)!
  }

  it('one the app has is handed to the engine, under the path that job.json names', async () => {
    const f = setup()
    await build(f, 'out')
    expect(f.hashCalls).toHaveLength(1)
    let seen = ''
    expect((await measure(f, () => (seen = existsSync(cacheFile(f)) ? readFileSync(cacheFile(f), 'utf8') : ''))).status).toBe('done')
    expect(JSON.parse(seen || '{}')).toMatchObject({ sha256: SHA, path: JSON.parse(readFileSync(win32.join(folder(f), 'job.json'), 'utf8')).model.source })
    expect(f.hashCalls).toHaveLength(1)
  })

  it('a measurement counts as a use of the kept checksum, so another model loses its own first', async () => {
    const f = setup()
    await build(f, 'out')
    const kept = (f.svc as unknown as { hashes: Map<string, unknown> }).hashes
    const [source] = kept.keys()
    kept.set('C:\\other.safetensors', kept.get(source))
    expect((await measure(f)).status).toBe('done')
    expect([...kept.keys()]).toEqual(['C:\\other.safetensors', source])
  })

  it('without one the app reads nothing, and takes over the one the engine made', async () => {
    const f = setup()
    let handed = true
    const job = await measure(f, () => {
      handed = existsSync(cacheFile(f))
      writeFileSync(cacheFile(f), text(f, ENGINE_SHA))
    })
    expect([job.status, handed, f.hashCalls.length]).toEqual(['done', false, 0])
    await build(f, 'out')
    expect(f.hashCalls).toHaveLength(0)
    expect(JSON.parse(readFileSync(win32.join(f.runDir, 'recipe.json'), 'utf8')).model.sha256).toBe(ENGINE_SHA)
  })

  it('one of another file is not taken over', async () => {
    const f = setup()
    await measure(f, () => writeFileSync(cacheFile(f), text(f, ENGINE_SHA, `${f.source}2`)))
    await build(f, 'one')
    expect(f.hashCalls).toHaveLength(1)
  })

  it('one of a model that changed since is not taken over', async () => {
    const f = setup()
    await measure(f, () => {
      writeFileSync(cacheFile(f), text(f, ENGINE_SHA))
      writeFileSync(f.source, Buffer.alloc(4000, 1))
      utimesSync(f.source, 1_600_000_000, 1_600_000_000)
    })
    await build(f, 'one')
    expect(f.hashCalls).toHaveLength(1)
  })

  it('nor the one of a measurement that failed', async () => {
    const f = setup()
    expect((await measure(f, () => writeFileSync(cacheFile(f), text(f, ENGINE_SHA)), 3)).status).toBe('error')
    await build(f, 'one')
    expect(f.hashCalls).toHaveLength(1)
  })

  it('a changed model is not handed the old checksum', async () => {
    const f = setup()
    await build(f, 'out')
    writeFileSync(f.source, Buffer.alloc(4000, 1))
    utimesSync(f.source, 1_600_000_000, 1_600_000_000)
    let handed = true
    await measure(f, () => (handed = existsSync(cacheFile(f))))
    expect(handed).toBe(false)
  })
})

it("the engine's checksum file is read back only for the same path, size and time", () => {
  const path = 'C:\\m\\a.safetensors'
  const id = { size: 25_769_803_776n, mtimeNs: 1_766_448_000_123_456_700n }
  const own = shaCacheText(path, id, SHA)!
  const engine = JSON.stringify({ path, size: Number(id.size), mtime_ns: 0, sha256: SHA }, null, 2).replace('"mtime_ns": 0', `"mtime_ns": ${id.mtimeNs}`)
  for (const text of [own, engine]) {
    expect(readShaCacheText(text, 'C:/m/a.safetensors', id)).toBe(SHA)
    expect(readShaCacheText(text, 'C:\\m\\b.safetensors', id)).toBeNull()
    expect(readShaCacheText(text, path, { ...id, size: id.size + 1n })).toBeNull()
    expect(readShaCacheText(text, path, { ...id, mtimeNs: id.mtimeNs + 1n })).toBeNull() // lost when read as a number
  }
  for (const text of ['', 'null', '[]', '{', own.replace(SHA, 'abc')]) expect(readShaCacheText(text, path, id)).toBeNull()
})

// Needs a Python with torch (RULZ_TEST_PYTHON, or `python`); skipped without one.
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const env = { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
const hasTorch = spawnSync(PYTHON, ['-c', 'import torch'], { env, windowsHide: true, timeout: 60_000 }).status === 0
const src = join(__dirname, '..', 'src', 'main').replaceAll('\\', '/')
const python = <T>(code: string, ...args: string[]): T => {
  const r = spawnSync(PYTHON, ['-c', code, ...args], { env, windowsHide: true, encoding: 'utf8', timeout: 200_000 })
  expect(r.status, r.stderr).toBe(0)
  return JSON.parse(r.stdout) as T
}

describe.skipIf(!hasTorch)('with a real Python', () => {
  it('the scores of a sweep run AlexNet and the blurs of the reference once, with the same scores', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-scores-'))
    try {
      // score_images.py as the app runs it, with a small "AlexNet" and an "engine" that only loads the images. Both count
      // what is computed; the wanted scores come from the plain sums here.
      const out = python<{ want: number[][]; result: object; alexnet: number; blurs: number }>(
        `
import json, os, pathlib, subprocess, sys
import torch
script, folder = sys.argv[1:]
root = pathlib.Path(folder)
(root / "mqo").mkdir()
(root / "mqo" / "__init__.py").write_text("")
(root / "lpips").mkdir()
(root / "lpips" / "__init__.py").write_text("")
(root / "lpips" / "pretrained_networks.py").write_text('''
import torch
CALLS = [0]
class alexnet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.kernels = [torch.rand(3, 3, 3, 3, generator=g) for _ in range(2)]
    def forward(self, x):
        CALLS[0] += 1
        out = []
        for k in self.kernels:
            x = torch.nn.functional.conv2d(x, k).relu()
            out.append(x)
        return out
''')
(root / "mqo" / "verify.py").write_text('''
import atexit, sys, torch
from lpips import pretrained_networks as pn
def load_png(p):
    return torch.load(p)
def make_lpips():
    net = pn.alexnet()
    def f(a, b):
        fa, fb = net.forward(a[None] * 2 - 1), net.forward(b[None] * 2 - 1)
        return float(sum(((x - y) ** 2).mean() for x, y in zip(fa, fb)))
    return f, None
BLURS = [0]
plain = torch.nn.functional.conv2d
def conv2d(x, k, *a, **kw):
    if x.dtype == torch.float64:
        BLURS[0] += 1
    return plain(x, k, *a, **kw)
torch.nn.functional.conv2d = conv2d
if "score_images" in sys.argv[0]:
    atexit.register(lambda: print("COUNTS=%d,%d" % (pn.CALLS[0], BLURS[0]), flush=True))
''')
sys.path[:0] = [os.path.dirname(script), folder]
import score_images as S
from mqo.verify import make_lpips
lp, _ = make_lpips()
g = torch.Generator().manual_seed(4)
def image(h, w):
    return (torch.rand(3, h, w, generator=g) * 255).round() / 255
def save(name, t):
    torch.save(t, str(root / name))
    return str(root / name)
def whole(a, b):
    n = a.shape[1] - 10
    if n <= 32:
        return S.ssim(a, b)
    return sum(S.ssim(a[:, y:y + min(32, n - y) + 10], b[:, y:y + min(32, n - y) + 10]) * min(32, n - y) for y in range(0, n, 32)) / n
pairs, want = [], []
for r, (h, w) in enumerate([(120, 50), (120, 50), (30, 40)]):
    a = image(h, w)
    ref = save("ref%d.pt" % r, a)
    pairs.append({"a": ref, "b": ref})
    want.append([1.0, 0.0])
    for c in range(4):
        b = image(h, w)
        pairs.append({"a": ref, "b": save("%d-%d.pt" % (r, c), b)})
        want.append([round(whole(a, b), 6), round(lp(a, b), 6)])
job = str(root / "job.json")
with open(job, "w", encoding="utf-8") as f:
    json.dump({"engine": folder, "pairs": pairs, "allowDownload": False}, f)
r = subprocess.run([sys.executable, script, job, "unused"], capture_output=True, text=True)
lines = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in r.stdout.splitlines() if "=" in x}
assert "RULZ_RESULT" in lines, r.stdout + r.stderr
alexnet, blurs = map(int, lines["COUNTS"].split(","))
print(json.dumps({"want": [list(x) for x in zip(*want)], "result": json.loads(lines["RULZ_RESULT"]), "alexnet": alexnet, "blurs": blurs}))
`,
        `${src}/grid/score_images.py`,
        dir
      )
      expect(out.result).toMatchObject({ ssim: out.want[0], lpips: out.want[1], notes: [] })
      // 3 references and 12 images, not 24 inputs.
      expect(out.alexnet).toBe(15)
      // A blur is 2 passes. Two references of 120 rows (4 strips): 2 blurs for the reference and 3 for each of 4 images. The
      // small one is scored in one piece, 5 blurs for each of 4 images.
      expect(out.blurs).toBe(2 * (2 * 4 * (2 + 3 * 4) + 5 * 4))
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }, 220_000)

  it('Compare models adds whole pieces on several threads, to the very same sums', () => {
    const out = python<{ plain: string[]; sums: string[][]; threads: number }>(
      `
import json, sys, threading
sys.path[:0] = sys.argv[1:]
import diff_models as D
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(3)
D.CHUNK = 1 << 12
g = torch.Generator().manual_seed(3)
a = torch.randn(300, 700, generator=g) * 0.03
b = (a + torch.randn(300, 700, generator=g) * 0.001).bfloat16()
a = a.half()
grids = [("float", "F16", D.FLOATS["F16"], 1.0), ("float", "BF16", D.FLOATS["BF16"], 1.0)]
# the sums of the pieces, one after the other on one thread
torch.set_num_threads(1)
total = [0.0] * 6
for i in range(0, a.numel(), D.CHUNK):
    x, y = (t.reshape(-1)[i:i + D.CHUNK].double() for t in (a, b))
    d = y - x
    part = [float(torch.dot(d, d)), float(torch.dot(x, x)), float(torch.dot(y, y)), float(torch.dot(x, y)),
            D.float_noise(grids[0], x, y), D.float_noise(grids[1], y, x)]
    total = [s + p for s, p in zip(total, part)]
torch.set_num_threads(3)
seen, plain = {}, D.float_noise
def noted(*args):
    seen[threading.get_ident()] = [torch.get_num_threads(), torch.is_grad_enabled()]
    return plain(*args)
D.float_noise = noted
sums = [[x.hex() for x in D.sums(a, b, *grids)] for _ in range(3)]
others = {k: v for k, v in seen.items() if k != threading.get_ident()}
D.CHUNK = 1 << 18
seen.clear()
D.sums(a, b, *grids)
print(json.dumps({"plain": [x.hex() for x in total], "sums": sums, "threads": len(others), "torchThreads": sorted({v[0] for v in others.values()}),
                  "grad": any(v[1] for v in others.values()), "after": torch.get_num_threads(), "one": list(seen) == [threading.get_ident()]}))
`,
      `${src}/diffmap`,
      `${src}/extract`
    )
    for (const s of out.sums) expect(s).toEqual(out.plain)
    // Which threads get a piece is up to the system: at least one of its own, never more than six in all three runs.
    expect(out.threads).toBeGreaterThan(0)
    expect(out.threads).toBeLessThanOrEqual(6)
    expect(out).toMatchObject({ torchThreads: [1], grad: false, after: 3, one: true })
  }, 220_000)
})
