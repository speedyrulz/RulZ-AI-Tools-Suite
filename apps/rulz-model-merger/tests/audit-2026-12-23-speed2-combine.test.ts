// The speed-ups of 2026-12-23 in "Combine fine-tunes" and in the scores of a sweep: the app's check on helper threads, layers
// side by side in combine_models.py, and SSIM in two passes. Each must give what the slow way gave.
import { spawnSync } from 'node:child_process'
import { copyFileSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { build } from 'vite'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { PlanTensor } from '../src/main/combine/plan'
import { helperCount, verifyCombined, type CombineVerifyRequest } from '../src/main/combine/verify'
import type { CombineWorkerMessage } from '../src/main/combine/worker'
import { spawnWorker } from '../src/main/loras/service'
import { readSafetensorsHeader } from '../src/main/models/safetensors'

const ROOT = join(__dirname, '..')

describe('how many helper threads', () => {
  const GIB = 1024 ** 3
  it('one per core up to three, none when only one would run', () => {
    const small = Array(16).fill(1e6)
    expect([1, 2, 3, 4, 6, 12, 32].map((cores) => helperCount(small, cores))).toEqual([0, 0, 0, 2, 3, 3, 3])
    expect(helperCount([1e6], 12)).toBe(0)
    expect(helperCount([], 12)).toBe(0)
  })
  it('only as many as there are layers that fit into 1.5 GiB together', () => {
    expect(helperCount([0.75 * GIB, 0.75 * GIB, 0.75 * GIB], 12)).toBe(2)
    expect(helperCount([0.8 * GIB, 0.8 * GIB], 12)).toBe(0)
    expect(helperCount([1.4 * GIB, 0.5 * GIB, 0.5 * GIB, 0.5 * GIB], 12)).toBe(3)
  })
})

describe('the check on helper threads', () => {
  let dir = ''
  let bundle = ''
  let log = ''
  let files = 0

  beforeAll(async () => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-combine-threads-'))
    log = join(dir, 'started.txt')
    // The worker file as electron-vite bundles it: one CommonJS file that needs only Node.
    await build({
      configFile: false,
      logLevel: 'silent',
      resolve: { alias: { '@shared': join(ROOT, 'src/shared') } },
      build: {
        ssr: join(ROOT, 'src/main/combine/worker.ts'),
        outDir: join(dir, 'bundle'),
        rollupOptions: { output: { format: 'cjs', entryFileNames: 'worker.cjs' } }
      }
    })
    bundle = join(dir, 'bundle', 'worker.cjs')
  }, 60_000)
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

  /** A worker file that notes its start, does `first`, and then is the real one. */
  function worker(first = ''): string {
    const path = join(dir, `worker-${files++}.cjs`)
    writeFileSync(log, '')
    writeFileSync(path, `const { parentPort, workerData } = require('node:worker_threads')\nrequire('node:fs').appendFileSync(${JSON.stringify(log)}, 'x')\n${first}\nrequire(${JSON.stringify(bundle)})\n`)
    return path
  }
  const started = (): number => readFileSync(log, 'utf8').length

  function write(path: string, layers: Array<[string, Uint16Array]>): void {
    const head: Record<string, unknown> = {}
    let at = 0
    for (const [key, codes] of layers) {
      head[key] = { dtype: 'BF16', shape: [codes.length], data_offsets: [at, at + codes.byteLength] }
      at += codes.byteLength
    }
    const text = Buffer.from(JSON.stringify(head))
    const size = Buffer.alloc(8)
    size.writeBigUInt64LE(BigInt(text.length))
    writeFileSync(path, Buffer.concat([size, text, ...layers.map(([, c]) => Buffer.from(c.buffer, c.byteOffset, c.byteLength))]))
  }

  /** A base model and two fine-tunes, the second one the base model's own values: each layer is taken from the first. */
  async function model(sizes: number[]): Promise<{ req: CombineVerifyRequest; spoil: (layer: number, entry: number) => Promise<void> }> {
    const id = files++
    const path = (name: string): string => join(dir, `${name}-${id}.safetensors`)
    const layers = sizes.map((n, l): [string, Uint16Array] => [`l${l}`, Uint16Array.from({ length: n }, (_, j) => 0x3c00 + ((j * 7 + l) % 300))])
    write(path('a'), layers)
    write(path('one'), layers.map(([k, c]) => [k, c.map((v) => v + 1)]))
    copyFileSync(path('a'), path('two'))
    copyFileSync(path('one'), path('saved'))
    const headers = await Promise.all(['a', 'one', 'two', 'saved'].map((n) => readSafetensorsHeader(path(n))))
    const tensors = sizes.map((n, l): PlanTensor => ({ key: `l${l}`, name: `l${l}`, dtype: 'BF16', shape: [n], from: [`l${l}`, `l${l}`] }))
    const req: CombineVerifyRequest = {
      a: path('a'),
      tunes: [path('one'), path('two')].map((p) => ({ path: p, weight: 1 })),
      saved: path('saved'),
      headerSha256: headers.slice(0, 3).map((h) => h.headerSha256),
      method: 'ties',
      keep: 0.2,
      drop: 0.5,
      seed: 0,
      tensors,
      kinds: 's'.repeat(sizes.length),
      bytes: headers[3].fileBytes,
      metadata: {}
    }
    const spoil = async (layer: number, entry: number): Promise<void> => {
      const h = await readSafetensorsHeader(req.saved)
      const bytes = readFileSync(req.saved)
      bytes[8 + h.headerBytes + h.tensors[`l${layer}`].offsets[0] + 2 * entry] ^= 1
      writeFileSync(req.saved, bytes)
    }
    return { req, spoil }
  }

  const SIZES = [500, 3000, 70_000, 40, 200_000, 9000, 1, 60_000]

  it.each(['script-output.json', 'non-finite-output.json'])('says the same as one thread about what the script saved (%s)', async (name) => {
    const all = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'combine', name), 'utf8'))
    for (const [f, data] of (all.files ?? [all]).entries()) {
      const paths = [data.a, ...data.tunes].map((text: string, i: number) => {
        const p = join(dir, `${name}-${f}-${i}.safetensors`)
        writeFileSync(p, Buffer.from(text, 'base64'))
        return p
      })
      const headerSha256 = await Promise.all(paths.map(async (p) => (await readSafetensorsHeader(p)).headerSha256))
      const run = data.runs[0]
      const saved = join(dir, `${name}-${f}-saved.safetensors`)
      writeFileSync(saved, Buffer.from(run.saved, 'base64'))
      const req: CombineVerifyRequest = {
        ...run,
        a: paths[0],
        tunes: paths.slice(1).map((path, i) => ({ path, weight: data.weights[i] })),
        saved,
        headerSha256,
        tensors: data.tensors,
        kinds: run.result.kinds,
        bytes: run.result.bytes,
        nonFinite: run.result.nonFinite
      }
      const seen: Array<[number, number]> = []
      const one = await verifyCombined(req)
      expect(await verifyCombined({ ...req, workerPath: worker() }, (d, t) => seen.push([d, t]), 12)).toBe(one)
      expect(started()).toBe(3)
      const total = seen[0][1]
      expect(seen).toEqual(Array.from({ length: total + 1 }, (_, d) => [d, total]))
    }
  }, 60_000)

  it('refuses a wrong layer, and names the first one in the file when there are several', async () => {
    // Layer 4 is the largest, so it is looked at first; 3 is the smallest wrong one.
    for (const wrong of [[0], [7], [4, 3], [7, 4, 2]]) {
      const { req, spoil } = await model(SIZES)
      for (const l of wrong) await spoil(l, SIZES[l] - 1)
      const message = `The app computed the layer l${Math.min(...wrong)} itself and got other values`
      await expect(verifyCombined(req)).rejects.toThrow(message)
      await expect(verifyCombined({ ...req, workerPath: worker() }, undefined, 12)).rejects.toThrow(message)
      // The first wrong layer can settle it before every helper is up.
      expect(started()).toBeGreaterThan(0)
    }
  }, 60_000)

  it('checks the layers itself when the helpers do not start, end early or cannot tell', async () => {
    const { req, spoil } = await model(SIZES)
    const one = await verifyCombined(req)
    const broken = {
      'no such file': join(dir, 'nowhere.cjs'),
      'ends at once': worker('process.exit(3)'),
      throws: worker("throw new Error('no')"),
      'ends at its first layer': worker("parentPort.on('message', () => process.exit(1))"),
      'ends at one layer': worker("const on = parentPort.on.bind(parentPort)\nparentPort.on = (e, f) => on(e, (i) => (i === 4 ? process.exit(1) : f(i)))"),
      'cannot tell': worker("parentPort.on('message', (i) => parentPort.postMessage({ i, reads: null })); return"),
      'cannot read': worker('workerData.files[0].fd = 99999')
    }
    for (const [what, workerPath] of Object.entries(broken)) {
      let last = 0
      expect(await verifyCombined({ ...req, workerPath }, (d) => (last = d), 12), what).toBe(one)
      expect(last, what).toBe(SIZES.length)
    }
    await spoil(4, 5)
    for (const [what, workerPath] of Object.entries(broken)) {
      await expect(verifyCombined({ ...req, workerPath }, undefined, 12), what).rejects.toThrow('computed the layer l4 itself')
    }
  }, 60_000)

  /** Files of this test the process still has open (Linux only). */
  const open = (): string[] =>
    process.platform !== 'linux'
      ? []
      : readdirSync('/proc/self/fd').flatMap((fd) => {
          try {
            const to = readlinkSync(`/proc/self/fd/${fd}`)
            return to.startsWith(dir) && to.endsWith('.safetensors') ? [to] : []
          } catch {
            return []
          }
        })

  // Helpers that opened the files themselves left some open now and then when they were stopped.
  it('as the app runs it: the files are free once the result is there, and after a cancel', async () => {
    const { req } = await model(Array(8).fill(1_000_000))
    const workerPath = worker()
    const run = (onMessage: (m: CombineWorkerMessage) => void): ReturnType<typeof spawnWorker<CombineVerifyRequest, CombineWorkerMessage>> =>
      spawnWorker<CombineVerifyRequest, CombineWorkerMessage>(workerPath, { ...req, workerPath }, onMessage)
    const whole = run(() => undefined)
    expect(await whole.done).toEqual({ type: 'done', message: 'Read back from the saved file and complete. The app computed 8 of 8 layers itself: the same, bit for bit.' })
    // Before the thread itself is stopped: the helpers must be gone by now.
    expect(open()).toEqual([])
    await whole.terminate()

    for (const wait of [0, 40, 120]) {
      let begun: () => void
      const first = new Promise<void>((r) => (begun = r))
      const stopped = run(() => begun())
      await first
      await new Promise((r) => setTimeout(r, wait))
      await stopped.terminate()
      expect(open()).toEqual([])
      renameSync(req.saved, `${req.saved}.moved`)
      renameSync(`${req.saved}.moved`, req.saved)
    }
  }, 60_000)
})

// Needs a Python with torch (RULZ_TEST_PYTHON, or `python`); skipped without one.
const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const env = { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
const hasTorch = spawnSync(PYTHON, ['-c', 'import torch, numpy'], { env, windowsHide: true, timeout: 60_000 }).status === 0

describe.skipIf(!hasTorch)('with a real Python', () => {
  it('combine_models.py passes its golden test', () => {
    const r = spawnSync(PYTHON, [join(__dirname, 'combine-golden.py')], { env, windowsHide: true, encoding: 'utf8', timeout: 170_000 })
    expect(r.status, r.stderr).toBe(0)
    expect(r.stdout).toContain('two bad layers: ok')
    expect(r.stdout).toContain('all ok')
  }, 180_000)

  it('the scores of a sweep are those of the engine, to 6 decimals, for every size of image', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-ssim-'))
    try {
      // The engine's SSIM on the whole image, and score_images.py run as the app runs it. Its "engine" here only loads the
      // images (no PNG library is needed that way) and has no SSIM of its own.
      const code = `
import json, os, pathlib, subprocess, sys
import torch
engine, script, folder = sys.argv[1:]
text = pathlib.Path(engine, "mqo", "verify.py").read_text(encoding="utf-8")
space = {"torch": torch}
exec("from __future__ import annotations\\n" + text[text.index("def _gaussian_kernel"):text.index("def load_png")], space)
sys.path.insert(0, os.path.dirname(script))
import score_images as S
fake = pathlib.Path(folder, "mqo")
fake.mkdir()
(fake / "__init__.py").write_text("")
(fake / "verify.py").write_text("import torch\\ndef load_png(p):\\n    return torch.load(p)\\ndef make_lpips():\\n    return None, 'lpips not available'\\n")
g = torch.Generator().manual_seed(4)
pairs, want, far = [], [], 0.0
for h, w in [(1, 1), (2, 5), (3, 40), (40, 4), (10, 10), (10, 90), (11, 11), (12, 11), (42, 30), (43, 30), (75, 64), (200, 7), (257, 131)]:
    for kind in ("noise", "close", "flat"):
        a = torch.rand(3, h, w, generator=g)
        b = torch.rand(3, h, w, generator=g) if kind == "noise" else (a + torch.randn(3, h, w, generator=g) * 0.02).clamp(0, 1)
        if kind == "flat":
            a, b = torch.full((3, h, w), 0.25), torch.full((3, h, w), 0.5)
        a, b = (a * 255).round() / 255, (b * 255).round() / 255
        whole = space["ssim"](a, b)
        far = max(far, abs(S.ssim(a, b) - whole))
        if torch.equal(a, b):
            continue
        n = len(want)
        names = [os.path.join(folder, "{}{}.pt".format(x, n)) for x in "ab"]
        torch.save(a, names[0])
        torch.save(b, names[1])
        pairs.append({"a": names[0], "b": names[1]})
        want.append(round(whole, 6))
job = os.path.join(folder, "job.json")
with open(job, "w", encoding="utf-8") as f:
    json.dump({"engine": folder, "pairs": pairs, "allowDownload": False}, f)
r = subprocess.run([sys.executable, script, job, "unused"], capture_output=True, text=True)
line = [x for x in r.stdout.splitlines() if x.startswith("RULZ_RESULT=")]
print(json.dumps({"far": far, "want": want, "result": json.loads(line[0][12:]) if line else r.stdout + r.stderr}))
`
      const r = spawnSync(PYTHON, ['-c', code, join(ROOT, 'engine'), join(ROOT, 'src/main/grid/score_images.py'), dir], { env, windowsHide: true, encoding: 'utf8', timeout: 100_000 })
      expect(r.status, r.stderr).toBe(0)
      const out = JSON.parse(r.stdout) as { far: number; want: number[]; result: { ssim: number[]; notes: string[] } }
      expect(out.far).toBeLessThan(1e-12)
      expect(out.want.length).toBeGreaterThan(30)
      expect(out.result).toMatchObject({ ssim: out.want, notes: [] })
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }, 120_000)
})
