// Combine fine-tunes, run for real on the CPU: small synthetic fp16 models go through the real service, the process host and
// ComfyUI's Python running combine_models.py; the app's check (verifyCombined) runs in this process instead of a worker
// thread.
//
// Off unless RULZ_REAL_COMFY=1 (and ComfyUI's venv is at C:\ai\ComfyUI). Every child runs with CUDA_VISIBLE_DEVICES=-1, so
// no GPU is used, and nothing is written into the ComfyUI folder (no .pyc files). The temp folder is removed at the end.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { DEFAULT_COMBINE_RECIPE, type CombineJob, type CombineRecipe } from '@shared/combine'
import { DEFAULT_SETTINGS } from '@shared/types'
import { ramNeeded } from '../src/main/combine/check'
import { CombineService, type CombineServiceDeps } from '../src/main/combine/service'
import { verifyCombined } from '../src/main/combine/verify'
import type { CombineWorkerMessage } from '../src/main/combine/worker'

const COMFY = 'C:\\ai\\ComfyUI'
const PYTHON = join(COMFY, 'venv', 'Scripts', 'python.exe')
const HELPERS = fileURLToPath(new URL('../engine/win', import.meta.url))
const real = process.env.RULZ_REAL_COMFY === '1' && process.platform === 'win32' && existsSync(PYTHON)

const until = async (cond: () => boolean, what: string, ms = 180_000): Promise<void> => {
  const end = Date.now() + ms
  while (!cond()) {
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`)
    await new Promise((r) => setTimeout(r, 20))
  }
}

/** A safetensors file of F16 layers given as 16-bit codes. */
function writeModel(path: string, layers: Array<[string, number[], Uint16Array]>): void {
  const head: Record<string, unknown> = {}
  let at = 0
  for (const [key, shape, codes] of layers) {
    head[key] = { dtype: 'F16', shape, data_offsets: [at, at + codes.byteLength] }
    at += codes.byteLength
  }
  let text = JSON.stringify(head)
  while ((8 + text.length) % 8) text += ' '
  const size = Buffer.alloc(8)
  size.writeBigUInt64LE(BigInt(text.length))
  writeFileSync(path, Buffer.concat([size, Buffer.from(text), ...layers.map(([, , c]) => Buffer.from(c.buffer, c.byteOffset, c.byteLength))]))
}

describe.runIf(real)('the real script on small fp16 models', () => {
  let dir = ''
  let models = ''
  let base = ''
  const settings = (): typeof DEFAULT_SETTINGS.ownServer => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: COMFY, modelsDir: models, baseDir: base })
  const runWorker: CombineServiceDeps['runWorker'] = (req, onMessage) => ({
    done: verifyCombined(req, (done, total) => onMessage({ type: 'progress', done, total })).then(
      (message): CombineWorkerMessage => ({ type: 'done', message }),
      (e: Error): CombineWorkerMessage => ({ type: 'error', message: e.message })
    ),
    terminate: () => undefined
  })
  const recipe = (over: Partial<CombineRecipe> = {}): CombineRecipe => ({
    ...DEFAULT_COMBINE_RECIPE,
    kind: 'diffusion',
    a: 'base.safetensors',
    tunes: [
      { name: 'one.safetensors', weight: 1 },
      { name: 'two.safetensors', weight: 0.7 }
    ],
    outputName: 'combined',
    ...over
  })

  beforeAll(() => {
    dir = realpathSync(mkdtempSync(join(tmpdir(), 'rulz-combine-real-')))
    models = join(dir, 'models')
    base = join(dir, 'base')
    mkdirSync(join(models, 'diffusion_models'), { recursive: true })
    mkdirSync(base, { recursive: true })
    let seed = 7
    const rand = (): number => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31
    // 40 layers of 64 x 1024 values: enough that the cancel test can stop the script while it computes.
    const n = 64 * 1024
    const files: Array<Array<[string, number[], Uint16Array]>> = [[], [], [], [], [], []]
    for (let l = 0; l < 40; l++) {
      const key = l === 11 ? 'te.layers.11.weight' : `blocks.${l}.weight`
      const a = Uint16Array.from({ length: n }, () => 0x3000 + Math.floor(rand() * 0x0bff))
      const change = (): Uint16Array => a.map((c) => (rand() < 0.5 ? c + Math.floor(rand() * 64) - 32 : c))
      files[0].push([key, [64, 1024], a])
      // As in the SDXL checkpoint that led to the rule: one layer of a fine-tune holds only NaN.
      files[1].push([key, [64, 1024], l === 11 ? new Uint16Array(n).fill(0x7e00) : change()])
      for (let t = 2; t <= 5; t++) files[t].push([key, [64, 1024], change()])
    }
    for (const [i, name] of ['base', 'one', 'two', 'three', 'four', 'five'].entries()) writeModel(join(models, 'diffusion_models', `${name}.safetensors`), files[i])
  })
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

  it('combines under the smallest memory limit it can get, checks the file read back, and moves it into merged', async () => {
    // The limit of the job is then exactly the estimate: Python, numpy and torch must start within it.
    const svc = new CombineService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0, runWorker, freeMemory: () => ramNeeded(2) })
    const events: CombineJob[] = []
    svc.on('job', (j: CombineJob) => events.push({ ...j }))
    await svc.start(recipe())
    await until(() => ['done', 'error', 'cancelled'].includes(svc.jobs()[0].status), 'the merge')
    const done = svc.jobs()[0]
    expect(done.error).toBeNull()
    expect(done.status).toBe('done')
    const out = done.output!
    expect(out.wslPath).toBe(win32.join(models, 'diffusion_models', 'merged', 'combined.safetensors'))
    expect(out.modelName).toBe('merged/combined.safetensors')
    expect(out.verify.message).toMatch(/^Read back from the saved file and complete\./)
    expect(out.nonFinite).toEqual([{ tune: 1, file: 'one.safetensors', layers: ['te.layers.11.weight'] }])
    expect([out.combined, out.single]).toEqual([39, 1])
    const sidecar = JSON.parse(readFileSync(`${out.wslPath}.recipe.json`, 'utf8'))
    expect(sidecar.nonFinite).toEqual(out.nonFinite)
    // Nothing held the file when it was moved, and the job folder is gone.
    expect(existsSync(out.wslPath)).toBe(true)
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
    expect(events.some((e) => e.status === 'checking')).toBe(true)
  }, 200_000)

  it('combines five fine-tunes within the estimate for five', async () => {
    const svc = new CombineService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0, runWorker, freeMemory: () => ramNeeded(5) })
    const names = ['one', 'two', 'three', 'four', 'five']
    await svc.start(recipe({ tunes: names.map((n, i) => ({ name: `${n}.safetensors`, weight: 1 - i * 0.1 })), method: 'dare', drop: 0.3, seed: 4, outputName: 'five' }))
    await until(() => ['done', 'error', 'cancelled'].includes(svc.jobs()[0].status), 'the merge')
    const done = svc.jobs()[0]
    expect(done.error).toBeNull()
    expect(done.output?.combined).toBe(40)
    expect(done.output?.nonFinite).toEqual([{ tune: 1, file: 'one.safetensors', layers: ['te.layers.11.weight'] }])
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
  }, 200_000)

  it('stops the script on cancel while it computes, and leaves nothing behind', async () => {
    const svc = new CombineService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0, runWorker, killMs: 4000 })
    await svc.start(recipe({ outputName: 'cancelled' }))
    const id = svc.jobs()[0].id
    await until(() => (svc.jobs()[0].progress?.done ?? 0) > 0 || svc.jobs()[0].status !== 'running', 'the first layers')
    const phase = svc.jobs()[0].status
    const asked = Date.now()
    const ended = await svc.cancel(id)
    const took = Date.now() - asked
    // Usually still computing; a fast machine may already be checking or done.
    expect(['cancelled', 'done']).toContain(ended.status)
    if (phase === 'running') {
      expect(ended.status).toBe('cancelled')
      // The script ended on Ctrl+C, the first step: closing its job would only come after killMs.
      expect(took).toBeLessThan(4000)
    }
    console.log(`cancel came while the job was ${phase}; it ended ${ended.status} after ${took} ms`)
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
    expect(existsSync(join(models, 'diffusion_models', 'merged', 'cancelled.safetensors'))).toBe(ended.status === 'done')
  }, 200_000)
})
