// Extract a LoRA and Compare models, run for real on the CPU: two tiny Wan 2.1 models (made with ComfyUI's own model class
// by tests/fixtures/tiny_wan.py) go through the real services, the process host and ComfyUI's Python.
//
// Off unless RULZ_REAL_COMFY=1 (and ComfyUI's venv is at C:\ai\ComfyUI): it starts ComfyUI's Python three times
// (about 20 s of CPU in all). Every child runs with CUDA_VISIBLE_DEVICES=-1, so no GPU is used, and nothing is written
// into the ComfyUI folder (no .pyc files). The temp folder is removed at the end.
import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import type { DiffJob } from '@shared/diffmap'
import { DEFAULT_EXTRACT_RECIPE, type ExtractJob } from '@shared/extract'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DiffService } from '../src/main/diffmap/service'
import { DiffStore } from '../src/main/diffmap/store'
import { ExtractService } from '../src/main/extract/service'
import { describeModelFile } from '../src/main/merge/inspect'
import { readSafetensorsHeader } from '../src/main/models/safetensors'
import { buildScoreSpec, parseScoreLine, parseScoreSummary } from '../src/main/grid/scoreScripts'
import { runChild } from '../src/main/proc/childRun'
import { pythonEnv } from '../src/main/win/env'

const COMFY = 'C:\\ai\\ComfyUI'
const PYTHON = join(COMFY, 'venv', 'Scripts', 'python.exe')
const HELPERS = fileURLToPath(new URL('../engine/win', import.meta.url))
const ENGINE = fileURLToPath(new URL('../engine', import.meta.url))
const SCORER = fileURLToPath(new URL('../src/main/grid/score_images.py', import.meta.url))
const GENERATOR = fileURLToPath(new URL('./fixtures/tiny_wan.py', import.meta.url))
const real = process.env.RULZ_REAL_COMFY === '1' && process.platform === 'win32' && existsSync(PYTHON)

const until = async (cond: () => boolean, what: string, ms = 180_000): Promise<void> => {
  const end = Date.now() + ms
  while (!cond()) {
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`)
    await new Promise((r) => setTimeout(r, 100))
  }
}

describe.runIf(real)('the real scripts on two tiny models', () => {
  let dir = ''
  let models = ''
  let base = ''
  const settings = (): typeof DEFAULT_SETTINGS.ownServer => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: COMFY, modelsDir: models, baseDir: base })

  beforeAll(() => {
    dir = realpathSync(mkdtempSync(join(tmpdir(), 'rulz-real-')))
    models = join(dir, 'models')
    base = join(dir, 'base')
    mkdirSync(join(models, 'diffusion_models'), { recursive: true })
    mkdirSync(join(models, 'loras'), { recursive: true })
    mkdirSync(base, { recursive: true })
    const made = spawnSync(PYTHON, [GENERATOR, COMFY, join(models, 'diffusion_models', 'a.safetensors'), join(models, 'diffusion_models', 'b.safetensors')], {
      env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }),
      windowsHide: true,
      encoding: 'utf8',
      timeout: 170_000
    })
    if (made.status !== 0) throw new Error(`the tiny models could not be made: ${made.stderr}`)
    // A second pair, twice as wide: A holds its large block matrices in w6a8 (written by the bundled engine), B is plain.
    const q = spawnSync(PYTHON, [GENERATOR, COMFY, join(models, 'diffusion_models', 'qa.safetensors'), join(models, 'diffusion_models', 'qb.safetensors'), ENGINE], {
      env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1' }),
      windowsHide: true,
      encoding: 'utf8',
      timeout: 170_000
    })
    if (q.status !== 0) throw new Error(`the w6a8 models could not be made: ${q.stderr}`)
  }, 360_000)
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

  it('extracts a LoRA: the script runs, the file is read back and moved into loras\\extracted', async () => {
    const svc = new ExtractService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0 })
    const events: ExtractJob[] = []
    svc.on('job', (j: ExtractJob) => events.push({ ...j }))
    const job = await svc.start({ ...DEFAULT_EXTRACT_RECIPE, kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors', rank: 4, outputName: 'tiny lora' })
    expect(job.status).toBe('running')
    await until(() => ['done', 'error', 'cancelled'].includes(svc.jobs()[0].status), 'the extract')
    const done = svc.jobs()[0]
    expect(done.error).toBeNull()
    expect(done.status).toBe('done')
    const out = done.output
    expect(out?.wslPath).toBe(win32.join(models, 'loras', 'extracted', 'tiny lora.safetensors'))
    expect(out?.loraName).toBe('extracted/tiny lora.safetensors')
    // four low-rank matrices, and the one changed bias saved as it is
    expect(out?.layers).toBe(4)
    expect(out?.diffs).toBe(1)
    expect(out?.verify?.ok).toBe(true)
    expect(existsSync(out!.wslPath)).toBe(true)
    expect(existsSync(`${out!.wslPath}.recipe.json`)).toBe(true)
    const header = await readSafetensorsHeader(out!.wslPath)
    expect(Object.keys(header.tensors).some((k) => k.endsWith('lora_up.weight'))).toBe(true)
    // the job folder is gone, and the progress was reported
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
    expect(events.some((e) => e.progress && e.progress.done > 0)).toBe(true)
  }, 200_000)

  it('compares the models: every layer is reported, the four changed matrices differ', async () => {
    const store = new DiffStore(join(dir, 'diff-store'))
    const svc = new DiffService({ settings, appVersion: 'test', helpersDir: HELPERS, results: store, progressMs: 0 })
    await svc.start({ kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors' })
    await until(() => ['done', 'error', 'cancelled'].includes(svc.state()?.status ?? ''), 'the comparison')
    const j = svc.state() as DiffJob
    expect(j.error).toBeNull()
    expect(j.status).toBe('done')
    expect(j.result?.layers.length).toBe(j.result?.summary.layers)
    expect(j.result?.layers.filter((l) => l.d2 > 0).length).toBeGreaterThanOrEqual(5)
    expect(j.result?.summary.unmatched).toBe(0)
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
  }, 200_000)

  it('unpacks a w6a8 model: it is called w6a8, and Extract and Compare read its real weights', async () => {
    const header = await readSafetensorsHeader(join(models, 'diffusion_models', 'qa.safetensors'))
    expect(describeModelFile('qa.safetensors', header).quantLabel).toBe('w6a8')

    const extract = new ExtractService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0 })
    await extract.start({ ...DEFAULT_EXTRACT_RECIPE, kind: 'diffusion', a: 'qa.safetensors', b: 'qb.safetensors', rank: 4, outputName: 'w6a8 lora' })
    await until(() => ['done', 'error', 'cancelled'].includes(extract.jobs()[0].status), 'the w6a8 extract')
    expect(extract.jobs()[0].error).toBeNull()
    expect(extract.jobs()[0].output?.quantized).toBe(true)
    expect(extract.jobs()[0].output?.verify?.ok).toBe(true)

    const svc = new DiffService({ settings, appVersion: 'test', helpersDir: HELPERS, results: new DiffStore(join(dir, 'diff-store-w6')), progressMs: 0 })
    await svc.start({ kind: 'diffusion', a: 'qa.safetensors', b: 'qb.safetensors' })
    await until(() => ['done', 'error', 'cancelled'].includes(svc.state()?.status ?? ''), 'the w6a8 comparison')
    const j = svc.state() as DiffJob
    expect(j.error).toBeNull()
    expect(j.result?.summary.quantized).toBe(true)
    expect(j.result?.summary.unmatched).toBe(0)
    // 10 matrices of the block are w6a8 and B changed at most 4 of them, so at least 6 differ by the w6a8 rounding alone (a few
    // percent). Codes read as weights would be far off.
    const rounding = j.result!.layers.filter((l) => l.d2 > 0 && Math.sqrt(l.d2 / l.a2) < 0.08)
    expect(rounding.length).toBeGreaterThanOrEqual(6)
  }, 200_000)

  it('stops a run on cancel and leaves nothing behind', async () => {
    const svc = new ExtractService({ settings, appVersion: 'test', helpersDir: HELPERS, progressMs: 0, killMs: 4000 })
    await svc.start({ ...DEFAULT_EXTRACT_RECIPE, kind: 'diffusion', a: 'a.safetensors', b: 'b.safetensors', rank: 4, outputName: 'cancelled lora' })
    const id = svc.jobs()[0].id
    const ended = await svc.cancel(id)
    // Either the cancel won (the usual case, the import of torch takes seconds) or the run was already over.
    expect(['cancelled', 'done']).toContain(ended.status)
    expect(readdirSync(join(base, 'lora-merge'))).toEqual([])
  }, 100_000)

  it('scores two images with SSIM, and says LPIPS is not installed (the bundled engine folder is used as it is)', async () => {
    const pics = join(dir, 'pics')
    mkdirSync(pics)
    const make = join(dir, 'make_pngs.py')
    writeFileSync(
      make,
      [
        'import sys',
        'from PIL import Image',
        'import random',
        'random.seed(1)',
        'a = Image.new("RGB", (64, 64))',
        'a.putdata([(random.randrange(256), random.randrange(256), 90) for _ in range(64 * 64)])',
        'a.save(sys.argv[1] + "/a.png")',
        'b = a.point(lambda v: min(255, v + 25))',
        'b.save(sys.argv[1] + "/b.png")',
        ''
      ].join('\n')
    )
    const made = spawnSync(PYTHON, [make, pics], { env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }), windowsHide: true, encoding: 'utf8', timeout: 60_000 })
    expect(made.status, made.stderr).toBe(0)
    const jobPath = join(dir, 'score-job.json')
    const pairs = [
      { a: join(pics, 'a.png'), b: join(pics, 'a.png') },
      { a: join(pics, 'a.png'), b: join(pics, 'b.png') }
    ]
    writeFileSync(jobPath, JSON.stringify({ engine: ENGINE, pairs, allowDownload: false }))
    const spec = buildScoreSpec(settings(), { jobDir: dir, scriptPath: SCORER, jobPath, lpipsDir: null })
    let summary: ReturnType<typeof parseScoreSummary> = null
    const lines: string[] = []
    const r = await runChild({ proc: null, cancelled: false }, { helpersDir: HELPERS, killMs: 4000 }, spec, (l) => {
      lines.push(l)
      const parsed = parseScoreLine(l, pairs.length)
      if (parsed?.type === 'result') summary = parsed.summary
    })
    expect(r.code, `${r.lastErrLine} ${lines.join(' | ')}`).toBe(0)
    expect(summary).not.toBeNull()
    const got = summary as unknown as { ssim: number[]; lpips: number[] | null; lpipsAbsent: { code: string } | null }
    expect(got.ssim[0]).toBeCloseTo(1, 3)
    expect(got.ssim[1]).toBeLessThan(1)
    expect(got.lpips).toBeNull()
    expect(got.lpipsAbsent?.code).toBe('notInstalled')
  }, 100_000)
})
