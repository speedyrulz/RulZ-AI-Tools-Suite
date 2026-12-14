import { EventEmitter } from 'node:events'
import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import type { QuantInspect, QuantJob, QuantLogEvent } from '@shared/quant'
import { QuantService } from '../src/main/quant/service'
import { manifestDigest } from '../src/main/quant/scripts'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/jeff/ComfyUI/models'
const INSTALL = '/home/jeff/.rulz-model-merger/mqo/abcdef012345'
const RUNDIR = '/home/jeff/.rulz-model-merger/quant/q-test-1'
const SHA = 'a'.repeat(64)
const manifest = { commit: 'abcdef0123456789abcdef0123456789abcdef01', version: '0.1.0', files: { 'mqo/a.py': 'b'.repeat(64) } }

const inspectData = (over: Partial<QuantInspect> = {}): QuantInspect => ({
  layers: [
    { name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null },
    { name: 'l1', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, dtype: 'bf16', protected: null },
    { name: 'emb', block: '', kind: 'emb', shape: [8, 8], params: 64, allowed: ['bf16'], bytes: { bf16: 128 }, dtype: 'bf16', protected: 'embedding' }
  ],
  total_params: 192,
  total_bytes: 384,
  tensor_count: 3,
  orig_dtype: 'bf16',
  arch: 'x',
  non_quantizable_bytes: 128,
  already_quantized: false,
  notes: [],
  ...over
})

interface Spawned {
  script: string
  child: EventEmitter & { stdout: EventEmitter; stderr: EventEmitter }
  out: (t: string) => void
  err: (t: string) => void
  close: (code: number | null) => void
}

interface Fake {
  svc: QuantService
  scripts: string[]
  spawned: Spawned[]
  written: Array<{ path: string; text: string }>
  jobs: QuantJob[]
  logs: QuantLogEvent[]
  inspectJson: string
  inspectCode: number
  statOut: string
  moveOut: string
  moveCalled: string[]
  clock: { t: number }
}

function setup(opts: { killMs?: number; settings?: Partial<typeof DEFAULT_SETTINGS.ownServer> } = {}): Fake {
  const f = {} as Fake
  f.scripts = []
  f.spawned = []
  f.written = []
  f.jobs = []
  f.logs = []
  f.moveCalled = []
  f.clock = { t: 1000 }
  f.inspectJson = JSON.stringify({ ...inspectData(), metadata: { huge: 'x' } })
  f.inspectCode = 0
  f.statOut = 'RULZ_SIZE=4000\nRULZ_AVAIL=999999999999\n'
  f.moveOut = `RULZ_SIDECAR=${MODELS}/diffusion_models/quantized/out.safetensors.recipe.json\nRULZ_MOVED=${MODELS}/diffusion_models/quantized/out.safetensors\n`
  const wsl: WslRunner = {
    run: async (_d, script) => {
      f.scripts.push(script)
      if (script.includes('RULZ_RUNDIR')) return { code: 0, stdout: `RULZ_RUNDIR=${RUNDIR}\n`, stderr: '' }
      if (script.includes('RULZ_INSTALLED')) return { code: 0, stdout: `RULZ_INSTALL=${INSTALL}\nRULZ_INSTALLED=skip\n`, stderr: '' }
      if (script.includes('RULZ_SIZE')) return { code: 0, stdout: f.statOut, stderr: '' }
      if (script.includes('-m mqo')) {
        return f.inspectCode === 0
          ? { code: 0, stdout: f.inspectJson, stderr: '' }
          : { code: f.inspectCode, stdout: '', stderr: 'mqo: error: not a safetensors file\n' }
      }
      if (script.includes('mv -n')) {
        f.moveCalled.push(script)
        return { code: 0, stdout: f.moveOut, stderr: '' }
      }
      if (script.includes('RULZ_MODEL|')) return { code: 0, stdout: 'RULZ_MODEL|b.safetensors\nRULZ_MODEL|a.safetensors\n', stderr: '' }
      if (script.includes('RULZ_GONE') || script.includes('rm -f --')) return { code: 0, stdout: '', stderr: '' }
      if (script.includes('RULZ_PYTHON') || script.includes('RULZ_COMFYDIR')) {
        return { code: 0, stdout: 'RULZ_COMFYDIR=1\nRULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6\nRULZ_NVIDIA=1\nRULZ_SYSTEMD=1\n', stderr: '' }
      }
      return { code: 0, stdout: `${MODELS}\n`, stderr: '' }
    },
    spawn: (_d, script) => {
      const child = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() })
      const sp: Spawned = {
        script,
        child,
        out: (t) => child.stdout.emit('data', Buffer.from(t)),
        err: (t) => child.stderr.emit('data', Buffer.from(t)),
        close: (code) => child.emit('close', code)
      }
      f.spawned.push(sp)
      return child as never
    }
  }
  f.svc = new QuantService({
    wsl,
    settings: () => ({ ...DEFAULT_SETTINGS.ownServer, comfyDir: '/home/jeff/ComfyUI', python: 'venv/bin/python', modelsDir: '', ...opts.settings }),
    appVersion: '9.9.9',
    engineDir: () => 'C:\\app\\engine',
    readManifest: () => JSON.stringify(manifest),
    newId: () => 'q-test-1',
    now: () => f.clock.t,
    toUnc: (_d, p) => `UNC:${p}`,
    writeText: async (path, text) => {
      f.written.push({ path, text })
    },
    killMs: opts.killMs ?? 20,
    logMs: 5,
    progressMs: 0
  })
  f.svc.on('job', (j: QuantJob) => f.jobs.push(j))
  f.svc.on('log', (e: QuantLogEvent) => f.logs.push(e))
  return f
}

const recipe = { source: 'x.safetensors', format: 'nvfp4' as const, outputName: 'out' }
const tick = (ms = 10): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function until(cond: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 200; i++) {
    if (cond()) return
    await tick(5)
  }
  throw new Error(`timed out waiting for ${label}`)
}

async function startRun(f: Fake): Promise<QuantJob> {
  const job = await f.svc.start(recipe)
  await until(() => f.spawned.length >= 1, 'hash spawn')
  return job
}

const finishHash = (f: Fake): void => {
  const h = f.spawned[0]
  h.out('RULZ_PID=111\nRULZ_START=5000\n')
  h.out(`${SHA}  ${MODELS}/diffusion_models/x.safetensors\n`)
  h.close(0)
}

const lastJob = (f: Fake): QuantJob => f.jobs[f.jobs.length - 1]

describe('QuantService read-only calls', () => {
  it('lists diffusion models, sorted', async () => {
    const f = setup()
    expect(await f.svc.list()).toEqual(['a.safetensors', 'b.safetensors'])
  })

  it('inspects a file and returns the source check without metadata', async () => {
    const f = setup()
    const info = await f.svc.inspect('x.safetensors')
    expect(info.problems).toEqual([])
    expect(info.sizeBytes).toBe(4000)
    expect(info.quantizableLayers).toBe(2)
    expect(info.estimates).toEqual({ int8_convrot: 128 + 140 + 0, nvfp4: 128 + 80 })
    expect(info.inspect).not.toHaveProperty('metadata')
    const mqo = f.scripts.find((s) => s.includes('-m mqo'))!
    expect(mqo).toContain(`'inspect' '${MODELS}/diffusion_models/x.safetensors' '--json'`)
    expect(mqo).toContain('CUDA_VISIBLE_DEVICES=')
  })

  it('reports mqo errors, a missing file and unsafe names', async () => {
    const f = setup()
    f.inspectCode = 2
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual(['not a safetensors file'])
    f.statOut = ''
    expect((await f.svc.inspect('x.safetensors')).problems[0]).toMatch(/not found/)
    await expect(f.svc.inspect('../etc/passwd')).rejects.toThrow(/not a name inside/)
  })

  it('blocks already quantized files', async () => {
    const f = setup()
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    expect((await f.svc.inspect('x.safetensors')).problems[0]).toMatch(/already quantized/)
  })

  it('probes after installing the engine', async () => {
    const f = setup()
    const p = await f.svc.probe()
    expect(p).toMatchObject({ ok: true, installed: true, engineCommit: manifest.commit, python: '3.12.3', torch: '2.8.0', cuda: true })
    expect(f.scripts[0]).toContain(manifestDigest(manifest))
  })
})

describe('QuantService quick quantize', () => {
  it('runs install, hash, build and move, writes the recipe and sidecar, and finishes done', async () => {
    const f = setup()
    const job = await startRun(f)
    expect(job.runDir).toBe(RUNDIR)
    expect(job.recipe).toEqual({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')

    const build = f.spawned[1]
    expect(build.script).toContain(`'build' '${RUNDIR}/recipe.json' '--model' '${MODELS}/diffusion_models/x.safetensors' '--out' '${RUNDIR}/out.safetensors'`)
    expect(build.script).toContain(`PYTHONPATH='${INSTALL}'`)
    const recipeFile = f.written.find((w) => w.path === `UNC:${RUNDIR}/recipe.json`)!
    const mqo = JSON.parse(recipeFile.text)
    expect(mqo).toMatchObject({ schema: 'mqo/1', kind: 'recipe', mode: 'reference', default_format: 'bf16', layers: { l0: 'nvfp4', l1: 'nvfp4' }, output_name: 'out.safetensors' })
    expect(mqo.model).toEqual({ name: 'x.safetensors', sha256: SHA })

    build.out('RULZ_PID=222\nRULZ_START=6000\n')
    build.err('[mqo] quantized 1/2 layers\n[mqo] quantized 2/2 layers\n')
    build.out('{\n "out": "x", "bytes": 3333, "layers": {"nvfp4": 2, "bf16": 1}\n}\n')
    build.close(0)
    await until(() => lastJob(f).status !== 'running', 'finish')

    const done = lastJob(f)
    expect(done.status).toBe('done')
    expect(done.stage).toBe('move')
    expect(done.finishedAt).toBe(1000)
    expect(done.progress).toEqual({ done: 2, total: 2 })
    expect(done.output).toEqual({
      wslPath: `${MODELS}/diffusion_models/quantized/out.safetensors`,
      modelName: 'quantized/out.safetensors',
      sizeBytes: 3333,
      layers: { nvfp4: 2, bf16: 1 },
      sidecarPath: `${MODELS}/diffusion_models/quantized/out.safetensors.recipe.json`
    })
    expect(f.jobs.map((j) => j.stage)).toEqual(expect.arrayContaining(['install', 'hash', 'build', 'move']))
    expect(f.jobs.some((j) => j.progress?.done === 1 && j.progress.total === 2)).toBe(true)

    const side = JSON.parse(f.written.find((w) => w.path === `UNC:${RUNDIR}/out.safetensors.recipe.json`)!.text)
    expect(side).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', kind: 'quick-quantize', engineCommit: manifest.commit, sourceSha256: SHA })
    expect(side.mqoRecipe.layers).toEqual({ l0: 'nvfp4', l1: 'nvfp4' })
    expect(f.moveCalled[0]).toContain(`SRC='${RUNDIR}/out.safetensors'`)
    expect(f.moveCalled[0]).toContain(`DIR='${MODELS}/diffusion_models/quantized'`)
    expect(f.scripts.some((s) => s.includes("rm -f -- '"))).toBe(false)

    expect(f.written.some((w) => w.path === `UNC:${RUNDIR}/run.log`)).toBe(true)
    expect(f.svc.log('q-test-1')).toContain('[mqo] quantized 2/2 layers')
    expect(f.svc.log('q-test-1')).not.toContain('RULZ_PID')
    expect(f.logs.map((l) => l.text).join('\n')).toContain('[mqo] quantized 1/2 layers')
    // Every log batch and the snapshot end with a line break, so appended batches never join two lines.
    expect(f.logs.every((l) => l.text.endsWith('\n'))).toBe(true)
    expect(f.svc.log('q-test-1').endsWith('\n')).toBe(true)
    expect(f.svc.jobs()).toHaveLength(1)
  })

  it('a start whose checks are still running when the app quits launches nothing', async () => {
    const f = setup()
    const started = f.svc.start(recipe)
    await f.svc.dispose()
    await expect(started).rejects.toThrow('The app is closing.')
    expect(f.svc.jobs()).toHaveLength(0)
    expect(f.scripts.some((s) => s.includes(' build '))).toBe(false)
  })

  it('refuses invalid recipes, blocked sources and a second run', async () => {
    const f = setup()
    await expect(f.svc.start({ ...recipe, format: 'bf16' as never })).rejects.toThrow(/int8_convrot or nvfp4/)
    await expect(f.svc.start({ ...recipe, source: '../x.safetensors' })).rejects.toThrow(/not a name inside/)
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    await expect(f.svc.start(recipe)).rejects.toThrow(/already quantized/)
    f.inspectJson = JSON.stringify(inspectData())
    expect(f.svc.jobs()).toHaveLength(0)
    await startRun(f)
    await expect(f.svc.start(recipe)).rejects.toThrow(/already going/)
  })

  it('sanitizes the output name', async () => {
    const f = setup()
    const job = await f.svc.start({ ...recipe, outputName: 'a/b:c.safetensors' })
    expect(job.recipe.outputName).toBe('a_b_c')
  })

  it('turns an mqo RAM-guard stop into an error and removes only its own partial files', async () => {
    const f = setup()
    await startRun(f)
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')
    f.spawned[1].out('RULZ_PID=222\nRULZ_START=6000\n')
    f.spawned[1].err('mqo: RAM guard stopped the run (exit 86): out of memory\n')
    f.spawned[1].close(86)
    await until(() => lastJob(f).status !== 'running', 'finish')
    const j = lastJob(f)
    expect(j.status).toBe('error')
    expect(j.error).toMatch(/^mqo stopped to protect WSL's memory\./)
    expect(j.error).toContain('out of memory')
    const clean = f.scripts.filter((s) => s.includes('rm -f --'))
    expect(clean).toHaveLength(1)
    expect(clean[0]).toContain(`rm -f -- 'out.safetensors.partial' 'out.safetensors'`)
    expect(clean[0]).toContain(`cd -- '${RUNDIR}'`)
    expect(f.moveCalled).toHaveLength(0)
  })

  it('shows mqo checked errors', async () => {
    const f = setup()
    await startRun(f)
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')
    f.spawned[1].err('mqo: error: the recipe does not match this model\n')
    f.spawned[1].close(2)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).error).toBe('mqo: the recipe does not match this model')
  })

  it('fails when the checksum cannot be read', async () => {
    const f = setup()
    await startRun(f)
    f.spawned[0].err('sha256sum: x: No such file\n')
    f.spawned[0].close(1)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toMatch(/checksum/)
  })

  it('keeps the built file when only the move failed', async () => {
    const f = setup()
    f.moveOut = 'RULZ_ERR=The move failed.\n'
    await startRun(f)
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')
    f.spawned[1].out('{"bytes": 5, "layers": {}}\n')
    f.spawned[1].close(0)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toContain('The move failed.')
    expect(lastJob(f).error).toContain(RUNDIR)
    const clean = f.scripts.find((s) => s.includes("rm -f -- '"))!
    expect(clean).toContain(`rm -f -- 'out.safetensors.partial'\n`)
    expect(clean).not.toContain("'out.safetensors'\n")
  })

  it('cancel sends SIGINT to the recorded pid and start time, then cleans up and reports cancelled', async () => {
    const f = setup({ killMs: 1000 })
    const job = await startRun(f)
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')
    f.spawned[1].out('RULZ_PID=222\nRULZ_START=6000\n')
    f.spawned[1].err('[mqo] quantized 20/312 layers\n')
    await tick()
    f.svc.cancel(job.id)
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 222')), 'SIGINT')
    const stop = f.scripts.find((s) => s.includes('kill -s INT 222'))!
    expect(stop).toContain(`[ "$ST" = '6000' ]`)
    f.spawned[1].close(130)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).status).toBe('cancelled')
    expect(lastJob(f).error).toBeNull()
    expect(f.scripts.some((s) => s.includes('kill -s KILL'))).toBe(false)
    expect(f.scripts.filter((s) => s.includes('rm -f --'))).toHaveLength(1)
    // Free for another run afterwards.
    await expect(f.svc.start(recipe)).resolves.toBeTruthy()
  })

  it('sends SIGKILL when the process is still alive after the wait', async () => {
    const f = setup({ killMs: 15 })
    const job = await startRun(f)
    finishHash(f)
    await until(() => f.spawned.length === 2, 'build spawn')
    f.spawned[1].out('RULZ_PID=222\nRULZ_START=6000\n')
    await tick()
    f.svc.cancel(job.id)
    await until(() => f.scripts.some((s) => s.includes('kill -s KILL 222')), 'SIGKILL')
    f.spawned[1].close(137)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).status).toBe('cancelled')
  })

  it('a cancel before the pid is known stops the process as soon as it reports', async () => {
    const f = setup()
    const job = await startRun(f)
    f.svc.cancel(job.id)
    await tick(20)
    expect(f.scripts.some((s) => s.includes('kill -s INT'))).toBe(false)
    f.spawned[0].out('RULZ_PID=111\nRULZ_START=5000\n')
    await until(() => f.scripts.some((s) => s.includes('kill -s INT 111')), 'SIGINT')
    f.spawned[0].close(130)
    await until(() => lastJob(f).status !== 'running', 'finish')
    expect(lastJob(f).status).toBe('cancelled')
    expect(f.spawned).toHaveLength(1)
  })

  it('cancel of an unknown run throws, and of a finished run returns it unchanged', async () => {
    const f = setup()
    expect(() => f.svc.cancel('nope')).toThrow(/not known/)
    await startRun(f)
    f.spawned[0].close(1)
    await until(() => lastJob(f).status === 'error', 'finish')
    expect(f.svc.cancel('q-test-1').status).toBe('error')
  })

  it('caps the stored log', async () => {
    const f = setup()
    await startRun(f)
    f.spawned[0].err(Array.from({ length: 2500 }, (_, i) => `noise ${i}`).join('\n') + '\n')
    const lines = f.svc.log('q-test-1').replace(/\n$/, '').split('\n')
    expect(lines).toHaveLength(2000)
    expect(lines[lines.length - 1]).toBe('noise 2499')
    f.spawned[0].close(1)
    await until(() => lastJob(f).status === 'error', 'finish')
  })
})
