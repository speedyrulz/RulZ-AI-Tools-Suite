import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { QuantJob } from '@shared/quant'
import { pythonOf } from '../src/main/server/launch'
import { GUARD_MISSING_MESSAGE } from '../src/main/quant/winEngine'
import { GUARD, HELPERS, SHA, engineRun, finishBuild, inspectData, lastJob, manifest, setupWin, tick, until, type WinFake } from './quant-win-fakes'

// The quick quantize path on Windows: the engine runs through engine/win/mqo_run.py in the (fake) process host, in a
// real temp folder (models, base folder); the move into the models folder is the real moveNoOverwrite.

const recipe = { source: 'x.safetensors', format: 'nvfp4' as const, outputName: 'out' }
const made: WinFake[] = []

function setup(opts: Parameters<typeof setupWin>[0] = {}): WinFake {
  const f = setupWin(opts)
  made.push(f)
  return f
}

afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})

async function startRun(f: WinFake): Promise<QuantJob> {
  const job = await f.svc.start(recipe)
  await until(() => engineRun(f, 'build') !== null, 'build start')
  return job
}

const build = (f: WinFake): NonNullable<ReturnType<typeof engineRun>> => engineRun(f, 'build') as NonNullable<ReturnType<typeof engineRun>>
const runFile = (f: WinFake, name: string): string => win32.join(f.runDir, name)
const quantized = (f: WinFake, name: string): string => win32.join(f.models, 'diffusion_models', 'quantized', name)
const finished = (f: WinFake): Promise<void> => until(() => lastJob(f)?.status !== 'running', 'finish')

describe('QuantService read-only calls', () => {
  it('lists diffusion models, sorted', async () => {
    const f = setup({ files: ['diffusion_models/sub/c.safetensors', 'diffusion_models/notes.txt'] })
    expect(await f.svc.list()).toEqual(['a.safetensors', 'b.safetensors', 'sub/c.safetensors', 'x.safetensors'])
  })

  it('inspects a file and returns the source check without metadata', async () => {
    const f = setup()
    const info = await f.svc.inspect('x.safetensors')
    expect(info.problems).toEqual([])
    expect(info.sizeBytes).toBe(4000)
    expect(info.quantizableLayers).toBe(2)
    expect(info.estimates).toEqual({ int8_convrot: 128 + 140 + 0, w6a8: 128 + 256, nvfp4: 128 + 80 })
    expect(info.inspect).not.toHaveProperty('metadata')
    const spec = f.specs.find((s) => s.target[2] === 'inspect')!
    // Old: the WSL script held 'inspect' '<MODELS>/diffusion_models/x.safetensors' '--json' and CUDA_VISIBLE_DEVICES=.
    expect(spec.target).toEqual([pythonOf(f.tree.settings), win32.join(HELPERS, 'mqo_run.py'), 'inspect', f.source, '--json'])
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.memLimitBytes).toBeUndefined()
  })

  it('reports mqo errors, a missing file and unsafe names', async () => {
    const f = setup()
    f.inspectCode = 2
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual(['not a safetensors file'])
    expect((await f.svc.inspect('missing.safetensors')).problems[0]).toMatch(/not found/)
    await expect(f.svc.inspect('../etc/passwd')).rejects.toThrow(/not a name inside/)
  })

  it('blocks already quantized files', async () => {
    const f = setup()
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    expect((await f.svc.inspect('x.safetensors')).problems[0]).toMatch(/already quantized/)
  })

  it('probes after checking the bundled engine', async () => {
    const f = setup()
    const p = await f.svc.probe()
    expect(p).toMatchObject({ ok: true, installed: true, engineCommit: manifest.commit, python: '3.12.3', torch: '2.8.0', cuda: true })
    // Old: the first WSL script installed the engine (it held the manifest digest). Now the engine is checked in place.
    expect(f.verifyCalls).toEqual([{ dir: 'C:\\app\\engine', helpers: HELPERS }])
    expect(f.rentalStarts).toBe(0)
  })
})

describe('QuantService quick quantize', () => {
  it('runs the engine check, hash, build and move, writes the recipe and sidecar, and finishes done', async () => {
    const f = setup()
    const job = await startRun(f)
    expect(job.runDir).toBe(f.runDir)
    expect(job.recipe).toEqual({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    expect(f.hashCalls).toEqual([f.source])

    const b = build(f)
    // Old: the bash script held 'build' '<RUNDIR>/recipe.json' '--model' '<source>' '--out' '<RUNDIR>/out.safetensors'
    // and PYTHONPATH='<INSTALL>'. Now: the wrapper with exactly mqo's arguments, in the run folder.
    expect(b.spec.target).toEqual([
      pythonOf(f.tree.settings),
      win32.join(HELPERS, 'mqo_run.py'),
      'build',
      runFile(f, 'recipe.json'),
      '--model',
      f.source,
      '--out',
      runFile(f, 'out.safetensors')
    ])
    expect(b.spec.cwd).toBe(f.runDir)
    expect(b.spec.helpersDir).toBe(HELPERS)
    expect(b.spec.memLimitBytes).toBeUndefined()
    expect(b.spec.env).toMatchObject({ HF_HUB_OFFLINE: '1', RULZ_MQO_USER_DIR: runFile(f, 'comfy-user'), CUDA_VISIBLE_DEVICES: '-1', MQO_COMFY_ROOT: f.tree.comfy })
    expect(Object.keys(b.spec.env ?? {}).some((k) => k.toUpperCase() === 'RULZ_EXPECT_GPU')).toBe(false)
    const mqo = JSON.parse(readFileSync(runFile(f, 'recipe.json'), 'utf8'))
    expect(mqo).toMatchObject({ schema: 'mqo/1', kind: 'recipe', mode: 'reference', default_format: 'bf16', layers: { l0: 'nvfp4', l1: 'nvfp4' }, output_name: 'out.safetensors' })
    expect(mqo.model).toEqual({ name: 'x.safetensors', sha256: SHA })

    finishBuild(f, b)
    await finished(f)

    const done = lastJob(f)
    expect(done.error).toBeNull()
    expect(done.status).toBe('done')
    expect(done.stage).toBe('move')
    expect(done.finishedAt).toBe(1000)
    expect(done.progress).toEqual({ done: 2, total: 2 })
    expect(done.output).toEqual({
      wslPath: quantized(f, 'out.safetensors'),
      modelName: 'quantized/out.safetensors',
      sizeBytes: 3333,
      layers: { nvfp4: 2, bf16: 1 },
      sidecarPath: quantized(f, 'out.safetensors.recipe.json')
    })
    expect(f.jobs.map((j) => j.stage)).toEqual(expect.arrayContaining(['install', 'hash', 'build', 'move']))
    expect(f.jobs.some((j) => j.progress?.done === 1 && j.progress.total === 2)).toBe(true)

    const side = JSON.parse(readFileSync(quantized(f, 'out.safetensors.recipe.json'), 'utf8'))
    expect(side).toMatchObject({ app: 'RulZ Model Merger', appVersion: '9.9.9', kind: 'quick-quantize', engineCommit: manifest.commit, sourceSha256: SHA })
    expect(side.mqoRecipe.layers).toEqual({ l0: 'nvfp4', l1: 'nvfp4' })
    // Old: the move script held SRC='<RUNDIR>/out.safetensors' and DIR='<MODELS>/diffusion_models/quantized'.
    expect(f.moves).toEqual([{ from: runFile(f, 'out.safetensors'), toDir: win32.join(f.models, 'diffusion_models', 'quantized') }])
    expect(readFileSync(quantized(f, 'out.safetensors')).length).toBe(3333)
    expect(existsSync(runFile(f, 'out.safetensors'))).toBe(false)
    // Old: no `rm -f` script on success. Now: nothing is deleted.
    expect(f.unlinked).toEqual([])

    expect(existsSync(runFile(f, 'run.log'))).toBe(true)
    expect(f.svc.log('q-test-1')).toContain('[mqo] quantized 2/2 layers')
    expect(f.svc.log('q-test-1')).toContain(GUARD)
    expect(f.logs.map((l) => l.text).join('\n')).toContain('[mqo] quantized 1/2 layers')
    // Every log batch and the snapshot end with a line break, so appended batches never join two lines.
    expect(f.logs.every((l) => l.text.endsWith('\n'))).toBe(true)
    expect(f.svc.log('q-test-1').endsWith('\n')).toBe(true)
    expect(f.svc.jobs()).toHaveLength(1)
  })

  it('never overwrites a model of the same name: the result gets the next free name, its recipe file along', async () => {
    const f = setup()
    mkdirSync(win32.join(f.models, 'diffusion_models', 'quantized'), { recursive: true })
    writeFileSync(quantized(f, 'out.safetensors'), 'old model')
    writeFileSync(quantized(f, 'out.safetensors.recipe.json'), 'old recipe')
    await startRun(f)
    finishBuild(f, build(f))
    await finished(f)
    const done = lastJob(f)
    expect(done.status).toBe('done')
    expect(done.output).toMatchObject({ wslPath: quantized(f, 'out-2.safetensors'), modelName: 'quantized/out-2.safetensors', sidecarPath: quantized(f, 'out-2.safetensors.recipe.json') })
    expect(readFileSync(quantized(f, 'out.safetensors'), 'utf8')).toBe('old model')
    expect(readFileSync(quantized(f, 'out.safetensors.recipe.json'), 'utf8')).toBe('old recipe')
    expect(JSON.parse(readFileSync(quantized(f, 'out-2.safetensors.recipe.json'), 'utf8')).kind).toBe('quick-quantize')
  })

  it('a start whose checks are still running when the app quits launches nothing', async () => {
    const f = setup()
    const started = f.svc.start(recipe)
    await f.svc.dispose()
    await expect(started).rejects.toThrow('The app is closing.')
    expect(f.svc.jobs()).toHaveLength(0)
    // Old: no WSL script with ' build '. Now: no build was started and no run folder was made.
    expect(engineRun(f, 'build')).toBeNull()
    expect(existsSync(f.runDir)).toBe(false)
  })

  it('refuses invalid recipes, blocked sources and a second run', async () => {
    const f = setup()
    await expect(f.svc.start({ ...recipe, format: 'bf16' as never })).rejects.toThrow(/int8_convrot, w6a8 or nvfp4/)
    await expect(f.svc.start({ ...recipe, source: '../x.safetensors' })).rejects.toThrow(/not a name inside/)
    f.inspectJson = JSON.stringify(inspectData({ already_quantized: true }))
    await expect(f.svc.start(recipe)).rejects.toThrow(/already quantized/)
    // Another file now: the answer for the old one is not asked for again.
    writeFileSync(f.source, Buffer.alloc(4001))
    f.inspectJson = JSON.stringify(inspectData())
    expect(f.svc.jobs()).toHaveLength(0)
    await startRun(f)
    await expect(f.svc.start(recipe)).rejects.toThrow(/already going/)
  })

  it('sanitizes the output name, and refuses a name Windows keeps for a device', async () => {
    const f = setup()
    await expect(f.svc.start({ ...recipe, outputName: 'con' })).rejects.toThrow(/cannot be used as a file name on Windows/)
    expect(existsSync(f.runDir)).toBe(false)
    const job = await f.svc.start({ ...recipe, outputName: 'a/b:c.safetensors' })
    expect(job.recipe.outputName).toBe('a_b_c')
  })

  it('turns a memory-guard stop (exit 86) into an error naming the limit, and removes only its own files', async () => {
    const f = setup()
    await startRun(f)
    const b = build(f)
    b.err(`${GUARD}\n[mqo] quantized 1/2 layers\n`)
    writeFileSync(runFile(f, 'out.safetensors.partial'), 'part')
    b.err('mqo: RAM guard stopped the run (exit 86): mqo uses 31.2 GB, over the limit of 30.0 GB\n')
    b.exit(86)
    await finished(f)
    const j = lastJob(f)
    expect(j.status).toBe('error')
    // Old: /^mqo stopped to protect WSL's memory\./ and the breach text.
    expect(j.error).toMatch(/^The memory guard stopped the run/)
    expect(j.error).toContain('stop at 30.0 GB used by mqo or under 4.0 GB available')
    expect(j.error).toContain('mqo uses 31.2 GB, over the limit of 30.0 GB')
    // Old: one `rm -f -- 'out.safetensors.partial' 'out.safetensors'` in the run folder.
    expect(f.unlinked).toEqual([runFile(f, 'out.safetensors.partial'), runFile(f, 'out.safetensors'), runFile(f, 'out.safetensors.recipe.json')])
    expect(existsSync(runFile(f, 'out.safetensors.partial'))).toBe(false)
    expect(f.moves).toHaveLength(0)
  })

  it('a wrong GPU (exit 87) names the expected and the reported card', async () => {
    const f = setup()
    await startRun(f)
    build(f).err('mqo_run: wrong GPU: expected NVIDIA GeForce RTX 5090, got NVIDIA GeForce RTX 3090\n')
    build(f).exit(87)
    await finished(f)
    expect(lastJob(f).error).toBe('The run was stopped before any model was loaded: the engine sees the GPU "NVIDIA GeForce RTX 3090", not the chosen "NVIDIA GeForce RTX 5090".')
  })

  it('stops and fails a build whose progress comes before the memory guard line', async () => {
    const f = setup()
    await startRun(f)
    const b = build(f)
    b.err('[mqo] quantized 1/2 layers\n')
    await finished(f)
    expect(b.stops).toHaveLength(1)
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toBe(GUARD_MISSING_MESSAGE)
    expect(f.unlinked).toContain(runFile(f, 'out.safetensors.partial'))
    expect(f.moves).toHaveLength(0)
  })

  it('stops and fails a build when mqo says the memory guard is off', async () => {
    const f = setup()
    await startRun(f)
    const b = build(f)
    b.err('mqo: warning: could not read total RAM, so the RAM guard is off\n')
    await finished(f)
    expect(b.stops).toHaveLength(1)
    expect(lastJob(f).error).toBe(GUARD_MISSING_MESSAGE)
  })

  it('fails a build that ended well but never printed the memory guard line, and removes what it built', async () => {
    const f = setup()
    await startRun(f)
    const b = build(f)
    writeFileSync(runFile(f, 'out.safetensors'), 'x')
    b.say('{"bytes": 5, "layers": {}}\n')
    b.exit(0)
    await finished(f)
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toBe(GUARD_MISSING_MESSAGE)
    expect(f.moves).toHaveLength(0)
    expect(existsSync(runFile(f, 'out.safetensors'))).toBe(false)
  })

  it('shows mqo checked errors', async () => {
    const f = setup()
    await startRun(f)
    build(f).err(`${GUARD}\nmqo: error: the recipe does not match this model\n`)
    build(f).exit(2)
    await finished(f)
    expect(lastJob(f).error).toBe('mqo: the recipe does not match this model')
  })

  it('fails when the checksum cannot be read', async () => {
    const f = setup()
    f.hashError = new Error('EBUSY: resource busy or locked')
    await f.svc.start(recipe)
    await finished(f)
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toMatch(/checksum/)
    expect(engineRun(f, 'build')).toBeNull()
  })

  it('keeps the built file when only the move failed', async () => {
    const f = setup()
    f.moveError = new Error('The move failed.')
    await startRun(f)
    finishBuild(f, build(f))
    await finished(f)
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toContain('The move failed.')
    expect(lastJob(f).error).toContain(f.runDir)
    // Old: the cleanup removed only 'out.safetensors.partial', not 'out.safetensors'.
    expect(f.unlinked).toEqual([runFile(f, 'out.safetensors.partial')])
    expect(existsSync(runFile(f, 'out.safetensors'))).toBe(true)
    expect(existsSync(runFile(f, 'out.safetensors.recipe.json'))).toBe(true)
  })

  it('cancel stops the engine (Ctrl+C, closing the job, ending the host), then cleans up and reports cancelled', async () => {
    const f = setup({ killMs: 1000 })
    const job = await startRun(f)
    const b = build(f)
    b.err(`${GUARD}\n[mqo] quantized 20/312 layers\n`)
    await tick()
    f.svc.cancel(job.id)
    await finished(f)
    // Old: `kill -s INT 222` guarded by the start time 6000. Now: one stop of the host, each step waiting killMs.
    expect(b.stops).toEqual([{ ctrlCTimeoutMs: 1000, closeTimeoutMs: 1000, killTimeoutMs: 1000 }])
    expect(lastJob(f).status).toBe('cancelled')
    expect(lastJob(f).error).toBeNull()
    // Old: exactly one `rm -f --` script.
    expect(f.unlinked).toEqual([runFile(f, 'out.safetensors.partial'), runFile(f, 'out.safetensors'), runFile(f, 'out.safetensors.recipe.json')])
    // Free for another run afterwards.
    await expect(f.svc.start(recipe)).resolves.toBeTruthy()
  })

  it('a stop Windows does not confirm keeps every file and says so', async () => {
    const f = setup()
    const job = await startRun(f)
    const b = build(f)
    b.onStop = () => ({ exited: false, step: 'taskkill' })
    b.err(`${GUARD}\n`)
    writeFileSync(runFile(f, 'out.safetensors.partial'), 'part')
    f.svc.cancel(job.id)
    await finished(f)
    expect(lastJob(f).status).toBe('error')
    expect(lastJob(f).error).toMatch(/Windows did not confirm that the engine process ended/)
    expect(lastJob(f).error).toContain(`The job files were kept in ${f.runDir}`)
    expect(f.unlinked).toEqual([])
    expect(existsSync(runFile(f, 'out.safetensors.partial'))).toBe(true)
  })

  it('a cancel before the host named the process still stops it', async () => {
    const f = setup()
    f.holdBuildName = true
    const job = await startRun(f)
    const b = build(f)
    expect(b.info()).toBeNull()
    // Old: SIGINT waited for RULZ_PID. Now the host is stopped at once (without Ctrl+C when it has no process number).
    f.svc.cancel(job.id)
    await finished(f)
    expect(b.stops).toHaveLength(1)
    expect(lastJob(f).status).toBe('cancelled')
  })

  it('a cancel during the checksum stops it and starts no engine', async () => {
    const f = setup()
    let open!: () => void
    f.hashGate = new Promise<void>((r) => (open = r))
    const job = await f.svc.start(recipe)
    await until(() => f.hashCalls.length === 1, 'hash')
    f.svc.cancel(job.id)
    await finished(f)
    open()
    expect(lastJob(f).status).toBe('cancelled')
    expect(engineRun(f, 'build')).toBeNull()
  })

  it('cancel of an unknown run throws, and of a finished run returns it unchanged', async () => {
    const f = setup()
    expect(() => f.svc.cancel('nope')).toThrow(/not known/)
    await startRun(f)
    build(f).exit(1)
    await until(() => lastJob(f).status === 'error', 'finish')
    expect(f.svc.cancel('q-test-1').status).toBe('error')
  })

  it('caps the stored log', async () => {
    const f = setup()
    await startRun(f)
    build(f).err(`${GUARD}\n` + Array.from({ length: 2500 }, (_, i) => `noise ${i}`).join('\n') + '\n')
    await tick(20)
    const lines = f.svc.log('q-test-1').replace(/\n$/, '').split('\n')
    expect(lines).toHaveLength(2000)
    expect(lines[lines.length - 1]).toBe('noise 2499')
    build(f).exit(1)
    await until(() => lastJob(f).status === 'error', 'finish')
  })

  it('app quit stops a running build and waits for its cleanup', async () => {
    const f = setup()
    await startRun(f)
    const b = build(f)
    b.err(`${GUARD}\n`)
    await f.svc.dispose()
    expect(b.stops).toHaveLength(1)
    expect(lastJob(f).status).toBe('cancelled')
    expect(f.unlinked).toContain(runFile(f, 'out.safetensors.partial'))
  })
})
