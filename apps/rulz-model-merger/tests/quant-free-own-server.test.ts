import { mkdirSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VERIFY } from '@shared/quant'
import type { FakeHosted } from './fixtures/fakeHosted'
import { destroyed, setupVast, startRun, workflow, type VastFake } from './quant-vast-fakes'
import { engineRun, finishBuild, inspectData, lastJob, manifest, putLpips, setupWin, SHA, until, type WinFake } from './quant-win-fakes'

// Before the engine starts on this PC, the app's own idle ComfyUI server is asked to unload its models.

const made: Array<WinFake | VastFake> = []
function setup(freeOwnServer?: () => Promise<boolean>): WinFake {
  const f = setupWin({ over: { freeOwnServer } })
  made.push(f)
  return f
}
afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})
const recipe = { source: 'x.safetensors', format: 'nvfp4' as const, outputName: 'out' }
const NOTE = 'was asked to unload its models'
const build = async (f: WinFake): Promise<FakeHosted> => {
  await until(() => !!engineRun(f, 'build'), 'the build')
  return engineRun(f, 'build') as FakeHosted
}

describe('the own server makes room for a Quantize run', () => {
  it('is asked once, before the engine starts, and the log says so', async () => {
    let started: boolean | null = null
    let calls = 0
    const f = setup(async () => {
      calls++
      started = !!engineRun(f, 'build')
      return true
    })
    await f.svc.start(recipe)
    finishBuild(f, await build(f))
    await until(() => lastJob(f).status !== 'running', 'the end')
    expect(lastJob(f).status).toBe('done')
    expect(calls).toBe(1)
    expect(started).toBe(false)
    await until(() => JSON.stringify(f.logs).includes(NOTE), 'the log line')
  })

  it('a server that was not asked, or a request that fails, changes nothing', async () => {
    for (const free of [async () => false, async () => Promise.reject(new Error('gone')), undefined]) {
      const f = setup(free)
      await f.svc.start(recipe)
      finishBuild(f, await build(f))
      await until(() => lastJob(f).status !== 'running', 'the end')
      expect(lastJob(f).status).toBe('done')
      expect(JSON.stringify(f.logs)).not.toContain(NOTE)
    }
  })

  it('a cancel while the server is asked starts no engine', async () => {
    let release = (): void => undefined
    let asked = false
    const f = setup(() => {
      asked = true
      return new Promise((resolve) => (release = () => resolve(true)))
    })
    const job = await f.svc.start(recipe)
    await until(() => asked, 'the request')
    const cancelled = f.svc.cancel(job.id)
    release()
    await cancelled
    await until(() => lastJob(f).status !== 'running', 'the end')
    expect(lastJob(f).status).toBe('cancelled')
    expect(engineRun(f, 'build')).toBeNull()
  })

  it('a run that stops at the checksum leaves the server alone', async () => {
    let calls = 0
    const f = setup(async () => {
      calls++
      return true
    })
    f.hashError = new Error('no')
    await f.svc.start(recipe)
    await until(() => lastJob(f).status === 'error', 'the end')
    expect(calls).toBe(0)
  })

  /** A workflow whose files are there; `asked` tells for every request whether the engine command had started. */
  function withWorkflow(command: string): { f: WinFake; asked: boolean[] } {
    const asked: boolean[] = []
    const f = setupWin({
      files: ['text_encoders/enc.safetensors', 'vae/sub/vae.safetensors'],
      over: {
        readFileText: async () => JSON.stringify(workflow()),
        freeOwnServer: async () => {
          asked.push(!!engineRun(f, command))
          return true
        }
      }
    })
    made.push(f)
    f.inspectJson = JSON.stringify({ ...inspectData(), metadata: {} })
    putLpips(f)
    return { f, asked }
  }
  const run = { workflowPath: 'C:\\w\\flow.json', prompts: ['a fox'], seeds: [11], device: { kind: 'gpu' as const, index: 0 } }

  it('a measurement on this PC asks before its engine starts', async () => {
    const { f, asked } = withWorkflow('run')
    await f.svc.startMeasure({ ...DEFAULT_MEASURE, ...run, source: 'x.safetensors' })
    await until(() => !!engineRun(f, 'run'), 'the measurement')
    expect(asked).toEqual([false])
    engineRun(f, 'run')?.exit(2)
    await until(() => f.measureJobs[f.measureJobs.length - 1].status === 'error', 'the end')
  })

  it('a verification asks before its engine starts', async () => {
    const { f, asked } = withWorkflow('verify')
    const target = win32.join(f.models, 'diffusion_models', 'quantized', 'x_int8.safetensors')
    mkdirSync(win32.dirname(target), { recursive: true })
    writeFileSync(target, 'quantized')
    writeFileSync(
      `${target}.recipe.json`,
      JSON.stringify({
        app: 'RulZ Model Merger',
        appVersion: '0.9.0',
        kind: 'quick-quantize',
        createdAt: '2026-11-30T10:00:00.000Z',
        recipe: { source: 'x.safetensors', format: 'int8_convrot', outputName: 'x_int8' },
        engineCommit: manifest.commit,
        sourceSha256: SHA,
        mqoRecipe: { schema: 'mqo/1', kind: 'recipe', model: { name: 'x.safetensors', sha256: SHA }, mode: 'reference', default_format: 'bf16', layers: { l0: 'int8_convrot' }, output_name: 'x_int8.safetensors' }
      })
    )
    await f.svc.startVerify({ ...DEFAULT_VERIFY, ...run, target: 'quantized/x_int8.safetensors' })
    await until(() => !!engineRun(f, 'verify'), 'the verification')
    expect(asked).toEqual([false])
    engineRun(f, 'verify')?.exit(2)
    await until(() => f.verifyJobs[f.verifyJobs.length - 1].status === 'error', 'the end')
  })

  it('a rental leaves the server of this PC alone', async () => {
    let calls = 0
    const f = setupVast({
      over: {
        freeOwnServer: async () => {
          calls++
          return true
        }
      }
    })
    made.push(f)
    const r = await startRun(f)
    destroyed(f, r, 1)
    await until(() => f.mjobs[f.mjobs.length - 1].status !== 'running', 'the end')
    expect(calls).toBe(0)
  })
})
