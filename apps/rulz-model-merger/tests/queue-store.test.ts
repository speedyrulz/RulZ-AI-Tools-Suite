import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_EXTRACT_RECIPE } from '@shared/extract'
import { DEFAULT_LORA_MERGE_RECIPE } from '@shared/loraMerge'
import { DEFAULT_RECIPE } from '@shared/merge'
import { QUEUE_VERSION } from '@shared/queue'
import { freeOwnServerIfIdle } from '../src/main/queue/free'
import { NEWER_QUEUE_TEXT, QueueStore } from '../src/main/queue/store'
import {
  stableStringify,
  validateExtractRecipe,
  validateGridRequest,
  validateLoraMergeRecipe,
  validateMergeRecipe,
  validateMixBuildRequest,
  validateQuickQuantRecipe,
  validatePlace,
  validateTarget
} from '../src/main/queue/validate'

const dir = (): string => mkdtempSync(join(tmpdir(), 'rulz-queue-'))

describe('queue file', () => {
  it('a missing file is an empty queue', async () => {
    const s = new QueueStore(join(dir(), 'queue.json'))
    expect(await s.load()).toEqual({ file: null, notice: null, locked: null })
  })

  it('writes in order, with tmp + rename, and reads back', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    const s = new QueueStore(file)
    void s.save({ stopOnFailure: true, entries: [{ id: 'a' }] })
    void s.save({ stopOnFailure: false, entries: [{ id: 'a' }, { id: 'b' }] })
    await s.whenIdle()
    const r = await new QueueStore(file).load()
    expect(r.file).toMatchObject({ version: QUEUE_VERSION, stopOnFailure: false })
    expect(QUEUE_VERSION).toBe(2)
    expect(r.file?.entries).toHaveLength(2)
    expect(readdirSync(d).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('a damaged file is renamed, not deleted, and the queue starts empty with a message', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    writeFileSync(file, '{ not json')
    const s = new QueueStore(file, () => 123)
    const r = await s.load()
    expect(r.file).toBeNull()
    expect(r.notice).toContain('damaged')
    expect(readdirSync(d)).toContain('queue.damaged-123.json')
    expect(readFileSync(join(d, 'queue.damaged-123.json'), 'utf8')).toBe('{ not json')
    await s.save({ stopOnFailure: true, entries: [] })
    expect(readdirSync(d)).toContain('queue.json')
  })

  it('a file that is not a queue (no entries list) is damaged too', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    writeFileSync(file, JSON.stringify({ version: 1, entries: 'x' }))
    expect((await new QueueStore(file, () => 5).load()).notice).toContain('damaged')
  })

  it('a newer version is not read and not overwritten', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    const text = JSON.stringify({ version: QUEUE_VERSION + 1, entries: [{ future: true }] })
    writeFileSync(file, text)
    const s = new QueueStore(file)
    const r = await s.load()
    expect(r).toEqual({ file: null, notice: null, locked: NEWER_QUEUE_TEXT })
    await expect(s.save({ stopOnFailure: true, entries: [] })).rejects.toThrow()
    expect(readFileSync(file, 'utf8')).toBe(text)
  })

  it('a newer version with another shape is newer, not damaged', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    const text = JSON.stringify({ version: QUEUE_VERSION + 1, jobs: {} })
    writeFileSync(file, text)
    expect((await new QueueStore(file).load()).locked).toBe(NEWER_QUEUE_TEXT)
    expect(readFileSync(file, 'utf8')).toBe(text)
  })

  it('a file of version 1 (the WSL days) is read as it is, for the service to migrate', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    writeFileSync(file, JSON.stringify({ version: 1, stopOnFailure: false, entries: [{ id: 'x', wsl: { distro: 'U', comfyDir: '~/ComfyUI', modelsDir: '' } }] }))
    const r = await new QueueStore(file).load()
    expect(r.locked).toBeNull()
    expect(r.file).toMatchObject({ version: 1, stopOnFailure: false })
    expect(r.file?.entries).toHaveLength(1)
  })

  it('a write replaces the old file in one step and leaves no temporary file', async () => {
    const d = dir()
    const file = join(d, 'queue.json')
    writeFileSync(file, 'old')
    const s = new QueueStore(file)
    await s.save({ stopOnFailure: true, entries: [] })
    expect(JSON.parse(readFileSync(file, 'utf8'))).toMatchObject({ version: QUEUE_VERSION, app: 'RulZ Model Merger', entries: [] })
    expect(readdirSync(d)).toEqual(['queue.json'])
  })

  it('a write that cannot happen rejects (the queue then goes on in memory)', async () => {
    const d = dir()
    const blocker = join(d, 'blocker')
    writeFileSync(blocker, 'a file where a folder should be')
    const s = new QueueStore(join(blocker, 'queue.json'))
    await expect(s.save({ stopOnFailure: true, entries: [] })).rejects.toThrow()
    // A later write is still tried (the chain is not broken by the failure).
    await expect(s.save({ stopOnFailure: true, entries: [] })).rejects.toThrow()
  })
})

describe('free memory between jobs', () => {
  const client = (queue: { running: string[]; pending: string[] }, calls: string[], failFree = false) => ({
    queue: async () => queue,
    free: async () => {
      calls.push('free')
      if (failFree) throw new Error('refused')
    }
  })

  it('only on the own server that runs and is idle', async () => {
    const calls: string[] = []
    expect(await freeOwnServerIfIdle(() => ({ status: 'running', url: 'http://127.0.0.1:8188' }), () => client({ running: [], pending: [] }, calls))).toBe(true)
    expect(calls).toEqual(['free'])
  })

  it('not while the server has something running or pending', async () => {
    const calls: string[] = []
    expect(await freeOwnServerIfIdle(() => ({ status: 'running', url: 'u' }), () => client({ running: ['p'], pending: [] }, calls))).toBe(false)
    expect(await freeOwnServerIfIdle(() => ({ status: 'running', url: 'u' }), () => client({ running: [], pending: ['p'] }, calls))).toBe(false)
    expect(calls).toEqual([])
  })

  it('not when the own server is not running (a server of someone else is never asked)', async () => {
    const calls: string[] = []
    for (const status of ['stopped', 'starting', 'error'] as const) {
      expect(await freeOwnServerIfIdle(() => ({ status, url: 'u' }), () => client({ running: [], pending: [] }, calls))).toBe(false)
    }
    expect(await freeOwnServerIfIdle(() => ({ status: 'running', url: null }), () => client({ running: [], pending: [] }, calls))).toBe(false)
    expect(calls).toEqual([])
  })

  it('a failed /free or a failed look is not a failure', async () => {
    const calls: string[] = []
    expect(await freeOwnServerIfIdle(() => ({ status: 'running', url: 'u' }), () => client({ running: [], pending: [] }, calls, true))).toBe(false)
    expect(
      await freeOwnServerIfIdle(
        () => ({ status: 'running', url: 'u' }),
        () => ({
          queue: async () => {
            throw new Error('down')
          },
          free: async () => undefined
        })
      )
    ).toBe(false)
  })
})

describe('shape checks with hostile data', () => {
  const merge = {
    kind: 'checkpoint',
    mode: 'weighted',
    a: 'a.safetensors',
    b: 'b.safetensors',
    c: null,
    ratio: 0.5,
    multiplier: 1,
    blockNode: null,
    blocks: { 'in.0': 0.1 },
    clip: 'merge',
    vae: 'a',
    weightDtype: 'default',
    outputName: 'out',
    loras: [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }]
  }

  it('builds a new recipe from the known fields only', () => {
    const r = validateMergeRecipe({ ...merge, extra: 'dropped', __proto__: { evil: 1 } })
    expect(r).toEqual(merge)
    expect(Object.keys(r)).not.toContain('extra')
  })

  it('refuses wrong shapes with a plain message', () => {
    for (const bad of [null, 42, 'x', [], { ...merge, a: 5 }, { ...merge, ratio: '0.5' }, { ...merge, ratio: Infinity }, { ...merge, mode: 'rm -rf' }, { ...merge, loras: 'x' }, { ...merge, a: 'x\0y' }, { ...merge, blocks: { a: 'x' } }, { ...merge, outputName: 'x'.repeat(5000) }]) {
      expect(() => validateMergeRecipe(bad)).toThrow()
    }
  })

  it('refuses a forbidden block key and too many loras', () => {
    expect(() => validateMergeRecipe({ ...merge, blocks: JSON.parse('{"__proto__": 1}') })).toThrow()
    expect(() => validateMergeRecipe({ ...merge, loras: Array.from({ length: 11 }, () => merge.loras[0]) })).toThrow()
  })

  it('LoRA merge, extract, quantize and mix build', () => {
    const lora = { inputs: [{ name: 'a', weight: 1 }], mode: 'concat', rank: 8, dtype: 'source', outputName: 'o' }
    expect(validateLoraMergeRecipe({ ...lora, x: 1 })).toEqual(lora)
    expect(() => validateLoraMergeRecipe({ ...lora, inputs: [{ name: 'a' }] })).toThrow()
    expect(() => validateLoraMergeRecipe({ ...lora, inputs: Array.from({ length: 11 }, () => lora.inputs[0]) })).toThrow()
    expect(() => validateLoraMergeRecipe({ ...lora, mode: 'x' })).toThrow()

    const ex = { ...DEFAULT_EXTRACT_RECIPE, a: 'a', b: 'b', rank: 4, outputName: 'o' }
    expect(validateExtractRecipe({ ...ex, junk: 1 })).toEqual({ kind: ex.kind, a: 'a', b: 'b', rank: 4, outputName: 'o' })
    expect(() => validateExtractRecipe({ ...ex, rank: 'big' })).toThrow()

    const q = { source: 's.safetensors', format: 'nvfp4', outputName: 'o' }
    expect(validateQuickQuantRecipe({ ...q, junk: 1 })).toEqual(q)
    expect(() => validateQuickQuantRecipe({ ...q, format: 'mix' })).toThrow()
    expect(() => validateQuickQuantRecipe({ ...q, source: 1 })).toThrow()

    const m = { reportId: 'r', mixId: 'm', outputName: 'o' }
    expect(validateMixBuildRequest({ ...m, junk: 1 })).toEqual(m)
    expect(() => validateMixBuildRequest({ ...m, mixId: null })).toThrow()
  })

  it('sweep', () => {
    const grid = {
      recipe: merge,
      axis: { kind: 'ratio', loraIndex: null, values: [0, 0.5, 1] },
      prompts: ['a cat'],
      seed: 1,
      templatePath: 'C:\\w\\wf.json'
    }
    const r = validateGridRequest({ ...grid, junk: 1 })
    expect(r.axis.values).toEqual([0, 0.5, 1])
    expect('junk' in r).toBe(false)
    expect(() => validateGridRequest({ ...grid, axis: { kind: 'ratio', values: 'x' } })).toThrow()
    expect(() => validateGridRequest({ ...grid, axis: { ...grid.axis, kind: 'exec' } })).toThrow()
    expect(() => validateGridRequest({ ...grid, prompts: Array.from({ length: 9 }, () => 'p') })).toThrow()
    expect(() => validateGridRequest({ ...grid, templatePath: 5 })).toThrow()
    expect(() => validateGridRequest({ ...grid, axisY: 'x' })).toThrow()
  })

  it('target and folder settings', () => {
    expect(validateTarget(null)).toBeNull()
    expect(validateTarget({ mode: 'own', url: 'x' })).toEqual({ mode: 'own' })
    expect(validateTarget({ mode: 'url', url: 'http://h:8188' })).toEqual({ mode: 'url', url: 'http://h:8188' })
    expect(() => validateTarget({ mode: 'url' })).toThrow()
    expect(() => validateTarget({ mode: 'ftp' })).toThrow()
    expect(validatePlace(null)).toBeNull()
    expect(validatePlace({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '', extra: 1 })).toEqual({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' })
    // a distro of an old file is not copied
    expect(validatePlace({ distro: 'U', comfyDir: '~', modelsDir: '' })).toEqual({ comfyDir: '~', modelsDir: '' })
    expect(() => validatePlace({ comfyDir: 1, modelsDir: '' })).toThrow()
    expect(() => validatePlace({ comfyDir: 'C:\\x' })).toThrow()
  })

  it('stable JSON does not depend on key order', () => {
    expect(stableStringify({ b: 1, a: { d: [1, { z: 1, y: 2 }], c: null } })).toBe(stableStringify({ a: { c: null, d: [1, { y: 2, z: 1 }] }, b: 1 }))
    expect(stableStringify({ a: 1 })).not.toBe(stableStringify({ a: 2 }))
  })
})

describe('what the page sends comes through unchanged', () => {
  it('the defaults and a sweep with every optional field', () => {
    expect(validateMergeRecipe(DEFAULT_RECIPE)).toEqual(DEFAULT_RECIPE)
    expect(validateLoraMergeRecipe(DEFAULT_LORA_MERGE_RECIPE)).toEqual(DEFAULT_LORA_MERGE_RECIPE)
    expect(validateExtractRecipe(DEFAULT_EXTRACT_RECIPE)).toEqual(DEFAULT_EXTRACT_RECIPE)
    const recipe = { ...DEFAULT_RECIPE, mode: 'blocks' as const, blockNode: 'ModelMergeFlux1', blocks: { double_blocks_0: 0.25 }, loras: [{ name: 'l', strength: -1.5, clipStrength: 0 }] }
    const grid = {
      recipe,
      axis: { kind: 'blockRatio' as const, loraIndex: null, values: [0, 0.25, 0.5, 0.75, 1, 0.1, 0.2, 0.3], blockKeys: ['double_blocks_0'] },
      axisY: { kind: 'loraStrength' as const, loraIndex: 0, values: [0, 1] },
      rowKind: 'seeds' as const,
      prompts: ['x'.repeat(2000)],
      seed: 0,
      seeds: [1, 2, 3, 4],
      templatePath: 'C:\\w\\wf.json'
    }
    expect(validateGridRequest(grid)).toEqual(grid)
    const models = { ...grid, axis: { kind: 'modelFile' as const, loraIndex: null, values: [0, 1], models: ['a.safetensors', 'b.safetensors'] }, axisY: undefined }
    expect(validateGridRequest(models)).toEqual({ ...models, axisY: undefined })
    // Keep video clips: yes and no are kept apart from "not said" (an older queue file).
    for (const clips of [true, false]) expect(JSON.parse(JSON.stringify(validateGridRequest({ ...grid, clips })))).toEqual({ ...grid, clips })
    expect('clips' in validateGridRequest(grid)).toBe(false)
    for (const clips of ['yes', 1, null, {}]) expect(() => validateGridRequest({ ...grid, clips })).toThrow('video clips')
  })
})
