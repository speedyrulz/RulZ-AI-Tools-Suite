import { EventEmitter } from 'node:events'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { combineMemoryProblem, DEFAULT_COMBINE_RECIPE } from '@shared/combine'
import { DEFAULT_RECIPE } from '@shared/merge'
import { memoryProblem } from '../src/main/extract/check'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { BusyError } from '../src/main/queue/busy'
import { heavyBusyWhat } from '../src/main/queue/busy-what'
import { makeLoraEnv } from './lora-env'

const env = makeLoraEnv()
afterAll(() => env.cleanup())

const GIB = 1024 ** 3

interface Calls {
  /** Folders whose free space was asked on Windows. */
  freeAsked: string[]
}

const RULZ_BASE = 'C:\\Users\\j\\rulz-base'

function make(
  over: Partial<Record<'merge' | 'lora' | 'extract' | 'combine' | 'quant' | 'grids', unknown>> = {},
  opts: {
    /** Free bytes by folder, when it differs (the LoRA merge asks for two folders). */
    freeFor?: (dir: string) => number | null
    outputFree?: number | null
    record?: boolean
    readFile?: (p: string) => Promise<string>
    settings?: AdapterServices['settings']
  } = {}
) {
  const calls: Calls = { freeAsked: [] }
  const services = {
    merge: Object.assign(new EventEmitter(), { jobs: () => [], isBusy: () => false }, over.merge ?? {}),
    lora: Object.assign(new EventEmitter(), { jobs: () => [] }, over.lora ?? {}),
    extract: Object.assign(new EventEmitter(), { jobs: () => [] }, over.extract ?? {}),
    combine: Object.assign(new EventEmitter(), { jobs: () => [] }, over.combine ?? {}),
    quant: Object.assign(new EventEmitter(), { jobs: () => [], cancel: () => undefined }, over.quant ?? {}),
    grids: Object.assign(new EventEmitter(), {}, over.grids ?? {}),
    settings: opts.settings ?? env.settings,
    ownRecord: () => (opts.record === false ? null : { baseDir: RULZ_BASE }),
    freeSpace: async (dir: string) => {
      calls.freeAsked.push(dir)
      return opts.freeFor ? opts.freeFor(dir) : (opts.outputFree ?? null)
    },
    readFile: opts.readFile
  }
  return { adapters: buildAdapters(services as unknown as AdapterServices), calls, services }
}

const mergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'out' }
const info = (size: number | null): unknown => ({ name: 'x', readable: true, sizeBytes: size })
const check = (over: Record<string, unknown> = {}): unknown => ({ a: info(5 * GIB), b: info(4 * GIB), c: null, problems: [], warnings: [], ramNeededBytes: null, ramFreeBytes: null, ...over })

describe('merge adapter precheck', () => {
  it('memory over 0.8 of what is free is a soft memory case with the page\'s words; below it is not', async () => {
    const tight = make({ merge: { inspect: async () => check({ ramNeededBytes: 40 * GIB, ramFreeBytes: 45 * GIB }) } })
    expect((await tight.adapters.merge.precheck(mergeRecipe)).memory).toEqual({
      hard: false,
      message: 'The merge may need about 40.0 GiB of memory and only 45.0 GiB is free. It may run slowly or fail.'
    })
    const ok = make({ merge: { inspect: async () => check({ ramNeededBytes: 35 * GIB, ramFreeBytes: 45 * GIB }) } })
    expect((await ok.adapters.merge.precheck(mergeRecipe)).memory).toBeNull()
    const unknown = make({ merge: { inspect: async () => check() } })
    expect((await unknown.adapters.merge.precheck(mergeRecipe)).memory).toBeNull()
  })

  it('inspect problems are kept; the largest source against the free space of the output folder', async () => {
    const m = make({ merge: { inspect: async () => check({ problems: ['A is not compatible with B.'] }) } }, { outputFree: 1000 * 1024 })
    const r = await m.adapters.merge.precheck(mergeRecipe)
    expect(r.problems[0]).toBe('A is not compatible with B.')
    expect(r.problems[1]).toContain('needs about 5.0 GiB')
    // The folder asked is the own server's output folder.
    expect(m.calls.freeAsked).toEqual([`${RULZ_BASE}\\output`])
  })

  it('unknown free space or an unknown size never blocks, and a server by URL has no folder to ask', async () => {
    const unknownFree = make({ merge: { inspect: async () => check() } }, { outputFree: null })
    expect((await unknownFree.adapters.merge.precheck(mergeRecipe)).problems).toEqual([])
    const noSize = make({ merge: { inspect: async () => check({ a: info(null), b: info(null) }) } }, { outputFree: 1 })
    expect((await noSize.adapters.merge.precheck(mergeRecipe)).problems).toEqual([])
    const url = make({ merge: { inspect: async () => check() } }, { outputFree: 1, record: false })
    expect((await url.adapters.merge.precheck(mergeRecipe)).problems).toEqual([])
    expect(url.calls.freeAsked).toEqual([])
  })

  it('a merge needs a target, and uses local files only when it goes to the own server', () => {
    const m = make()
    expect(m.adapters.merge.needsTarget).toBe(true)
    expect(m.adapters.merge.usesLocalFiles({ mode: 'own' })).toBe(true)
    expect(m.adapters.merge.usesLocalFiles({ mode: 'url', url: 'http://h:1' })).toBe(false)
    expect(m.adapters.grid.needsTarget).toBe(true)
    expect(m.adapters.grid.usesLocalFiles({ mode: 'own' })).toBe(false)
    for (const k of ['loraMerge', 'extract', 'quantize', 'quantMix'] as const) expect(m.adapters[k].usesLocalFiles(null)).toBe(true)
  })
})

describe('extract adapter precheck', () => {
  const ex = (needed: number | null, free: number | null, problems: string[] = []) =>
    make({ extract: { inspect: async () => ({ a: null, b: null, problems, warnings: [], ramNeededBytes: needed, ramFreeBytes: free }) } })
  const recipe = { kind: 'diffusion', a: 'a', b: 'b', rank: 8, outputName: 'o' }

  it('takes the memory sentence out of the problems and hands it over as a hard memory case', async () => {
    const text = memoryProblem(30 * GIB, 10 * GIB)
    const r = await ex(30 * GIB, 10 * GIB, ['Model A was not found.', text]).adapters.extract.precheck(recipe)
    expect(r.problems).toEqual(['Model A was not found.'])
    expect(r.memory).toEqual({ hard: true, message: text })
    expect(text).toBe('This needs about 30.0 GiB of memory and only 10.0 GiB is free. Close other programs or use a lower rank.')
  })

  it('enough memory or unknown memory is no memory case', async () => {
    expect((await ex(10 * GIB, 30 * GIB).adapters.extract.precheck(recipe)).memory).toBeNull()
    expect((await ex(null, null).adapters.extract.precheck(recipe)).memory).toBeNull()
  })
})

describe('combine adapter', () => {
  const recipe = { ...DEFAULT_COMBINE_RECIPE, a: 'a', tunes: [{ name: 'b', weight: 1 }, { name: 'c', weight: 0.5 }], outputName: 'o' }
  const co = (needed: number | null, free: number | null, problems: string[] = []) =>
    make({ combine: { inspect: async (r: object) => ({ a: null, tunes: [], problems: 'outputName' in r ? ['name'] : problems, warnings: [], ramNeededBytes: needed, ramFreeBytes: free }) } }).adapters.combine

  it('takes the memory sentence out of the problems and hands it over as a hard memory case', async () => {
    const text = combineMemoryProblem(3 * GIB, 1 * GIB)
    expect(await co(3 * GIB, 1 * GIB, ['Choose fine-tune 2.', text]).precheck(recipe)).toEqual({ problems: ['Choose fine-tune 2.'], memory: { hard: true, message: text } })
    expect(await co(1 * GIB, 3 * GIB).precheck(recipe)).toEqual({ problems: [], memory: null })
    expect((await co(null, null).precheck(recipe)).memory).toBeNull()
  })

  it('needs no server, works on files on this PC, names the job, and takes only a whole recipe', () => {
    const c = co(null, null)
    expect([c.needsTarget, c.usesLocalFiles(null), c.title(recipe)]).toEqual([false, true, 'Combine: o'])
    expect(c.validate({ ...recipe, extra: 1 })).toEqual(recipe)
    for (const bad of [null, {}, { ...recipe, kind: 'lora' }, { ...recipe, method: 'x' }, { ...recipe, keep: 'a' }, { ...recipe, seed: NaN }, { ...recipe, textEncoder: 'b' }, { ...recipe, tunes: 'x' }, { ...recipe, tunes: [{ name: 'b' }] }, { ...recipe, tunes: Array(6).fill({ name: 'b', weight: 1 }) }]) {
      expect(() => c.validate(bad)).toThrow()
    }
  })
})

describe('LoRA merge adapter precheck', () => {
  const recipe = { inputs: [{ name: 'a', weight: 1 }], mode: 'concat', rank: 8, dtype: 'source', outputName: 'o' }
  const staging = join(env.base, 'lora-merge')
  const lm = (est: number | null, freeFor: (dir: string) => number | null, settings?: AdapterServices['settings']) =>
    make({ lora: { inspect: async () => ({ problems: [], warnings: [], estimatedBytes: est }) } }, { freeFor, settings })

  it('the estimate against the smaller free space of the models folder and the staging folder; unknown numbers never block', async () => {
    const small = lm(5 * GIB, (d) => (d === staging ? 1000 : 100_000_000_000))
    const got = (await small.adapters.loraMerge.precheck(recipe)).problems[0]
    expect(got).toContain('needs about 5.0 GiB')
    expect(got).toContain('only 0.0 GiB free')
    // The two folders asked are the models folder (as the service resolves it) and the staging folder.
    expect(small.calls.freeAsked.sort()).toEqual([env.models, staging].sort())
    const smallModels = lm(5 * GIB, (d) => (d === env.models ? 1000 : 100_000_000_000))
    expect((await smallModels.adapters.loraMerge.precheck(recipe)).problems[0]).toContain('needs about 5.0 GiB')
    expect((await lm(5 * GIB, () => null).adapters.loraMerge.precheck(recipe)).problems).toEqual([])
    expect((await lm(5 * GIB, (d) => (d === staging ? 1000 : null)).adapters.loraMerge.precheck(recipe)).problems[0]).toContain('needs about 5.0 GiB')
    expect((await lm(null, () => 1).adapters.loraMerge.precheck(recipe)).problems).toEqual([])
    expect((await lm(1000, () => 100_000).adapters.loraMerge.precheck(recipe)).problems).toEqual([])
  })

  it('a missing models folder gives no disk problem (the service reports the folder itself)', async () => {
    const nowhere = lm(5 * GIB, () => 1, () => ({ ...env.settings(), modelsDir: join(env.dir, 'nowhere') }))
    expect((await nowhere.adapters.loraMerge.precheck(recipe)).problems).toEqual([])
  })
})

describe('stamps', () => {
  const grid = { recipe: mergeRecipe, axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['p'], seed: 1, templatePath: 'C:\\w\\wf.json' }

  it('a sweep is stamped with the SHA-256 of the workflow text, a byte order mark dropped like the service does', async () => {
    const same = async (p: string) => (p === 'C:\\w\\wf.json' ? '{"a":1}' : '')
    const bom = async () => '\uFEFF{"a":1}'
    const other = async () => '{"a":2}'
    const a = await make({}, { readFile: same }).adapters.grid.stamp(grid)
    const b = await make({}, { readFile: bom }).adapters.grid.stamp(grid)
    const c = await make({}, { readFile: other }).adapters.grid.stamp(grid)
    expect(a).toMatch(/^[0-9a-f]{64}$/)
    expect(b).toBe(a)
    expect(c).not.toBe(a)
    await expect(
      make({}, {
        readFile: async () => {
          throw new Error('ENOENT')
        }
      }).adapters.grid.stamp(grid)
    ).rejects.toThrow('ENOENT')
  })

  it('a mix build is stamped with the mix settings, the report and its source file', async () => {
    const report = (settings: unknown, source: string | null, sha = 'r1') => ({
      report: async () => ({ meta: { reportSha256: sha, source }, mixes: [{ id: 'm', settings }] })
    })
    const req = { reportId: 'r', mixId: 'm', outputName: 'o' }
    const base = await make({ quant: report({ pins: { a: 1, b: 2 }, cap: 3 }, 'x.safetensors') }).adapters.quantMix.stamp(req)
    // the same data in another key order
    expect(await make({ quant: report({ cap: 3, pins: { b: 2, a: 1 } }, 'x.safetensors') }).adapters.quantMix.stamp(req)).toBe(base)
    // changed settings, another source file (setReportSource), another report
    expect(await make({ quant: report({ pins: { a: 1, b: 9 }, cap: 3 }, 'x.safetensors') }).adapters.quantMix.stamp(req)).not.toBe(base)
    expect(await make({ quant: report({ pins: { a: 1, b: 2 }, cap: 3 }, 'y.safetensors') }).adapters.quantMix.stamp(req)).not.toBe(base)
    expect(await make({ quant: report({ pins: { a: 1, b: 2 }, cap: 3 }, 'x.safetensors', 'r2') }).adapters.quantMix.stamp(req)).not.toBe(base)
    await expect(make({ quant: { report: async () => ({ meta: {}, mixes: [] }) } }).adapters.quantMix.stamp(req)).rejects.toThrow('not saved any more')
  })

  it('a mix whose report has no source file is refused the way Build refuses it', async () => {
    const q = make({ quant: { report: async () => ({ meta: { source: null }, mixes: [] }) } })
    expect((await q.adapters.quantMix.precheck({ reportId: 'r', mixId: 'm', outputName: 'o' })).problems).toEqual(['Pick the model file this report was measured on first.'])
  })
})

describe('jobs', () => {
  it('a sweep that is done with failed cells reports the count; find asks the service', async () => {
    const job = { id: 'g1', status: 'done', error: null, cells: [{ status: 'done' }, { status: 'error' }, { status: 'error' }] }
    const m = make({ grids: { start: async () => job, getJob: async (id: string) => (id === 'g1' ? job : null) } })
    expect(await m.adapters.grid.start({})).toEqual({ id: 'g1', status: 'done', error: null, failedCells: 2 })
    expect(await m.adapters.grid.find('g1')).toMatchObject({ failedCells: 2 })
    expect(await m.adapters.grid.find('nope')).toBeNull()
  })

  it('events are mapped, and the unsubscribe stops them', () => {
    const m = make()
    const seen: unknown[] = []
    const off = m.adapters.extract.onJob((j) => seen.push(j))
    m.services.extract.emit('job', { id: 'e1', status: 'saving', error: null, extra: 1 })
    off()
    m.services.extract.emit('job', { id: 'e1', status: 'done', error: null })
    expect(seen).toEqual([{ id: 'e1', status: 'saving', error: null }])
  })
})

describe('what counts as busy', () => {
  const idle = {
    merge: { isBusy: () => false },
    lora: { isBusy: () => false, isTableRunning: () => false },
    extract: { isBusy: false },
    combine: { isBusy: false },
    diff: { isBusy: false },
    quant: { isBusy: () => false },
    grids: { isBusy: () => false },
    scores: { isBusy: () => false }
  }
  it('names each heavy thing, a running rank table included', () => {
    expect(heavyBusyWhat(idle)).toBeNull()
    expect(heavyBusyWhat({ ...idle, merge: { isBusy: () => true } })).toBe('a merge')
    expect(heavyBusyWhat({ ...idle, lora: { isBusy: () => false, isTableRunning: () => true } })).toBe('the rank table')
    expect(heavyBusyWhat({ ...idle, lora: { isBusy: () => true, isTableRunning: () => false } })).toBe('a LoRA merge')
    expect(heavyBusyWhat({ ...idle, extract: { isBusy: true } })).toBe('an extract')
    expect(heavyBusyWhat({ ...idle, combine: { isBusy: true } })).toBe('a merge of fine-tunes')
    expect(heavyBusyWhat({ ...idle, diff: { isBusy: true } })).toBe('a comparison')
    expect(heavyBusyWhat({ ...idle, quant: { isBusy: () => true } })).toBe('a quantize run')
    expect(heavyBusyWhat({ ...idle, grids: { isBusy: () => true } })).toBe('a sweep')
    expect(heavyBusyWhat({ ...idle, scores: { isBusy: () => true } })).toBe('the scores or a reference image')
  })
})

describe('Quantize on Windows', () => {
  // Old: Quantize was off, so every quantize and mix-build job refused with "Quantize is not available on Windows yet"
  // before the quantizer was asked anything. Now both kinds go to the service like the other kinds do.
  it('quantize and mix-build jobs are checked and started through the service', async () => {
    const asked: string[] = []
    const quant = {
      inspect: async (name: string) => {
        asked.push(`inspect ${name}`)
        return { problems: ['Not enough room.'] }
      },
      report: async () => {
        asked.push('report')
        return { meta: { source: 'x.safetensors' }, mixes: [] }
      },
      start: async (r: unknown) => {
        asked.push(`start ${(r as { source: string }).source}`)
        return { id: 'q1', status: 'running', error: null }
      },
      buildMix: async (r: unknown) => {
        asked.push(`buildMix ${(r as { mixId: string }).mixId}`)
        return { id: 'q2', status: 'running', error: null }
      }
    }
    const { adapters } = make({ quant })
    expect(await adapters.quantize.precheck({ source: 'x.safetensors' })).toEqual({ problems: ['Not enough room.'], memory: null })
    expect(await adapters.quantMix.precheck({ reportId: 'r', mixId: 'm', outputName: 'o' })).toEqual({ problems: ['Not enough room.'], memory: null })
    expect(await adapters.quantize.start({ source: 'x.safetensors' })).toMatchObject({ id: 'q1', status: 'running' })
    expect(await adapters.quantMix.start({ reportId: 'r', mixId: 'm', outputName: 'o' })).toMatchObject({ id: 'q2', status: 'running' })
    expect(asked).toEqual(['inspect x.safetensors', 'report', 'inspect x.safetensors', 'start x.safetensors', 'buildMix m'])
  })

  it('a busy quantizer is passed on as the service\'s own BusyError, so the queue waits', async () => {
    const busy = new BusyError('A quantize run is going.')
    const { adapters } = make({ quant: { start: async () => Promise.reject(busy), buildMix: async () => Promise.reject(busy) } })
    await expect(adapters.quantize.start({ source: 'x.safetensors' })).rejects.toBe(busy)
    await expect(adapters.quantMix.start({ reportId: 'r', mixId: 'm', outputName: 'o' })).rejects.toBe(busy)
  })
})
