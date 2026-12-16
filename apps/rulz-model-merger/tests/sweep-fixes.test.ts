// Regression tests of the review of the per-block sweeps and sweeps of two settings (fixes 1 to 13). Pure helpers are imported
// directly; the stores are loaded by path at run time (this file is typechecked without DOM types) with a mocked window.rulz.
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { GridJob, GridRequest } from '../src/shared/grid'
import { DEFAULT_RECIPE, type MergeCheck, type MergeRecipe } from '../src/shared/merge'
import {
  FILE_STEM_MAX,
  NO_KEYS,
  UNVERIFIED_BLOCKS_TEXT,
  blockListVerified,
  buildBlockState,
  fitNameParts,
  gridBlockReason,
  gridImageName,
  otherBlockKeys,
  pageForGrid,
  promptsDescription,
  resolveAxisOption,
  rowsFieldLabel,
  type GridBlockState
} from '../src/renderer/src/lib/grid'
import { PER_BLOCK_UNAVAILABLE_TEXT, perBlockState } from '../src/renderer/src/lib/merge'
import { cellImageName, saveGridImageReason } from '../src/renderer/src/lib/results'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const recipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => ({ ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', ...over })
const lora = (name: string) => ({ name, strength: 1, clipStrength: 1 })
const ACTIVE = ['double_blocks.0.', 'double_blocks.1.', 'single_blocks.0.']
const blocksRecipe = (over: Partial<MergeRecipe> = {}): MergeRecipe => recipe({ mode: 'blocks', blockNode: 'ModelMergeFlux1', ...over })
const node = (match: number | null, name = 'ModelMergeFlux1') => ({ node: name, inputs: ACTIVE, match, activeInputs: ACTIVE })
const readable = { readable: true } as MergeCheck['a']
const unreadable = { readable: false } as MergeCheck['a']
const check = (over: Partial<MergeCheck> = {}): MergeCheck => ({ a: readable, blockNodes: [node(1)], ...over }) as MergeCheck
const template = { path: 'C:\\w\\flow.json', name: 'flow.json', error: null, warnings: [], modelLoader: { id: '1', classType: 'UNETLoader' }, promptInput: null, seedInputs: [], imageOutputs: ['9'], defaultPrompt: null }

// ---- 1: the block picker's selector never makes a new list ----

describe('fix 1: otherBlockKeys', () => {
  it('returns the same array on every call, for every combination', () => {
    const keysX = ['double_blocks.0.']
    const keysY = ['double_blocks.1.']
    for (const axisKey of ['ratio', 'blockRatio']) {
      for (const axisYKey of ['none', 'blockRatio']) {
        const s = { axisKey, axisYKey, blockKeys: keysX, blockKeysY: keysY }
        for (const side of ['x', 'y'] as const) {
          const first = otherBlockKeys(s, side)
          expect(otherBlockKeys(s, side)).toBe(first)
          expect(otherBlockKeys({ ...s }, side)).toBe(first)
        }
        // What is returned: the other setting's blocks when it is Block ratio, else the one shared empty list.
        expect(otherBlockKeys(s, 'x')).toBe(axisYKey === 'blockRatio' ? keysY : NO_KEYS)
        expect(otherBlockKeys(s, 'y')).toBe(axisKey === 'blockRatio' ? keysX : NO_KEYS)
      }
    }
  })
})

// ---- 2: unverified blocks ----

describe('fix 2: is the block list verified', () => {
  it('is verified only when A was read (the node has a match)', () => {
    const r = blocksRecipe()
    expect(blockListVerified(check(), r)).toBe(true)
    expect(blockListVerified(check({ blockNodes: [node(0.65)] }), r)).toBe(true)
    expect(blockListVerified(check({ a: unreadable, blockNodes: [node(null)] }), r)).toBe(false)
    expect(blockListVerified(null, r)).toBe(false)
    expect(blockListVerified(check(), blocksRecipe({ blockNode: 'Other' }))).toBe(false)
    expect(blockListVerified(check(), recipe())).toBe(false)
    expect(UNVERIFIED_BLOCKS_TEXT).toMatch(/could not read model A/)
  })
})

// ---- 13: per block available ----

describe('fix 13: Per block is available only when a block node fits', () => {
  it('uses one rule for the Merge page and the Sweep page', () => {
    expect(perBlockState(null)).toBe('unchecked')
    expect(perBlockState(check())).toBe('ok')
    // A was read and the best node fits badly (FLUX.3 Klein int8: ModelMergeFlux1, 65%).
    expect(perBlockState(check({ blockNodes: [node(0.65)] }))).toBe('unavailable')
    expect(perBlockState(check({ blockNodes: [] }))).toBe('unavailable')
    // One node fits, the user picked a badly fitting one: still allowed (the Merge page shows a badge).
    expect(perBlockState(check({ blockNodes: [node(0.65), node(0.95, 'Other')] }))).toBe('ok')
    // A URL server: the header is not readable, nothing is known about the fit.
    expect(perBlockState(check({ a: unreadable, blockNodes: [node(null)] }))).toBe('ok')
    expect(perBlockState(check({ a: unreadable, blockNodes: [] }))).toBe('unreadable')
    expect(PER_BLOCK_UNAVAILABLE_TEXT).toMatch(/^Per block is not available for this model: no block node on the server fits it well enough\./)
  })

  const form = {
    template,
    axisKey: 'ratio',
    valuesText: '0, 1',
    models: [],
    blockKeys: [],
    axisYKey: 'none',
    valuesTextY: '0, 1',
    blockKeysY: [],
    rowKind: 'prompts' as const,
    prompts: ['p'],
    seed: 1,
    seeds: [1],
    grids: [],
    starting: false
  }
  it('turns Start off for any sweep of a per-block merge when no node fits, but not for other modes', () => {
    const bad = check({ blockNodes: [node(0.65)] })
    const r = blocksRecipe()
    expect(gridBlockReason(buildBlockState(true, form, r, bad))).toBe(PER_BLOCK_UNAVAILABLE_TEXT)
    expect(gridBlockReason(buildBlockState(true, { ...form, axisKey: 'blockRatio', blockKeys: ['double_blocks.0.'] }, r, bad))).toBe(PER_BLOCK_UNAVAILABLE_TEXT)
    const l = blocksRecipe({ loras: [lora('x/l.safetensors')] })
    expect(gridBlockReason(buildBlockState(true, { ...form, axisKey: 'lora:0' }, l, bad))).toBe(PER_BLOCK_UNAVAILABLE_TEXT)
    // Not a per-block merge: the rule does not apply.
    expect(gridBlockReason(buildBlockState(true, form, recipe(), bad))).toBeNull()
    // A node that fits: Start works.
    expect(gridBlockReason(buildBlockState(true, form, r, check()))).toBeNull()
    // The flag itself decides (Re-run and the question before a big sweep use the same function).
    const st: GridBlockState = { connected: true, template: template as never, recipe: r, axis: resolveAxisOption(r, 'ratio'), valuesText: '0, 1', prompts: ['p'], seed: 1, grids: [], starting: false, perBlockUnavailable: true }
    expect(gridBlockReason(st)).toBe(PER_BLOCK_UNAVAILABLE_TEXT)
    expect(gridBlockReason({ ...st, perBlockUnavailable: false })).toBeNull()
  })
})

// ---- 11: pages, not rows ----

describe('fix 11: the Prompts card says pages with a second setting', () => {
  it('says rows for one setting and pages for two', () => {
    expect(rowsFieldLabel(false)).toBe('Rows')
    expect(rowsFieldLabel(true)).toBe('Pages')
    expect(promptsDescription('prompts', false)).toBe('Each prompt is one row. Every image uses the same seed, so the columns differ only by the value.')
    expect(promptsDescription('seeds', false)).toBe('One prompt, one row per seed. The columns differ only by the value, so the rows show how much the seed matters.')
    expect(promptsDescription('prompts', true)).toMatch(/Each prompt is one page/)
    expect(promptsDescription('seeds', true)).toMatch(/one page per seed/)
    expect(promptsDescription('prompts', true)).not.toMatch(/one row/)
    expect(promptsDescription('seeds', true)).not.toMatch(/one row/)
  })
})

// ---- 12: file names ----

describe('fix 12: suggested file names keep page, column, row and date', () => {
  const longA = 'folder/' + 'FirstLoraWithAVeryLongName_'.repeat(6) + '.safetensors'
  const longB = 'folder/' + 'SecondLoraWithAnotherLongName_'.repeat(6) + '.safetensors'
  const mk = (two: boolean): GridJob =>
    ({
      id: 'g',
      createdAt: Date.UTC(2026, 11, 14, 12, 0),
      request: {
        recipe: recipe({ loras: [lora(longA), lora(longB)] }),
        axis: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] },
        ...(two ? { axisY: { kind: 'loraStrength', loraIndex: 1, values: [0, 1] } } : {}),
        prompts: ['a', 'b', 'c'],
        seed: 1,
        templatePath: 't'
      } as GridRequest,
      cells: []
    }) as unknown as GridJob
  const stem = (n: string): string => n.replace(/\.png$/, '')

  it('cuts the setting names, never the tail', () => {
    const j = mk(true)
    const name = gridImageName(j, 2)
    expect(stem(name).length).toBeLessThanOrEqual(FILE_STEM_MAX)
    expect(name).toMatch(/_by_.*_page3_\d{4}-\d{2}-\d{2}\.png$/)
    const cell = cellImageName(j, { col: 1, row: 5 })
    expect(stem(cell).length).toBeLessThanOrEqual(FILE_STEM_MAX)
    expect(cell).toMatch(/_page3_col2_row2_\d{4}-\d{2}-\d{2}\.png$/)
    const one = mk(false)
    expect(stem(gridImageName(one)).length).toBeLessThanOrEqual(FILE_STEM_MAX)
    expect(gridImageName(one)).toMatch(/_\d{4}-\d{2}-\d{2}\.png$/)
    expect(stem(cellImageName(one, { col: 1, row: 2 })).length).toBeLessThanOrEqual(FILE_STEM_MAX)
    expect(cellImageName(one, { col: 1, row: 2 })).toMatch(/_col2_row3_\d{4}-\d{2}-\d{2}\.png$/)
  })
  it('leaves names that fit exactly as they are', () => {
    expect(fitNameParts(['abc', 'de'], 5)).toEqual(['abc', 'de'])
    expect(fitNameParts(['abcdefgh', 'ab'], 6)).toEqual(['abcd', 'ab'])
    expect(fitNameParts(['abcdef', 'abcdef'], 6)).toEqual(['abc', 'abc'])
    const short = mk(true)
    short.request.recipe.loras = [lora('a.safetensors'), lora('b.safetensors')]
    expect(gridImageName(short, 0)).toBe('grid_a_strength_by_b_strength_page1_2026-12-14.png')
  })
})

// ---- 9a, 10: pages belong to a grid; Save grid image with Starred only ----

describe('fix 9a and 10: page per grid, Save grid image reason', () => {
  it('uses the picked page only for the grid it was picked for', () => {
    expect(pageForGrid({ id: 'a', page: 2 }, 'a')).toBe(2)
    expect(pageForGrid({ id: 'a', page: 2 }, 'b')).toBe(0)
    expect(pageForGrid({ id: null, page: 2 }, 'a')).toBe(0)
    expect(pageForGrid({ id: 'a', page: 2 }, undefined)).toBe(0)
  })
  it('keeps the page and its grid together in the results store', async () => {
    const { useResults } = await freshStores()
    useResults.getState().setGridPage(2, 'a')
    const s = useResults.getState()
    expect(pageForGrid({ id: s.gridPageId, page: s.gridPage }, 'a')).toBe(2)
    expect(pageForGrid({ id: s.gridPageId, page: s.gridPage }, 'b')).toBe(0)
    useResults.getState().reset()
    expect(pageForGrid({ id: useResults.getState().gridPageId, page: useResults.getState().gridPage }, 'a')).toBe(0)
  })
  it('turns Save grid image off for a two-setting grid in Starred only', () => {
    const two = { request: { axisY: { kind: 'ratio' } } } as unknown as GridJob
    const one = { request: {} } as unknown as GridJob
    expect(saveGridImageReason(two, true)).toBe('Turn off Starred only to save a page as one image.')
    expect(saveGridImageReason(two, false)).toBeNull()
    expect(saveGridImageReason(one, true)).toBeNull()
  })
})

// ---- the stores ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()
const flush = () => new Promise((r) => setTimeout(r, 0))
const status = (over: Record<string, unknown> = {}) => ({ url: 'http://127.0.0.1:8188', reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null, ...over })
let remembered: string | null = null

async function freshStores() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  toast.error.mockReset()
  toast.info.mockReset()
  toast.success.mockReset()
  remembered = null
  ;(globalThis as unknown as { localStorage: unknown }).localStorage = {
    getItem: () => remembered,
    setItem: (_k: string, v: string) => {
      remembered = v
    },
    removeItem: () => {
      remembered = null
    }
  }
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
  const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
  const app = await load('stores/app.ts')
  const merge = await load('stores/merge.ts')
  const grid = await load('stores/grid.ts')
  const history = await load('stores/history.ts')
  const results = await load('stores/results.ts')
  return { useApp: app.useApp, useMerge: merge.useMerge, useGrid: grid.useGrid, useHistory: history.useHistory, useResults: results.useResults }
}

describe('fix 3: Re-run takes its snapshot before the file check finishes', () => {
  const setup = async () => {
    const s = await freshStores()
    s.useApp.setState({ status: status() })
    const start = vi.fn(async () => undefined)
    s.useGrid.setState({ template, axisKey: 'ratio', valuesText: '0, 1', prompts: ['p'], seed: 1, rowKind: 'prompts', grids: [], start, loadList: async () => undefined })
    s.useMerge.setState({ recipe: recipe(), checking: true })
    s.useHistory.setState({ reopen: async () => true })
    return { ...s, start }
  }
  const entry = { kind: 'grid', job: {} } as never

  it('stops when the form is edited while the files are checked', async () => {
    const { useGrid, useMerge, useHistory, start } = await setup()
    const run = useHistory.getState().rerun(entry)
    await flush()
    useGrid.setState({ prompts: ['edited meanwhile'] })
    useMerge.setState({ checking: false })
    await run
    expect(start).not.toHaveBeenCalled()
    expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/changed/))
  })
  it('stops when the check replaces the block node or the fixed block values', async () => {
    const { useMerge, useHistory, start } = await setup()
    useMerge.setState({ recipe: blocksRecipe({ blocks: { 'double_blocks.0.': 0.2 } }) })
    const run = useHistory.getState().rerun(entry)
    await flush()
    // What runCheck does when the node of the request is not on the server.
    useMerge.setState({ recipe: { ...useMerge.getState().recipe, blockNode: 'ModelMergeOther', blocks: {} }, checking: false })
    await run
    expect(start).not.toHaveBeenCalled()
    expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/changed/))
  })
  it('still starts an ordinary Re-run', async () => {
    const { useMerge, useHistory, start } = await setup()
    const run = useHistory.getState().rerun(entry)
    await flush()
    useMerge.setState({ checking: false })
    await run
    expect(start).toHaveBeenCalledTimes(1)
  })
})

describe('fix 4: the remembered workflow never replaces one that is loading', () => {
  const req = (): GridRequest => ({ recipe: { ...DEFAULT_RECIPE }, axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['p'], seed: 1, templatePath: 'C:\\w\\reopen.json' })

  it('does not start while another template load is in progress', async () => {
    const { useGrid } = await freshStores()
    remembered = 'C:\\w\\flow.json'
    useGrid.setState({ template: null, loadingTemplate: true })
    await useGrid.getState().reloadRemembered()
    expect(invoke).not.toHaveBeenCalled()
    expect(useGrid.getState().loadingTemplate).toBe(true)
    // Idle: it loads.
    useGrid.setState({ loadingTemplate: false })
    invoke.mockResolvedValue({ ...template, name: 'flow.json' })
    await useGrid.getState().reloadRemembered()
    expect(invoke).toHaveBeenCalledWith('grid:loadTemplate', 'C:\\w\\flow.json')
    expect(useGrid.getState().template?.name).toBe('flow.json')
  })
  it('lets Reopen win when the remembered load is already in flight', async () => {
    const { useGrid } = await freshStores()
    remembered = 'C:\\w\\flow.json'
    const pending: Record<string, (v: unknown) => void> = {}
    invoke.mockImplementation((_ch: string, path: string) => new Promise((r) => (pending[path] = r)))
    const remembered$ = useGrid.getState().reloadRemembered()
    const reopened$ = useGrid.getState().loadRequest(req())
    pending['C:\\w\\reopen.json']({ ...template, path: 'C:\\w\\reopen.json', name: 'reopen.json' })
    pending['C:\\w\\flow.json']({ ...template, name: 'flow.json' })
    await Promise.all([remembered$, reopened$])
    expect(await reopened$).toBe(true)
    expect(useGrid.getState().template?.name).toBe('reopen.json')
    expect(useGrid.getState().loadingTemplate).toBe(false)
  })
  it('does not replace the workflow a Reopen is loading when the remembered load starts after it', async () => {
    const { useGrid } = await freshStores()
    remembered = 'C:\\w\\flow.json'
    const pending: Record<string, (v: unknown) => void> = {}
    invoke.mockImplementation((_ch: string, path: string) => new Promise((r) => (pending[path] = r)))
    const reopened$ = useGrid.getState().loadRequest(req())
    await useGrid.getState().reloadRemembered()
    expect(invoke).toHaveBeenCalledTimes(1)
    pending['C:\\w\\reopen.json']({ ...template, path: 'C:\\w\\reopen.json', name: 'reopen.json' })
    expect(await reopened$).toBe(true)
    expect(useGrid.getState().template?.name).toBe('reopen.json')
  })
})

describe('fix 5: a server switch makes the Merge page file check stale', () => {
  const fakeCheck = { a: readable, blockNodes: [node(1)] } as unknown as MergeCheck
  it('drops the check and runs it again when the connection becomes reachable or moves, and drops it while disconnected', async () => {
    vi.useFakeTimers()
    try {
      const { useApp, useMerge } = await freshStores()
      invoke.mockImplementation(async (ch: string) => (ch === 'merge:jobs' ? [] : { nodes: {}, loras: [] }))
      const off = useMerge.getState().init()
      useMerge.setState({ recipe: blocksRecipe(), check: fakeCheck, checking: false })
      // First reachable status: the check of before is stale.
      useApp.getState().setStatus(status())
      expect(useMerge.getState().check).toBeNull()
      expect(useMerge.getState().checking).toBe(true)
      // The same server reporting again changes nothing.
      useMerge.setState({ check: fakeCheck, checking: false })
      useApp.getState().setStatus(status({ version: '1.2.3' }))
      expect(useMerge.getState().check).toBe(fakeCheck)
      // Another address.
      useApp.getState().setStatus(status({ url: 'http://other:8188' }))
      expect(useMerge.getState().check).toBeNull()
      expect(useMerge.getState().checking).toBe(true)
      // Disconnected: no block list from the old answer.
      useMerge.setState({ check: fakeCheck, checking: false })
      useApp.getState().setStatus(status({ url: 'http://other:8188', reachable: false }))
      expect(useMerge.getState().check).toBeNull()
      expect(useMerge.getState().checking).toBe(false)
      // Back again: checked again.
      useApp.getState().setStatus(status({ url: 'http://other:8188' }))
      expect(useMerge.getState().checking).toBe(true)
      // Unsubscribed.
      off()
      useMerge.setState({ check: fakeCheck, checking: false })
      useApp.getState().setStatus(status({ url: 'http://third:8188' }))
      expect(useMerge.getState().check).toBe(fakeCheck)
      await vi.advanceTimersByTimeAsync(1000)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('fix 6: the question before a big sweep applies the Start conditions again', () => {
  const big = '0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7'
  const setup = async () => {
    const s = await freshStores()
    s.useApp.setState({ status: status() })
    s.useMerge.setState({ recipe: recipe(), check: null })
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:start') return { id: 'new', status: 'running', createdAt: 9, cells: [], request: {} }
      throw new Error('no mock')
    })
    s.useGrid.setState({ template, axisKey: 'ratio', valuesText: big, axisYKey: 'none', prompts: ['a', 'b'], seed: 1, rowKind: 'prompts', grids: [], starting: false, pendingStart: null })
    // 8 images across, 2 prompts = 16: make it big with a second setting.
    s.useMerge.setState({ recipe: recipe({ loras: [lora('x/l.safetensors')] }) })
    s.useGrid.setState({ axisYKey: 'lora:0', valuesTextY: big })
    await s.useGrid.getState().start()
    expect(s.useGrid.getState().pendingStart?.cells).toBe(128)
    return s
  }
  const started = () => invoke.mock.calls.filter((c) => c[0] === 'grid:start')

  it('starts the sweep that was asked about, once', async () => {
    const { useGrid } = await setup()
    await Promise.all([useGrid.getState().confirmStart(), useGrid.getState().confirmStart()])
    expect(started()).toHaveLength(1)
    expect(useGrid.getState().pendingStart).toBeNull()
  })
  it('does not start when the settings changed while the question was open', async () => {
    const { useGrid } = await setup()
    useGrid.setState({ prompts: ['a', 'changed'] })
    await useGrid.getState().confirmStart()
    expect(started()).toHaveLength(0)
    expect(useGrid.getState().pendingStart).toBeNull()
    expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/settings changed/))
  })
  it('does not start when the connection was lost or the Start conditions no longer hold', async () => {
    const { useGrid, useApp } = await setup()
    useApp.setState({ status: status({ reachable: false }) })
    await useGrid.getState().confirmStart()
    expect(started()).toHaveLength(0)
    expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/Connect to ComfyUI/))
  })
  it('does not start when another grid is running now', async () => {
    const { useGrid } = await setup()
    useGrid.setState({ grids: [{ id: 'r', status: 'running', createdAt: 1, cells: [], request: {} }] })
    await useGrid.getState().confirmStart()
    expect(started()).toHaveLength(0)
    expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/still running/))
  })
})

describe('fix 9b: images that wait for a turn are dropped when nobody wants them', () => {
  const gridWith = (id: string, files: string[]) => ({
    id,
    status: 'done',
    createdAt: 1,
    request: { recipe: recipe(), axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['p'], seed: 1, templatePath: 't' },
    cells: files.map((f, i) => ({ col: i, row: 0, status: 'done', file: f, error: null, seconds: 1 }))
  })

  it('does not fetch queued images of a page that is gone, asks again when it is shown again, and exports still get theirs', async () => {
    const { useGrid } = await freshStores()
    const files = ['1', '2', '3', '4', '5', '6'].map((n) => `${n}.png`)
    useGrid.setState({ grids: [gridWith('g1', files)], images: {}, failedImages: {} })
    const calls: string[] = []
    const release: Array<() => void> = []
    invoke.mockImplementation(
      (ch: string, _id: string, file: string) =>
        new Promise((resolveIt) => {
          if (ch !== 'grid:image') return resolveIt(undefined)
          calls.push(file)
          release.push(() => resolveIt(`data:${file}`))
        })
    )
    const live = { on: true }
    for (const f of files) void useGrid.getState().ensureImage('g1', f, () => live.on)
    await flush()
    expect(calls).toHaveLength(4)
    // The screen moves to another page: the two that wait are not wanted any more.
    live.on = false
    while (release.length) {
      release.shift()?.()
      await flush()
    }
    expect(calls).toEqual(['1.png', '2.png', '3.png', '4.png'])
    expect(Object.keys(useGrid.getState().images)).toHaveLength(4)
    expect(Object.keys(useGrid.getState().failedImages)).toHaveLength(0)
    // The page is shown again: they are asked for.
    live.on = true
    for (const f of files.slice(4)) void useGrid.getState().ensureImage('g1', f, () => live.on)
    await flush()
    while (release.length) {
      release.shift()?.()
      await flush()
    }
    expect(calls).toHaveLength(6)
    expect(Object.keys(useGrid.getState().images)).toHaveLength(6)
    // Save grid image does not depend on what the screen wants.
    useGrid.setState({ images: {} })
    const now = useGrid.getState().fetchImageNow('g1', '1.png')
    await flush()
    release.shift()?.()
    expect(await now).toBe(true)
  })

  it('keeps an image queued while the newest screen still wants it', async () => {
    const { useGrid } = await freshStores()
    const files = ['1', '2', '3', '4', '5'].map((n) => `${n}.png`)
    useGrid.setState({ grids: [gridWith('g1', files)], images: {}, failedImages: {} })
    const release: Array<() => void> = []
    invoke.mockImplementation((ch: string, _id: string, file: string) => new Promise((r) => ch === 'grid:image' && release.push(() => r(`data:${file}`))))
    // The first screen's closure says no, but the next draw asks again with a new closure that says yes.
    let old = true
    for (const f of files) void useGrid.getState().ensureImage('g1', f, () => old)
    await flush()
    old = false
    void useGrid.getState().ensureImage('g1', '5.png', () => true)
    while (release.length) {
      release.shift()?.()
      await flush()
    }
    expect(Object.keys(useGrid.getState().images).sort()).toEqual(['g1/1.png', 'g1/2.png', 'g1/3.png', 'g1/4.png', 'g1/5.png'])
  })
})
