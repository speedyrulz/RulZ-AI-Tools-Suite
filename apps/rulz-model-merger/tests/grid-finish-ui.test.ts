// "Finish missing images" in the window: when it is offered, what the dialog says and what its store does. The stores are loaded
// by path at run time (this file is typechecked without DOM types) with a mocked window.rulz.
import { resolve } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridCell, GridJob } from '../src/shared/grid'
import { resumedAtOf, type GridFinishPlan } from '../src/shared/gridFinish'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import type { ScoreEntry } from '../src/shared/scores'
import { FINISH_UNCHECKED_TEXT, finishIntro, finishLabel, finishReason, keepTicks, lostImageKeys, missingCount, unscoredText } from '../src/renderer/src/lib/finish'
import { estimateSweep, imageKey, newerGrid, upsertGrid } from '../src/renderer/src/lib/grid'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const cell = (col: number, status: GridCell['status'] = 'done', over: Partial<GridCell> = {}): GridCell => ({ col, row: 0, status, file: status === 'done' ? `c${col}-r0.png` : null, error: null, seconds: status === 'done' ? 10 : null, ...over })
const job = (over: Partial<GridJob> = {}): GridJob => ({
  id: 'g1',
  request: { recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' }, axis: { kind: 'ratio', loraIndex: null, values: [0, 0.5, 1] }, prompts: ['p'], seed: 1, templatePath: 't.json' },
  templateName: 't.json',
  status: 'cancelled',
  serverUrl: 'http://127.0.0.1:8188',
  own: true,
  createdAt: 1000,
  finishedAt: 2000,
  cells: [cell(0), cell(1, 'cancelled'), cell(2, 'error')],
  progress: null,
  error: null,
  ...over
})
const plan = (over: Partial<GridFinishPlan> = {}): GridFinishPlan => ({ missing: 2, blocks: [], confirms: [], ...over })
const point = { code: 'version:1', message: 'Another version.' }

describe('helpers', () => {
  it('counts what is not done and what could not be read, and nothing while it runs', () => {
    expect(missingCount(job(), {})).toBe(2)
    expect(missingCount(job(), { [imageKey('g1', 'c0-r0.png')]: true, [imageKey('g2', 'c0-r0.png')]: true })).toBe(3)
    expect(missingCount(job({ status: 'running' }), {})).toBe(0)
    expect(missingCount(job({ status: 'done', cells: [cell(0), cell(1), cell(2)] }), {})).toBe(0)
    expect(finishLabel(2)).toBe('Finish missing images (2)')
  })

  it('says how many, and how long going by the images it has', () => {
    expect(finishIntro(job(), 1)).toMatch(/^This makes the 1 missing image in the same sweep\. That takes about .+, going by/)
    expect(finishIntro(job({ cells: [cell(0, 'error')] }), 1)).toBe('This makes the 1 missing image in the same sweep. The images you have and your stars stay as they are.')
  })

  it('names everything the app does not check', () => {
    for (const what of ['VAE', 'text encoder', 'custom nodes', 'start options', 'graphics card']) expect(FINISH_UNCHECKED_TEXT).toContain(what)
  })

  it('the button always has a reason when it is off', () => {
    const s = { plan: plan(), checking: false, starting: false, ticks: [] as string[] }
    expect(finishReason(s)).toBeNull()
    expect(finishReason({ ...s, starting: true })).toMatch(/being started/)
    expect(finishReason({ ...s, checking: true })).toMatch(/being checked/)
    expect(finishReason({ ...s, plan: null })).toMatch(/could not be checked/)
    expect(finishReason({ ...s, plan: plan({ blocks: ['x'] }) })).toMatch(/See above/)
    expect(finishReason({ ...s, plan: plan({ confirms: [point] }) })).toBe('Tick every box above first.')
    expect(finishReason({ ...s, plan: plan({ confirms: [point] }), ticks: [point.code] })).toBeNull()
  })

  it('a tick counts only for the text it was given for', () => {
    expect(keepTicks(['version:1', 'version:2'], plan({ confirms: [point] }))).toEqual(['version:1'])
    expect(keepTicks(['version:1'], null)).toEqual([])
  })

  it('a resumed grid replaces the ended one, and a late answer from before does not bring that back', () => {
    const old = job()
    const running = job({ status: 'running', finishedAt: null, resumedAt: 5000 })
    expect(newerGrid(old, running)).toBe(running)
    expect(newerGrid(running, old)).toBe(running)
    const ended = job({ status: 'done', resumedAt: 5000 })
    expect(newerGrid(ended, running)).toBe(ended)
    expect(newerGrid(running, ended)).toBe(ended)
    // Without a second start the old rule stays.
    expect(newerGrid(old, job({ status: 'running' }))).toBe(old)
    expect(resumedAtOf({ resumedAt: 'x' as unknown as number })).toBe(0)
    // It keeps its place in the list.
    const newer = job({ id: 'g2', createdAt: 3000 })
    expect(upsertGrid([newer, old], running).map((g) => g.id)).toEqual(['g2', 'g1'])
  })

  it('knows the cached images that are made again', () => {
    const next = job({ status: 'running', cells: [cell(0, 'pending'), cell(1, 'pending'), cell(2, 'pending')] })
    expect(lostImageKeys(job(), next)).toEqual([imageKey('g1', 'c0-r0.png')])
    expect(lostImageKeys(undefined, next)).toEqual([])
    expect(lostImageKeys(job(), job())).toEqual([])
  })

  it('says when images were made after the scores', () => {
    const entry: ScoreEntry = { reference: { kind: 'column', col: 0 }, ssim: [1, null, null], lpips: [0, null, null], lpipsAbsent: null, notes: [], createdAt: 3000 }
    const later = job({ cells: [cell(0), cell(1, 'done', { madeAt: 4000 }), cell(2, 'error')] })
    expect(unscoredText(later, entry)).toBe('1 image has no score, because images were made after the scores. Score again to add it.')
    expect(unscoredText(later, { ...entry, createdAt: 5000 })).toBeNull()
    expect(unscoredText(job(), entry)).toBeNull()
    expect(unscoredText(later, null)).toBeNull()
  })

  it('the time estimate goes by the time per image, never by the pause', () => {
    const paused = job({ status: 'done', createdAt: 1000, resumedAt: 90_000_000, finishedAt: 90_030_000, cells: [cell(0), cell(1), cell(2)] })
    const plain = { ...paused, resumedAt: undefined, finishedAt: 31_000 }
    expect(estimateSweep([paused], 3)).toMatchObject({ perCell: 10, total: 30 })
    expect(estimateSweep([paused], 3)).toEqual(estimateSweep([plain], 3))
  })
})

describe('the store', () => {
  type Handler = (payload: unknown) => void
  const handlers = new Map<string, Handler>()
  const invoke = vi.fn()

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let s: Record<string, any>
  beforeEach(async () => {
    vi.resetModules()
    handlers.clear()
    invoke.mockReset()
    const g = globalThis as unknown as Record<string, unknown>
    g.localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
    g.window = {
      rulz: {
        invoke,
        on: (ch: string, h: Handler) => {
          handlers.set(ch, h)
          return () => handlers.delete(ch)
        }
      },
      setTimeout: globalThis.setTimeout,
      clearTimeout: globalThis.clearTimeout,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    }
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p))
    const [app, grid, finish] = [await load('stores/app.ts'), await load('stores/grid.ts'), await load('stores/finish.ts')]
    s = { app: app.useApp, grid: grid.useGrid, finish: finish.useFinish }
    s.grid.setState({ grids: [job({ id: 'g2', createdAt: 9000 }), job()] })
  })
  const state = (): Record<string, unknown> => s.finish.getState()

  it('opens with a check, and an answer that comes after closing changes nothing', async () => {
    let answer!: (p: GridFinishPlan) => void
    invoke.mockReturnValueOnce(new Promise((ok) => (answer = ok)))
    s.finish.getState().open(job())
    expect(state()).toMatchObject({ job: { id: 'g1' }, checking: true, plan: null })
    s.finish.getState().close()
    answer(plan())
    await new Promise((ok) => setTimeout(ok, 0))
    expect(state()).toMatchObject({ job: null, plan: null, checking: false })
  })

  it('starts with the ticks, shows the sweep on the Sweep page and closes', async () => {
    const running = job({ status: 'running', finishedAt: null, resumedAt: 5000 })
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:finishPlan' ? plan({ confirms: [point] }) : running))
    s.finish.getState().open(job())
    await vi.waitFor(() => expect(state().plan).not.toBeNull())
    s.finish.getState().tick(point.code, true)
    s.finish.getState().tick(point.code, true)
    await s.finish.getState().finish()
    expect(invoke).toHaveBeenCalledWith('grid:finish', 'g1', [point.code])
    expect(state()).toMatchObject({ job: null, starting: false })
    expect(s.grid.getState().selectedId).toBe('g1')
    expect(s.grid.getState().grids.map((g: GridJob) => [g.id, g.status])).toEqual([['g2', 'cancelled'], ['g1', 'running']])
    expect(s.app.getState().page).toBe('sweep')
  })

  it('a refusal checks again: the new block is shown, and a tick for an old text is gone', async () => {
    const plans = [plan({ confirms: [point] }), plan({ blocks: ['The file is gone.'], confirms: [{ code: 'version:2', message: 'Yet another.' }] })]
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:finishPlan') return plans.shift()
      throw new Error('The file is gone.')
    })
    s.finish.getState().open(job())
    await vi.waitFor(() => expect(state().plan).not.toBeNull())
    s.finish.getState().tick(point.code, true)
    await s.finish.getState().finish()
    expect(state()).toMatchObject({ job: { id: 'g1' }, plan: { blocks: ['The file is gone.'] }, ticks: [], error: null, starting: false })
  })

  it('a refusal that the check does not explain is shown itself', async () => {
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'grid:finishPlan') return plan()
      throw new Error('The sweep could not be saved.')
    })
    s.finish.getState().open(job())
    await vi.waitFor(() => expect(state().plan).not.toBeNull())
    await s.finish.getState().finish()
    expect(state().error).toMatch(/could not be saved/)
  })

  it('an image that is made again is dropped from the cache when its cell starts over', () => {
    const off = s.grid.getState().init()
    s.grid.setState({ images: { [imageKey('g1', 'c0-r0.png')]: 'old', [imageKey('g2', 'c0-r0.png')]: 'other' } })
    handlers.get('grid:job')?.(job({ status: 'running', finishedAt: null, resumedAt: 5000, cells: [cell(0, 'pending'), cell(1, 'pending'), cell(2, 'pending')] }))
    expect(s.grid.getState().images).toEqual({ [imageKey('g2', 'c0-r0.png')]: 'other' })
    off?.()
  })
})
