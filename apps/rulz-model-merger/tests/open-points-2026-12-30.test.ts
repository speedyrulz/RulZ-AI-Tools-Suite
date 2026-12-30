// Open points of the interface audit (30 December 2026): a button on the Queue page that its own press turns off hands the
// focus on, and why "Render again" is off is said on screen.
// Needs DOM types, so it is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { act, createElement, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import type { QueueEntry, QueueState, QueueStatus } from '../src/shared/queue'
import { focused, miniDom, type MiniNode } from './miniDom'

vi.setConfig({ testTimeout: 30_000 })
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
vi.mock('@radix-ui/react-switch', () => ({ Root: () => null, Thumb: () => null }))

/** What the main process answers to the next call. */
let answer: unknown

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  clearTimeout,
  setTimeout,
  rulz: { invoke: async () => answer, on: () => () => undefined }
})

let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))

beforeEach(async () => {
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

const entry = (id: string, status: QueueStatus): QueueEntry =>
  ({ id, kind: 'merge', title: id, status, jobId: null, error: null, note: null, recipe: { a: 'a', b: 'b', loras: [], mode: 'weighted' } }) as unknown as QueueEntry

let rev = 0
const queue = (over: Partial<QueueState> = {}): QueueState => ({
  rev: ++rev,
  running: false,
  pausing: false,
  pauseReason: null,
  stopOnFailure: true,
  entries: [entry('old', 'done'), entry('next', 'waiting')],
  waiting: null,
  notice: null,
  saveError: null,
  locked: null,
  ...over
})

/** The Queue page on this state. `press` presses a button by its words, from the keyboard, and the queue answers. */
async function queuePage(first: QueueState) {
  const { QueuePage } = await import('../src/renderer/src/pages/QueuePage')
  const { useQueue } = await import('../src/renderer/src/stores/queue')
  useQueue.setState({ state: first })
  await show(createElement(QueuePage))
  const button = (name: string): MiniNode => box.button(name)!
  const press = (name: string, then: QueueState): Promise<void> => {
    answer = then
    button(name).focus()
    return act(async () => button(name).click())
  }
  const jobs = (): MiniNode => box.all((n) => n.getAttribute('aria-label') === 'Jobs')[0]
  const event = (s: QueueState): Promise<void> => act(async () => useQueue.setState({ state: s }))
  return { button, press, jobs, event }
}

describe('a button of the queue that its press turns off', () => {
  it('Start queue hands the focus to Pause after this job', async () => {
    const page = await queuePage(queue())
    await page.press('Start queue', queue({ running: true }))
    expect(focused()).toBe(page.button('Pause after this job'))
  })

  it('Keep going does the same', async () => {
    const page = await queuePage(queue({ running: true, pausing: true }))
    await page.press('Keep going', queue({ running: true }))
    expect(focused()).toBe(page.button('Pause after this job'))
  })

  it('Pause after this job hands it to Keep going, or to the list with no job left to keep going with', async () => {
    const page = await queuePage(queue({ running: true }))
    await page.press('Pause after this job', queue({ running: true, pausing: true }))
    expect(focused()).toBe(page.button('Keep going'))
    await page.press('Keep going', queue({ running: true, entries: [entry('next', 'running')] }))
    await page.press('Pause after this job', queue({ running: true, pausing: true, entries: [entry('next', 'running')] }))
    expect(focused()).toBe(page.jobs())
  })

  it('Clear finished hands it to the list of jobs', async () => {
    const page = await queuePage(queue())
    await page.press('Clear finished', queue({ entries: [entry('next', 'waiting')] }))
    expect(focused()).toBe(page.jobs())
    // with every job finished the list is left empty, and it still takes the focus
    await page.event(queue({ entries: [entry('old', 'done')] }))
    await page.press('Clear finished', queue({ entries: [] }))
    expect(focused()).toBe(page.jobs())
  })

  it('waits for the answer that turns it off, past one that does not', async () => {
    const page = await queuePage(queue())
    await page.press('Clear finished', queue({ notice: 'Something else changed.' }))
    expect(focused()).toBe(page.button('Clear finished'))
    await page.event(queue({ entries: [entry('next', 'waiting')] }))
    expect(focused()).toBe(page.jobs())
  })

  it('takes the focus from nowhere else: not when the user moved on, and not after a click that had no focus', async () => {
    const page = await queuePage(queue())
    await page.press('Start queue', queue())
    page.button('Remove next').focus()
    await page.event(queue({ running: true }))
    expect(focused()).toBe(page.button('Remove next'))
    // the same button with the focus on it does hand it on
    await page.event(queue())
    await page.press('Start queue', queue({ running: true }))
    expect(focused()).toBe(page.button('Pause after this job'))
    await page.event(queue())
    page.button('Remove next').focus()
    answer = queue({ entries: [entry('next', 'waiting')] })
    await act(async () => page.button('Clear finished').click())
    expect(focused()).toBe(page.button('Remove next'))
  })
})

describe('Render again', () => {
  it('says on screen why it is off', async () => {
    const { ScoreCard } = await import('../src/renderer/src/components/results/ScoreCard')
    const { useScores } = await import('../src/renderer/src/stores/scores')
    const job = {
      id: 'g1',
      request: { recipe: { kind: 'diffusion', mode: 'weighted', a: 'a', b: 'b', loras: [] }, axis: { kind: 'ratio', loraIndex: null, values: [0.5] }, prompts: ['one'], seed: 1, templatePath: 't' },
      status: 'done',
      cells: [{ col: 0, row: 0, status: 'done', file: 'c0-r0.png', error: null, seconds: 1 }]
    } as unknown as GridJob
    // Model A alone is kept, and no server is connected: the kept image can still be scored, but not rendered again.
    useScores.setState({ byGrid: { g1: { entries: [], pureA: {}, blocked: null, setupProblem: null } as never }, chosen: { g1: 'pureA' } })
    await show(createElement(ScoreCard, { job }))
    expect(box.button('Render again')!.hasAttribute('disabled')).toBe(true)
    expect(box.textContent).toContain('Render again is off: Model A alone needs a connected ComfyUI server')
  })
})
