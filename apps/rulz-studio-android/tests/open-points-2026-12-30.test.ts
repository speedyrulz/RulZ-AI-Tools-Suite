import { beforeEach, describe, expect, it, vi } from 'vitest'

// Open points of the UI audit, 30 December 2026: a cancel button goes when the computer's next job list arrives, and
// the keyboard focus must not go with it to the top of the page. The real Queue is run by a small stand-in for React's
// hooks over a made-up page (no DOM needed); the real focus, ring and scroll were measured in a browser.

const h = vi.hoisted(() => ({ frame: null as null | { slots: any[]; at: number; effects: (() => void)[] } }))

vi.mock('react', async (orig) => {
  const r: any = await orig()
  const slot = (init: () => any): any => {
    const f = h.frame!
    if (f.at === f.slots.length) f.slots.push(init())
    return f.slots[f.at++]
  }
  const same = (a: any[] | undefined, b: any[] | undefined): boolean => !!a && !!b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]))
  const useEffect = (fn: any, deps?: any[]): void => {
    const s = slot(() => ({}))
    if (s.ran && same(s.deps, deps)) return
    Object.assign(s, { ran: true, deps })
    h.frame!.effects.push(() => void fn())
  }
  const useMemo = (fn: any, deps?: any[]): any => {
    const s = slot(() => ({}))
    if (!('v' in s) || !same(s.deps, deps)) Object.assign(s, { v: fn(), deps })
    return s.v
  }
  const o = {
    ...r,
    useState: (init: any) => {
      const s = slot(() => ({ v: typeof init === 'function' ? init() : init }))
      return [s.v, (v: any) => { s.v = typeof v === 'function' ? v(s.v) : v }]
    },
    useRef: (init: any) => slot(() => ({ current: init })),
    useMemo,
    useEffect,
    useLayoutEffect: useEffect
  }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  const made = (init: any): any => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) }
  return { create: (init?: any) => (init ? made(init) : made) }
})
vi.mock('../src/lib/remote', () => ({ link: { invoke: async () => new Promise(() => undefined), on: () => () => undefined, onState: () => () => undefined } }))

import { Queue } from '../src/pages/Queue'
import { useCatalog } from '../src/stores/catalog'
import { useJobs } from '../src/stores/jobs'

const job = (index: number, state: string): any => ({ id: 'j' + index, batchId: 'b1', index, state, recipeId: 'r', prompt: 'p', createdAt: 1, resultIds: [] })

// The made-up page: one batch with its heading, "Cancel batch" and the jobs' cancel buttons.
const body = { dataset: {} }
let focus: any = body
const button = (dataset: Record<string, string>): any => {
  const b = { dataset, isConnected: true, focus: () => void (focus = b), matches: () => true, scrollIntoView: () => undefined }
  return b
}
let heading: any
let cancelBatch: any
let jobButtons: any[]
const card = {
  dataset: { batch: 'b1' },
  querySelectorAll: () => jobButtons.filter((b) => b.isConnected),
  querySelector: () => heading
}
const page = { querySelectorAll: () => [card], querySelector: () => heading }

/** Every element of a drawn tree. */
function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    elements(n.props.children, out)
  }
  return out
}

/** The Queue on its own. `list` is the computer's next job list: React draws it, takes the buttons of finished jobs off
 *  the page (the focus goes with a button that had it) and then runs the effects. */
function open(first: any[]): (list: any[]) => void {
  useJobs.setState({ jobs: first, loaded: true, error: '' })
  const slots: any[] = []
  const draw = (commit?: () => void): any => {
    const frame = { slots, at: 0, effects: [] as (() => void)[] }
    h.frame = frame
    const tree = Queue()
    h.frame = null
    commit?.()
    frame.effects.forEach((run) => run())
    return tree
  }
  const ref = elements(draw()).map((e) => e.props.ref).find(Boolean)
  if (ref) ref.current = page
  return (list) => {
    useJobs.setState({ jobs: list })
    draw(() => {
      const over = (state: string): boolean => state === 'done' || state === 'failed' || state === 'cancelled'
      for (const b of jobButtons) if (over(list[Number(b.dataset.job)].state)) b.isConnected = false
      if (list.every((j) => over(j.state))) cancelBatch.isConnected = false
      if (!focus.isConnected && focus !== body) focus = body
    })
  }
}

beforeEach(() => {
  focus = body
  heading = button({})
  cancelBatch = button({ cancel: 'b1' })
  jobButtons = [0, 1, 2].map((i) => button({ cancel: 'b1', job: String(i) }))
  ;(globalThis as any).document = {
    body,
    get activeElement() {
      return focus
    }
  }
  useCatalog.setState({ recipes: [], servers: [] } as any)
})

const queued = (): any[] => [job(0, 'queued'), job(1, 'queued'), job(2, 'queued')]

describe('the focus after a cancel', () => {
  it('stays on the button while it is there, then goes on to the next job', () => {
    const next = open(queued())
    jobButtons[0].focus()
    next([job(0, 'running'), job(1, 'queued'), job(2, 'queued')])
    expect(focus).toBe(jobButtons[0])
    next([job(0, 'cancelled'), job(1, 'queued'), job(2, 'queued')])
    expect(focus).toBe(jobButtons[1])
  })

  it('goes to the batch heading after the last job of the batch', () => {
    const next = open(queued())
    jobButtons[2].focus()
    next([job(0, 'queued'), job(1, 'queued'), job(2, 'cancelled')])
    expect(focus).toBe(heading)
  })

  it('goes to the batch heading when the whole batch is cancelled', () => {
    const next = open(queued())
    cancelBatch.focus()
    next([job(0, 'cancelled'), job(1, 'cancelled'), job(2, 'cancelled')])
    expect(focus).toBe(heading)
  })

  it('is not taken from where the user went', () => {
    const next = open(queued())
    const settings = button({})
    jobButtons[0].focus()
    settings.focus()
    next([job(0, 'cancelled'), job(1, 'queued'), job(2, 'queued')])
    expect(focus).toBe(settings)
    jobButtons[1].focus()
    next([job(0, 'cancelled'), job(1, 'cancelled'), job(2, 'queued')])
    expect(focus).toBe(jobButtons[2])
  })
})
