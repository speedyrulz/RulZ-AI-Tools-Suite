// Store tests of the similarity scores with a mocked window.rulz. Like quant-store.test.ts this file needs DOM types, so it is
// typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridScores, ScoreJobState } from '../src/shared/scores'

vi.setConfig({ testTimeout: 30000 })

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()

const scores = (n: number): GridScores => ({ entries: [], pureA: null, blocked: n === 0 ? null : `s${n}`, setupProblem: null, sweepServerVersion: null })
const job = (over: Partial<ScoreJobState> = {}): ScoreJobState => ({ gridId: 'g1', reference: { kind: 'pureA' }, phase: 'rendering', done: 0, total: 2, status: 'running', error: null, ...over })

async function fresh() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    }
  }
  const { useScores } = await import('../src/renderer/src/stores/scores')
  const { useGrid } = await import('../src/renderer/src/stores/grid')
  return { useScores, useGrid }
}

const deferred = <T,>() => {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('scores store', () => {
  beforeEach(() => vi.useRealTimers())

  it('4: the old scores vanish at once when the render ends and scoring begins, and are read again', async () => {
    const { useScores } = await fresh()
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:scoreState' ? null : scores(0)))
    useScores.setState({ byGrid: { g1: scores(7) } })
    useScores.getState().init()
    handlers.get('grid:score')?.(job())
    expect(useScores.getState().byGrid.g1).toBeDefined()
    const reload = deferred<GridScores>()
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:scores' ? reload.promise : null))
    handlers.get('grid:score')?.(job({ phase: 'scoring', done: 0, total: 6 }))
    expect(useScores.getState().byGrid.g1).toBeUndefined()
    reload.resolve(scores(1))
    await vi.waitFor(() => expect(useScores.getState().byGrid.g1?.blocked).toBe('s1'))
  })

  it('6: the order of requests is per grid, not global', async () => {
    const { useScores } = await fresh()
    const a = deferred<GridScores>()
    const b = deferred<GridScores>()
    invoke.mockImplementation(async (_ch: string, id: string) => (id === 'g1' ? a.promise : b.promise))
    const first = useScores.getState().load('g1')
    const other = useScores.getState().load('g2')
    // g2's later request must not make g1's (only) answer "old"
    b.resolve(scores(2))
    a.resolve(scores(1))
    await Promise.all([first, other])
    expect(useScores.getState().byGrid.g1?.blocked).toBe('s1')
    expect(useScores.getState().byGrid.g2?.blocked).toBe('s2')
  })

  it('6: an older answer for the same grid does not replace a newer one, and a deleted grid is forgotten', async () => {
    const { useScores } = await fresh()
    const a = deferred<GridScores>()
    const b = deferred<GridScores>()
    let n = 0
    invoke.mockImplementation(async () => (++n === 1 ? a.promise : b.promise))
    const first = useScores.getState().load('g1')
    const second = useScores.getState().load('g1')
    b.resolve(scores(2))
    await second
    a.resolve(scores(1))
    await first
    expect(useScores.getState().byGrid.g1?.blocked).toBe('s2')
    useScores.getState().choose('g1', 'col:1')
    useScores.getState().forget('g1')
    expect(useScores.getState().byGrid.g1).toBeUndefined()
    expect(useScores.getState().chosen.g1).toBeUndefined()
  })

  it('6: an answer that arrives after the grid was forgotten does not bring it back', async () => {
    const { useScores } = await fresh()
    const a = deferred<GridScores>()
    invoke.mockImplementation(async () => a.promise)
    const p = useScores.getState().load('g1')
    useScores.getState().forget('g1')
    a.resolve(scores(1))
    await p
    expect(useScores.getState().byGrid.g1).toBeUndefined()
  })

  it('8: after a reload with a running job and no choice, the job’s reference is chosen', async () => {
    const { useScores } = await fresh()
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:scoreState' ? job({ reference: { kind: 'column', col: 2 }, phase: 'scoring' }) : scores(0)))
    useScores.getState().init()
    await vi.waitFor(() => expect(useScores.getState().chosen.g1).toBe('col:2'))
  })

  it('8: a choice the user already made is kept', async () => {
    const { useScores } = await fresh()
    useScores.getState().choose('g1', 'col:0')
    invoke.mockImplementation(async (ch: string) => (ch === 'grid:scoreState' ? job({ reference: { kind: 'pureA' } }) : scores(0)))
    useScores.getState().init()
    await vi.waitFor(() => expect(useScores.getState().job?.gridId).toBe('g1'))
    expect(useScores.getState().chosen.g1).toBe('col:0')
  })
})
