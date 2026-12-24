// Blind pick: which settings, the pairs, the ranking and the voting store (with a mocked window.rulz). It needs DOM types, so
// it is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BlindState, BlindVote } from '../src/shared/blind'
import { gridRowCount, type GridAxis, type GridCellRef, type GridJob, type GridRequest } from '../src/shared/grid'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { blindCellId, blindKey, blindPairs, blindPlan, blindQueue, blindRanking, candidateOf, doneCells, shownGridId, voteKey, votesFor, type BlindCandidate } from '../src/renderer/src/lib/blind'
import { useBlind } from '../src/renderer/src/stores/blind'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

const ratio = (n: number): GridAxis => ({ kind: 'ratio', loraIndex: null, values: Array.from({ length: n }, (_, i) => i / 10) })
const strength: GridAxis = { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1, 1.5] }

function job(over: { cols?: number; axisY?: GridAxis; prompts?: string[]; missing?: string[]; status?: GridJob['status'] } = {}): GridJob {
  const request: GridRequest = {
    recipe: { ...DEFAULT_RECIPE, loras: [{ name: 'style.safetensors', strength: 1 }] as GridRequest['recipe']['loras'] },
    axis: ratio(over.cols ?? 3),
    ...(over.axisY ? { axisY: over.axisY } : {}),
    prompts: over.prompts ?? ['one', 'two'],
    seed: 5,
    templatePath: 't.json'
  }
  const cells: GridJob['cells'] = []
  for (let row = 0; row < gridRowCount(request); row++) {
    for (let col = 0; col < request.axis.values.length; col++) {
      const gone = over.missing?.includes(`${col}/${row}`)
      cells.push({ col, row, status: gone ? 'error' : 'done', file: gone ? null : `c${col}-r${row}.png`, error: null, seconds: 1 })
    }
  }
  return { id: 'g1', request, templateName: 't.json', status: over.status ?? 'done', serverUrl: '', own: true, createdAt: 1, finishedAt: 2, cells, progress: null, error: null }
}

const cols = (n: number): BlindCandidate[] => Array.from({ length: n }, (_, col) => ({ col, yi: 0 }))
/** A repeatable stand-in for Math.random. */
const dice = (): (() => number) => {
  let i = 0
  return () => (++i * 0.37) % 1
}
const cell = (col: number, row: number): GridCellRef => ({ col, row })
const vote = (l: GridCellRef, r: GridCellRef, result: BlindVote['result']): BlindVote => ({ left: l, right: r, result })

describe('which settings', () => {
  it('a one-setting sweep compares every column that has a picture', () => {
    expect(blindPlan(job())).toEqual({ kind: 'go', candidates: cols(3) })
    expect(blindPlan(job({ missing: ['1/0', '1/1'] }))).toEqual({ kind: 'go', candidates: [cols(3)[0], cols(3)[2]] })
  })

  it('is off with a reason while running, with one setting or without a common prompt', () => {
    expect(blindPlan(job({ status: 'running' }))).toMatchObject({ kind: 'off', reason: expect.stringContaining('runs') })
    expect(blindPlan(job({ cols: 2, missing: ['1/0', '1/1'] }))).toMatchObject({ kind: 'off', reason: expect.stringContaining('2 settings') })
    expect(blindPlan(job({ cols: 2, missing: ['0/0', '1/1'] }))).toMatchObject({ kind: 'off', reason: expect.stringContaining('same prompt') })
  })

  it('a two-setting sweep takes the settings of the starred cells, over all pages', () => {
    const j = job({ axisY: strength })
    // Rows 0..2 are page 1, rows 3..5 page 2.
    const plan = blindPlan(j, [cell(2, 1), cell(0, 3)])
    // Said before the voting, with every row and column to take instead.
    expect(plan).toMatchObject({ kind: 'starred', candidates: [{ col: 0, yi: 0 }, { col: 2, yi: 1 }] })
    const all = blindPlan(j, [])
    if (all.kind !== 'choose' || plan.kind !== 'starred') throw new Error('wrong kind')
    expect({ rows: plan.rows, cols: plan.cols }).toEqual({ rows: all.rows, cols: all.cols })
  })

  it('without 2 to 8 starred settings it asks for a row value or a column', () => {
    const j = job({ cols: 3, axisY: strength })
    const nine = j.cells.filter((c) => c.row < 3).map((c) => cell(c.col, c.row))
    for (const stars of [[], [cell(0, 0), cell(0, 3)], nine]) {
      const plan = blindPlan(j, stars)
      expect(plan.kind).toBe('choose')
      if (plan.kind !== 'choose') continue
      expect(plan.rows.map((r) => r.candidates.length)).toEqual([3, 3, 3])
      expect(plan.cols.map((c) => c.candidates.length)).toEqual([3, 3, 3])
      expect(plan.cols[1].candidates).toEqual([{ col: 1, yi: 0 }, { col: 1, yi: 1 }, { col: 1, yi: 2 }])
    }
  })
})

describe('the schedule', () => {
  it('has every unordered pair once per page', () => {
    const j = job()
    const pairs = blindPairs(j, cols(3), doneCells(j))
    expect(pairs).toHaveLength(6)
    expect(new Set(pairs.map((p) => p.key)).size).toBe(6)
  })

  it('leaves out a pair with a missing picture', () => {
    const j = job({ missing: ['1/1'] })
    expect(blindPairs(j, cols(3), doneCells(j))).toHaveLength(4)
  })

  it('shows both pictures of one page, with sides and order from the dice, without the judged pairs', () => {
    const j = job()
    const pairs = blindPairs(j, cols(3), doneCells(j))
    const all = blindQueue(j, pairs, [], dice())
    expect(all).toHaveLength(6)
    for (const t of all) {
      expect([t.left.row, t.right.row]).toEqual([t.page, t.page])
      expect(voteKey(j, vote(t.left, t.right, 'tie'))).toBe(t.key)
    }
    expect(all.map((t) => t.key)).not.toEqual(pairs.map((p) => p.key))
    expect(blindQueue(j, pairs, [], () => 0.1)[0].left.col).toBeLessThan(blindQueue(j, pairs, [], () => 0.1)[0].right.col)
    expect(blindQueue(j, pairs, [], () => 0.9).every((t) => t.left.col > t.right.col)).toBe(true)
    // The same pair with the sides the other way round counts as judged.
    const rest = blindQueue(j, pairs, [vote(all[0].right, all[0].left, 'left')], dice())
    expect(rest).toHaveLength(5)
    expect(rest.map((t) => t.key)).not.toContain(all[0].key)
  })

  it('counts only votes on the pairs compared, one per pair', () => {
    const j = job()
    const pairs = blindPairs(j, cols(2), doneCells(j))
    const votes = [vote(cell(0, 0), cell(1, 0), 'left'), vote(cell(0, 0), cell(2, 0), 'left'), vote(cell(0, 0), cell(1, 1), 'left'), vote(cell(1, 0), cell(0, 0), 'tie')]
    expect(votesFor(j, pairs, votes)).toEqual([votes[3]])
  })
})

describe('the ranking', () => {
  it('is wins plus half the ties over comparisons, with shared places', () => {
    const j = job({ cols: 4, prompts: ['one'] })
    const rows = blindRanking(j, cols(4), [vote(cell(0, 0), cell(2, 0), 'left'), vote(cell(2, 0), cell(1, 0), 'right'), vote(cell(0, 0), cell(1, 0), 'tie')])
    expect(rows.map((r) => [r.candidate.col, r.place, r.share, r.comparisons])).toEqual([
      [0, 1, 0.75, 2],
      [1, 1, 0.75, 2],
      [2, 3, 0, 2],
      [3, null, null, 0]
    ])
    expect([rows[0].wins, rows[0].ties, rows[0].losses]).toEqual([1, 1, 0])
  })

  it('adds up a second-setting candidate over its pages', () => {
    const j = job({ axisY: strength })
    const c = [{ col: 0, yi: 1 }, { col: 1, yi: 2 }]
    const rows = blindRanking(j, c, [vote(cell(0, 1), cell(1, 2), 'left'), vote(cell(1, 5), cell(0, 4), 'right')])
    expect(rows[0]).toMatchObject({ candidate: c[0], wins: 2, share: 1, place: 1 })
    expect(candidateOf(j, cell(1, 5))).toEqual(c[1])
  })
})

describe('keys', () => {
  it('maps the voting keys and ignores held keys and shortcuts', () => {
    expect(['ArrowLeft', 'ArrowRight', 'ArrowDown', 's', 'S', 'Backspace', 'Escape', 'ArrowUp'].map((key) => blindKey({ key }))).toEqual(['left', 'right', 'tie', 'skip', 'skip', 'undo', null, null])
    expect(blindKey({ key: 'ArrowLeft', repeat: true })).toBeNull()
    expect(blindKey({ key: 's', ctrlKey: true })).toBeNull()
  })
})

describe('the voting store', () => {
  let state: BlindState
  let calls: unknown[][]
  let fail = false
  const j = job()

  beforeEach(() => {
    calls = []
    fail = false
    state = { images: j.cells.map((c) => cell(c.col, c.row)), votes: [], problem: null, notice: null }
    vi.stubGlobal('window', {
      rulz: {
        invoke: async (...args: unknown[]) => {
          calls.push(args)
          if (fail) throw new Error('disk full')
          return args[0] === 'grid:blind' ? state : undefined
        }
      }
    })
  })
  afterEach(() => {
    useBlind.getState().close()
    vi.unstubAllGlobals()
  })

  const s = (): ReturnType<typeof useBlind.getState> => useBlind.getState()
  const show = (): void => s().setShown(s().queue[0].key)
  const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 0))

  it('votes only on the pair that is on screen', async () => {
    await s().open(j, cols(3))
    const first = s().queue[0]
    s().vote('left')
    expect(s().votes).toEqual([])
    show()
    s().vote('left')
    // A second press before the next pair is shown does nothing.
    s().vote('left')
    expect(s().votes).toEqual([vote(first.left, first.right, 'left')])
    expect(s().queue).toHaveLength(5)
    expect(calls.filter((c) => c[0] === 'grid:blindVote')).toEqual([['grid:blindVote', 'g1', vote(first.left, first.right, 'left')]])
  })

  it('does not repeat judged pairs after reopening', async () => {
    state.votes = [vote(cell(0, 0), cell(1, 0), 'left')]
    await s().open(j, cols(3))
    expect(s().votes).toHaveLength(1)
    expect(s().queue).toHaveLength(5)
    expect(s().queue.map((t) => t.key)).not.toContain(voteKey(j, state.votes[0]))
  })

  it('a skipped pair comes back at the end', async () => {
    await s().open(j, cols(2))
    const [a, b] = s().queue
    s().skip()
    expect(s().queue).toEqual([b, a])
    expect(s().votes).toEqual([])
  })

  it('undo brings the last pair back with the same sides', async () => {
    await s().open(j, cols(3))
    const first = s().queue[0]
    show()
    s().vote('tie')
    s().undo()
    expect(s().votes).toEqual([])
    expect(s().queue[0]).toEqual(first)
    expect(calls.at(-1)).toEqual(['grid:blindUndo', 'g1', first.left, first.right])
  })

  it('a vote that could not be saved is asked again', async () => {
    await s().open(j, cols(3))
    const first = s().queue[0]
    show()
    fail = true
    s().vote('right')
    await settle()
    expect(s().votes).toEqual([])
    expect(s().queue[0]).toEqual(first)
    expect(s().queue).toHaveLength(6)
  })

  it('start over clears the votes and asks every pair again', async () => {
    state.votes = [vote(cell(0, 0), cell(1, 0), 'left')]
    await s().open(j, cols(3))
    s().setRanking(true)
    await s().startOver()
    expect(s().votes).toEqual([])
    expect(s().queue).toHaveLength(6)
    expect(s().ranking).toBe(false)
  })

  it('cannot vote when the saved votes are from a newer app', async () => {
    state.problem = 'newer'
    await s().open(j, cols(3))
    show()
    s().vote('left')
    expect(s().votes).toEqual([])
    expect(calls).toHaveLength(1)
  })

  it('leaves out pictures the app did not find on disk', async () => {
    state.images = state.images.filter((c) => blindCellId(c) !== '1/0')
    await s().open(j, cols(3))
    expect(s().pairs).toHaveLength(4)
  })

  it('keeps what was said about a damaged votes file', async () => {
    state.notice = 'set aside'
    await s().open(j, cols(3))
    expect(s().notice).toBe('set aside')
    show()
    s().vote('left')
    expect(s().votes).toHaveLength(1)
  })

  it('Results stays on the pinned grid when a newer sweep ends', async () => {
    const newer: GridJob = { ...job({ status: 'running' }), id: 'g2', createdAt: 9 }
    // While the newer sweep runs (and is the selected one), the older grid is shown.
    expect(shownGridId([j, newer], 'g2', null)).toBe('g1')
    s().pin('g1')
    await s().open(j, cols(3))
    const ended: GridJob = { ...newer, status: 'done' }
    expect(shownGridId([j, ended], 'g2', s().pinned)).toBe('g1')
    // Closing does not move the page; unpinning does.
    s().close()
    expect(shownGridId([j, ended], 'g2', s().pinned)).toBe('g1')
    s().pin(null)
    expect(shownGridId([j, ended], 'g2', s().pinned)).toBe('g2')
  })

  it('drops an answer that comes after the dialog was closed', async () => {
    const opened = s().open(j, cols(3))
    s().close()
    await opened
    expect(s().job).toBeNull()
  })
})
