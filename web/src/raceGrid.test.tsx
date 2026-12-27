// @vitest-environment happy-dom
// The racer grid, the race-length line and Suggest prompts (slice L): the pure model, then each piece drawn on its own
// with a fake server in place of the app.
import { act, createElement, StrictMode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RaceGrid, RaceLength, SuggestPrompts, type GridMode } from './RaceGrid'
import { buildGrid, clampCount, gridNames, needsAsk, runTrigger, suggestBody, summaryBody } from './raceGridModel'
import { dismissNote } from './trainActions'
import type { PairSpec } from './trainModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const specs = new Map<string, PairSpec>([
  ['learning_rate', { key: 'learning_rate', kind: 'number', label: 'Learning rate', choices: [] }],
  ['seed', { key: 'seed', kind: 'number', label: 'Seed', choices: [] }],
  ['dora', { key: 'dora', kind: 'switch', label: 'DoRA', choices: [] }],
  ['optimizer', { key: 'optimizer', kind: 'select', label: 'Optimizer', choices: [['adamw', 'AdamW'], ['prodigy', 'Prodigy']] }]
])
const base = { learning_rate: 0.0001, seed: 42, dora: true, optimizer: 'prodigy' }
const offer = [{ name: 'LR & optimizer', keys: ['learning_rate', 'optimizer'] }, { name: 'Seed', keys: ['seed', 'dora'] }]

describe('the grid model', () => {
  it('keeps the racer count from 2 to 8', () => {
    expect([clampCount(0), clampCount(1), clampCount(5), clampCount('7'), clampCount(99), clampCount('x'), clampCount(3.9)]).toEqual([2, 2, 5, 7, 8, 2, 3])
  })
  it('names the racers like the classic and never repeats a name', () => {
    expect(gridNames(3, [])).toEqual(['base', 'r2', 'r3'])
    expect(gridNames(2, ['c1', 'c2'])).toEqual(['r3', 'r4'])
    expect(gridNames(2, ['r2'])).toEqual(['r3', 'r4'])
    expect(new Set(gridNames(8, ['base', 'r2', 'r5'])).size).toBe(8)
  })
  it('gives every racer the base value of every picked setting', () => {
    const rows = buildGrid(3, ['learning_rate', 'optimizer', 'dora', 'nope', 'learning_rate'], specs, base, [])
    expect(rows.map((r) => r.name)).toEqual(['base', 'r2', 'r3'])
    for (const r of rows) {
      expect(r.pairs.map((p) => p.key)).toEqual(['learning_rate', 'optimizer', 'dora'])
      expect(r.pairs.map((p) => p.value)).toEqual([0.0001, 'prodigy', true])
      expect(r.pairs.every((p) => !p.odd)).toBe(true)
    }
  })
  it('works out the summary body from what the draft shows', () => {
    const v: Record<string, unknown> = { steps: 3000, probe_every: 250.7, race_warmup_probes: null, race_drop_lowest: true, race_follow: 'yes' }
    expect(summaryBody(3, (k) => v[k])).toEqual({ rows: 3, steps: 3000, probe_every: 250, race_warmup_probes: 0, race_patience: 0, race_drop_lowest: true, race_follow: false, race_pick: false, race_patience_drop: false, race_patience_rising: false })
  })
  it('asks only when the box holds other text', () => {
    expect(needsAsk('', 'a')).toBe(false)
    expect(needsAsk('  \n', 'a')).toBe(false)
    expect(needsAsk('a\n', 'a')).toBe(false)
    expect(needsAsk('mine', 'a')).toBe(true)
    expect(needsAsk(['x', 'y'], 'a')).toBe(true)
    expect(needsAsk(undefined, 'a')).toBe(false)
  })
  it('reads the trigger word as the server does: the run\'s own, else the first set on a dataset', () => {
    const rows = [{ path: 'a' }, { path: 'b', trigger: ' ' }, { path: 'c', trigger: ' zxq  woman ' }, { path: 'd', trigger: 'bob7' }]
    expect(runTrigger(' ohwx ', rows)).toBe('ohwx')
    expect(runTrigger('  ', rows)).toBe('zxq woman')
    expect(runTrigger('', [])).toBe('')
    expect(runTrigger(undefined, undefined)).toBe('')
  })
  it('builds the suggest body', () => {
    expect(suggestBody('character', 'face_only', ' ohwx ')).toEqual({ goal: 'character', focus: 'face_only', trigger: 'ohwx' })
    expect(suggestBody(null, null, undefined)).toEqual({ goal: null, trigger: '' })
  })
})

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
let root: Root | null = null
let host: HTMLElement | null = null
const posts: { path: string; body: Record<string, unknown> }[] = []
let answer: (path: string, body: Record<string, unknown>) => { status: number; body: unknown } = () => ({ status: 200, body: {} })

beforeEach(() => {
  posts.length = 0
  dismissNote()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(String(init.body)) : {}
    posts.push({ path: String(url), body })
    const r = answer(String(url), body)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
})
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

async function show(el: ReturnType<typeof createElement>) {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
}
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const type = async (el: HTMLInputElement, v: string) => {
  await act(async () => {
    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!
    set.call(el, v)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  })
}

describe('RaceGrid', () => {
  const draw = (existing: number, on: (c: number, k: string[], m: GridMode) => void, enabled = true) =>
    show(createElement(RaceGrid, { enabled, offer, specs, existing, onCreate: on }))
  const tick = (k: string) => click(q(`[data-grid-key="${k}"] [role="checkbox"]`))

  it('is closed until asked, and off when the editor is', async () => {
    await draw(0, vi.fn(), false)
    expect(q<HTMLButtonElement>('[data-act="grid"]').disabled).toBe(true)
    expect(document.querySelector('.rg__panel')).toBeNull()
  })

  it('creates the racers at once when the editor is empty', async () => {
    const on = vi.fn()
    await draw(0, on)
    await click(q('[data-act="grid"]'))
    expect(q<HTMLButtonElement>('[data-act="grid-create"]').disabled).toBe(true)
    await type(q('.rg__n'), '4')
    await click(q('.rg__group summary'))
    await tick('learning_rate')
    await tick('optimizer')
    expect(document.body.textContent).toContain('4 racers, 2 settings each')
    await click(q('[data-act="grid-create"]'))
    expect(on).toHaveBeenCalledWith(4, ['learning_rate', 'optimizer'], 'replace')
    expect(document.querySelector('.rg__panel')).toBeNull()
  })

  it('does not throw rows away without asking', async () => {
    const on = vi.fn()
    await draw(2, on)
    await click(q('[data-act="grid"]'))
    await click(q('.rg__group summary'))
    await tick('learning_rate')
    await click(q('[data-act="grid-create"]'))
    expect(on).not.toHaveBeenCalled()
    expect(q('[role="dialog"]').textContent).toContain('already have')
    await click(q('[data-act="grid-add"]'))
    expect(on).toHaveBeenCalledWith(3, ['learning_rate'], 'add')
  })

  it('replaces only on the replace answer, and keeps everything on the first button', async () => {
    const on = vi.fn()
    await draw(2, on)
    await click(q('[data-act="grid"]'))
    await click(q('.rg__group summary'))
    await tick('learning_rate')
    await click(q('[data-act="grid-create"]'))
    const keep = Array.from(document.querySelectorAll('[role="dialog"] button')).find((b) => /Keep mine/.test(b.textContent ?? ''))!
    await click(keep)
    expect(on).not.toHaveBeenCalled()
    await click(q('[data-act="grid-create"]'))
    await click(q('[data-act="grid-replace"]'))
    expect(on).toHaveBeenCalledWith(3, ['learning_rate'], 'replace')
  })

  it('finds a setting by its label', async () => {
    await draw(0, vi.fn())
    await click(q('[data-act="grid"]'))
    await type(q('.rg__find'), 'learning')
    expect(Array.from(document.querySelectorAll('[data-grid-key]')).map((e) => e.getAttribute('data-grid-key'))).toEqual(['learning_rate'])
    await type(q('.rg__find'), 'Seed')  // (a group's name finds all of its settings)
    expect(Array.from(document.querySelectorAll('[data-grid-key]')).map((e) => e.getAttribute('data-grid-key'))).toEqual(['seed', 'dora'])
  })
})

describe('RaceLength', () => {
  const body = summaryBody(3, (k) => ({ steps: 3000, probe_every: 250, race_drop_lowest: true, race_warmup_probes: 1 } as Record<string, unknown>)[k])

  it('shows the server text, asked once the numbers settle', async () => {
    answer = () => ({ status: 200, body: { text: '3 configurations: 3 rounds' } })
    await show(createElement(RaceLength, { body }))
    expect(posts).toHaveLength(0)
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    await flush()
    expect(posts).toHaveLength(1)
    expect(posts[0].path.split('?')[0]).toBe('/api/v1/race/summary')
    expect(Object.fromEntries(new URLSearchParams(posts[0].path.split('?')[1]))).toEqual(Object.fromEntries(Object.entries(body).map(([k, v]) => [k, String(v)])))
    expect(q('[data-race-summary]').textContent).toBe('3 configurations: 3 rounds')
  })

  it('asks again for new numbers and shows nothing when the server has no text', async () => {
    answer = () => ({ status: 503, body: { error: 'unavailable', message: 'no' } })
    await show(createElement(RaceLength, { body }))
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    await flush()
    expect(document.querySelector('[data-race-summary]')).toBeNull()
    answer = (p) => ({ status: 200, body: { text: `${new URLSearchParams(p.split('?')[1]).get('rows')} configurations` } })
    await act(async () => { root!.render(createElement(RaceLength, { body: { ...body, rows: 5 } })) })
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    await flush()
    expect(q('[data-race-summary]').textContent).toBe('5 configurations')
  })
})

describe('SuggestPrompts', () => {
  const draw = (current: unknown, onWrite: (t: string) => void) =>
    show(createElement(SuggestPrompts, { goal: 'character', focus: 'face_only', trigger: 'ohwx', current, onWrite }))
  beforeEach(() => { answer = () => ({ status: 200, body: { prompts: ['a', 'b'], text: 'a\nb' } }) })

  it('writes at once into an empty box, sending the goal, trigger and focus', async () => {
    const w = vi.fn()
    await draw('', w)
    await click(q('[data-act="suggest-prompts"]'))
    expect(posts[0].path).toBe('/api/v1/suggested-prompts')
    expect(posts[0].body).toEqual({ goal: 'character', focus: 'face_only', trigger: 'ohwx' })
    expect(w).toHaveBeenCalledWith('a\nb')
  })

  it('asks before it replaces the prompts the person typed', async () => {
    const w = vi.fn()
    await draw('my own prompt', w)
    await click(q('[data-act="suggest-prompts"]'))
    expect(w).not.toHaveBeenCalled()
    expect(q('[role="dialog"]').textContent).toContain('a\nb')
    await click(Array.from(document.querySelectorAll('[role="dialog"] button')).find((b) => /Keep mine/.test(b.textContent ?? ''))!)
    expect(w).not.toHaveBeenCalled()
    await click(q('[data-act="suggest-prompts"]'))
    await click(q('[data-act="suggest-replace"]'))
    expect(w).toHaveBeenCalledWith('a\nb')
  })

  it('neither asks nor writes when the box already holds the suggestions (a write would make the app\'s text the owner\'s, and it would stop following the trigger word)', async () => {
    const w = vi.fn()
    await draw('a\nb', w)
    await click(q('[data-act="suggest-prompts"]'))
    expect(w).not.toHaveBeenCalled()
    expect(document.querySelector('[role="dialog"]')).toBeNull()
  })

  it('asks about text typed while the suggestions were on their way', async () => {
    let release: () => void = () => undefined
    const gate = new Promise<void>((r) => { release = r })
    vi.stubGlobal('fetch', async () => {
      await gate
      return { ok: true, status: 200, text: async () => JSON.stringify({ prompts: ['a', 'b'], text: 'a\nb' }) } as Response
    })
    const w = vi.fn()
    await draw('', w)
    await click(q('[data-act="suggest-prompts"]'))
    // the person types while the answer is on its way
    await act(async () => { root!.render(createElement(SuggestPrompts, { goal: 'character', focus: 'face_only', trigger: 'ohwx', current: 'typed meanwhile', onWrite: w })) })
    release()
    await flush()
    expect(w).not.toHaveBeenCalled()
    expect(q('[role="dialog"]').textContent).toContain('Replace your sample prompts?')
  })

  it('works under React StrictMode (setup, cleanup, setup leaves it alive)', async () => {
    const w = vi.fn()
    await show(createElement(StrictMode, null, createElement(SuggestPrompts, { goal: 'character', focus: 'face_only', trigger: 'ohwx', current: '', onWrite: w })))
    await click(q('[data-act="suggest-prompts"]'))
    expect(w).toHaveBeenCalledWith('a\nb')
    expect(q<HTMLButtonElement>('[data-act="suggest-prompts"]').disabled).toBe(false)
  })

  it('writes nothing when the server refuses', async () => {
    answer = () => ({ status: 400, body: { error: 'bad_request', message: 'goal is wrong' } })
    const w = vi.fn()
    await draw('', w)
    await click(q('[data-act="suggest-prompts"]'))
    expect(w).not.toHaveBeenCalled()
    expect(q<HTMLButtonElement>('[data-act="suggest-prompts"]').disabled).toBe(false)
  })
})
