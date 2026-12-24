import { beforeEach, describe, expect, it, vi } from 'vitest'

// Faster review of changes and "Ask about this file": the real components run by a small stand-in for React's hooks, as
// in audit-tasks-2026-12.test.ts.

const h = vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  return { handlers: new Map<string, (p: any) => void>(), invoke: vi.fn(), frame: null as null | { slots: any[]; at: number; effects: (() => void)[] } }
})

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
    h.frame!.effects.push(() => {
      s.off?.()
      s.off = fn()
      // As React would fail on: it calls whatever an effect gives back.
      if (s.off !== undefined && typeof s.off !== 'function') throw new TypeError('an effect gave back something that is not a cleanup')
    })
  }
  const o = {
    ...r,
    useState: (init: any) => {
      const s = slot(() => ({ v: typeof init === 'function' ? init() : init }))
      return [s.v, (v: any) => { s.v = typeof v === 'function' ? v(s.v) : v }]
    },
    // An element ref stands for a box in a newer WebView, where scrolling gives back a promise.
    useRef: (init: any) => slot(() => ({ current: init === null ? { scrollIntoView: () => Promise.resolve() } : init })),
    useMemo: (fn: any, deps?: any[]) => {
      const s = slot(() => ({}))
      if (!('v' in s) || !same(s.deps, deps)) Object.assign(s, { v: fn(), deps })
      return s.v
    },
    useEffect,
    useLayoutEffect: useEffect
  }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return { create: (init: any) => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) } }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined }) }))
vi.mock('../src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: (c: string, f: any) => { h.handlers.set(c, f); return () => undefined },
  errorMessage: (e: any) => String(e?.message ?? e)
}))

import type { ChangedFile, TaskRecord } from '@shared/types'
import { AskAboutFile } from '../src/components/AskAboutFile'
import { FileList, ReviewCard } from '../src/components/TaskViews'
import { reviewableTask, reviewPosition, withFilePath } from '../src/lib/uiLogic'
import { draftOf, useComposer } from '../src/stores/composer'
import { useUi } from '../src/stores/ui'
import '../src/stores/workspace'

const A = 'C:\\A'
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 5))

function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    for (const p of [n.props.children, n.props.footer, n.props.actions]) elements(p, out)
  }
  return out
}
const text = (n: any): string => (Array.isArray(n) ? n.map(text).join('') : n && typeof n === 'object' ? text(n.props?.children) : typeof n === 'string' || typeof n === 'number' ? String(n) : '')
const named = (tree: any, name: string): any => elements(tree).find((e) => (e.type?.name ?? e.type?.type?.name) === name)

function mount(component: any, props: any = {}): { draw: (props?: any) => any } {
  const slots: any[] = []
  let last = props
  const draw = (next: any = last): any => {
    last = next
    let tree: any
    for (let i = 0; i < 5; i++) {
      const frame = { slots, at: 0, effects: [] as (() => void)[] }
      h.frame = frame
      try {
        tree = component(last)
      } finally {
        h.frame = null
      }
      if (!frame.effects.length) break
      frame.effects.forEach((run) => run())
    }
    return tree
  }
  return { draw }
}

const f = (path: string, change: ChangedFile['change'] = 'changed'): ChangedFile => ({ path, change })
const task = (id: string, over: Partial<TaskRecord> = {}): TaskRecord => ({ id, title: id, startedAt: 0, outcome: 'done', steps: [], files: [f('a.ts'), f('b.ts'), f('c.ts')], ...over }) as TaskRecord
const asked = (taskId: string): any => ({ id: `u-${taskId}`, kind: 'user', text: 'x', taskId })
const state = (over: any = {}): any => ({ project: { path: A, name: 'A', lastOpened: 0 }, timeline: [asked('t1')], tasks: [task('t1')], running: false, prompt: null, notes: [], runCommand: null, memory: '', context: null, ...over })
const changed = (s: any): void => h.handlers.get('project:changed')!(s && structuredClone(s))
const agent = (e: any): void => h.handlers.get('agent:event')!({ projectPath: A, ...e })
const diffCalls = (): string[] => h.invoke.mock.calls.filter((c) => c[0] === 'files:diff').map((c) => c[3])

beforeEach(() => {
  h.invoke.mockReset()
  h.invoke.mockImplementation(async () => null)
  changed(null)
  useUi.setState({ view: 'workspace', tab: 'files' })
  useComposer.setState({ drafts: {}, draftFor: {} })
})

describe('where a file stands among the changed ones', () => {
  const files = [f('a'), f('b'), f('c')]
  it('first, middle and last', () => {
    expect(reviewPosition(files, 'a')).toEqual({ index: 0, total: 3, prev: null, next: files[1] })
    expect(reviewPosition(files, 'b')).toEqual({ index: 1, total: 3, prev: files[0], next: files[2] })
    expect(reviewPosition(files, 'c')).toEqual({ index: 2, total: 3, prev: files[1], next: null })
  })
  it('the only one, or one no longer there', () => {
    expect(reviewPosition([f('a')], 'a')).toEqual({ index: 0, total: 1, prev: null, next: null })
    expect(reviewPosition(files, 'gone')).toBeNull()
  })
})

describe('which task the chat offers to review', () => {
  const timeline = [asked('t1'), asked('t2')]
  it('is the newest one that ended with changed files, also when it was stopped or failed', () => {
    for (const outcome of ['done', 'stopped', 'error'] as const) {
      const tasks = [task('t1'), task('t2', { outcome })]
      expect(reviewableTask(tasks, timeline)).toBe(tasks[1])
    }
  })
  it('is none while it runs, once undone, without files or request, or without tasks', () => {
    for (const over of [{ outcome: 'running' as const }, { undone: true }, { files: [] }]) {
      expect(reviewableTask([task('t1'), task('t2', over)], timeline)).toBeUndefined()
    }
    // Its request was deleted: a notice of it may remain.
    expect(reviewableTask([task('t2')], [{ kind: 'notice', taskId: 't2' }])).toBeUndefined()
    expect(reviewableTask([], timeline)).toBeUndefined()
  })
})

describe('adding a path to the message', () => {
  it('goes at the end, quoted when it has spaces', () => {
    expect(withFilePath('', 'a.ts')).toBe('a.ts')
    expect(withFilePath('why is this', 'a.ts')).toBe('why is this a.ts')
    expect(withFilePath('look:\n', 'a.ts')).toBe('look:\na.ts')
    expect(withFilePath('see ', 'my file.ts')).toBe('see "my file.ts"')
    expect(withFilePath('   ', 'a.ts')).toBe('a.ts')
  })
  const add = (q?: string): void => useComposer.getState().addPath(A, 'a.ts', q)
  const mark = (): string | undefined => Object.values(useComposer.getState().draftFor)[0]

  it('is ordinary text without a question', () => {
    add()
    expect([draftOf(A), mark()]).toEqual(['a.ts', undefined])
  })
  it('counts as the answer to an open question when nothing was typed yet', () => {
    add('q1')
    expect([draftOf(A), mark()]).toEqual(['a.ts', 'q1'])
  })
  it('keeps text begun before the question ordinary', () => {
    useComposer.getState().setDraft(A, 'fix')
    add('q1')
    expect([draftOf(A), mark()]).toEqual(['fix a.ts', undefined])
  })
  it('drops an answer typed for an earlier question first', () => {
    useComposer.getState().setDraft(A, 'yes, the old one', 'q1')
    add('q2')
    expect([draftOf(A), mark()]).toEqual(['a.ts', 'q2'])
  })

  it('from the button: fills the box, closes the sheet, goes to the chat and sends nothing', () => {
    changed(state({ prompt: { id: 'q1', kind: 'question', question: '?' }, running: true }))
    h.invoke.mockClear()
    const done = vi.fn()
    mount(AskAboutFile, { path: 'src/x.ts', onDone: done }).draw().props.onClick()
    expect([draftOf(A), mark()]).toEqual(['src/x.ts', 'q1'])
    expect(done).toHaveBeenCalled()
    expect(useUi.getState().tab).toBe('chat')
    expect(h.invoke).not.toHaveBeenCalled()
  })
})

/** A review open on the first file, its sheet and the body that shows the file. */
function opened(component: any = FileList) {
  const host = mount(component)
  const sheetProps = (): any => named(host.draw(), 'DiffSheet').props
  // Opened the way the owner does: a file in the list, or the card's Review button.
  const tree = host.draw()
  const list = named(tree, 'ChangedFiles')
  if (list) list.props.onPick(f('a.ts'))
  else elements(tree).find((e) => e.props.onClick && text(e).trim() === 'Review').props.onClick()
  const Sheet = named(host.draw(), 'DiffSheet').type
  const sheet = mount(Sheet)
  const drawSheet = (): any => sheet.draw(sheetProps())
  return { host, sheetProps, drawSheet, body: () => named(drawSheet(), 'DiffBody') }
}
const footer = (sheet: any): string => text(elements(sheet).find((e) => e.props.footer)?.props.footer)
const press = (sheet: any, label: string): void => elements(sheet).find((e) => e.props.onClick && text(e).trim() === label).props.onClick()

describe('stepping through a review', () => {
  it('goes to the next file with a fresh body, and fetches it', async () => {
    changed(state())
    const r = opened()
    expect(footer(r.drawSheet())).toContain('1 of 3')
    const first = r.body()
    const body = mount(first.type)
    body.draw(first.props)
    press(r.drawSheet(), 'Next')
    const second = r.body()
    expect(second.props.file.path).toBe('b.ts')
    // Another key: React starts the body over, so the last file's diff can't show under this name.
    expect(second.key).not.toBe(first.key)
    mount(second.type).draw(second.props)
    expect(diffCalls()).toEqual(['a.ts', 'b.ts'])
    expect(footer(r.drawSheet())).toContain('2 of 3')
  })

  it('does not fetch again when the file objects are replaced, and counts files added meanwhile', () => {
    changed(state())
    const r = opened()
    const body = mount(r.body().type)
    body.draw(r.body().props)
    agent({ type: 'files', taskId: 't1', files: [f('a.ts'), f('b.ts'), f('c.ts'), f('d.ts')] })
    changed(state({ tasks: [task('t1', { files: [f('a.ts'), f('b.ts'), f('c.ts'), f('d.ts')] })] }))
    body.draw(r.body().props)
    // Also given a new object for the same file.
    body.draw({ ...r.body().props, file: { ...r.body().props.file } })
    expect(diffCalls()).toEqual(['a.ts'])
    expect(footer(r.drawSheet())).toContain('1 of 4')
  })

  it('drops a late answer for the file shown before', async () => {
    changed(state())
    const answers: ((d: any) => void)[] = []
    h.invoke.mockImplementation((channel: string) => (channel === 'files:diff' ? new Promise((r) => answers.push(r)) : Promise.resolve(null)))
    const r = opened()
    const body = mount(r.body().type)
    body.draw(r.body().props)
    press(r.drawSheet(), 'Next')
    body.draw(r.body().props)
    answers[0]({ path: 'a.ts', before: '', after: 'OLD', binary: false, tooLarge: false })
    await settle()
    expect(text(body.draw())).toContain('Loading')
  })

  it('hides the position when the open file leaves the list, or is the only one', () => {
    changed(state())
    const r = opened()
    agent({ type: 'files', taskId: 't1', files: [f('b.ts'), f('c.ts')] })
    expect(footer(r.drawSheet())).toBe('')
    expect(r.sheetProps().file.path).toBe('a.ts')
    agent({ type: 'files', taskId: 't1', files: [f('a.ts')] })
    expect(footer(r.drawSheet())).toBe('')
  })
})

describe('the review card', () => {
  const card = (tree: any): string => text(elements(tree).find((e) => e.type === 'section'))

  it('says how many files changed and names the first three', () => {
    changed(state({ tasks: [task('t1', { files: ['a', 'b', 'c', 'd', 'e'].map((p) => f(p)) })] }))
    const shown = card(mount(ReviewCard).draw())
    expect(shown).toContain('5 files changed')
    expect(shown).toContain('abc+2 more')
  })

  it('goes while a task runs, but an open review stays on its own task', () => {
    changed(state())
    const r = opened(ReviewCard)
    agent({ type: 'task-start', task: task('t2', { outcome: 'running', files: [] }), item: asked('t2') })
    expect(card(r.host.draw())).toBe('')
    expect(r.sheetProps()).toMatchObject({ taskId: 't1', file: { path: 'a.ts' } })
  })
})
