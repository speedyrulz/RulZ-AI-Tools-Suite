import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// The task screens and their stores, with the real components run by a small stand-in for React's hooks (no DOM needed):
// `mount` keeps one component's state and effects between renders, as React does, and gives back what it drew.

const h = vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  return {
  handlers: new Map<string, (p: any) => void>(),
  invoke: vi.fn(),
  toasts: [] as string[],
  frame: null as null | { slots: any[]; at: number; effects: (() => void)[] }
  }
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
    })
  }
  const o = {
    ...r,
    useState: (init: any) => {
      const s = slot(() => ({ v: typeof init === 'function' ? init() : init }))
      return [s.v, (v: any) => { s.v = typeof v === 'function' ? v(s.v) : v }]
    },
    useRef: (init: any) => slot(() => ({ current: init })),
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
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: (m: string) => h.toasts.push(m), success: () => undefined }) }))
vi.mock('../src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: (c: string, f: any) => { h.handlers.set(c, f); return () => undefined },
  errorMessage: (e: any) => String(e?.message ?? e)
}))

import type { AgentEvent, TaskRecord } from '@shared/types'
import { FileBrowser } from '../src/components/FileBrowser'
import { CodeBlock } from '../src/components/Markdown'
import { HistorySheet, NotesSheet } from '../src/components/ProjectSheets'
import { FileList } from '../src/components/TaskViews'
import { Button } from '../src/components/ui'
import { Workspace } from '../src/pages/Workspace'
import { alertFor, DEFAULT_ALERT_PREFS, plainText } from '../src/lib/alerts'
import { formatDuration } from '../src/lib/format'
import { link, UnconfirmedError } from '../src/lib/remote'
import { useApp } from '../src/stores/app'
import { useBrowse } from '../src/stores/browse'
import { draftOf, useComposer } from '../src/stores/composer'
import { useLink } from '../src/stores/link'
import { useUi } from '../src/stores/ui'
import { tasksUndoneBy, undoableTask, useWorkspace } from '../src/stores/workspace'

const A = 'C:\\A'
const B = 'C:\\B'
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 5))

/** Every element of a drawn tree, props that hold elements (a sheet's footer) included. */
function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    elements(n.props.children, out)
    elements(n.props.footer, out)
  }
  return out
}
const text = (n: any): string => (Array.isArray(n) ? n.map(text).join('') : n && typeof n === 'object' ? text(n.props?.children) : typeof n === 'string' || typeof n === 'number' ? String(n) : '')
const named = (tree: any, name: string): any => elements(tree).find((e) => e.type?.name === name)
const button = (tree: any, label: string): any => elements(tree).find((e) => (e.type === 'button' || e.type === Button) && text(e).trim().startsWith(label))

function mount(component: any, props: any = {}): { draw: (props?: any) => any } {
  const slots: any[] = []
  let last = props
  const draw = (next: any = last): any => {
    last = next
    let tree: any
    // Again until no effect ran: an effect may have set state.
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
/** A component that is not exported, as the screen that holds it draws it. */
const inside = (parent: any, name: string, props?: any): any => named(mount(parent, props).draw(), name).type

const task = (id: string, over: Partial<TaskRecord> = {}): TaskRecord => ({ id, title: id, startedAt: 0, outcome: 'done', steps: [], files: [], snapshot: { kind: 'git' }, ...over }) as unknown as TaskRecord
const state = (path: string, over: any = {}): any => ({ project: { path, name: path.slice(3), lastOpened: 0 }, timeline: [], tasks: [], running: false, prompt: null, notes: [], runCommand: null, memory: '', context: null, ...over })
const changed = (s: any): void => h.handlers.get('project:changed')!(s && structuredClone(s))
const agent = (e: any): void => h.handlers.get('agent:event')!({ projectPath: A, ...e })
/** What the computer answers, by channel; a function gets the arguments. */
const answers = (map: Record<string, any>): void => {
  h.invoke.mockImplementation(async (channel: string, ...args: any[]) => (typeof map[channel] === 'function' ? map[channel](...args) : (map[channel] ?? null)))
}
const calls = (channel: string): any[][] => h.invoke.mock.calls.filter((c) => c[0] === channel).map((c) => c.slice(1))
const ws = () => useWorkspace.getState()

beforeEach(() => {
  h.invoke.mockReset()
  answers({})
  changed(null)
  h.toasts.length = 0
  useUi.setState({ view: 'projects', previous: 'projects', tab: 'chat' })
  useComposer.setState({ drafts: {}, draftFor: {}, tryOther: null })
  useLink.setState({ currentId: null })
})

describe('9: the tasks "Go back to before this" removes', () => {
  const three = state(A, { tasks: [task('a'), task('b'), task('c')] })
  it('are the same after the list was replaced with fresh copies', () => {
    changed(three)
    const held = ws().tasks[0]
    changed(three)
    expect(tasksUndoneBy(ws().tasks, held).map((t) => t.id)).toEqual(['a', 'b', 'c'])
    expect(tasksUndoneBy(ws().tasks, task('gone'))).toEqual([])
  })
  it('stay listed in the confirmation, which goes away with its task', () => {
    changed(three)
    const sheet = mount(HistorySheet, { open: true, onOpenChange: () => undefined })
    const oldest = elements(sheet.draw()).filter((e) => e.props.onGoBack).at(-1) // the oldest: a
    button(mount(oldest.type.type, oldest.props).draw(), 'Go back to before this').props.onClick()
    changed(three)
    expect(text(sheet.draw())).toContain('Everything these 3 tasks')
    changed(state(A, { tasks: [task('a', { undone: true }), task('b'), task('c')] }))
    expect(sheet.draw().props.title).toBe('History')
    changed(three)
    expect(sheet.draw().props.title).toBe('History')
  })
})

describe('10: an open diff', () => {
  const f = (path: string): any => ({ path, change: 'changed' })
  it('stays on its own task when the next one starts, and does not come back for another', () => {
    changed(state(A, { tasks: [task('t1', { files: [f('old.ts')] })] }))
    const list = mount(FileList)
    const pick = named(list.draw(), 'ChangedFiles')
    pick.props.onPick(f('old.ts'))
    const shown = (): any => named(list.draw(), 'DiffSheet').props
    const file = shown().file
    expect(file.path).toBe('old.ts')
    agent({ type: 'task-start', task: task('t2', { outcome: 'running' }), item: { id: 'u', kind: 'user', text: 'x' } })
    expect(shown()).toMatchObject({ taskId: 't1', file: { path: 'old.ts' } })
    agent({ type: 'files', taskId: 't2', files: [f('new.ts')] })
    expect(shown().taskId).toBe('t1')
    expect(shown().file).toBe(file) // the same object: no second request
    changed(state(B, { tasks: [task('t9', { files: [f('old.ts')] })] }))
    expect(shown().file).toBeNull()
    changed(state(A, { tasks: [task('t1', { files: [f('old.ts')] })] }))
    expect(shown().file).toBeNull()
  })
})

describe('11: the status line after a full state', () => {
  const running = (over: any = {}): any => state(A, { running: true, tasks: [task('a', { outcome: 'running' })], ...over })
  const resync = async (s: any): Promise<void> => {
    answers({ 'projects:current': s })
    await ws().resync()
  }
  it('shows work for a task that started while the phone was away', async () => {
    changed(state(A))
    await resync(running())
    expect(ws().status).toEqual({ phase: 'working', text: 'Working…' })
  })
  it('does not keep waiting for a question answered elsewhere', async () => {
    changed(running({ prompt: { id: 'q', kind: 'approval', action: 'x', why: '', detail: '' } }))
    agent({ type: 'status', status: { phase: 'waiting', text: 'Waiting for you' } })
    await resync(running())
    expect(ws().status.phase).toBe('working')
  })
  it('says it waits when a question is open', async () => {
    changed(running())
    agent({ type: 'status', status: { phase: 'thinking', text: 'Thinking…' } })
    await resync(running({ prompt: { id: 'q', kind: 'question', question: '?' } }))
    expect(ws().status).toEqual({ phase: 'waiting', text: 'Waiting for your answer' })
    await resync(running({ prompt: { id: 's', kind: 'stuck', message: 'm', reason: 'errors' } }))
    expect(ws().status).toEqual({ phase: 'waiting', text: 'Waiting for you' })
  })
  it('keeps a live status for the same task only', async () => {
    const live = { phase: 'thinking', text: 'Thinking…' }
    changed(running())
    agent({ type: 'status', status: live })
    changed(running({ memory: 'saved meanwhile' }))
    expect(ws().status).toEqual(live)
    await resync(state(A, { running: true, tasks: [task('a'), task('b', { outcome: 'running' })] }))
    expect(ws().status.phase).toBe('working')
    await resync(state(A))
    expect(ws().status.phase).toBe('idle')
  })
})

describe('12: plain text for notifications', () => {
  it.each([
    ['Move old_data_file.txt to the Recycle Bin', 'Move old_data_file.txt to the Recycle Bin'],
    ['Rename user_id to userid?', 'Rename user_id to userid?'],
    ['I wrote `my_app.py` in C#', 'I wrote my_app.py in C#'],
    ['Change __init__.py and pkg/__main__.py, then __name__', 'Change __init__.py and pkg/__main__.py, then __name__'],
    ['Delete *.log and *.tmp?', 'Delete *.log and *.tmp?'],
    ['Delete src/*/a and src/**/*.ts or **/*.js', 'Delete src/*/a and src/**/*.ts or **/*.js'],
    ['2 * 3 * 4 and x**2 + y**2 > 5', '2 * 3 * 4 and x**2 + y**2 > 5'],
    ['Look in ~/a and ~/b', 'Look in ~/a and ~/b'],
    ['Keep `**this**` as is', 'Keep **this** as is'],
    ['Delete dist/*, build/*?', 'Delete dist/*, build/*?'],
    ['Remove test-*, spec-* files', 'Remove test-*, spec-* files'],
    ['Clean **/a and src/**', 'Clean **/a and src/**']
  ])('keeps names, patterns and sums: %s', (md, plain) => expect(plainText(md)).toBe(plain))
  it.each([
    ['## Title\n> > quoted\n* one\n***\nend', 'Title quoted one end'],
    ['**`a_b`** is ***very*** *nice*, _really_, __quite so__, ~~not~~.', 'a_b is very nice, really, quite so, not.'],
    ['**a *b* c** and **d**: ok', 'a b c and d: ok'],
    ['**/etc/hosts** changed', '/etc/hosts changed'],
    ['**Done.\nAll good.**', 'Done. All good.'],
    ['The **Error**s are fixed', 'The Errors are fixed']
  ])('takes the formatting off: %s', (md, plain) => expect(plainText(md)).toBe(plain))
  it('reaches the notification', () => {
    const e = { type: 'prompt', projectPath: A, prompt: { id: 'q', kind: 'question', question: 'Rename user_id to userid?' } } as AgentEvent
    expect(alertFor(e, { prefs: DEFAULT_ALERT_PREFS, projectName: 'P', timeline: [], finishedCount: 0 })).toMatchObject([{ body: 'Rename user_id to userid?' }])
  })
})

describe('13: "Undo last task"', () => {
  it('offers only the newest task, like the computer', () => {
    const none = { snapshot: undefined }
    expect(undoableTask([task('a'), task('b', none)])).toBeUndefined()
    expect(undoableTask([task('a'), task('b', { ...none, undone: true }), task('c', { ...none, outcome: 'running' })])?.id).toBe('a')
    expect(undoableTask([task('a'), task('b')])?.id).toBe('b')
    expect(undoableTask([])).toBeUndefined()
  })
  it('passes over "Just ask" and "Plan first", like the computer', () => {
    const read = (id: string, readOnly: 'ask' | 'plan'): TaskRecord => task(id, { snapshot: undefined, request: { text: id, readOnly } })
    const tasks = [task('a'), read('b', 'ask'), read('c', 'plan')]
    expect(undoableTask(tasks)?.id).toBe('a')
    expect(tasksUndoneBy(tasks, tasks[0]).map((t) => t.id)).toEqual(['a'])
    expect(undoableTask([read('b', 'ask')])).toBeUndefined()
  })
})

describe('24: the Browse tab', () => {
  const file = (name: string): any => ({ name, kind: 'file', size: 1 })
  const names = (): any => useBrowse.getState().listing?.entries.map((e) => e.name)
  let files: any[]
  let content: string
  let down: boolean
  beforeEach(async () => {
    files = []
    content = 'one'
    down = false
    useBrowse.setState({ scope: null, supported: {}, dir: '', listing: null, file: null, error: '', loading: false })
    const up = <T,>(v: () => T): T => { if (down) throw new Error('Not connected to PC.'); return v() }
    answers({ 'files:list': (_p: string, dir: string) => up(() => ({ dir, entries: files })), 'files:read': (_p: string, path: string) => up(() => ({ path, size: 3, kind: 'text', text: content })) })
    useLink.setState({ currentId: 'pc', state: { kind: 'connected' } as any })
    changed(state(A))
    await useBrowse.getState().probe({ computer: 'pc', project: A })
  })
  it('a deleted file or folder with "connection" in its name is an error, not a lost connection', async () => {
    const gone = (_p: string, path: string): never => { throw new Error(`"${path}" doesn't exist.`) }
    files = [file('connection.ts')]
    await useBrowse.getState().go('src/connections')
    await useBrowse.getState().openFile('src/connections/connection.ts')
    answers({ 'files:list': gone, 'files:read': gone })
    await useBrowse.getState().refresh()
    expect(useBrowse.getState()).toMatchObject({ listing: null, error: '"src/connections" doesn\'t exist.', file: { state: 'error' } })
  })
  it('shows files made since the folder was read: on opening it, when a task ends, and after a reconnect', async () => {
    expect(names()).toEqual([])
    files = [file('index.html')]
    const tab = mount(FileBrowser)
    tab.draw()
    await settle()
    expect(names()).toEqual(['index.html'])

    agent({ type: 'task-start', task: task('t', { outcome: 'running' }), item: { id: 'u', kind: 'user', text: 'x' } })
    tab.draw()
    await settle()
    files = [file('a.js'), file('index.html')]
    agent({ type: 'task-end', task: task('t'), runCommand: null })
    tab.draw()
    expect(names()).toEqual(['index.html']) // no empty moment while it loads
    await settle()
    expect(names()).toEqual(['a.js', 'index.html'])

    down = true
    useLink.setState({ state: { kind: 'connecting' } as any })
    tab.draw()
    await settle()
    expect(names()).toEqual(['a.js', 'index.html']) // the list stays while the link is down
    expect(useBrowse.getState()).toMatchObject({ error: '', loading: false })
    down = false
    files = []
    useLink.setState({ state: { kind: 'connected' } as any })
    tab.draw()
    await settle()
    expect(names()).toEqual([])
  })
  it('brings an open file up to date without closing it', async () => {
    await useBrowse.getState().openFile('a.js')
    content = 'two'
    const again = useBrowse.getState().refresh()
    expect(useBrowse.getState().file).toMatchObject({ state: 'ready', content: { text: 'one' } })
    await again
    expect(useBrowse.getState().file).toMatchObject({ state: 'ready', content: { text: 'two' } })
    down = true
    await useBrowse.getState().refresh()
    expect(useBrowse.getState().file).toMatchObject({ state: 'ready', content: { text: 'two' } })
  })
  it('still says so when the folder itself is gone', async () => {
    answers({ 'files:list': () => { throw new Error('That folder does not exist.') } })
    await useBrowse.getState().refresh()
    expect(useBrowse.getState()).toMatchObject({ listing: null, error: 'That folder does not exist.' })
  })
})

describe('26: notes typed for one project', () => {
  it('are never saved over the notes of another one opened meanwhile', async () => {
    changed(state(A, { memory: 'notes A' }))
    const onOpenChange = vi.fn()
    const sheet = mount(NotesSheet, { open: false, onOpenChange })
    sheet.draw()
    sheet.draw({ open: true, onOpenChange })
    const box = (): any => elements(sheet.draw()).find((e) => 'maxLength' in e.props)
    box().props.onChange({ target: { value: 'typed for A' } })
    changed(state(B, { memory: 'notes B' }))
    await button(sheet.draw(), 'Save').props.onClick()
    expect(calls('project:setMemory')).toEqual([])
    expect(h.toasts).toHaveLength(1)
    expect(onOpenChange).not.toHaveBeenCalled()
    expect(box().props.value).toBe('typed for A')
    // Its own project again (the computer may spell the path another way).
    changed(state(A.toLowerCase()))
    await button(sheet.draw(), 'Save').props.onClick()
    expect(calls('project:setMemory')).toEqual([[A.toLowerCase(), 'typed for A']])
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })
  it('27: a late answer does not land in another project', async () => {
    let done!: () => void
    answers({ 'project:setMemory': () => new Promise<void>((r) => (done = r)) })
    changed(state(A))
    const saving = ws().setMemory('new A')
    changed(state(B, { memory: 'notes B' }))
    done()
    await saving
    expect(ws().memory).toBe('notes B')
  })
})

describe('29: "Try another way" on the paused card', () => {
  const stuck = (id: string): any => ({ type: 'prompt', prompt: { id, kind: 'stuck', message: 'I keep failing.', reason: 'errors' } })
  const box = (tree: any): any => elements(tree).find((e) => String(e.props.placeholder).startsWith('Optional'))
  it('keeps what was typed through a failed send and a tab switch, and only for that pause', async () => {
    changed(state(A, { running: true }))
    agent(stuck('p1'))
    const Card = inside(Workspace, 'PromptCard')
    let card = mount(Card)
    button(card.draw(), 'Try another way').props.onClick()
    box(card.draw()).props.onChange({ target: { value: 'use another library' } })

    answers({ 'task:answer': () => { throw new Error('Not connected to PC.') } })
    const sent = button(card.draw(), 'Try that').props.onClick()
    expect(card.draw()).toBeNull() // the question is away while it is sent
    await sent
    expect(box(card.draw()).props.value).toBe('use another library')

    card = mount(Card)
    expect(box(card.draw()).props.value).toBe('use another library')

    answers({})
    await button(card.draw(), 'Try that').props.onClick()
    expect(calls('task:answer').at(-1)).toEqual([A, 'p1', { kind: 'stuck', decision: 'change', text: 'use another library' }])
    expect(useComposer.getState().tryOther).toBeNull()
  })
  it('starts closed for the next pause', () => {
    changed(state(A, { running: true }))
    useComposer.getState().setTryOther({ promptId: 'p1', text: 'old' })
    agent(stuck('p2'))
    const card = mount(inside(Workspace, 'PromptCard'))
    expect(box(card.draw())).toBeUndefined()
  })
})

describe('30: an answer typed for one question', () => {
  const ask = (id: string | null): any => ({ type: 'prompt', prompt: id && { id, kind: 'question', question: '?' } })
  const type = (tree: any, value: string): void => elements(tree).find((e) => e.type === 'textarea').props.onChange({ target: { value } })
  let Composer: any
  beforeEach(() => {
    changed(state(A, { running: true }))
    Composer = inside(Workspace, 'Composer')
  })
  it('is not kept for the next one, also after a tab switch', () => {
    const box = mount(Composer)
    agent(ask('q1'))
    type(box.draw(), 'Red')
    agent(ask(null))
    box.draw()
    agent(ask('q1')) // sending failed: the same question comes back
    box.draw()
    expect(draftOf(A)).toBe('Red')
    agent(ask(null))
    agent(ask('q2'))
    mount(Composer).draw()
    expect(draftOf(A)).toBe('')
  })
  it('text begun before the question stays, also when more of it is typed while the question is open', () => {
    const box = mount(Composer)
    type(box.draw(), 'also add a dark mod')
    agent(ask('q1'))
    type(box.draw(), 'also add a dark mode')
    agent(ask(null))
    box.draw()
    agent(ask('q2'))
    box.draw()
    expect(draftOf(A)).toBe('also add a dark mode')
  })
  it('text typed without a question, or shared from another app, stays', () => {
    const box = mount(Composer)
    type(box.draw(), 'a longer request')
    agent(ask('q1'))
    box.draw()
    expect(draftOf(A)).toBe('a longer request')
    type(box.draw(), 'Red')
    useComposer.getState().appendShared(A, 'shared text')
    agent(ask('q2'))
    box.draw()
    expect(draftOf(A)).toContain('shared text')
  })
})

describe('32: a project closed while Settings is open', () => {
  it('leaves Settings open, and back goes to the projects', () => {
    changed(state(A))
    useUi.getState().go('workspace')
    useUi.getState().go('settings')
    changed(null)
    expect(useUi.getState().view).toBe('settings')
    useUi.getState().back()
    expect(useUi.getState().view).toBe('projects')
  })
})

describe('33: Copy on a code block', () => {
  it('says Copied only when the phone took it', async () => {
    const write = vi.fn(async () => { throw new Error('NotAllowedError') })
    vi.stubGlobal('navigator', { clipboard: { writeText: write } })
    const block = mount(CodeBlock, { code: 'x', lang: 'js' })
    button(block.draw(), 'Copy').props.onClick()
    await settle()
    expect(button(block.draw(), 'Copied')).toBeUndefined()
    expect(h.toasts).toEqual(['The phone wouldn’t copy that. Try again.'])
    write.mockImplementation(async () => undefined as never)
    button(block.draw(), 'Copy').props.onClick()
    await settle()
    expect(button(block.draw(), 'Copied')).toBeDefined()
    vi.unstubAllGlobals()
  })
})

describe('35: durations', () => {
  it.each([
    [999.6, '1.00 s'], [999, '999 ms'], [9996, '10.0 s'], [59940, '59.9 s'], [59970, '1m 0s'], [119600, '2m 0s'], [90000, '1m 30s'], [3599800, '60m 0s']
  ])('%d ms', (ms, shown) => expect(formatDuration(ms)).toBe(shown))
})

describe('37: the model sheet', () => {
  it('asks for the settings when it opens and always sends the chosen model', () => {
    const refreshSettings = vi.fn(async () => undefined)
    const updateSettings = vi.fn(async () => true)
    useApp.setState({ refreshSettings, updateSettings, connection: { status: 'connected', url: '', models: [{ id: 'A' }, { id: 'B' }] } as any })
    changed(state(A))
    const Sheet = inside(inside(inside(Workspace, 'Header'), 'ModelLine'), 'ModelSheet')
    const sheet = mount(Sheet, { open: false, onOpenChange: () => undefined, current: 'A' })
    sheet.draw()
    expect(refreshSettings).not.toHaveBeenCalled()
    const tree = sheet.draw({ open: true, onOpenChange: () => undefined, current: 'A' })
    expect(refreshSettings).toHaveBeenCalledTimes(1)
    button(tree, 'A').props.onClick()
    expect(updateSettings).toHaveBeenCalledWith({ model: 'A' })
  })
  it('says how large the memory is, which the header leaves out on a narrow phone', () => {
    useApp.setState({ connection: { status: 'connected', url: '', models: [{ id: 'A' }] } as any })
    changed(state(A))
    useWorkspace.setState({ context: { used: 16384, size: 32768 } as any })
    const line = mount(inside(inside(Workspace, 'Header'), 'ModelLine'))
    const sheet = elements(line.draw()).find((e: any) => 'memory' in e.props)
    expect(sheet.props.memory).toMatch(/^50% of its 3\dK memory is in use\.$/)
  })
})

describe('a request whose answer was lost', () => {
  const request = (id: string, text: string, over: any = {}): any => ({ id, kind: 'user', text, taskId: `t-${id}`, ...over })
  const lose = async (text: string, timeline: any[] = [], error: Error = new UnconfirmedError('Lost the connection to PC.')): Promise<void> => {
    changed(state(A, { timeline }))
    useComposer.getState().setDraft(A, text)
    answers({ 'task:start': () => Promise.reject(error) })
    expect(await ws().send(text)).toBe(false)
    expect(draftOf(A)).toBe(text)
  }
  it('leaves the message box once it shows up in the chat', async () => {
    await lose('Add a dark mode')
    changed(state(A, { running: true, timeline: [request('u1', 'Add a dark mode')] }))
    expect(draftOf(A)).toBe('')
  })
  it('leaves it too when the task had started before the connection dropped', async () => {
    changed(state(A))
    useComposer.getState().setDraft(A, 'Add a dark mode')
    answers({
      'task:start': () => {
        agent({ type: 'task-start', task: task('t-u1', { outcome: 'running' }), item: request('u1', 'Add a dark mode') })
        return Promise.reject(new UnconfirmedError('Lost the connection to PC.'))
      }
    })
    await ws().send('Add a dark mode')
    expect(draftOf(A)).toBe('')
  })
  it('stays when the chat only has the same request from before, a note, or something else', async () => {
    const old = request('u0', 'Go on')
    await lose('Go on', [old])
    changed(state(A, { timeline: [old, request('u1', 'Go on', { note: 'queued' }), request('u2', 'Other')] }))
    expect(draftOf(A)).toBe('Go on')
  })
  it('stays when the computer refused it, and when it was changed since', async () => {
    await lose('Go on', [], new Error('A task is running.'))
    changed(state(A, { timeline: [request('u1', 'Go on')] }))
    expect(draftOf(A)).toBe('Go on')
    await lose('Go on')
    useComposer.getState().setDraft(A, 'Go on, please')
    changed(state(A, { timeline: [request('u2', 'Go on')] }))
    expect(draftOf(A)).toBe('Go on, please')
  })
})

describe('loading everything from a computer that was left meanwhile', () => {
  const pc = (id: string): any => ({ id, name: id, host: '127.0.0.1', port: 1, token: 't' })
  // Both chosen without connecting: a refusal kept from before.
  const choose = (id: string): void => link.hold(pc(id), 'phone', 'wrong-code')
  afterEach(() => link.disconnect())
  it.each([
    ['the project', 'projects:current', () => ws().resync()],
    ['the settings', 'server:status', () => useApp.getState().resync()]
  ])('%s: says nothing about the closed connection, but shows a real failure', async (_name, channel, resync) => {
    let fail = (_e: Error): void => undefined
    answers({ [channel]: () => new Promise((_r, reject) => (fail = reject)) })
    choose('one')
    let done = resync()
    choose('two')
    fail(new UnconfirmedError('The connection was closed.'))
    await done
    expect(h.toasts).toEqual([])
    done = resync()
    fail(new UnconfirmedError('Lost the connection to two.'))
    await done
    expect(h.toasts).toEqual(['Lost the connection to two.'])
  })
})
