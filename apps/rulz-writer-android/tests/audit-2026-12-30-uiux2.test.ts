import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { Pencil } from 'lucide-react'
import React from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// Second UI audit (2026-12-30): a crash on the Interview tab, lost focus, unnamed controls, a conversation and
// settings dropped without a question, and wording. The components are run by a small stand-in for React's hooks.

const h = vi.hoisted(() => {
  const listeners = new Map<string, (e: any) => void>()
  const listen = (name: string, f: any): void => void listeners.set(name, f)
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: listen, removeEventListener: none }
  ;(globalThis as any).document = { visibilityState: 'visible', addEventListener: none, removeEventListener: none, createElement: () => ({}), documentElement: { classList: { toggle: none, add: none, remove: none } } }
  return { listeners, frame: null as null | { slots: any[]; at: number; effects: (() => void)[] } }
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
    useCallback: (fn: any, deps?: any[]) => useMemo(() => fn, deps),
    useEffect,
    useLayoutEffect: useEffect
  }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return { create: (init: any) => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) } }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined, info: () => undefined, warning: () => undefined }) }))
import { BibleTab } from '../src/components/BibleTab'
import { BufferTextarea } from '../src/components/EditorParts'
import { InterviewTab } from '../src/components/InterviewTab'
import { StateTab } from '../src/components/StateTab'
import { WriteTab } from '../src/components/WriteTab'
import { SettingsSheet } from '../src/components/adventure/PlaySheets'
import { Row } from '../src/components/guided/parts'
import { Badge, Button, Field, focusAfterClose, Input, Select, Sheet, Textarea } from '../src/components/ui'
import { counted } from '../src/lib/format'
import { writtenNote } from '../src/lib/guidedPlan'
import { link } from '../src/lib/remote'
import { Adventures, AdventureNew, startNeeds } from '../src/pages/Adventures'
import { Connecting } from '../src/pages/Computers'
import { Settings } from '../src/pages/Settings'
import { useAdventure } from '../src/stores/adventure'
import { useApp } from '../src/stores/app'
import { useEntry } from '../src/stores/editor'
import { useGoals } from '../src/stores/goals'
import { chatKey, useInterview } from '../src/stores/interview'
import { useJobs } from '../src/stores/jobs'
import { useLink } from '../src/stores/link'
import { useProject } from '../src/stores/project'
import { useUi } from '../src/stores/ui'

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
const typeName = (e: any): string | undefined => e.type?.name || e.type?.type?.name
const named = (tree: any, name: string): any => elements(tree).find((e) => typeName(e) === name)
const button = (tree: any, label: string): any => elements(tree).find((e) => (e.type === 'button' || e.type === Button) && text(e).trim().startsWith(label))
const byLabel = (tree: any, label: string): any => elements(tree).find((e) => e.props['aria-label'] === label)
const openSheet = (tree: any, title: RegExp): any => elements(tree).find((e) => e.props.open === true && title.test(String(e.props.title)))

function mount(component: any, first: any = {}): { draw: (props?: any) => any } {
  const slots: any[] = []
  let last = first
  const draw = (next: any = last): any => {
    last = next
    let tree: any
    // Again until no effect ran: an effect may have set state.
    for (let i = 0; i < 5; i++) {
      const frame = { slots, at: 0, effects: [] as (() => void)[] }
      h.frame = frame
      try {
        tree = (component.render ?? component.type ?? component)(last, null)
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

const OUTLINE = { chapters: [{ id: 'c1', title: 'One', scenes: [{ id: 's1', file: 's1.md', title: 'Start', beats: '', status: 'draft' }] }] }
const bible = [{ id: 'e1', name: 'Mara Vell', kind: 'character', aliases: [], always: false, problems: [] }]
const fact = { id: 'f1', entity: 'e1', kind: 'location', value: 'the harbour', about: null, from: 's1', until: null }
const project = { folder: 'F', project: { id: 'p', title: 'P', modelId: null }, bible, words: {}, missing: [], state: { facts: [fact], problem: null }, outline: OUTLINE } as any

beforeEach(() => {
  vi.restoreAllMocks()
  vi.spyOn(link, 'invoke').mockImplementation((async () => []) as never)
  useProject.setState({ state: project, fromCopy: false })
  useUi.setState({ view: 'workspace', tab: 'write', sceneId: 's1', characterId: null, focus: false, captureOpen: false })
})

describe('S1: the Interview tab where scrollIntoView returns a promise', () => {
  it('hands React no clean-up', () => {
    const tab = mount(InterviewTab)
    const end = elements(tab.draw()).find((e) => e.type === 'div' && e.props.ref && !e.props.children && !e.props.className)
    const scrolled = vi.fn(() => Promise.resolve())
    end.props.ref.current = { scrollIntoView: scrolled }
    const say = (n: number): void => useInterview.setState({ chats: { [chatKey('F', 'e1')]: Array.from({ length: n }, () => ({ role: 'user' as const, text: 'Who are you?' })) } })
    say(1)
    tab.draw()
    say(2)
    expect(() => tab.draw()).not.toThrow()
    expect(scrolled).toHaveBeenCalledTimes(2)
  })
})

describe('S3: clearing an interview', () => {
  it('asks first, naming the character, and Cancel keeps it', () => {
    const clear = vi.fn()
    useInterview.setState({ chats: { [chatKey('F', 'e1')]: [{ role: 'user', text: 'Hello' }] }, waiting: {}, clear })
    const tab = mount(InterviewTab)
    byLabel(tab.draw(), 'Clear the conversation').props.onClick()
    expect(clear).not.toHaveBeenCalled()
    const ask = openSheet(tab.draw(), /Clear the conversation with Mara Vell\?/)
    button(ask, 'Cancel').props.onClick()
    expect(openSheet(tab.draw(), /Clear/)).toBeUndefined()
    byLabel(tab.draw(), 'Clear the conversation').props.onClick()
    button(openSheet(tab.draw(), /Clear/), 'Clear').props.onClick()
    expect(clear).toHaveBeenCalledWith('F', 'e1')
  })
})

describe('S4, S5: a label names the control under it', () => {
  it.each([
    ['Field', Field],
    ['Row', Row]
  ])('%s', (_name, Part: any) => {
    for (const control of [Input, Textarea, Select]) {
      const tree = Part({ label: 'Kind', children: React.createElement(control as any, {}) })
      expect(elements(tree).find((e) => e.type === control).props['aria-label']).toBe('Kind')
    }
    const own = Part({ label: 'Rules', children: React.createElement(Textarea, { 'aria-label': 'Canon rules' }) })
    expect(elements(own).find((e) => e.type === Textarea).props['aria-label']).toBe('Canon rules')
    const buttons = Part({ label: 'Alternatives', children: React.createElement('div', {}, React.createElement('button', {}, '1')) })
    expect(buttons.props).toMatchObject({ role: 'group', 'aria-label': 'Alternatives' })
    const radios = Part({ label: 'Chapters per act', children: React.createElement('div', { role: 'radiogroup' }) })
    expect(radios.props.role).toBeUndefined()
  })
})

describe('S6: the text boxes of an entry and a scene', () => {
  it('have a name', () => {
    useEntry.setState({ buffer: { folder: 'F', path: 'bible/e1.md', text: 'x', baseHash: 'h', readOnly: false } as any, loading: false, loadError: undefined })
    const box = mount(BufferTextarea, { store: useEntry, label: 'Entry text' })
    expect(elements(box.draw()).find((e) => e.type === 'textarea' || e.type === Textarea).props['aria-label']).toBe('Entry text')
  })
})

describe('S7, S21: the State tab', () => {
  it('a proposed change is a tick box that says whether it is ticked', () => {
    const job = { id: 'j1', folder: 'F', status: 'done', request: { action: 'updateState' }, result: { kind: 'state', items: [{ key: 'k', op: 'add', label: '', fact }], left: [] } }
    useJobs.setState({ jobs: { j1: job as any } })
    const tab = mount(StateTab)
    const card = elements(tab.draw()).find((e) => e.props.job)
    const proposal = mount(card.type, { job })
    const tick = (): any => elements(proposal.draw()).find((e) => e.props.role === 'checkbox')
    expect(tick().props['aria-checked']).toBe(true)
    tick().props.onClick()
    expect(tick().props['aria-checked']).toBe(false)
    useJobs.setState({ jobs: {} })
  })
  it('names the fact on its buttons', () => {
    const section = elements(mount(StateTab).draw()).find((e) => 'canEnd' in e.props).type
    const tree = mount(section, { title: 't', empty: '', facts: [fact], sceneId: 's1', canEnd: true }).draw()
    expect(byLabel(tree, 'Remove this fact, Mara Vell: location — the harbour')).toBeDefined()
    expect(byLabel(tree, 'End here, Mara Vell: location — the harbour')).toBeDefined()
  })
})

describe('S8, S9: the chosen option is told', () => {
  it('in Settings', () => {
    useApp.setState({ theme: 'dark', textSize: 'm' as any })
    const page = mount(Settings)
    expect(button(page.draw(), 'Dark').props['aria-pressed']).toBe(true)
    expect(button(page.draw(), 'Light').props['aria-pressed']).toBe(false)
    const goal = mount(named(page.draw(), 'WritingGoal').type)
    useGoals.setState({ goal: 0 })
    expect(button(goal.draw(), 'Off').props['aria-pressed']).toBe(true)
  })
  it('in Write with AI, which also says "1 character"', () => {
    const sheet = named(mount(WriteTab).draw(), 'ActionSheet')
    const tree = mount(sheet.type, { snap: { folder: 'F', path: 'p', text: 'ab', baseHash: 'h', selectionStart: 0, selectionEnd: 1 }, onClose: () => undefined }).draw()
    const options = elements(tree).filter((e) => e.type === 'button')
    expect(options.every((e) => typeof e.props['aria-pressed'] === 'boolean')).toBe(true)
    expect(options.filter((e) => e.props['aria-pressed']).length).toBe(2)
    expect(elements(tree).find((e) => e.props.title === 'Write with AI').props.description).toBe('1 character selected')
  })
})

describe('S10, S23: a sheet', () => {
  const node = (extra: object = {}): any => ({ isConnected: true, closest: () => null, focus: vi.fn(), ...extra })
  it('gives the focus back to what opened it', () => {
    const opener = node()
    const doc = globalThis.document as any
    doc.body = node()
    doc.activeElement = opener
    const sheet = mount(Sheet, { open: true, onOpenChange: () => undefined, title: 'Export' })
    const content = elements(sheet.draw()).find((e) => 'onPointerDownOutside' in e.props)
    doc.activeElement = doc.body
    const event = { preventDefault: vi.fn() }
    content.props.onCloseAutoFocus(event)
    expect(opener.focus).toHaveBeenCalled()
    delete doc.activeElement
  })
  it('falls back to what opened the sheet around it, and leaves another sheet alone', () => {
    const gone = node({ isConnected: false })
    const off = node({ disabled: true })
    const first = node()
    expect(focusAfterClose([gone, off, first], null)).toBe(first)
    expect(focusAfterClose([gone], null)).toBeNull()
    expect(focusAfterClose([first], node({ closest: () => ({}) }))).toBeNull()
  })
  it('without a description has none, instead of the title twice', () => {
    const tree = mount(Sheet, { open: true, onOpenChange: () => undefined, title: 'Export' }).draw()
    const content = elements(tree).find((e) => 'onPointerDownOutside' in e.props)
    expect('aria-describedby' in content.props).toBe(true)
    expect(content.props['aria-describedby']).toBeUndefined()
    expect(elements(tree).filter((e) => e.props.children === 'Export')).toHaveLength(1)
  })
})

describe('S11: deleting a story bible entry', () => {
  it('says it can be restored from Trash', () => {
    const tab = mount(BibleTab)
    const entry = named(tab.draw(), 'EntrySheet')
    expect(text(mount(entry.type, { ...entry.props, id: 'e1' }).draw())).toMatch(/trash on the computer\. You can restore it/)
  })
})

describe('S12: the green words', () => {
  const css = readFileSync(join(__dirname, '../src/styles.css'), 'utf8')
  const token = (block: RegExp, name: string): number[] => [1, 3, 5].map((i) => parseInt(new RegExp(`--${name}: (#[0-9a-f]{6})`).exec(block.exec(css)![0])![1].slice(i, i + 2), 16))
  const lum = (c: number[]): number => c.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4)).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0)
  it('read at 4.5:1 on their tint in the light theme, and the badge uses them', () => {
    const light = /:root \{[^}]*\}/
    const ok = token(light, 'ok')
    const tint = token(light, 'panel-2').map((v, i) => v * 0.9 + ok[i] * 0.1)
    expect((lum(tint) + 0.05) / (lum(token(light, 'ok-text')) + 0.05)).toBeGreaterThan(4.5)
    expect(Badge({ children: 'Saved', tone: 'ok' }).props.className).toContain('text-ok-text')
  })
})

describe('S17, S18, S19, S20, R2: adventures and new entries', () => {
  const item = { id: 'a', title: 'Library', genre: 'Fantasy', nodeCount: 1, updatedAt: Date.now(), worldTitle: '', ended: false }
  it('one passage is not "1 passages", and the pencil renames on Enter', () => {
    const update = vi.fn(async () => true)
    useAdventure.setState({ list: [item as any], error: undefined, load: async () => undefined, update: update as any })
    const page = mount(Adventures)
    expect(text(page.draw())).toContain('1 passage ·')
    const rename = elements(page.draw()).find((e) => e.props.label === 'Rename Library')
    expect(rename.props.children.type).toBe(Pencil)
    rename.props.onClick()
    // Enter that only accepts a suggestion of the keyboard is not the end of the name.
    byLabel(page.draw(), 'Title').props.onKeyDown({ key: 'Enter', nativeEvent: { isComposing: true } })
    expect(update).not.toHaveBeenCalled()
    byLabel(page.draw(), 'Title').props.onKeyDown({ key: 'Enter', nativeEvent: { isComposing: false } })
    expect(update).toHaveBeenCalledWith('a', { title: 'Library' })
  })
  it('New adventure says what Start still needs', () => {
    useUi.setState({ view: 'adventure-new' })
    const page = mount(AdventureNew)
    expect(text(page.draw())).toContain('Add a title and a premise to start.')
    const form = elements(page.draw()).find((e) => e.props.setSetup)
    form.props.setSetup({ ...form.props.setup, title: 'T' })
    expect(text(page.draw())).toContain('Add a premise to start.')
    expect(startNeeds({ title: '', premise: '' }, true, '')).toBe('Add a title and choose a project to start.')
    expect(startNeeds({ title: 'T', premise: '' }, true, 'F')).toBeNull()
  })
  it('Enter creates a new entry', () => {
    const made = vi.fn(async () => new Promise(() => undefined))
    vi.mocked(link.invoke).mockImplementation(made as never)
    const sheet = named(mount(BibleTab).draw(), 'NewEntrySheet')
    const form = mount(sheet.type, { ...sheet.props, open: true })
    const box = (): any => elements(form.draw()).find((e) => e.type === Input)
    box().props.onChange({ target: { value: 'Mara' } })
    box().props.onKeyDown({ key: 'Enter', nativeEvent: { isComposing: true } })
    expect(made).not.toHaveBeenCalled()
    box().props.onKeyDown({ key: 'Enter', nativeEvent: { isComposing: false } })
    // A second press while the first is on its way makes no second entry.
    box().props.onKeyDown({ key: 'Enter', nativeEvent: { isComposing: false } })
    expect(made).toHaveBeenCalledTimes(1)
  })
})

describe('S16, S17: wording', () => {
  it('names the Write tab, which the phone has, not an Editor', () => {
    expect(writtenNote({ index: 0 } as any)).toBe('Chapter 1 already has written scenes; plan the rest on the Write tab.')
  })
  it('counts of one are singular', () => {
    expect(counted(1, 'scene')).toBe('1 scene')
    expect(counted(1200, 'word')).toBe('1,200 words')
    expect(counted(0, 'passage')).toBe('0 passages')
  })
})

describe('S22: the connecting page', () => {
  it('says once that the computer cannot be reached', () => {
    useLink.setState({ computers: [{ id: 'c', name: 'Studio PC', host: 'h', port: 1, token: 't' }], currentId: 'c', state: { kind: 'connecting', attempt: 2, error: 'Can\'t reach Studio PC.' } })
    expect(text(mount(Connecting).draw()).split('reach Studio PC')).toHaveLength(2)
    useLink.setState({ state: { kind: 'connecting', attempt: 2, error: 'The connection dropped.' } })
    expect(text(mount(Connecting).draw())).toContain('The connection dropped.')
  })
})

describe('R1: adventure settings', () => {
  it('asks before changed settings are dropped, and not when nothing changed', () => {
    let setup: any = { title: 'T', genre: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: 0.8 }
    const props = (): any => ({ setup, setSetup: () => undefined, models: [], saving: false, onClose: () => undefined, onSave: () => undefined })
    const sheet = mount(SettingsSheet, props())
    const changed = (): boolean => elements(sheet.draw(props())).find((e) => typeName(e) === 'EditSheet').props.changed
    expect(changed()).toBe(false)
    setup = { ...setup, tone: 'Dark' }
    expect(changed()).toBe(true)
  })
})
