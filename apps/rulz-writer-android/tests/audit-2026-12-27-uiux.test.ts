import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// UI audit of 2026-12-27: typed text that was lost, a fact removed without a question, controls without a name and
// text too pale in the light theme. The real components are run by a small stand-in for React's hooks (no DOM needed).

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
import { Badge, Button, Input } from '../src/components/ui'
import { StateTab } from '../src/components/StateTab'
import { link } from '../src/lib/remote'
import { AdventureNew } from '../src/pages/Adventures'
import { Computers } from '../src/pages/Computers'
import { Workspace } from '../src/pages/Workspace'
import { useAdventure } from '../src/stores/adventure'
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
        tree = (component.type ?? component)(last)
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
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 5))
const byLabel = (tree: any, label: string): any => elements(tree).find((e) => e.props['aria-label'] === label)
const src = join(__dirname, '../src')

const STARTERS = [
  { id: 's1', title: 'Lighthouse', genre: 'Horror', premise: 'starter premise', character: 'A keeper', tone: 'Dark' },
  { id: 's2', title: 'Heist', genre: 'Crime', premise: 'second premise', character: 'A thief', tone: 'Light' }
]
let create: () => Promise<any>
let created: any[]
let computer = 0

beforeEach(() => {
  vi.restoreAllMocks()
  created = []
  create = async () => ({ id: 'a', setup: { title: 'T' }, nodes: {}, rootId: null, currentId: null, rev: 1 })
  vi.spyOn(link, 'invoke').mockImplementation((async (channel: string, ...args: any[]) => {
    if (channel === 'adventure:starters') return STARTERS
    if (channel === 'adventure:create') { created.push(args); return create() }
    return []
  }) as never)
  // A new computer for each test: an unfinished adventure belongs to one computer.
  const id = `pc${++computer}`
  useLink.setState({ computers: [{ id, name: id, host: '100.1.1.1', port: 7421, token: 't' }], currentId: id })
  useUi.setState({ view: 'adventure-new' })
})

/** The New adventure page, with its setup form's props. */
const newAdventure = async () => {
  const page = mount(AdventureNew)
  page.draw()
  await settle()
  const form = (): any => elements(page.draw()).find((e) => e.props.setSetup)
  const type = (patch: any): void => form().props.setSetup({ ...form().props.setup, ...patch })
  return { page, type, setup: () => form().props.setup }
}

describe('4: starter ideas', () => {
  it('ask before they replace typed text, and not between untouched starters', async () => {
    const { page, type, setup } = await newAdventure()
    button(page.draw(), 'Lighthouse').props.onClick()
    expect(setup().premise).toBe('starter premise')
    button(page.draw(), 'Heist').props.onClick()
    expect(setup()).toMatchObject({ title: 'Heist', premise: 'second premise' })
    type({ premise: 'my own long premise' })
    button(page.draw(), 'Lighthouse').props.onClick()
    expect(setup()).toMatchObject({ title: 'Heist', premise: 'my own long premise' })
    button(page.draw(), 'Keep mine').props.onClick()
    expect(setup().premise).toBe('my own long premise')
    button(page.draw(), 'Lighthouse').props.onClick()
    button(page.draw(), 'Replace').props.onClick()
    expect(setup()).toMatchObject({ title: 'Lighthouse', premise: 'starter premise' })
  })
})

describe('5: leaving New adventure', () => {
  it('keeps the form for this computer only', async () => {
    const first = await newAdventure()
    first.type({ title: 'Mine', premise: 'typed premise' })
    expect((await newAdventure()).setup()).toMatchObject({ title: 'Mine', premise: 'typed premise' })
    useLink.setState({ computers: [{ id: 'other', name: 'other', host: '100.1.1.2', port: 7421, token: 't' }], currentId: 'other' })
    expect((await newAdventure()).setup()).toMatchObject({ title: '', premise: '' })
  })
  it('does not start from a project that is gone by now', async () => {
    let projects = [{ folder: 'F', title: 'Book' }]
    const answer = vi.mocked(link.invoke).getMockImplementation() as any
    vi.mocked(link.invoke).mockImplementation((async (channel: string, ...args: any[]) => (channel === 'novel:listProjects' ? projects : answer(channel, ...args))) as never)
    const first = await newAdventure()
    first.type({ title: 'Mine' })
    elements(first.page.draw()).find((e) => e.props.onCheckedChange).props.onCheckedChange(true)
    byLabel(first.page.draw(), 'Project').props.onChange({ target: { value: 'F' } })
    const kept = await newAdventure()
    expect(byLabel(kept.page.draw(), 'Project').props.value).toBe('F')
    expect(button(kept.page.draw(), 'Start').props.disabled).toBe(false)
    projects = []
    const later = await newAdventure()
    expect(byLabel(later.page.draw(), 'Project').props.value).toBe('')
    expect(button(later.page.draw(), 'Start').props.disabled).toBe(true)
  })
  it('clears it once the adventure is there, keeps it when creating failed, and never creates it twice', async () => {
    const first = await newAdventure()
    first.type({ title: 'Mine', premise: 'typed premise' })
    create = async () => { throw new Error('No model is loaded.') }
    button(first.page.draw(), 'Start').props.onClick()
    await settle()
    expect((await newAdventure()).setup().title).toBe('Mine')

    let done!: (a: any) => void
    create = () => new Promise((r) => (done = r))
    button(first.page.draw(), 'Start').props.onClick()
    // Left and opened again while the computer is still at it.
    const second = await newAdventure()
    expect(button(second.page.draw(), 'Start').props.disabled).toBe(true)
    done({ id: 'a', setup: { title: 'Mine' }, nodes: {}, rootId: null, currentId: null, rev: 1 })
    await settle()
    expect(second.setup().title).toBe('')
    expect(created).toHaveLength(2)
    useAdventure.getState().close()
  })
})

describe('9: the computers page', () => {
  it('names every box after its label', () => {
    const page = mount(Computers)
    button(page.draw(), 'Add computer').props.onClick()
    const add = mount(named(page.draw(), 'AddComputer').type, { onDone: () => undefined })
    button(add.draw(), 'No camera').props.onClick()
    expect(elements(add.draw()).filter((e) => e.type === Input).map((e) => e.props['aria-label'])).toEqual(['Pairing link', 'Address', 'Port', 'Pairing code', 'Name'])
  })
})

describe('10, 13: a writing project', () => {
  const OUTLINE = { chapters: [{ id: 'c1', title: 'One', scenes: [{ id: 's1', title: 'Start', beats: '', words: 0 }] }] }
  const fact = { id: 'f1', entity: 'e1', kind: 'location', value: 'the harbour', about: null, from: 's1', until: null }
  const statePatch = vi.fn(async () => true)
  const remove = 'Remove this fact, e1: location — the harbour'
  beforeEach(() => {
    statePatch.mockClear()
    useProject.setState({ state: { folder: 'F', project: { title: 'P' }, bible: [], missing: [], state: { facts: [fact] }, outline: OUTLINE } as any, statePatch: statePatch as any })
    useUi.setState({ view: 'workspace', tab: 'state', sceneId: 's1', focus: false })
  })
  const factSection = (): any => elements(mount(StateTab).draw()).find((e) => 'canEnd' in e.props).type
  it('asks before a fact is removed', () => {
    const section = mount(factSection(), { title: 'True after this scene', empty: '', facts: [fact], sceneId: 's1', canEnd: true })
    byLabel(section.draw(), remove).props.onClick()
    expect(statePatch).not.toHaveBeenCalled()
    expect(text(section.draw())).toMatch(/End here/)
    expect(elements(section.draw()).some((e) => e.props.open && text(e).includes('the harbour'))).toBe(true)
    button(section.draw(), 'Cancel').props.onClick()
    expect(elements(section.draw()).some((e) => e.props.open)).toBe(false)
    byLabel(section.draw(), remove).props.onClick()
    button(section.draw(), 'Remove').props.onClick()
    expect(statePatch).toHaveBeenCalledTimes(1)
  })
  it('does not name "End here" where there is no such button', () => {
    const section = mount(factSection(), { title: 'Ended in this scene', empty: '', facts: [fact], sceneId: 's1', canEnd: false })
    byLabel(section.draw(), remove).props.onClick()
    expect(text(section.draw())).not.toMatch(/End here/)
  })
  it('the open tab is told to a screen reader', () => {
    const tabs = elements(mount(Workspace).draw()).filter((e) => e.type === 'nav').flatMap((e) => elements(e)).filter((e) => e.type === 'button')
    expect(tabs).toHaveLength(6)
    expect(tabs.filter((t) => t.props['aria-current'] === 'page').map(text)).toEqual(['State'])
  })
})

describe('11: warnings and errors in the light theme', () => {
  const css = readFileSync(join(src, 'styles.css'), 'utf8')
  const light = css.slice(css.indexOf(':root'), css.indexOf('.dark {'))
  const token = (name: string): number[] => {
    const hex = new RegExp(`--${name}: #([0-9a-f]{6});`).exec(light)?.[1] ?? ''
    return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16))
  }
  const lum = (c: number[]): number => {
    const [r, g, b] = c.map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }
  const contrast = (a: number[], b: number[]): number => {
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x)
    return (hi + 0.05) / (lo + 0.05)
  }
  it.each(['warn', 'danger'])('%s text reaches 4.5:1 on its own tint', (tone) => {
    for (const panel of ['panel', 'panel-2']) {
      const tint = token(tone).map((v, i) => v * 0.1 + token(panel)[i] * 0.9)
      expect(contrast(token(`${tone}-text`), tint)).toBeGreaterThanOrEqual(4.5)
    }
    expect(css).toContain(`--color-${tone}-text: var(--${tone}-text);`)
    expect(Badge({ children: '', tone: tone as 'warn' }).props.className).toContain(`text-${tone}-text`)
  })
  it('the people missing from the story bible are readable on their panel-2 card', () => {
    const line = readFileSync(join(src, 'components/guided/PlanSection.tsx'), 'utf8').split('\n').find((l) => l.includes('Not in the story bible:'))
    expect(line).toContain('text-warn-text')
  })
  it('no text uses the plain colour on its tint', () => {
    const files = (readdirSync(src, { recursive: true }) as string[]).filter((f) => f.endsWith('.tsx'))
    const bad = files.flatMap((f) => readFileSync(join(src, f), 'utf8').split('\n').filter((l) => /bg-(warn|danger)\/1\d\b/.test(l) && /\btext-(warn|danger)(?![-\w])/.test(l)).map((l) => `${f}: ${l.trim()}`))
    expect(bad).toEqual([])
  })
})
