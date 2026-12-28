import { beforeEach, describe, expect, it, vi } from 'vitest'

// UI audit of 2026-12-27: typed text that was lost, words that named nothing, and controls without a name. The real
// components are run by a small stand-in for React's hooks (no DOM needed), as in audit-tasks-2026-12.test.ts.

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
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined }) }))
vi.mock('../src/lib/api', () => ({ invoke: async () => null, on: () => () => undefined, errorMessage: (e: any) => String(e?.message ?? e) }))

import { MessageActions } from '../src/components/MessageActions'
import { NotesSheet } from '../src/components/ProjectSheets'
import { QrScanner } from '../src/components/QrScanner'
import { Button, Input } from '../src/components/ui'
import { cameraProblem } from '../src/lib/qrScan'
import { Computers } from '../src/pages/Computers'
import { Workspace } from '../src/pages/Workspace'
import { useApp } from '../src/stores/app'
import { draftOf, useComposer } from '../src/stores/composer'
import { useLink } from '../src/stores/link'
import { useUi } from '../src/stores/ui'
import { useWatchers } from '../src/stores/watchers'
import { useWorkspace } from '../src/stores/workspace'

const A = 'C:\\A'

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
/** A component that is not exported, as the screen that holds it draws it. */
const inside = (parent: any, name: string, props?: any): any => named(mount(parent, props).draw(), name).type

beforeEach(() => {
  h.listeners.clear()
  useUi.setState({ view: 'workspace', previous: 'projects', tab: 'chat' })
  useComposer.setState({ drafts: {}, draftFor: {}, tryOther: null })
  useLink.setState({ currentId: null, computers: [] })
  useWorkspace.setState({ project: { path: A, name: 'A', lastOpened: 0 } as any, memory: 'saved notes', timeline: [], tasks: [], running: false, prompt: null, notes: [], context: null })
})

describe('1: example ideas', () => {
  it('never replace what was typed, only another idea', () => {
    mount(inside(Workspace, 'Composer')).draw()
    const fill = (detail: string): void => h.listeners.get('rulz:fill')!({ detail })
    fill('Make a simple to-do list desktop app')
    expect(draftOf(A)).toBe('Make a simple to-do list desktop app')
    fill('Make a calculator website with big buttons')
    expect(draftOf(A)).toBe('Make a calculator website with big buttons')
    useComposer.getState().setDraft(A, 'my long typed request')
    fill('Make a simple to-do list desktop app')
    expect(draftOf(A)).toBe('my long typed request\nMake a simple to-do list desktop app')
  })
})

describe('2: "Things to always remember"', () => {
  const opened = () => {
    const onOpenChange = vi.fn()
    const sheet = mount(NotesSheet, { open: true, onOpenChange })
    const box = (): any => elements(sheet.draw()).find((e) => 'maxLength' in e.props)
    return { onOpenChange, sheet, box }
  }
  it('asks before Back or a tap outside drops typed notes', () => {
    const { onOpenChange, sheet, box } = opened()
    box().props.onChange({ target: { value: 'typed notes' } })
    sheet.draw().props.onOpenChange(false)
    expect(onOpenChange).not.toHaveBeenCalled()
    expect(sheet.draw().props.title).toBe('Discard your changes?')
    // Back on the question goes back to the notes.
    sheet.draw().props.onOpenChange(false)
    expect(onOpenChange).not.toHaveBeenCalled()
    expect(box().props.value).toBe('typed notes')
    sheet.draw().props.onOpenChange(false)
    button(sheet.draw(), 'Discard').props.onClick()
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })
  it('closes at once when nothing was typed, also when the notes changed on the computer', () => {
    const { onOpenChange, sheet } = opened()
    sheet.draw()
    useWorkspace.setState({ memory: 'changed on the computer' })
    sheet.draw().props.onOpenChange(false)
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })
})

describe('3: "Edit and run again"', () => {
  const editing = () => {
    const item: any = { id: 'u1', kind: 'user', text: 'the request', taskId: 't1' }
    useWorkspace.setState({ timeline: [item], tasks: [{ id: 't1', title: 't', startedAt: 0, outcome: 'done', steps: [], files: [] }] as any })
    useLink.setState({ state: { kind: 'connected', computer: { version: '0.99.0' }, version: '0.99.0' } as any })
    const actions = mount(MessageActions, { item, align: 'end', children: null })
    const first = actions.draw()
    elements(first).find((e) => e.props['aria-label'] === 'Message actions').props.onClick()
    const opened = elements(actions.draw()).find((e) => typeof e.props.onClose === 'function')
    const onClose = vi.fn()
    const sheet = mount(opened.type, { ...opened.props, onClose })
    button(sheet.draw(), 'Edit and run again').props.onClick()
    const box = (): any => elements(sheet.draw()).find((e) => e.props['aria-label'] === 'Edit your request')
    return { sheet, onClose, box }
  }
  it('keeps a changed request when Back is pressed', () => {
    const { sheet, onClose, box } = editing()
    box().props.onChange({ target: { value: 'the request, rewritten' } })
    sheet.draw().props.onOpenChange(false)
    expect(onClose).not.toHaveBeenCalled()
    button(sheet.draw(), 'Edit and run again').props.onClick()
    expect(box().props.value).toBe('the request, rewritten')
  })
  it('closes when nothing was changed', () => {
    const { sheet, onClose } = editing()
    sheet.draw().props.onOpenChange(false)
    expect(onClose).toHaveBeenCalled()
  })
})

describe('7: the scanner without a camera', () => {
  it('names nothing that is not there', () => {
    for (const name of ['NotFoundError', 'NotReadableError', 'NotAllowedError', 'Other']) expect(cameraProblem({ name })).not.toMatch(/below/)
  })
  it('has a button that opens the fields on the page', () => {
    const onManual = vi.fn()
    const Camera = mount(inside(QrScanner, 'Camera', { open: true, onClose: () => undefined, onPair: () => undefined, onManual }), { onClose: () => undefined, onPair: () => undefined, onManual })
    Camera.draw()
    const tree = Camera.draw()
    expect(text(tree)).not.toMatch(/below|Point the camera/)
    button(tree, 'Type it in instead').props.onClick()
    expect(onManual).toHaveBeenCalled()

    const add = mount(inside(Computers, 'AddComputer'), { onDone: () => undefined })
    button(add.draw(), 'Scan QR code').props.onClick()
    named(add.draw(), 'QrScanner').props.onManual()
    expect(named(add.draw(), 'QrScanner').props.open).toBe(false)
    expect(elements(add.draw()).filter((e) => e.type === Input)).toHaveLength(5)
  })
})

describe('8: the model line', () => {
  it('is read with what it shows', () => {
    useApp.setState({ settings: { model: 'M' } as any, connection: { status: 'connected', url: '', models: [{ id: 'M', loaded: true }] } as any })
    useWorkspace.setState({ context: { used: 90, size: 100 } as any })
    const line = elements(mount(inside(inside(Workspace, 'Header'), 'ModelLine')).draw()).find((e) => e.type === 'button')
    expect(line.props['aria-label']).toBeUndefined()
    expect(text(line)).toMatch(/^Change the AI model: M, ready.*memory 90%/)
    useApp.setState({ connection: { status: 'error', url: '', models: [] } as any })
    expect(text(elements(mount(inside(inside(Workspace, 'Header'), 'ModelLine')).draw()).find((e) => e.type === 'button'))).toMatch(/not connected/)
  })
})

describe('9, 12: the computers page', () => {
  it('names every box after its label', () => {
    const add = mount(inside(Computers, 'AddComputer'), { onDone: () => undefined })
    button(add.draw(), 'No camera').props.onClick()
    expect(elements(add.draw()).filter((e) => e.type === Input).map((e) => e.props['aria-label'])).toEqual(['Pairing link', 'Address', 'Port', 'Pairing code', 'Name'])
  })
  it('does not write "Working" in the accent colour', () => {
    const computer = { id: 'c', name: 'PC', host: '100.1.1.1', port: 7420, token: 't' }
    useLink.setState({ computers: [computer] as any })
    useWatchers.setState({ summaries: { c: { link: { kind: 'connected' }, project: { name: 'P', path: A }, running: true, prompt: null } } as any })
    const line = mount(inside(Computers, 'ComputerState'), { computer }).draw()
    expect(text(line)).toBe('Working · P')
    expect(line.props.className.split(' ')).toContain('text-accent-text')
  })
})
