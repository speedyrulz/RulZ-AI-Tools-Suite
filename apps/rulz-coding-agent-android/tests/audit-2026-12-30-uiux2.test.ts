import { beforeEach, describe, expect, it, vi } from 'vitest'

// UI audit of 2026-12-30: a quick prompt that was lost by closing or deleting it, fields without a name, a sheet that
// lost the focus, and counts of one. The components are run by a small stand-in for React's hooks (no DOM needed), as in
// audit-2026-12-27-uiux.test.ts.

const h = vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  ;(globalThis as any).document = { visibilityState: 'visible', addEventListener: none, removeEventListener: none, createElement: () => ({}), documentElement: { classList: { toggle: none, add: none, remove: none } } }
  return { toasts: [] as { text: string; opts: any }[], errors: [] as string[], frame: null as null | { slots: any[]; at: number; effects: (() => void)[] } }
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
vi.mock('sonner', () => ({
  toast: Object.assign((text: string, opts?: any) => void h.toasts.push({ text, opts }), { error: (text: string) => void h.errors.push(text), success: () => undefined })
}))
vi.mock('../src/lib/api', () => ({ invoke: async () => null, on: () => () => undefined, errorMessage: (e: any) => String(e?.message ?? e) }))
vi.mock('../src/lib/native', async (orig) => ({ ...((await orig()) as object), loadPref: async (_k: string, d: unknown) => d, savePref: async () => undefined }))

import { ModelSelect } from '../src/components/common'
import { NotesSheet } from '../src/components/ProjectSheets'
import { QuickPrompts } from '../src/components/QuickPrompts'
import { Button, Sheet } from '../src/components/ui'
import { plural } from '../src/lib/format'
import { Connecting } from '../src/pages/Computers'
import { useLink } from '../src/stores/link'
import { MAX_QUICK_PROMPTS, restoreQuickPrompt } from '../src/lib/quickPrompts'
import { useQuickPrompts } from '../src/stores/quickPrompts'
import { useWorkspace } from '../src/stores/workspace'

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
const button = (tree: any, label: string): any => elements(tree).find((e) => (e.type === 'button' || e.type === Button) && text(e).trim() === label)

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

const ITEMS = [
  { id: 'a', text: 'First prompt' },
  { id: 'b', text: 'Second prompt' },
  { id: 'c', text: 'Third prompt' }
]
const texts = (): string[] => useQuickPrompts.getState().items.map((p) => p.text)

/** The row, with the edit sheet of the second prompt open (the pencil, then the chip). */
function editing() {
  const row = mount(QuickPrompts, { text: '', onPick: () => undefined })
  elements(row.draw()).find((e) => e.props['aria-label'] === 'Edit quick prompts').props.onClick()
  elements(row.draw()).find((e) => e.props.prompt?.id === 'b').props.onEdit()
  const open = elements(row.draw()).find((e) => typeof e.props.onClose === 'function')
  const onClose = vi.fn()
  const sheet = mount(open.type, { ...open.props, onClose })
  const box = (): any => elements(sheet.draw()).find((e) => e.props['aria-label'] === 'Quick prompt text')
  return { sheet, onClose, box, type: (value: string) => box().props.onChange({ target: { value } }) }
}

beforeEach(() => {
  h.toasts.length = 0
  h.errors.length = 0
  ;(document as any).querySelectorAll = () => []
  useQuickPrompts.setState({ loaded: true, items: ITEMS })
})

describe('closing an edited quick prompt', () => {
  it('asks first, on Back and on Cancel, and keeps the text', () => {
    for (const close of [(s: any) => s.draw().props.onOpenChange(false), (s: any) => button(s.draw(), 'Cancel').props.onClick()]) {
      const { sheet, onClose, box, type } = editing()
      type('Second prompt, rewritten')
      close(sheet)
      expect(onClose).not.toHaveBeenCalled()
      expect(sheet.draw().props.title).toBe('Discard your changes?')
      // Back on the question is "Keep editing".
      sheet.draw().props.onOpenChange(false)
      expect(box().props.value).toBe('Second prompt, rewritten')
      close(sheet)
      button(sheet.draw(), 'Discard').props.onClick()
      expect(onClose).toHaveBeenCalledTimes(1)
    }
    expect(texts()[1]).toBe('Second prompt')
  })
  it('closes at once when nothing changed', () => {
    const { sheet, onClose, type } = editing()
    type('Second prompt ')
    button(sheet.draw(), 'Cancel').props.onClick()
    expect(onClose).toHaveBeenCalled()
  })
})

describe('deleting a quick prompt', () => {
  const deleted = () => {
    const { sheet } = editing()
    elements(sheet.draw()).find((e) => e.type === Button && e.props.variant === 'danger').props.onClick()
    expect(texts()).toEqual(['First prompt', 'Third prompt'])
    return h.toasts.at(-1)!
  }
  it('can be undone, back in its place', () => {
    const t = deleted()
    expect(t.text).toBe('Quick prompt deleted.')
    expect(t.opts.action.label).toBe('Undo')
    const e = { preventDefault: vi.fn() }
    t.opts.action.onClick(e)
    expect(texts()).toEqual(['First prompt', 'Second prompt', 'Third prompt'])
    expect(e.preventDefault).not.toHaveBeenCalled()
  })
  it.each([['b', 'a'], ['a', 'b'], ['b', 'c'], ['c', 'b']])('two deleted ones (%s, %s) go back in their old order, whichever is undone first', (one, two) => {
    for (const undo of [[one, two], [two, one]]) {
      useQuickPrompts.setState({ items: ITEMS })
      useQuickPrompts.getState().remove(one)
      useQuickPrompts.getState().remove(two)
      for (const id of undo) expect(useQuickPrompts.getState().restore(ITEMS.find((p) => p.id === id)!)).toBeNull()
      expect(texts()).toEqual(['First prompt', 'Second prompt', 'Third prompt'])
    }
  })
  it('goes back behind one that was saved meanwhile', () => {
    useQuickPrompts.getState().remove('a')
    useQuickPrompts.getState().add('New prompt')
    useQuickPrompts.getState().restore(ITEMS[0])
    expect(texts()).toEqual(['New prompt', 'First prompt', 'Second prompt', 'Third prompt'])
  })
  it('moves the focus to the chip that takes its place', () => {
    vi.useFakeTimers()
    const chips = [{ focus: vi.fn() }, { focus: vi.fn() }]
    ;(document as any).querySelectorAll = () => chips
    deleted()
    vi.runAllTimers()
    vi.useRealTimers()
    expect(chips[1].focus).toHaveBeenCalled()
  })
  it('keeps the message when it can’t be undone yet', () => {
    const t = deleted()
    useQuickPrompts.getState().add('second  PROMPT')
    const e = { preventDefault: vi.fn() }
    t.opts.action.onClick(e)
    expect(h.errors).toEqual(['You already saved that.'])
    expect(e.preventDefault).toHaveBeenCalled()
  })
  it('is turned down when the list is full', () => {
    const full = Array.from({ length: MAX_QUICK_PROMPTS }, (_, i) => ({ id: `n${i}`, text: `prompt ${i}` }))
    expect(restoreQuickPrompt(full, ITEMS[0], [])).toMatchObject({ ok: false })
  })
})

describe('"Things to always remember"', () => {
  it('asks on Cancel too', () => {
    useWorkspace.setState({ memory: 'saved notes', project: { path: 'C:\\A', name: 'A', lastOpened: 0 } as any })
    const onOpenChange = vi.fn()
    const sheet = mount(NotesSheet, { open: true, onOpenChange })
    elements(sheet.draw()).find((e) => 'maxLength' in e.props).props.onChange({ target: { value: 'typed notes' } })
    button(sheet.draw(), 'Cancel').props.onClick()
    expect(onOpenChange).not.toHaveBeenCalled()
    expect(sheet.draw().props.title).toBe('Discard your changes?')
  })
})

describe('a closed sheet', () => {
  const control = (inDialog: boolean, field = false): any => ({
    isConnected: true,
    focus: vi.fn(),
    matches: () => field,
    closest: () => (inDialog ? {} : null)
  })
  /** Opens a sheet while `from` has the focus, then closes it and returns what Radix calls. */
  const closed = (from: any, dialogs: any[] = []) => {
    ;(document as any).activeElement = from
    ;(document as any).body = {}
    ;(document as any).querySelectorAll = () => dialogs
    const sheet = mount(Sheet, { open: true, onOpenChange: () => undefined, title: 'T' })
    const content = elements(sheet.draw()).find((e) => e.props.onCloseAutoFocus)
    ;(document as any).activeElement = (document as any).body
    return () => content.props.onCloseAutoFocus({ preventDefault: () => undefined, target: {} })
  }
  it('gives the focus back to what opened it', () => {
    const more = control(false)
    closed(more)()
    expect(more.focus).toHaveBeenCalled()
  })
  it('goes back to the page’s button when the opener was a row of a sheet that is gone', () => {
    const more = control(false)
    closed(more)
    const row = control(true)
    const close = closed(row)
    row.isConnected = false
    close()
    expect(more.focus).toHaveBeenCalled()
  })
  it('does not focus a text box, which would bring up the keyboard', () => {
    const box = control(false, true)
    closed(box)()
    expect(box.focus).not.toHaveBeenCalled()
  })
  it('leaves the focus with another sheet that is still up', () => {
    const more = control(false)
    closed(more, [{ contains: () => false }])()
    expect(more.focus).not.toHaveBeenCalled()
  })
})

describe('the offline screen', () => {
  const drawn = (error: string): string => {
    useLink.setState({ currentId: 'c1', computers: [{ id: 'c1', name: 'PC' }] as any, state: { kind: 'connecting', attempt: 2, error } as any })
    return text(mount(Connecting).draw())
  }
  it('says once that the computer can’t be reached', () => {
    expect(drawn('Can\'t reach PC.').match(/Can't reach PC/g)).toHaveLength(1)
  })
  it('keeps a reason that says something else', () => {
    expect(drawn('The connection dropped.')).toContain('The connection dropped.')
  })
})

describe('names and counts', () => {
  it('names the model picker', () => {
    const select = elements(mount(ModelSelect, { models: [], value: '', onChange: () => undefined }).draw())
    expect(select[0].props['aria-label']).toBe('AI model')
  })
  it('says one of one', () => {
    expect([plural(0, 'task'), plural(1, 'task'), plural(2, 'tool round')]).toEqual(['0 tasks', '1 task', '2 tool rounds'])
  })
})
