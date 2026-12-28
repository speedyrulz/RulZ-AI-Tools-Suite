import { beforeEach, describe, expect, it, vi } from 'vitest'

// UI audit of 2026-12-27: a pairing removed without a question, controls without a name, and trigger words read as a
// single choice. The real components are run by a small stand-in for React's hooks (no DOM needed).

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
  const made = (init: any): any => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) }
  return { create: (init?: any) => (init ? made(init) : made) }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined, info: () => undefined, warning: () => undefined }) }))
import { Badge, Button, Input } from '../src/components/ui'
import { LoraStack } from '../src/components/CreateParts'
import { Chip } from '../src/components/controls'
import { Computers } from '../src/pages/Computers'
import { Settings } from '../src/pages/Settings'
import { useLink } from '../src/stores/link'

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
const PC = { id: 'pc', name: 'Office', host: '100.1.1.1', port: 7422, token: 't' }
const remove = vi.fn(async () => undefined)
const inputs = (tree: any): any[] => elements(tree).filter((e) => e.type === Input).map((e) => e.props['aria-label'])

beforeEach(() => {
  remove.mockClear()
  useLink.setState({ computers: [PC], currentId: 'pc', device: 'Phone', remove } as any)
})

/** The question a page shows, drawn: the page passes it the computer. */
const question = (page: any): any => {
  const e = elements(page.draw()).find((x) => 'computer' in x.props && 'onClose' in x.props)
  return e ? mount(e.type, e.props).draw() : null
}

describe('6: forgetting a computer', () => {
  it.each([
    ['Settings', Settings, (tree: any) => button(tree, 'Forget this computer')],
    ['the list of computers', Computers, (tree: any) => elements(tree).find((e) => e.props.label === 'Forget Office')]
  ])('asks first in %s, and says what goes', (_where, Page, find) => {
    const page = mount(Page)
    find(page.draw()).props.onClick()
    expect(remove).not.toHaveBeenCalled()
    const sheet = question(page)
    expect(sheet.props).toMatchObject({ open: true, title: 'Forget Office?' })
    expect(text(sheet)).toMatch(/Create and Video/)
    button(sheet, 'Cancel').props.onClick()
    expect(question(page).props.open).toBe(false)
    expect(remove).not.toHaveBeenCalled()
    find(page.draw()).props.onClick()
    elements(question(page)).find((e) => e.props.variant === 'danger').props.onClick()
    expect(remove).toHaveBeenCalledWith('pc')
  })
})

describe('9: boxes', () => {
  it('are named after their labels', () => {
    const page = mount(Computers)
    button(page.draw(), 'Add computer').props.onClick()
    const add = mount(named(page.draw(), 'AddComputer').type, { onDone: () => undefined })
    button(add.draw(), 'No camera').props.onClick()
    expect(inputs(add.draw())).toEqual(['Pairing link', 'Address', 'Port', 'Pairing code', 'Name'])
    expect(inputs(mount(Settings).draw())).toEqual(["This phone's name"])
  })
})

describe('11: badges', () => {
  it.each(['warn', 'danger'])('%s uses the readable text colour', (tone) => {
    expect(Badge({ children: '', tone: tone as 'warn' }).props.className).toContain(`text-${tone}-text`)
  })
})

describe('14: trigger words', () => {
  it('are switches of their own, with the hint in sight', () => {
    const entry = { file: 'a.safetensors', strength: 1, candidates: ['ohwx', 'style'], off: [] }
    const card = mount(LoraStack, { entries: [entry], offered: [], family: 'sdxl', emptyText: '', onAdd: () => undefined, onRemove: () => undefined, onStrength: () => undefined, onToggle: () => undefined })
    const tree = card.draw()
    const chip = elements(tree).find((e) => e.type === Chip)
    const drawn = Chip(chip.props)
    expect(drawn.props.role).toBeUndefined()
    expect(drawn.props['aria-checked']).toBeUndefined()
    expect(typeof drawn.props['aria-pressed']).toBe('boolean')
    expect(text(tree)).toMatch(/Tap a trigger word to turn it off or on/)
    // Every other chip is one of a single choice.
    expect(Chip({ active: true, children: 'x' }).props).toMatchObject({ role: 'radio', 'aria-checked': true })
  })
})
