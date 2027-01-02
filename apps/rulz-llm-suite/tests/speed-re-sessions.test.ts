// The Reverse Engineering page shows its sessions in a box of about ten rows. The first rows are there at once and the
// others when the box is scrolled near them, so that thousands of sessions do not hold up the page. The list is the same in the end.
import { act, createElement, Fragment, Profiler, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { ReOutcome } from '@shared/types'
import { miniDom, type MiniNode } from './helpers/miniDom'
import { fakeScroll } from './helpers/scrollFake'

type Props = Record<string, any>
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({ Root: () => null, Portal: () => null, Overlay: () => null, Content: () => null, Title: () => null, Description: () => null, Close: () => null }))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Provider: passed }))
vi.mock('@radix-ui/react-switch', () => ({ Root: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

let traces: unknown[] = []
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async (channel: string) => (channel === 're:traces' ? traces : null), on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T = Record<string, ComponentType<any>>,>(path: string): Promise<T> => (await import(/* @vite-ignore */ '../src/renderer/src/' + path)) as T
let box: MiniNode
let root: Root
const scroll = fakeScroll()
/** How many sessions the page had after each change of it. */
const seen: number[] = []
/** Scrolls on until the last session is there. */
const toEnd = async (): Promise<void> => {
  while (scroll.watched()) await act(async () => scroll.near())
}

const OUTCOMES: ReOutcome[] = ['unrated', 'solved', 'partial', 'failed']
const session = (i: number): Props => ({ id: `s${i}`, title: `<${i}é>`, folder: null, pinned: false, updatedAt: 1, messageCount: 2, modelId: null, reOutcome: OUTCOMES[i % 4], reTarget: `C:\\x\\t${i}.exe` })
/** The first cell of each row of the sessions table. */
const rows = (): string[] => box.all((n) => n.nodeName === 'TR' && n.textContent.includes('.exe')).map((n) => n.childNodes[0].childNodes[0].textContent)
const titles = (n: number, test: (i: number) => boolean = () => true): string[] => Array.from({ length: n }, (_, i) => i).filter(test).map((i) => `<${i}é>`)
const show = async (count: number): Promise<void> => {
  const { useChat } = await import('../src/renderer/src/stores/chat')
  const { ReversePage } = await load('pages/ReversePage.tsx')
  seen.length = 0
  await act(async () => {
    useChat.setState({ summaries: Array.from({ length: count }, (_, i) => session(i)) } as never)
    root.render(createElement(Profiler, { id: 'page', onRender: () => void seen.push(rows().length) }, createElement(ReversePage, { key: count })))
  })
}

beforeEach(async () => {
  vi.resetModules()
  traces = []
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

describe('the sessions of the Reverse Engineering page', () => {
  it('show the first rows, and the others once the box is scrolled near them', async () => {
    await show(300)
    expect(Math.max(...seen)).toBe(20)
    await act(async () => scroll.near())
    expect(rows().length).toBe(80)
    await toEnd()
    expect(seen).toEqual([...seen].sort((a, b) => a - b))
    expect(rows()).toEqual(titles(300))
  })

  it('are all there in the same order, for any number of them', async () => {
    for (const count of [0, 1, 20, 21, 130]) {
      await show(count)
      await toEnd()
      expect(rows()).toEqual(titles(count))
      expect(box.textContent.includes('No sessions here yet.')).toBe(count === 0)
    }
  })

  it('are all there after a change of the filter, with the sessions of other apps at the end', async () => {
    traces = [{ conversationId: 'api-1', updatedAt: 1, responses: 1, toolRounds: 1, bytes: 1, trimmed: false, models: [], api: { title: 'Outside', goal: '', target: 'a.exe', outcome: 'solved', client: 'Agent' } }]
    await show(170)
    await toEnd()
    expect(rows()).toEqual([...titles(170), 'OutsideAgent'])
    await act(async () => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.startsWith('Solved ('))[0].click())
    expect(rows()).toEqual([...titles(170, (i) => i % 4 === 1), 'OutsideAgent'])
    await act(async () => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.startsWith('All ('))[0].click())
    await toEnd()
    expect(rows()).toEqual([...titles(170), 'OutsideAgent'])
  })
})
