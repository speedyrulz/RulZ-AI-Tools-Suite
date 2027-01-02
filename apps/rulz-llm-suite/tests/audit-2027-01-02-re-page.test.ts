// The task sets on the Reverse Engineering page follow what the main process does: a running generation stays visible and
// can be cancelled, and sets made elsewhere appear.
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { miniDom, type MiniNode } from './helpers/miniDom'

const passed = ({ children }: { children?: ReactNode }): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({ Root: () => null, Portal: () => null, Overlay: () => null, Content: () => null, Title: () => null, Description: () => null, Close: () => null }))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Provider: passed }))
vi.mock('@radix-ui/react-switch', () => ({ Root: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

let info: unknown
let status: unknown
const asked: string[] = []
const handlers = new Map<string, Set<(p: unknown) => void>>()
const fire = (channel: string, p?: unknown): Promise<void> => act(async () => handlers.get(channel)?.forEach((f) => f(p)))
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  setTimeout,
  clearTimeout,
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string) => {
      asked.push(channel)
      if (channel === 're:practiceList') return info
      if (channel === 're:generateStatus') return status
      if (channel === 're:traces' || channel === 're:batches') return []
      if (channel === 're:kitFamilies') return ['xor']
      return null
    },
    on: (channel: string, f: (p: unknown) => void) => {
      if (!handlers.has(channel)) handlers.set(channel, new Set())
      handlers.get(channel)!.add(f)
      return () => handlers.get(channel)!.delete(f)
    }
  }
})
const load = async (path: string): Promise<Record<string, ComponentType<any>>> => (await import(/* @vite-ignore */ '../src/renderer/src/' + path)) as never
const setsOf = (ids: string[]): unknown => ({
  kitDir: 'k',
  tasks: ids.map((id) => ({ id: `${id}-1`, family: 'xor', tier: 'easy', binary: 'a.exe', prompt: 'p', set: id })),
  sets: ids.map((id) => ({ id, label: `Set ${id}`, count: 1, families: ['xor'] }))
})
let box: MiniNode
let root: Root
const button = (text: string): MiniNode | undefined => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.includes(text))[0]
const settle = (): Promise<void> => act(async () => void (await new Promise((r) => setTimeout(r, 20))))

beforeEach(async () => {
  vi.resetModules()
  handlers.clear()
  asked.length = 0
  status = null
  info = setsOf(['original'])
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

describe('the task sets on the page', () => {
  it('shows a set that another app generated while the page is open', async () => {
    const { ReversePage } = await load('pages/ReversePage.tsx')
    await act(async () => root.render(createElement(ReversePage)))
    await settle()
    expect(box.textContent).toContain('Set original')
    info = setsOf(['original', 'fresh-1a2b'])
    await fire('re:setsChanged')
    await settle()
    expect(box.textContent).toContain('Set fresh-1a2b')
  })

  it('shows a generation that is going on, with Cancel, until it ends', async () => {
    const { PracticeSets } = await load('components/re/PracticeSets.tsx')
    status = { done: 3, total: 10, line: '' }
    const page = (key: number, setId = 'original') => createElement(PracticeSets, { key, info: setsOf(['original', 'two']), setId, onSet: () => undefined, onInfo: () => undefined })
    await act(async () => root.render(page(1)))
    await settle()
    expect(box.textContent).toContain('3 / 10 tasks')
    // Away and back: the page is made anew.
    await act(async () => root.render(page(2)))
    await fire('re:generateProgress', { done: 4, total: 10, line: '' })
    expect(box.textContent).toContain('4 / 10 tasks')
    await act(async () => button('Cancel')!.click())
    expect(asked).toContain('re:generateCancel')
    await fire('re:generateProgress', null)
    expect(button('Cancel')).toBeUndefined()
    expect(box.textContent).not.toContain('/ 10 tasks')
  })

  it('does not offer to remove a set during a batch run', async () => {
    const { PracticeSets } = await load('components/re/PracticeSets.tsx')
    const { useBatch } = await import('../src/renderer/src/stores/batch')
    await act(async () => root.render(createElement(PracticeSets, { info: setsOf(['original', 'two']), setId: 'two', onSet: () => undefined, onInfo: () => undefined })))
    const off = (): boolean => button('Remove set')!.getAttribute('disabled') !== null
    expect(off()).toBe(false)
    await act(async () => useBatch.setState({ activeId: 'run' }))
    expect(off()).toBe(true)
  })
})
