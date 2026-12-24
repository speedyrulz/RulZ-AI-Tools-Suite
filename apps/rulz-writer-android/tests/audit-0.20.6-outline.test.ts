import { beforeEach, expect, it, vi } from 'vitest'

// The outline's question sheet, driven without a DOM: React's hooks are kept in a list and the component is called as a function.
const h = vi.hoisted(() => ({ cells: [] as unknown[], at: 0, invoke: [] as string[], toasts: [] as string[] }))
vi.mock('react', async (orig) => {
  const real = await orig<typeof import('react')>()
  const useState = (init: unknown) => {
    const i = h.at++
    if (!(i in h.cells)) h.cells[i] = typeof init === 'function' ? (init as () => unknown)() : init
    return [h.cells[i], (v: unknown) => (h.cells[i] = typeof v === 'function' ? (v as (x: unknown) => unknown)(h.cells[i]) : v)]
  }
  const useRef = (v: unknown) => useState(() => ({ current: v }))[0]
  return { ...real, useState, useRef, useCallback: (f: unknown) => f, useMemo: (f: () => unknown) => f(), useDeferredValue: (v: unknown) => v, useEffect: () => undefined }
})
vi.mock('zustand', async () => {
  const { createStore } = await vi.importActual<typeof import('zustand/vanilla')>('zustand/vanilla')
  return {
    create: (init: never) => {
      const api = createStore(init) as unknown as { getState: () => unknown }
      return Object.assign((sel?: (s: unknown) => unknown) => (sel ? sel(api.getState()) : api.getState()), api)
    }
  }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => 0, { error: (m: string) => h.toasts.push(m), success: () => 0 }) }))
vi.mock('../src/lib/native', () => ({ isNative: false, loadPref: async (_k: string, f: unknown) => f, savePref: async () => true }))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class extends Error {}, NotSentError: class extends Error {}, TOO_LARGE: '',
  link: { connected: false, state: { kind: 'connecting' }, onState: () => () => 0, on: () => () => 0,
    invoke: async (c: string) => { h.invoke.push(c); throw Object.assign(new Error('Not connected to PC.'), { notSent: true }) } }
}))
beforeEach(() => { vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => 0 }) }) })

type El = { type: { name?: string }; props: Record<string, never> & { ask?: unknown; setAsk?: (a: unknown) => void; onSubmit?: () => void; children?: unknown } }
const walk = (n: unknown): El[] => (Array.isArray(n) ? n.flatMap(walk) : n && typeof n === 'object' && 'props' in n ? [n as El, ...walk((n as El).props.children)] : [])

it.each([
  ['plan note', { kind: 'plan-chapters', count: 5, note: 'Three acts, end on a cliffhanger' }],
  ['new chapter title', { kind: 'new-chapter', value: 'The long night at sea' }]
])('%s stays in the sheet when the computer could not be asked', async (_n, typed) => {
  h.cells = []; h.invoke = []; h.toasts = []
  const { OutlineSheet } = await import('../src/components/OutlineSheet')
  const { useProject } = await import('../src/stores/project')
  const { useUi } = await import('../src/stores/ui')
  useUi.setState({ outlineOpen: true })
  useProject.setState({ state: { folder: 'F', project: { id: 'p', title: 'T' }, outline: { chapters: [] }, bible: [], words: {}, missing: [], orphans: [] } as never, fromCopy: false })
  const render = (): El => { h.at = 0; return walk(OutlineSheet()).find((e) => e.type?.name === 'AskSheet')! }
  render().props.setAsk!(typed)
  render().props.onSubmit!()
  await new Promise((r) => setTimeout(r, 20))
  expect(h.toasts).toEqual(['Not connected to PC.'])
  expect(render().props.ask).toEqual(typed)
})

it('gives typed text back only where it was typed', async () => {
  const { askAgain } = await import('../src/components/OutlineSheet')
  const sent = { kind: 'new-scene', chapterId: 'c1', value: 'Storm' } as const
  const here = { sameProject: true, outlineOpen: true, hasChapter: (id: string) => id === 'c1' }
  expect(askAgain(null, sent, here)).toEqual(sent)
  expect(askAgain(null, sent, { ...here, sameProject: false })).toBeNull()
  expect(askAgain(null, sent, { ...here, outlineOpen: false })).toBeNull()
  expect(askAgain(null, sent, { ...here, hasChapter: () => false })).toBeNull()
  const other = { kind: 'delete-scene', id: 's' } as const
  expect(askAgain(other, sent, here)).toBe(other)
})
it('says the trash is empty only when the computer said so', async () => {
  const { trashLine } = await import('../src/components/OutlineSheet')
  expect([trashLine('loading', 0), trashLine('ready', 0), trashLine('ready', 2), trashLine('loading', 2)]).toEqual(['Loading…', 'The trash is empty.', null, null])
  expect(trashLine('failed', 0)).toMatch(/could not be read/)
  expect(trashLine('failed', 2)).toMatch(/list from before/)
  const { useProject } = await import('../src/stores/project')
  useProject.setState({ state: { folder: 'F', project: { id: 'p', title: 'T' } } as never })
  expect(await useProject.getState().loadTrash()).toBe(false)
})
