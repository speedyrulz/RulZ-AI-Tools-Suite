/// <reference lib="dom" />
// A clicked notification can switch the open dataset run or compare session while its page stays on screen. What belongs to
// the one that was open (an open Delete dialog, a typed prompt) must not carry over: the view is keyed by its id.
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it, vi } from 'vitest'

/** Keys of the run and session views the pages make; the views themselves are left out. */
const h = vi.hoisted(() => ({ keys: [] as unknown[] }))
const watched = <T extends object>(real: T): T => {
  const wrap = (make: (...a: unknown[]) => unknown) => (type: unknown, props: unknown, key: unknown, ...rest: unknown[]) => {
    if (typeof type !== 'function' || !['RunView', 'SessionView'].includes(type.name)) return make(type, props, key, ...rest)
    h.keys.push(key)
    return null
  }
  return Object.fromEntries(Object.entries(real).map(([name, v]) => [name, /^jsx/.test(name) && typeof v === 'function' ? wrap(v as never) : v])) as T
}
vi.mock('react/jsx-runtime', async (real) => watched(await real<object>()))
vi.mock('react/jsx-dev-runtime', async (real) => watched(await real<object>()))

// The stores read window and localStorage when they load.
;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
;(globalThis as unknown as { localStorage: unknown }).localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T,>(name: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${name}`)) as T
/** Renders with this store state: on the server, a store gives its initial state. */
const keyWith = (page: ComponentType<never>, store: { getInitialState: () => object }, state: object): unknown => {
  h.keys = []
  Object.assign(store.getInitialState(), state)
  const { TooltipProvider } = ui
  renderToStaticMarkup(createElement(TooltipProvider, null, createElement(page as ComponentType<object>, { onBack: () => undefined } as object)))
  expect(h.keys).toHaveLength(1)
  return h.keys[0]
}
const ui = await load<{ TooltipProvider: ComponentType }>('components/ui.tsx')

it('another dataset run gets a view of its own, so an open Delete or Export dialog closes', async () => {
  const { DatasetPage } = await load<{ DatasetPage: ComponentType<never> }>('pages/DatasetPage.tsx')
  const { useDataset } = await import('../src/renderer/src/stores/dataset')
  expect(['a', 'b'].map((id) => keyWith(DatasetPage, useDataset, { run: { id } }))).toEqual(['a', 'b'])
})

it('another compare session gets a view of its own, so a typed prompt is not sent to it', async () => {
  const { CompareView } = await load<{ CompareView: ComponentType<never> }>('components/compare/CompareView.tsx')
  const { useCompare } = await import('../src/renderer/src/stores/compare')
  const entries = ['a', 'b'].map((id) => ({ ok: true, session: { id, title: id } }))
  expect(['a', 'b'].map((openId) => keyWith(CompareView, useCompare, { entries, openId }))).toEqual(['a', 'b'])
})

it('another writing benchmark run gets a view of its own, so an open Judge dialog closes', async () => {
  const { WbenchView } = await load<{ WbenchView: ComponentType<never> }>('components/wbench/WbenchView.tsx')
  const { useWbench } = await import('../src/renderer/src/stores/wbench')
  const entries = ['a', 'b'].map((id) => ({ ok: true, run: { id } }))
  expect(['a', 'b'].map((openId) => keyWith(WbenchView, useWbench, { entries, openId }))).toEqual(['a', 'b'])
})
