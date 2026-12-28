// Fixes of the interface audit of 2026-12-27: where the focus goes after a dialog, Space in Compare, and names of fields.
// Needs DOM types, so it is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { act, createElement, Fragment, useState, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import { focused, miniDom, type MiniNode } from './miniDom'

vi.setConfig({ testTimeout: 30_000 })
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
/** Radix's dialog as far as the focus goes: the content is there and focused while open, and once it is gone Radix asks onCloseAutoFocus
 *  where the focus should go; without an answer it goes nowhere, because no dialog here has a Trigger. */
vi.mock('@radix-ui/react-dialog', async () => {
  const { createContext, createElement: h, useContext, useEffect, useRef } = await import('react')
  type Key = { key: string; stopPropagation: () => void }
  type P = { children?: ReactNode; open?: boolean; onOpenChange?: (o: boolean) => void; onCloseAutoFocus?: (e: unknown) => void; onKeyDown?: (e: Key) => void }
  const Ctx = createContext<P>({})
  const Content = ({ children, onCloseAutoFocus, onKeyDown }: P): ReactNode => {
    const { onOpenChange } = useContext(Ctx)
    const el = useRef<{ focus: () => void }>(null)
    useEffect(() => {
      el.current?.focus()
      return () => void setTimeout(() => onCloseAutoFocus?.({ preventDefault: () => undefined }), 0)
    }, [])
    const keys = (e: Key): void => {
      if (e.key !== 'Escape') return onKeyDown?.(e)
      // Only the window on top closes.
      e.stopPropagation()
      onOpenChange?.(false)
    }
    return h('div', { ref: el, role: 'dialog', onKeyDown: keys } as never, children)
  }
  const plain = ({ children }: P): ReactNode => h('div', null, children)
  return {
    Root: (p: P) => (p.open ? h(Ctx.Provider, { value: p }, p.children) : null),
    Portal: ({ children }: P) => children,
    Overlay: () => null,
    Title: plain,
    Description: plain,
    Close: () => null,
    Content
  }
})

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  clearTimeout,
  setTimeout,
  rulz: { invoke: async () => ({ images: [], votes: [], problem: null, notice: null }), on: () => () => undefined }
})

let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
/** Runs it, and lets the timers of a closing dialog run. */
const go = async (what: () => unknown): Promise<void> => {
  await act(async () => void what())
  await act(async () => new Promise((r) => setTimeout(r, 5)))
}
const click = (label: string): Promise<void> => {
  const b = box.button(label)
  if (!b) throw new Error(`No button "${label}"`)
  b.focus()
  return go(() => b.click())
}
const esc = (): Promise<void> => go(() => box.querySelectorAll('[role="dialog"]').at(-1)!.press('Escape'))
/** The accessible name React gave each text and number field. */
const names = (): unknown[] => box.all((n) => n.nodeName === 'INPUT' && (n.props as { type?: unknown }).type !== 'range').map((n) => n.getAttribute('aria-label'))

beforeEach(async () => {
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

describe('closing a dialog gives the focus back', () => {
  it('the shared dialog', async () => {
    const { Button, Dialog } = await import('../src/renderer/src/components/ui')
    const Page = (): ReactNode => {
      const [open, setOpen] = useState(false)
      return createElement(Fragment, null, createElement(Button, { onClick: () => setOpen(true) }, 'Open'), createElement(Dialog, { open, onOpenChange: setOpen, title: 'T' }))
    }
    await show(createElement(Page))
    await click('Open')
    await esc()
    expect(focused()).toBe(box.button('Open'))
  })

  it('the full size view, also past a dialog opened from it', async () => {
    const { Button, Dialog } = await import('../src/renderer/src/components/ui')
    const { FullSizeFrame } = await import('../src/renderer/src/components/results/FullSizeOverlay')
    const { useResults } = await import('../src/renderer/src/stores/results')
    const { setOpen } = useResults.getState()
    const Page = (): ReactNode => {
      const [zoom, setZoom] = useState(false)
      const toZoom = (): void => {
        setOpen(null)
        setZoom(true)
      }
      return createElement(
        Fragment,
        null,
        createElement(Button, { onClick: () => setOpen({ col: 0, row: 0 }) }, 'Cell'),
        createElement(FullSizeFrame, { cols: 2, rows: 1, title: 'T', description: 'D', done: true, image: null, footerExtra: createElement(Button, { onClick: toZoom }, 'Zoom in') }),
        createElement(Dialog, { open: zoom, onOpenChange: setZoom, title: 'Zoom in' }, createElement(Button, null, 'Start'))
      )
    }
    await show(createElement(Page))
    await click('Cell')
    await go(() => box.querySelectorAll('[role="dialog"]')[0].press('ArrowRight'))
    await esc()
    expect(focused()).toBe(box.button('Cell'))
    await click('Cell')
    await click('Zoom in')
    expect(box.querySelectorAll('[role="dialog"]')).toHaveLength(1)
    await esc()
    expect(focused()).toBe(box.button('Cell'))
  })

  it('Blind pick, which is mounted open', async () => {
    const { Button } = await import('../src/renderer/src/components/ui')
    const { BlindDialog } = await import('../src/renderer/src/components/results/BlindDialog')
    const { useBlind } = await import('../src/renderer/src/stores/blind')
    const job = { id: 'g', cells: [], request: { axis: { kind: 'alpha', values: [] }, seeds: [], prompts: [] } } as unknown as GridJob
    const Page = (): ReactNode => {
      const open = useBlind((s) => s.job !== null)
      return createElement(Fragment, null, createElement(Button, { onClick: () => useBlind.setState({ job, loading: true }) }, 'Blind pick'), open && createElement(BlindDialog, { job }))
    }
    await show(createElement(Page))
    await click('Blind pick')
    await esc()
    expect(focused()).toBe(box.button('Blind pick'))
  })
})

describe('Space in Compare', () => {
  it('flips from the picture and the frame, not from a button', async () => {
    const { CompareFrame } = await import('../src/renderer/src/components/results/CompareView')
    const { useResults } = await import('../src/renderer/src/stores/results')
    await show(createElement(CompareFrame, { urlA: 'a', urlB: 'b', titleA: 'A', titleB: 'B' }))
    const groups = (): MiniNode[] => box.querySelectorAll('[role="group"]')
    const shows = (): string => useResults.getState().flipShows
    expect([groups().length, shows()]).toEqual([2, 'A'])
    await go(() => groups()[1].press(' '))
    expect(shows()).toBe('B')
    await go(() => groups()[0].press(' '))
    expect(shows()).toBe('A')
    await go(() => box.button('Flip to B')!.press(' '))
    expect(shows()).toBe('A')
  })
})

describe('every field has a name', () => {
  it('on the Server page', async () => {
    const { OwnServerCard } = await import('../src/renderer/src/components/server/OwnServerCard')
    const own = { comfyDir: '', python: '', baseDir: '', modelsDir: '', extraArgs: '', portStart: 8200, minFreeRamGiB: 1, stopTimeoutSec: 9, loadCustomNodes: false, device: { kind: 'cpu' } }
    await show(createElement(OwnServerCard, { own: own as never, gpus: [], servers: [], locked: false, onChange: () => undefined }))
    const all = names()
    for (const n of ['ComfyUI folder', 'Python', 'Base folder', 'Models folder', 'First port', 'Extra options', 'Minimum free memory (GiB)', 'Stop wait (seconds)']) expect(all).toContain(n)
    expect(all).not.toContain(null)
    const { UrlCard } = await import('../src/renderer/src/components/server/UrlCard')
    await show(createElement(UrlCard, { url: '', onUrl: () => undefined } as never))
    expect(names()).toEqual(['URL'])
  })

  it('beside a slider', async () => {
    const { SliderField } = await import('../src/renderer/src/components/merge/controls')
    await show(createElement(SliderField, { value: 0.5, onChange: () => undefined, label: 'Share of A' }))
    expect(names()).toEqual(['Share of A, number'])
    const { LorasCard } = await import('../src/renderer/src/components/merge/LorasCard')
    const { useMerge } = await import('../src/renderer/src/stores/merge')
    const { recipe } = useMerge.getState()
    useMerge.setState({ recipe: { ...recipe, loras: [{ name: 'l.safetensors', strength: 1 }] } as never })
    await show(createElement(LorasCard, { caps: { loras: ['l.safetensors'] } as never }))
    expect(names()).toEqual(['Strength of LoRA 1, number'])
  })
})
