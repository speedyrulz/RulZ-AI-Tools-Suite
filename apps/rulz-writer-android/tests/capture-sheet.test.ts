import { createElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// Item C: a sheet that opens while the quick note layer is open would become the top modal layer but be painted under
// the note layer, which then stops responding. Such a sheet renders closed until the layer closes; its own open state
// is left alone (nothing tells it it was closed). Sheets that belong to the layer render as usual.

const h = vi.hoisted(() => ({ roots: [] as { open: boolean; onOpenChange: unknown }[] }))

vi.mock('@radix-ui/react-dialog', () => {
  const pass = ({ children }: { children?: ReactNode }) => children ?? null
  return {
    Root: ({ open, onOpenChange, children }: { open: boolean; onOpenChange: unknown; children?: ReactNode }) => {
      h.roots.push({ open, onOpenChange })
      return open ? children : null
    },
    Portal: pass,
    Overlay: () => null,
    Content: pass,
    Title: pass,
    Description: pass,
    Close: pass
  }
})

beforeEach(() => {
  vi.resetModules()
  h.roots = []
})

async function render(captureOpen: boolean, props: Record<string, unknown> = {}) {
  const { useUi } = await import('../src/stores/ui')
  // A server render reads the store's initial state.
  Object.assign(useUi.getInitialState(), { captureOpen })
  const { Sheet } = await import('../src/components/ui')
  const onOpenChange = vi.fn()
  const html = renderToStaticMarkup(createElement(Sheet as never, { open: true, onOpenChange, title: 'Rename', ...props }, 'Sheet body'))
  return { html, onOpenChange, root: h.roots[h.roots.length - 1] }
}

describe('C. sheets while the quick note layer is open', () => {
  it('renders a sheet of the page underneath closed, without telling it it was closed', async () => {
    const { html, onOpenChange, root } = await render(true)
    expect(root.open).toBe(false)
    expect(html).not.toContain('Sheet body')
    expect(onOpenChange).not.toHaveBeenCalled()
    // Its own handler is still the one Radix gets, for when it shows again.
    expect(root.onOpenChange).toBe(onOpenChange)
  })

  it('renders a sheet that belongs to the quick note layer as usual', async () => {
    const { html, root } = await render(true, { inCapture: true })
    expect(root.open).toBe(true)
    expect(html).toContain('Sheet body')
  })

  it('keeps a sheet already on screen when the layer opens, holds back one that opens under it, and shows it when the layer closes', async () => {
    const { sheetShown } = await import('../src/components/ui')
    const at = (open: boolean, captureOpen: boolean, onScreen: boolean, inCapture = false) => sheetShown({ open, captureOpen, inCapture, onScreen })
    // Already on screen when the layer opened: stays (under the layer, nothing inside it is reset).
    expect(at(true, true, true)).toBe(true)
    // Opens while the layer is open: waits.
    expect(at(true, true, false)).toBe(false)
    // The layer closed: it shows.
    expect(at(true, false, false)).toBe(true)
    // Closed by its owner: closed, whatever the layer does.
    expect(at(false, true, true)).toBe(false)
    expect(at(false, false, true)).toBe(false)
    // Part of the layer: as its owner says.
    expect(at(true, true, false, true)).toBe(true)
  })

  it('renders sheets as usual while the layer is closed', async () => {
    const { html, root } = await render(false)
    expect(root.open).toBe(true)
    expect(html).toContain('Sheet body')
  })
})
