import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { GalleryPage, inListOrder } from '@renderer/pages/GalleryPage'
import { useGallery } from '@renderer/stores/gallery'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads a store's initial state: serve the current one (same trick as smoke.test.tsx).
vi.mock('zustand', async (importOriginal) => {
  const real = await importOriginal<typeof import('zustand')>()
  const create = (init?: unknown): unknown => {
    const make = (f: unknown): unknown => {
      const store = (real.create as unknown as (f: unknown) => Record<string, unknown> & { getState: () => unknown })(f)
      const live = { ...store, getInitialState: store.getState }
      return Object.assign((selector?: (s: unknown) => unknown) => real.useStore(live as never, selector as never), live)
    }
    return init ? make(init) : make
  }
  return { ...real, create }
})

// There is no DOM to click in: the dialogs are stand-ins that show whether the page keeps them mounted.
vi.mock('@renderer/components/gallery/BulkUpscale', () => ({
  BulkUpscaleDialog: ({ open }: { open: boolean }) => createElement('i', { 'data-dialog': 'upscale', 'data-open': String(open) })
}))
vi.mock('@renderer/components/gallery/ExportDataset', () => ({
  ExportDatasetDialog: ({ open }: { open: boolean }) => createElement('i', { 'data-dialog': 'export', 'data-open': String(open) })
}))

let h: Harness
const page = (): string => renderToString(createElement(TooltipProvider, null, createElement(GalleryPage))).replaceAll('<!-- -->', '')
/** The opening tag of the button with this text. */
const button = (html: string, text: string): string => {
  const found = html.split('<button').find((part) => part.split('</button>')[0].endsWith(text))
  if (!found) throw new Error(`no button ${text}`)
  return found.slice(0, found.indexOf('>'))
}

beforeEach(async () => {
  h = await boot({ withVideo: true })
  await useGallery.getState().load()
})
afterEach(teardown)

describe('selection bar actions', () => {
  it('offers Upscale and Export for training, clips in the selection included', () => {
    const { items } = useGallery.getState()
    const clip = items.find((i) => i.kind === 'video')!
    const picture = items.find((i) => i.kind === 'image')!
    useGallery.setState({ selected: [picture.id, clip.id] })
    const html = page()
    expect(button(html, 'Upscale')).not.toContain('disabled=""')
    expect(button(html, 'Export for training')).not.toContain('disabled=""')
    expect(button(html, 'Send to Image Grid')).toContain('disabled=""')
    expect(h.errors).toEqual([])
  })

  it('keeps both dialogs mounted, closed, with and without a selection', () => {
    for (const selected of [[], [useGallery.getState().items[0].id]]) {
      useGallery.setState({ selected })
      const html = page()
      expect(html).toContain('<i data-dialog="upscale" data-open="false">')
      expect(html).toContain('<i data-dialog="export" data-open="false">')
      expect(html.includes('Export for training')).toBe(selected.length > 0)
    }
  })

  it('hands over the ids in the order of the gallery list, the others after them', () => {
    const { items } = useGallery.getState()
    const [a, b, c] = items.map((i) => i.id)
    expect(inListOrder([c, 'not-loaded', a, b], items)).toEqual([a, b, c, 'not-loaded'])
    expect(inListOrder([], items)).toEqual([])
  })
})
