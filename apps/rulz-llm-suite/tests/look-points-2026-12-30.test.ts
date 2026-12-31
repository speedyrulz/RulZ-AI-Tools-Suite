// Two points of the 2026-12-30 look pass: headings are in sentence case (capitals only for the brand label), and the top
// bar's memory meters are readable. (That nothing overlaps is measured in a browser; a test in plain node cannot lay a
// page out.)
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { formatMemoryUse } from '../src/renderer/src/lib/format'

const h = vi.hoisted(() => ({ app: {} as Record<string, unknown>, models: {} as Record<string, unknown> }))
const storeOf = (state: () => object) => Object.assign((pick: (s: unknown) => unknown) => pick(state()), { getState: state, setState: () => undefined, subscribe: () => () => undefined })
vi.mock('../src/renderer/src/stores/app', async (original) => ({ ...(await original<object>()), useApp: storeOf(() => h.app) }))
vi.mock('../src/renderer/src/stores/models', async (original) => ({ ...(await original<object>()), useModels: storeOf(() => h.models) }))
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), addEventListener: () => undefined, rulz: { invoke: async () => null, on: () => () => undefined } })

const MB = 1024 ** 2
const GB = 1024 ** 3
const TB = 1024 ** 4

describe('the text of a memory meter', () => {
  it('writes the unit once when both sides share it', () => {
    expect(formatMemoryUse(8.8 * GB, 16 * GB)).toBe('8.8 / 16 GB')
    expect(formatMemoryUse(40 * GB, 128 * GB)).toBe('40.0 / 128 GB')
    expect(formatMemoryUse(127.9 * GB, 128 * GB)).toBe('127.9 / 128 GB')
  })

  it('writes both units when they differ', () => {
    expect(formatMemoryUse(500 * MB, 16 * GB)).toBe('500 MB / 16 GB')
    expect(formatMemoryUse(1023 * MB, 24 * GB)).toBe('1023 MB / 24 GB')
    expect(formatMemoryUse(512 * GB, 2 * TB)).toBe('512.0 GB / 2 TB')
  })

  it('handles nothing used and terabytes', () => {
    expect(formatMemoryUse(0, 16 * GB)).toBe('0 B / 16 GB')
    expect(formatMemoryUse(1.5 * TB, 2 * TB)).toBe('1.5 / 2 TB')
  })

  it('keeps the dash of a number that is not there', () => {
    expect(formatMemoryUse(Number.NaN, 16 * GB)).toBe('— / 16 GB')
    expect(formatMemoryUse(Number.NaN, Number.NaN)).toBe('— / —')
  })
})

describe('the memory meters in the top bar', () => {
  it('are 12px on 15px lines, at least 120px wide and never wrap', async () => {
    h.app = { settings: { theme: 'dark' }, openPicker: () => undefined, showLog: () => undefined, setPage: () => undefined, setTheme: () => undefined }
    h.models = {
      instances: [],
      activeModelId: null,
      moeBusy: [],
      hardware: { gpus: [{ index: 0, name: 'GPU', utilPct: 0, memUsedMiB: 500, memTotalMiB: 16384 }], ramUsedBytes: 40 * GB, ramTotalBytes: 128 * GB },
      setActive: () => undefined,
      unload: () => undefined,
      setMoeCache: () => undefined
    }
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as T
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('components/ui.tsx')
    const { TopBar } = await load<{ TopBar: ComponentType }>('components/shell/TopBar.tsx')
    const html = renderToStaticMarkup(createElement(TooltipProvider, null, createElement(TopBar)))

    const meters = html.match(/class="[^"]*\bmin-w-30\b[^"]*"/g) ?? []
    expect(meters).toHaveLength(2) // GPU0 and RAM
    for (const meter of meters) {
      expect(meter).toContain('text-xs/[15px]')
      // Inherited by the label and the value alike, so neither can break onto a second line.
      expect(meter).toContain('whitespace-nowrap')
    }
    expect(html).toContain('>500 MB / 16 GB<')
    expect(html).toContain('>40.0 / 128 GB<')
  })
})

describe('headings are in sentence case', () => {
  const root = join(__dirname, '../src/renderer')
  const sources = readdirSync(root, { recursive: true, encoding: 'utf8' }).filter((f) => /\.(tsx?|css|html)$/.test(f))
  const CAPITALS = /\buppercase\b|text-transform:\s*uppercase|textTransform|small-caps|\btracking-(?!normal\b|tight)|letter-?[sS]pacing:\s*[.0-9]/

  it('leaves capitals and wide letters to the brand label and the group heading of the search results', () => {
    const found = sources.flatMap((f) =>
      readFileSync(join(root, f), 'utf8')
        .split(/\r?\n/)
        .filter((line) => CAPITALS.test(line))
        .map((line) => `${f.replaceAll('\\', '/')}: ${line.trim()}`)
    )
    expect(found.sort()).toEqual([
      'src/components/chat/ChatView.tsx: <div className="text-xs font-semibold tracking-[0.35em] text-muted uppercase">LLM Suite</div>',
      'src/components/chat/SearchResults.tsx: <div className="px-2 pb-1 text-[11px] font-medium tracking-wide text-faint uppercase">In messages</div>'
    ])
  })
})
