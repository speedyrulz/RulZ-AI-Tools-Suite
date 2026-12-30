// Open point of the 2026-12-30 UI audit: in a narrow window the vast.ai cost chip lay over the model picker in the top
// bar. The picker and the model's chip now give way and cut the name short, so the whole name has to be there on hover.
// (That nothing overlaps is measured in a browser; a test in plain node cannot lay a page out.)
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import type { LoadedInstance } from '@shared/types'

const h = vi.hoisted(() => ({ app: {} as Record<string, unknown>, models: {} as Record<string, unknown> }))
const storeOf = (state: () => object) => Object.assign((pick: (s: unknown) => unknown) => pick(state()), { getState: state, setState: () => undefined, subscribe: () => () => undefined })
vi.mock('../src/renderer/src/stores/app', async (original) => ({ ...(await original<object>()), useApp: storeOf(() => h.app) }))
vi.mock('../src/renderer/src/stores/models', async (original) => ({ ...(await original<object>()), useModels: storeOf(() => h.models) }))
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), addEventListener: () => undefined, rulz: { invoke: async () => null, on: () => () => undefined } })

const NAME = 'Qwen4-35B-A3B-Instruct-UD-Q4_K_XL'

/** The opening tags of the top bar's buttons, in order. The model picker is the first. */
async function buttons(instances: Partial<LoadedInstance>[]): Promise<string[]> {
  h.app = { settings: { theme: 'dark' }, openPicker: () => undefined, showLog: () => undefined, setPage: () => undefined, setTheme: () => undefined }
  h.models = { instances, activeModelId: instances[0]?.modelId ?? null, moeBusy: [], hardware: null, setActive: () => undefined, unload: () => undefined, setMoeCache: () => undefined }
  // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
  const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as T
  const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('components/ui.tsx')
  const { TopBar } = await load<{ TopBar: ComponentType }>('components/shell/TopBar.tsx')
  return renderToStaticMarkup(createElement(TooltipProvider, null, createElement(TopBar))).match(/<button[^>]*>/g)!
}

describe('the top bar in a narrow window', () => {
  it('offers the whole name of the loaded model on the picker and on its chip, where it may be cut short', async () => {
    const [picker, chip] = await buttons([{ instanceId: 'i1', modelId: 'm1', modelName: NAME, status: 'ready', progress: 1, contextLength: 32768 }])
    expect(picker).toContain(`title="${NAME}"`)
    expect(chip).toContain(`title="${NAME}"`)
    // With nothing loaded the picker says what to do and has nothing to add on hover.
    expect((await buttons([]))[0]).not.toContain('title=')
  })
})
