// Regression tests of the 2026-12-13 renderer audit (R1-R18). Pure helpers are imported directly; the stores need DOM types, so
// they are loaded by path at run time (this file is typechecked by tsconfig.node.json, which has no DOM) with a mocked window.rulz.
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { GridJob } from '../src/shared/grid'
import type { LoraEntry, MergeJob } from '../src/shared/merge'
import { CAPABILITY_RETRY_MS, fileSavedInModels, mergeMovedIn } from '../src/renderer/src/lib/capabilities'
import { IMAGE_FETCH_LIMIT, Limiter, changedImageKeys, generatedValuesText, hasFailedImages, imageKey, valuesAreGenerated } from '../src/renderer/src/lib/grid'
import { importEnvMessage, newlySetKeys } from '../src/renderer/src/lib/keys'
import { keepTicks } from '../src/renderer/src/lib/preflight'
import { OPTIONAL_NUMBER_HINT, optionalNumberError, parseOptionalNumber } from '../src/renderer/src/lib/quantMeasure'
import { listTarget, radioTarget, tabbableRadio } from '../src/renderer/src/lib/radio'
import { wheelZooms, zoomKey } from '../src/renderer/src/lib/results'
import { carryRowKeys, rowKey } from '../src/renderer/src/lib/rowKeys'

vi.setConfig({ testTimeout: 30000 })

const toast = vi.hoisted(() => ({ error: vi.fn(), info: vi.fn(), success: vi.fn() }))
vi.mock('sonner', () => ({ toast }))

const RENDERER = resolve(__dirname, '../src/renderer/src')
const read = (rel: string): string => readFileSync(resolve(RENDERER, rel), 'utf8')

// ---- store harness (the stores are loaded by path so this file's typecheck does not follow them into DOM code) ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()
async function freshStores() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  toast.error.mockReset()
  toast.info.mockReset()
  toast.success.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout: (fn: () => void, ms?: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: number) => globalThis.clearTimeout(id),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn()
  }
  const load = (p: string): Promise<Record<string, any>> => import(/* @vite-ignore */ resolve(RENDERER, p)) // eslint-disable-line @typescript-eslint/no-explicit-any
  const app = await load('stores/app.ts')
  const merge = await load('stores/merge.ts')
  const loraMerge = await load('stores/loraMerge.ts')
  const quant = await load('stores/quant.ts')
  const measure = await load('stores/quantMeasure.ts')
  const mix = await load('stores/quantMix.ts')
  const grid = await load('stores/grid.ts')
  const keys = await load('stores/keys.ts')
  const startReason = await load('stores/startReason.ts')
  return {
    useApp: app.useApp,
    refreshModelLists: app.refreshModelLists as () => void,
    useMerge: merge.useMerge,
    useLoraMerge: loraMerge.useLoraMerge,
    useQuant: quant.useQuant,
    useMeasure: measure.useMeasure,
    useMix: mix.useMix,
    useGrid: grid.useGrid,
    useKeys: keys.useKeys,
    subscribeStartReason: startReason.subscribeStartReason as (cb: () => void) => () => void
  }
}
const flush = () => new Promise((r) => setTimeout(r, 0))
const status = (over: Record<string, unknown> = {}) => ({ url: 'http://127.0.0.1:8188', reachable: true, own: true, version: null, devices: [], sharedQueueAccepted: false, error: null, ...over })

// ---- R1 ----

describe('R1 model lists refresh', () => {
  const mj = (moved: string | null): MergeJob => ({ id: 'j', output: { movedTo: moved } }) as unknown as MergeJob

  it('knows when a file landed in the models folder', () => {
    expect(mergeMovedIn(mj(null), mj('/m/a.safetensors'))).toBe(true)
    expect(mergeMovedIn(undefined, mj('/m/a.safetensors'))).toBe(true)
    expect(mergeMovedIn(mj('/m/a.safetensors'), mj('/m/a.safetensors'))).toBe(false)
    expect(mergeMovedIn(mj(null), mj(null))).toBe(false)
    expect(fileSavedInModels({ status: 'running' }, { status: 'done', output: {} })).toBe(true)
    expect(fileSavedInModels({ status: 'done' }, { status: 'done', output: {} })).toBe(false)
    expect(fileSavedInModels({ status: 'running' }, { status: 'error', output: null })).toBe(false)
  })

  it('keeps the error and retries with backoff until the read works', async () => {
    vi.useFakeTimers()
    try {
      const { useApp } = await freshStores()
      useApp.setState({ status: status() })
      invoke.mockRejectedValueOnce(new Error('boom 1')).mockRejectedValueOnce(new Error('boom 2')).mockResolvedValue({ nodes: {}, loras: ['l'] })
      await useApp.getState().refreshCapabilities()
      expect(useApp.getState().capabilities).toBeNull()
      expect(useApp.getState().capabilitiesError).toBe('boom 1')
      await vi.advanceTimersByTimeAsync(CAPABILITY_RETRY_MS[0])
      expect(useApp.getState().capabilitiesError).toBe('boom 2')
      await vi.advanceTimersByTimeAsync(CAPABILITY_RETRY_MS[1])
      expect(useApp.getState().capabilities).toEqual({ nodes: {}, loras: ['l'] })
      expect(useApp.getState().capabilitiesError).toBeNull()
      expect(invoke).toHaveBeenCalledTimes(3)
      expect(toast.error).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('stops retrying when the server goes away and tells the user when the retries are used up', async () => {
    vi.useFakeTimers()
    try {
      const { useApp } = await freshStores()
      useApp.setState({ status: status() })
      invoke.mockRejectedValue(new Error('down'))
      await useApp.getState().refreshCapabilities()
      useApp.getState().setStatus(status({ reachable: false }))
      await vi.advanceTimersByTimeAsync(60000)
      expect(invoke).toHaveBeenCalledTimes(1)
      expect(useApp.getState().capabilitiesError).toBeNull()

      useApp.setState({ status: status() })
      invoke.mockClear()
      await useApp.getState().refreshCapabilities()
      await vi.advanceTimersByTimeAsync(60000)
      expect(invoke).toHaveBeenCalledTimes(1 + CAPABILITY_RETRY_MS.length)
      expect(toast.error).toHaveBeenCalledTimes(1)
      expect(useApp.getState().capabilitiesError).toBe('down')
    } finally {
      vi.useRealTimers()
    }
  })

  it('reads the lists again when a merge job reports its file moved into the models folder', async () => {
    const { useApp, useMerge } = await freshStores()
    useApp.setState({ status: status() })
    invoke.mockImplementation(async (ch: string) => (ch.endsWith(':jobs') ? [] : { nodes: {}, loras: [] }))
    useMerge.getState().init()
    const job = (movedTo: string | null) => ({ id: 'j1', status: 'done', createdAt: 1, finishedAt: 2, output: { movedTo } })
    handlers.get('merge:job')?.(job(null))
    await flush()
    expect(invoke).not.toHaveBeenCalledWith('comfy:capabilities')
    handlers.get('merge:job')?.(job('/models/a.safetensors'))
    await flush()
    expect(invoke).toHaveBeenCalledWith('comfy:capabilities')
  })

  it('reads the lists again when a quantize or LoRA merge job finishes, but not while disconnected', async () => {
    const { useApp, useQuant, useLoraMerge } = await freshStores()
    invoke.mockImplementation(async (ch: string) => (ch.endsWith('Jobs') || ch.endsWith(':jobs') ? [] : ch === 'loraMerge:list' ? [] : { nodes: {}, loras: [] }))
    useQuant.getState().init()
    useLoraMerge.getState().init()
    await flush()
    invoke.mockClear()
    useApp.setState({ status: status({ reachable: false }) })
    handlers.get('quant:job')?.({ id: 'q1', status: 'done', createdAt: 1, output: { modelName: 'x' } })
    await flush()
    expect(invoke).not.toHaveBeenCalledWith('comfy:capabilities')
    useApp.setState({ status: status() })
    handlers.get('loraMerge:job')?.({ id: 'l1', status: 'done', createdAt: 1, output: { loraName: 'merged/x.safetensors' } })
    await flush()
    expect(invoke).toHaveBeenCalledWith('comfy:capabilities')
    expect(invoke).toHaveBeenCalledWith('loraMerge:list')
  })
})

// ---- R2 ----

describe('R2 start reasons follow every store they read', () => {
  it('the Measure reason changes with the lpips install and the subscription fires for it', async () => {
    const { useQuant, useMeasure, subscribeStartReason } = await freshStores()
    const seen: Array<string | null> = []
    const off = subscribeStartReason(() => seen.push(useMeasure.getState().startReason()))
    useQuant.setState({ lpipsInstalling: true })
    useQuant.setState({ lpipsInstalling: false })
    off()
    expect(seen[0]).toBe('lpips is being installed.')
    expect(seen[1]).not.toBe('lpips is being installed.')
  })
})

// ---- R3, R4 ----

describe('R3 and R4 unsaved mix edits', () => {
  async function withFailingSave() {
    const s = await freshStores()
    const mix = { id: 'm1', name: 'Mix 1', settings: { pins: {} }, createdAt: 1, updatedAt: 1 }
    s.useMix.setState({ reportId: 'r1', mixes: [mix] })
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:saveMixes') throw new Error("Error invoking remote method 'quant:saveMixes': Error: disk full")
      if (ch === 'quant:report') return { meta: { id: 'r2' }, report: { layers: [] }, mixes: [] }
      return undefined
    })
    s.useMix.getState().renameMix('m1', 'Renamed')
    return s
  }

  it('does not drop unsaved edits when another report is picked; asks first', async () => {
    const { useMix } = await withFailingSave()
    await useMix.getState().selectReport('r2')
    expect(useMix.getState().reportId).toBe('r1')
    expect(useMix.getState().mixes[0].name).toBe('Renamed')
    expect(useMix.getState().switchBlock).toEqual({ id: 'r2', error: 'disk full' })
    expect(invoke).not.toHaveBeenCalledWith('quant:report', 'r2')
    await useMix.getState().confirmSwitch()
    expect(useMix.getState().switchBlock).toBeNull()
    expect(invoke).toHaveBeenCalledWith('quant:report', 'r2')
    expect(useMix.getState().reportId).toBe('r2')
    expect(useMix.getState().mixes).toEqual([])
  })

  it('staying keeps the edits', async () => {
    const { useMix } = await withFailingSave()
    await useMix.getState().selectReport(null)
    expect(useMix.getState().switchBlock?.id).toBeNull()
    useMix.getState().cancelSwitch()
    expect(useMix.getState().switchBlock).toBeNull()
    expect(useMix.getState().reportId).toBe('r1')
  })

  it('flushes pending edits when the window unloads', async () => {
    const { useMix } = await freshStores()
    const w = (globalThis as unknown as { window: { addEventListener: ReturnType<typeof vi.fn> } }).window
    useMix.getState().init()
    expect(w.addEventListener).toHaveBeenCalledWith('beforeunload', expect.any(Function))
  })

  it('refuses to build and to export when the mixes could not be saved', async () => {
    const { useMix } = await withFailingSave()
    useMix.setState({ buildReason: () => null })
    await useMix.getState().build('m1')
    expect(invoke).not.toHaveBeenCalledWith('quant:buildMix', expect.anything())
    expect(toast.error).toHaveBeenCalledWith('The mixes could not be saved: disk full. Nothing was built.')
    await useMix.getState().exportRecipe('m1')
    expect(invoke).not.toHaveBeenCalledWith('quant:exportRecipe', 'r1', 'm1')
    expect(toast.error).toHaveBeenCalledWith('The mixes could not be saved: disk full. Nothing was exported.')
  })
})

// ---- R5, R11, R15, R16 (source rules) ----

describe('R5, R11, R15, R16 source rules', () => {
  const files = [
    'components/grid/SetupCards.tsx',
    'components/loraMerge/ResultCard.tsx',
    'components/merge/controls.tsx',
    'components/merge/RecipeCards.tsx',
    'components/quant/MeasureCards.tsx',
    'components/quant/MixCards.tsx',
    'components/quant/VerifyCards.tsx',
    'components/results/VerifyResults.tsx',
    'components/ui.tsx',
    'pages/ResultsPage.tsx'
  ]
  it('no field removes the focus ring', () => {
    for (const f of files) {
      const lines = read(f).split(/\r?\n/).filter((l) => l.includes('focus:outline-none'))
      // Only the dialog containers (focused by the dialog itself) may hide the ring.
      for (const l of lines) expect(l, f).toMatch(/fixed .*(top-1\/2|inset-4)/)
    }
  })
  it('disabled icon buttons and switches are at 40 percent and the glow is a token', () => {
    const ui = read('components/ui.tsx')
    expect(ui).not.toMatch(/rgba\(/)
    expect(ui).toContain('var(--shadow-accent-glow)')
    expect(read('styles.css')).toContain('--shadow-accent-glow:')
    const icon = ui.slice(ui.indexOf('export const IconButton'), ui.indexOf('export const Input'))
    expect(icon).toContain('disabled:opacity-40')
    const sw = ui.slice(ui.indexOf('export function Switch'), ui.indexOf('export function Checkbox'))
    expect(sw).toContain('disabled:opacity-40')
  })
  it('Check price says why it is off, and Open in Results beside Verify is not a second primary button', () => {
    expect(read('components/quant/VastCards.tsx')).not.toContain('Finish the form first.')
    const v = read('components/quant/VerifyCards.tsx')
    const at = v.indexOf('Open in Results')
    expect(v.slice(Math.max(0, at - 400), at)).not.toContain('variant="primary"')
  })
})

// ---- R6 ----

describe('R6 keyboard patterns', () => {
  it('radio groups move with the arrows, wrap, and Home and End', () => {
    expect(radioTarget('ArrowRight', 0, 3)).toBe(1)
    expect(radioTarget('ArrowDown', 2, 3)).toBe(0)
    expect(radioTarget('ArrowLeft', 0, 3)).toBe(2)
    expect(radioTarget('ArrowUp', 1, 3)).toBe(0)
    expect(radioTarget('Home', 2, 3)).toBe(0)
    expect(radioTarget('End', 0, 3)).toBe(2)
    expect(radioTarget('a', 0, 3)).toBeNull()
    expect(radioTarget('ArrowRight', 0, 0)).toBeNull()
  })
  it('only the checked radio is in the tab order', () => {
    expect(tabbableRadio([false, true, false])).toBe(1)
    expect(tabbableRadio([false, false])).toBe(0)
  })
  it('listbox arrows move the highlight without wrapping', () => {
    expect(listTarget('ArrowDown', -1, 3)).toBe(0)
    expect(listTarget('ArrowDown', 2, 3)).toBe(2)
    expect(listTarget('ArrowUp', 0, 3)).toBe(0)
    expect(listTarget('ArrowUp', 2, 3)).toBe(1)
    expect(listTarget('End', 0, 3)).toBe(2)
    expect(listTarget('Enter', 0, 3)).toBeNull()
  })
})

// ---- R7 ----

describe('R7 optional number box', () => {
  it('accepts empty (the default) and numbers above 0; everything else is named', () => {
    expect(parseOptionalNumber('')).toBeNull()
    expect(parseOptionalNumber(' 2.5 ')).toBe(2.5)
    for (const bad of ['abc', '0', '-1']) {
      expect(parseOptionalNumber(bad)).toBeUndefined()
      expect(optionalNumberError(bad)).toBe(OPTIONAL_NUMBER_HINT)
    }
    expect(OPTIONAL_NUMBER_HINT).toBe('Use a number above 0, or leave it empty.')
    expect(optionalNumberError('')).toBeNull()
  })
})

// ---- R8 ----

describe('R8 ticks survive a new check', () => {
  it('keeps the ticks whose warning is still there', () => {
    const issues = [
      { level: 'confirm', code: 'a' },
      { level: 'confirm', code: 'b' },
      { level: 'block', code: 'c' }
    ]
    expect([...keepTicks(new Set(['a', 'c', 'gone']), issues)]).toEqual(['a'])
    expect(keepTicks(new Set(), issues).size).toBe(0)
  })
})

// ---- R9 ----

describe('R9 typed values are kept', () => {
  const base = { axisKey: 'ratio', models: [] as string[], from: 0, to: 1, steps: 3 }
  it('tells generated lists from typed ones', () => {
    expect(generatedValuesText(base)).toBe('0, 0.5, 1')
    expect(valuesAreGenerated({ ...base, valuesText: '0, 0.5, 1' })).toBe(true)
    expect(valuesAreGenerated({ ...base, valuesText: '0, 0.3, 1' })).toBe(false)
    expect(valuesAreGenerated({ ...base, axisKey: 'modelFile', models: ['a', 'b'], valuesText: '0, 1' })).toBe(true)
  })
  it('the range rewrites an untouched list but leaves the user\'s own values', async () => {
    const { useGrid } = await freshStores()
    useGrid.setState({ axisKey: 'ratio', from: 0, to: 1, steps: 3, valuesText: '0, 0.5, 1' })
    useGrid.getState().setRange({ to: 2 })
    expect(useGrid.getState().valuesText).toBe('0, 1, 2')
    useGrid.getState().setValuesText('0, 0.3, 1')
    useGrid.getState().setRange({ to: 5 })
    expect(useGrid.getState().valuesText).toBe('0, 0.3, 1')
    expect(useGrid.getState().to).toBe(5)
    useGrid.getState().fillFromRange()
    expect(useGrid.getState().valuesText).toBe(generatedValuesText(useGrid.getState()))
  })
})

// ---- R12 ----

describe('R12 image fetching', () => {
  const job = (id: string, files: Array<string | null>, status: GridJob['cells'][number]['status'] = 'done'): GridJob =>
    ({
      id,
      status: 'done',
      createdAt: 1,
      finishedAt: 2,
      cells: files.map((file, i) => ({ col: i, row: 0, status: file ? status : 'pending', file, error: null, seconds: null }))
    }) as unknown as GridJob

  it('the limiter runs at most N at once and hands slots on', async () => {
    const lim = new Limiter(2)
    const order: number[] = []
    const run = async (n: number): Promise<void> => {
      await lim.acquire()
      order.push(n)
    }
    void run(1)
    void run(2)
    void run(3)
    await flush()
    expect(order).toEqual([1, 2])
    lim.release()
    await flush()
    expect(order).toEqual([1, 2, 3])
    expect(IMAGE_FETCH_LIMIT).toBe(4)
  })

  it('finds the cells whose image marks no longer apply', () => {
    const before = job('g', ['a.png', null])
    const after = job('g', ['a.png', 'b.png'])
    expect(changedImageKeys(before, after)).toEqual([imageKey('g', 'b.png')])
    expect(changedImageKeys(undefined, after)).toEqual([])
    expect(changedImageKeys(after, after)).toEqual([])
  })

  it('asks for at most four images at once, and not again after a failure until Retry images', async () => {
    const { useGrid } = await freshStores()
    const files = ['1', '2', '3', '4', '5', '6'].map((n) => `${n}.png`)
    useGrid.setState({ grids: [job('g1', files)] })
    let active = 0
    let peak = 0
    const calls: string[] = []
    const release: Array<() => void> = []
    invoke.mockImplementation(
      (ch: string, _id: string, file: string) =>
        new Promise((resolve, reject) => {
          if (ch !== 'grid:image') return resolve(undefined)
          calls.push(file)
          active++
          peak = Math.max(peak, active)
          release.push(() => {
            active--
            if (file === '1.png') reject(new Error('gone'))
            else resolve(`data:${file}`)
          })
        })
    )
    for (const f of files) void useGrid.getState().ensureImage('g1', f)
    await flush()
    expect(calls).toHaveLength(4)
    while (release.length) {
      release.shift()?.()
      await flush()
    }
    expect(peak).toBeLessThanOrEqual(4)
    expect(Object.keys(useGrid.getState().images)).toHaveLength(5)
    expect(hasFailedImages(useGrid.getState().failedImages, 'g1')).toBe(true)
    // A new render asks again: the failed one is not requested.
    const before = calls.length
    await useGrid.getState().ensureImage('g1', '1.png')
    expect(calls.length).toBe(before)
    invoke.mockImplementation(async () => 'data:retry')
    useGrid.getState().retryImages('g1')
    await flush()
    expect(useGrid.getState().images[imageKey('g1', '1.png')]).toBe('data:retry')
    expect(hasFailedImages(useGrid.getState().failedImages, 'g1')).toBe(false)
  })

  it('exports (fetchImageNow) share the four-at-a-time limit with the cells (Codex review)', async () => {
    const { useGrid } = await freshStores()
    const files = ['1', '2', '3', '4', '5', '6', '7'].map((n) => `${n}.png`)
    useGrid.setState({ grids: [job('g1', files)] })
    let active = 0
    let peak = 0
    const release: Array<() => void> = []
    invoke.mockImplementation(
      (ch: string, _id: string, file: string) =>
        new Promise((resolve) => {
          if (ch !== 'grid:image') return resolve(undefined)
          active++
          peak = Math.max(peak, active)
          release.push(() => {
            active--
            resolve(`data:${file}`)
          })
        })
    )
    void useGrid.getState().ensureImage('g1', '1.png')
    const all = Promise.all(files.slice(1).map((f) => useGrid.getState().fetchImageNow('g1', f)))
    await flush()
    expect(active).toBe(4)
    while (release.length) {
      release.shift()?.()
      await flush()
    }
    expect(await all).toEqual([true, true, true, true, true, true])
    expect(peak).toBe(4)
  })

  it('a deleted grid does not come back into the cache through fetchImageNow', async () => {
    const { useGrid } = await freshStores()
    useGrid.setState({ grids: [job('g1', ['a.png'])] })
    let finish: (v: string) => void = () => undefined
    invoke.mockImplementation(() => new Promise<string>((r) => (finish = r)))
    const pending = useGrid.getState().fetchImageNow('g1', 'a.png')
    await flush() // its turn at the fetch limit comes first
    useGrid.setState({ grids: [] })
    finish('data:x')
    expect(await pending).toBe(false)
    expect(useGrid.getState().images).toEqual({})
    expect(await useGrid.getState().fetchImageNow('gone', 'a.png')).toBe(false)
  })
})

// ---- R13 ----

describe('R13 cancel', () => {
  it('the store tells whether the main process answered', async () => {
    const { useMerge } = await freshStores()
    invoke.mockResolvedValueOnce({ id: 'j', status: 'running', createdAt: 1, output: null })
    expect(await useMerge.getState().cancel('j')).toBe(true)
    invoke.mockRejectedValueOnce(new Error('no'))
    expect(await useMerge.getState().cancel('j')).toBe(false)
    expect(toast.error).toHaveBeenCalledWith('no')
  })
})

// ---- R14 ----

describe('R14 keys', () => {
  it('names the keys an import set, never values', () => {
    expect(newlySetKeys({ HF_TOKEN: true }, { HF_TOKEN: true, VAST_API_KEY: true, CIVITAI_TOKEN: false })).toEqual(['VAST_API_KEY'])
    expect(importEnvMessage(['VAST_API_KEY', 'HF_TOKEN'])).toBe('Imported: Vast.ai API key, Hugging Face token.')
    expect(importEnvMessage([])).toContain('No new key')
  })
  it('the store says which keys were imported', async () => {
    const { useKeys } = await freshStores()
    useKeys.setState({ status: { set: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null } } })
    invoke.mockResolvedValue({ set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: true }, from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: 'app' } })
    await useKeys.getState().importEnv()
    expect(toast.info).toHaveBeenCalledWith('Imported: Vast.ai API key, Civitai token.')
  })
  it('an import over a key that the environment or the PC already gave is reported as stored', async () => {
    const { useKeys } = await freshStores()
    useKeys.setState({ status: { set: { VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: 'env', HF_TOKEN: 'pc', CIVITAI_TOKEN: null } } })
    invoke.mockResolvedValue({ set: { VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false }, from: { VAST_API_KEY: 'app', HF_TOKEN: 'app', CIVITAI_TOKEN: null } })
    await useKeys.getState().importEnv()
    expect(toast.info).toHaveBeenLastCalledWith('Imported: Vast.ai API key, Hugging Face token.')
  })
  it('the typed key is dropped after a save attempt, whether it worked or not', () => {
    const src = read('components/settings/CloudKeysCard.tsx')
    expect(src).not.toContain("if (ok) setValue('')")
    expect(src).toMatch(/void save\(name, next\)\.then\(\(\) => \{\s*setSaving\(false\)\s*setValue\(''\)/)
  })
  it('Clear asks first', () => {
    const src = read('components/settings/CloudKeysCard.tsx')
    expect(src).toContain('You will need to enter it again.')
    expect(src).not.toMatch(/onClick=\{\(\) => \{\s*setValue\(''\)\s*void save\(name, ''\)/)
  })
})

// ---- R17 ----

describe('R17 compare zoom', () => {
  it('the wheel only zooms with Ctrl or when already zoomed in', () => {
    expect(wheelZooms(1, false)).toBe(false)
    expect(wheelZooms(1, true)).toBe(true)
    expect(wheelZooms(2, false)).toBe(true)
  })
  it('plus, minus and 0 zoom from the keyboard', () => {
    const v = { scale: 1, x: 0, y: 0 }
    const zoomed = zoomKey(v, '+')
    expect(zoomed && zoomed.scale).toBeGreaterThan(1)
    expect(zoomKey(zoomed ?? v, '0')).toEqual({ scale: 1, x: 0, y: 0 })
    expect(zoomKey(v, '-')?.scale).toBe(1)
    expect(zoomKey(v, 'a')).toBeNull()
  })
})

// ---- R18 ----

describe('R18 row keys', () => {
  it('an edited row keeps its key, a moved row takes it along, a new row gets its own', () => {
    const a = { n: 'a' }
    const b = { n: 'b' }
    const before = [a, b]
    const ka = rowKey(a)
    const kb = rowKey(b)
    const edited = [{ ...a, n: 'a2' }, b]
    carryRowKeys(before, edited)
    expect(rowKey(edited[0])).toBe(ka)
    expect(rowKey(edited[1])).toBe(kb)
    const moved = [b, a]
    carryRowKeys(before, moved)
    expect(moved.map(rowKey)).toEqual([kb, ka])
    const added = [a, b, { n: 'c' }]
    carryRowKeys(before, added)
    expect(new Set(added.map(rowKey)).size).toBe(3)
    const removed = [b]
    carryRowKeys(before, removed)
    expect(rowKey(removed[0])).toBe(kb)
  })
  it('the merge store keeps the key of an LoRA across edits and moves it with a Move', async () => {
    const { useMerge } = await freshStores()
    // Loaded after freshStores so it is the copy the store uses.
    const keys = await import('../src/renderer/src/lib/rowKeys')
    const lib = await import('../src/renderer/src/lib/merge')
    useMerge.getState().patchLoras(lib.addLora)
    useMerge.getState().patchLoras(lib.addLora)
    const [x, y] = useMerge.getState().recipe.loras
    const kx = keys.rowKey(x)
    const ky = keys.rowKey(y)
    useMerge.getState().patchLoras((l: LoraEntry[]) => lib.setLora(l, 0, { name: 'one' }))
    expect(keys.rowKey(useMerge.getState().recipe.loras[0])).toBe(kx)
    useMerge.getState().patchLoras((l: LoraEntry[]) => lib.moveLora(l, 0, 1))
    expect(useMerge.getState().recipe.loras.map(keys.rowKey)).toEqual([ky, kx])
    // The saved recipe has no key in it.
    expect(JSON.stringify(useMerge.getState().recipe.loras)).not.toContain('row-')
  })
})
