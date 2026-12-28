/// <reference lib="dom" />
// Basalt models in the window with its components mounted: what a reset of the load settings puts into the form, the context
// a practice run gives each task at once, and what the table of a comparison says about its columns.
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SETTINGS } from '@shared/defaults'
import type { BatchTarget } from '@shared/remote'
import type { LoadConfig, ModelEntry } from '@shared/types'
import { miniDom, type MiniNode } from './helpers/miniDom'

type Props = Record<string, any>
const h = vi.hoisted(() => ({ calls: [] as [string, ...unknown[]][], answers: {} as Record<string, (...args: any[]) => unknown> }))

// The small DOM of these tests has no portals, so the Radix parts are drawn in place, and a tooltip's text beside its button.
const plain = (tag: string) => ({ children }: Props): ReactNode => createElement(tag, {}, children)
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({ Root: (p: Props) => (p.open ? createElement(Fragment, null, p.children) : null), Portal: passed, Overlay: () => null, Content: plain('section'), Title: plain('h2'), Description: plain('p'), Close: () => null }))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: passed, Content: plain('i'), Provider: passed, Arrow: () => null }))
vi.mock('@radix-ui/react-dropdown-menu', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Item: () => null, Separator: () => null }))
vi.mock('@radix-ui/react-collapsible', () => ({ Root: plain('div'), Trigger: plain('div'), Content: plain('div') }))
vi.mock('@radix-ui/react-switch', () => ({ Root: () => null, Thumb: () => null }))
vi.mock('@radix-ui/react-slider', () => ({ Root: () => null, Track: () => null, Range: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), message: vi.fn(), warning: vi.fn() }) }))

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  setTimeout,
  clearTimeout,
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      h.calls.push([channel, ...args])
      return h.answers[channel]?.(...args) ?? null
    },
    on: () => () => undefined
  }
})

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async (path: string): Promise<Record<string, any>> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as Record<string, any>
const called = (channel: string): unknown[][] => h.calls.filter((c) => c[0] === channel).map((c) => c.slice(1))

const PACK = 'b/pack.basalt'
const FILE = 'l/model.gguf'
const model = (id: string, over: Partial<ModelEntry> = {}): ModelEntry => ({
  id,
  name: id.split('/')[1],
  folder: '',
  path: id,
  files: [id],
  sizeBytes: 2e10,
  modifiedAt: 1,
  info: { architecture: 'qwen4exp', contextLength: 1048576, hasChatTemplate: true },
  ...over
})
const MODELS = [model(PACK, { engine: 'basalt', basalt: { expertBytes: 18e9, visionBytes: 0, drafterBytes: 0, drafters: [], vision: false, parts: 1 } }), model(FILE)]

let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
const press = (n: MiniNode): Promise<void> => act(async () => n.click())
const propsOf = (n: MiniNode): Props => (n as unknown as Props)[Object.keys(n).find((k) => k.startsWith('__reactProps$'))!]
/** The first button whose text starts with this. */
const button = (text: string): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim().startsWith(text))[0]
const APP_ARGS = '--no-warmup --no-mmap'

beforeEach(async () => {
  vi.resetModules()
  h.calls.length = 0
  h.answers = { 'discover:updates': () => ({ models: [], skipped: 0, checkedAt: null, running: false }) }
  box = miniDom()
  // The load window scrolls to the chosen model's row.
  Object.assign(document, { getElementById: () => null })
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useModels } = await import('../src/renderer/src/stores/models')
  useApp.setState({ settings: { ...structuredClone(DEFAULT_SETTINGS), defaultLoadConfig: { ...DEFAULT_LOAD_CONFIG, contextLength: 16384, extraArgs: APP_ARGS } } })
  useModels.setState({ models: MODELS, scanned: true })
})
afterEach(() => act(async () => root.unmount()))

describe('load settings of a Basalt pack and the extra llama-server arguments of the app', () => {
  /** The main process with settings saved for each model; it leaves the app's extra arguments out for a pack, as SettingsStore does. */
  const answerAsMain = (): void => {
    const saved: Record<string, LoadConfig | null> = {}
    for (const id of [PACK, FILE]) saved[id] = { ...DEFAULT_LOAD_CONFIG, contextLength: 4096 }
    h.answers['models:setDefaults'] = (id: string, config: LoadConfig | null) => void (saved[id] = config)
    h.answers['models:getDefaults'] = (id: string) =>
      saved[id] ? { config: saved[id], custom: true } : { config: { ...DEFAULT_LOAD_CONFIG, contextLength: 16384, extraArgs: id === PACK ? '' : APP_ARGS }, custom: false }
  }
  const failReading = (): void => {
    h.answers['models:getDefaults'] = () => {
      throw new Error('disk full')
    }
  }
  const openPicker = async (id: string): Promise<void> => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    useApp.getState().openPicker(id)
    await show(createElement((await load('components/models/ModelPicker.tsx')).ModelPicker))
  }
  /** What the load window loads the model with. */
  const loadedWith = async (): Promise<LoadConfig> => {
    await press(button('Load model'))
    return called('instances:load')[0][1] as LoadConfig
  }
  const openDetails = async (id: string): Promise<void> => {
    await show(createElement((await load('pages/ModelsPage.tsx')).ModelsPage))
    await press(box.all((n) => n.nodeName === 'TR' && n.textContent.includes(id.split('/')[1]))[0])
  }
  /** What the details panel saves as the model's own settings. */
  const savedAs = async (): Promise<LoadConfig> => {
    await press(button('Save as default'))
    return called('models:setDefaults').at(-1)![1] as LoadConfig
  }

  it('are not in the load window after a reset', async () => {
    answerAsMain()
    await openPicker(PACK)
    await press(button('Reset'))
    expect(called('models:setDefaults')).toEqual([[PACK, null]])
    expect(button('Reset')).toBeUndefined()
    expect(await loadedWith()).toEqual({ ...DEFAULT_LOAD_CONFIG, contextLength: 16384, extraArgs: '' })
  })

  it('are not in the details panel after a reset', async () => {
    answerAsMain()
    await openDetails(PACK)
    await press(button('Reset'))
    expect(called('models:setDefaults')).toEqual([[PACK, null]])
    expect(button('Reset')).toBeUndefined()
    expect(await savedAs()).toEqual({ ...DEFAULT_LOAD_CONFIG, contextLength: 16384, extraArgs: '' })
  })

  it('are in neither when the saved settings cannot be read', async () => {
    failReading()
    await openPicker(PACK)
    expect(await loadedWith()).toMatchObject({ contextLength: 16384, extraArgs: '' })
    await openDetails(PACK)
    expect(await savedAs()).toMatchObject({ contextLength: 16384, extraArgs: '' })
  })

  it('are not what a benchmark or a comparison falls back to either', async () => {
    failReading()
    const { savedLoadConfig } = await load('lib/loadDefaults.ts')
    expect(await savedLoadConfig(PACK)).toMatchObject({ contextLength: 16384, extraArgs: '' })
    expect(await savedLoadConfig(FILE)).toMatchObject({ contextLength: 16384, extraArgs: APP_ARGS })
  })

  it('stay for a llama.cpp model', async () => {
    answerAsMain()
    await openPicker(FILE)
    await press(button('Reset'))
    expect(await loadedWith()).toMatchObject({ contextLength: 16384, extraArgs: APP_ARGS })
    h.calls.length = 0
    failReading()
    await openDetails(FILE)
    expect(await savedAs()).toMatchObject({ contextLength: 16384, extraArgs: APP_ARGS })
  })
})

describe('the context of the tasks of a practice run', () => {
  /** The target the form gives for a model saved with 131,072 tokens and this many tasks at once, and its text. */
  const targetOf = async (id: string, tasks: number): Promise<{ target: BatchTarget; text: string }> => {
    h.answers['models:getDefaults'] = () => ({ config: { ...DEFAULT_LOAD_CONFIG, contextLength: 131072 }, custom: true })
    const { useTargetState } = await load('components/remote/TargetPicker.tsx')
    let target: BatchTarget | undefined
    const Form = (): ReactNode => {
      const state = useTargetState(id) as { target: BatchTarget; view: ReactNode }
      target = state.target
      return state.view
    }
    await show(createElement(Form as ComponentType))
    // The first number of the form: tasks at once.
    const field = (): Props => {
      const input = box.all((n) => n.nodeName === 'INPUT').find((n) => propsOf(n).type === 'number')!
      return propsOf(input)
    }
    await act(async () => field().onChange({ target: { value: String(tasks) } }))
    await act(async () => field().onBlur({ target: { value: String(tasks) } }))
    return { target: target!, text: box.textContent }
  }

  it('is the whole saved context for each task with Basalt', async () => {
    const { target, text } = await targetOf(PACK, 4)
    expect(target).toEqual({ hosts: [{ kind: 'local' }], sessionsPerHost: 4, contextPerSession: 131072, stopRentalsAfter: false })
    expect(text).toContain("saved in this model's default load settings.")
    expect(text).not.toContain('shared out')
    expect(text).not.toContain('is little for reverse engineering')
  })

  it('does not lower the number of tasks when each has the whole context', async () => {
    const { targetFor } = await load('lib/remote.ts')
    const rental = [{ kind: 'vast', rentalId: 1 }]
    expect(targetFor(rental, undefined, 86016, 1, true)).toMatchObject({ sessionsPerHost: 4, contextPerSession: 86016 })
    expect(targetFor(rental, undefined, 86016)).toMatchObject({ sessionsPerHost: 1, contextPerSession: 86016 })
  })

  it('is the model’s own for one task with either engine', async () => {
    for (const id of [PACK, FILE]) expect((await targetOf(id, 1)).target).toMatchObject({ sessionsPerHost: 1, contextPerSession: null })
  })

  it('is a share of it with llama.cpp', async () => {
    const { target, text } = await targetOf(FILE, 4)
    expect(target).toMatchObject({ sessionsPerHost: 4, contextPerSession: 32768 })
    expect(text).toContain('load settings, shared out over the tasks at once.')
    expect(text).toContain('32,768 tokens per task is little for reverse engineering')
  })
})

describe('the table of a comparison', () => {
  it('explains the context and a skipped model for both engines', async () => {
    const { BenchCompareTable } = await load('components/models/BenchCompare.tsx')
    const run = (engine?: 'basalt') => ({
      id: engine ?? 'llama', modelId: engine ? PACK : FILE, modelName: 'M', engine, label: '', startedAt: 1, status: 'done', base: DEFAULT_LOAD_CONFIG, axes: [],
      prompt: { promptTokens: 512, genTokens: 64, repeats: 1 }, skipLikelyOom: false, results: [{ combo: {}, status: 'skipped' }]
    })
    const rows = [{ modelId: PACK, run: run('basalt'), best: null }, { modelId: FILE, run: run(), best: null }]
    await show(createElement(BenchCompareTable as ComponentType<Props>, { rows, seriesId: 's', active: null, nameOf: (id: string) => id }))
    expect(box.textContent).toContain('With llama.cpp this is the loaded context divided by the model’s Parallel slots; with Basalt each request can use all of it.')
    expect(box.textContent.match(/or the engine left out a setting/g)).toHaveLength(2)
    expect(box.textContent).not.toContain('llama.cpp build')
  })
})
