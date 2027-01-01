/// <reference lib="dom" />
// Basalt models in the window: what the load form, the memory estimate, the lists and the dialogs show for a .basalt pack,
// and that a llama.cpp model sees none of it.
import { act, createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { adapterChoices } from '@shared/adapters'
import { BASALT_SAMPLERS, type BasaltStatus } from '@shared/basalt'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING, DEFAULT_SETTINGS } from '@shared/defaults'
import type { AdapterEntry, BasaltEstimate, BasaltLoad, BasaltPack, GgufInfo, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import { basaltCards, gpusOf, hasDrafter, kvLabel, mainCard, noPlanText, oneRequestOnly, packRows, planNotes, visionModesOf, withHelper, withMainCard } from '../src/renderer/src/lib/basaltModels'
import { noDryText, NOT_SUPPORTED, onBasalt, supportsOf } from '../src/renderer/src/lib/cloud'
import { matchesSearch, valuesOf } from '../src/renderer/src/lib/modelFilters'
import { gpuHint, sameGpuWarning } from '../src/renderer/src/lib/remote'
import { miniDom } from './helpers/miniDom'

interface NumberProps { value: number | null; placeholder?: string; min?: number; max?: number; disabled?: boolean; onChange: (v: number | null) => void }
interface SelectProps { value: string | number; children: ReactNode; onChange: (e: { target: { value: string } }) => void }
interface ButtonProps { children?: ReactNode; onClick?: () => void }
interface MenuProps { items: ('sep' | { label: string })[] }
const h = vi.hoisted(() => ({
  app: {} as Record<string, unknown>,
  models: {} as Record<string, unknown>,
  basalt: { status: null, load: async () => undefined } as { status: unknown; load: () => Promise<void> },
  numbers: [] as unknown[],
  selects: [] as unknown[],
  menus: [] as unknown[],
  buttons: [] as unknown[]
}))
const storeOf = (state: () => object) => Object.assign((pick: (s: unknown) => unknown) => pick(state()), { getState: state, setState: (patch: object) => Object.assign(state(), patch), subscribe: () => () => undefined })
vi.mock('../src/renderer/src/stores/app', async (original) => ({ ...(await original<object>()), useApp: storeOf(() => h.app) }))
vi.mock('../src/renderer/src/stores/models', async (original) => ({ ...(await original<object>()), useModels: storeOf(() => h.models) }))
vi.mock('../src/renderer/src/stores/basalt', () => ({ useBasalt: storeOf(() => h.basalt) }))
// Closed sections and dialogs draw nothing on the server, so here they are always open and in place.
vi.mock('@radix-ui/react-collapsible', async () => {
  const { createElement: el } = await import('react')
  const pass = (p: { children?: ReactNode }): ReactNode => el('div', null, p.children)
  return { Root: pass, Trigger: pass, Content: pass }
})
vi.mock('@radix-ui/react-dialog', async () => {
  const { createElement: el } = await import('react')
  const pass = (p: { children?: ReactNode }): ReactNode => el('div', null, p.children)
  return { Root: (p: { open?: boolean; children?: ReactNode }): ReactNode => (p.open ? el('div', null, p.children) : null), Portal: pass, Overlay: () => null, Content: pass, Title: pass, Description: pass, Close: pass }
})
// Keeps the props of the fields and menus, so a test can use one as a person would.
vi.mock('../src/renderer/src/components/ui', async (original) => {
  const ui = await original<Record<string, unknown> & { NumberInput: ComponentType<NumberProps>; Select: ComponentType<SelectProps>; Button: ComponentType<ButtonProps> }>()
  return {
    ...ui,
    NumberInput: (p: NumberProps) => (h.numbers.push(p), createElement(ui.NumberInput, p)),
    Select: (p: SelectProps) => (h.selects.push(p), createElement(ui.Select, p)),
    Button: (p: ButtonProps) => (h.buttons.push(p), createElement(ui.Button, p)),
    DropdownMenu: (p: MenuProps) => (h.menus.push(p), null)
  }
})
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), addEventListener: () => undefined, rulz: { invoke: async () => null, on: () => () => undefined } })

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as T
/** The markup of a component, without the entities that quotes become. */
async function draw(path: string, name: string, props: object = {}): Promise<string> {
  const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('components/ui.tsx')
  const component = (await load<Record<string, ComponentType>>(path))[name]
  return renderToStaticMarkup(createElement(TooltipProvider, null, createElement(component, props))).replace(/&#x27;/g, "'").replace(/&quot;/g, '"')
}
const textOf = (html: string): string => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')

const GB = 1024 ** 3
const TI5060 = { index: 0, name: 'NVIDIA GeForce RTX 5060 Ti' }
const TI4060 = { index: 1, name: 'NVIDIA GeForce RTX 4060 Ti' }
const SEEN_5060 = { ...TI5060, arch: '12.0', vramMiB: 16311, main: true }
const SEEN_4060 = { ...TI4060, arch: '8.9', vramMiB: 16380, main: false }

const pack = (over: Partial<BasaltPack> = {}): BasaltPack => ({ expertBytes: 30 * GB, visionBytes: 0, drafterBytes: 0, drafters: [], vision: false, parts: 1, ...over })
const entry = (id: string, over: Partial<ModelEntry> = {}, arch = 'llama'): ModelEntry => ({
  id,
  name: id.replace(/\.\w+$/, ''),
  folder: '',
  path: id,
  files: [id],
  sizeBytes: 40 * GB,
  info: { architecture: arch, contextLength: 262144, hasChatTemplate: false } as GgufInfo,
  modifiedAt: 1,
  ...over
})
const basaltModel = (arch = 'qwen4exp', over: Partial<BasaltPack> = {}): ModelEntry => entry('qwen.basalt', { engine: 'basalt', basalt: pack(over) }, arch)
const llamaModel = entry('small.gguf')
const instanceOf = (m: ModelEntry, over: Partial<LoadedInstance> = {}): LoadedInstance => ({
  instanceId: `i-${m.id}`,
  modelId: m.id,
  modelName: m.name,
  port: 9000,
  pid: 1,
  status: 'ready',
  progress: 1,
  stage: '',
  config: DEFAULT_LOAD_CONFIG,
  startedAt: 1,
  contextLength: 8192,
  hasVision: false,
  estimate: null,
  adapters: [],
  ...(m.engine ? { engine: m.engine } : {}),
  ...over
})
const status = (over: Partial<BasaltStatus> = {}): BasaltStatus => ({
  seq: 1,
  source: 'app',
  folder: 'basalt',
  version: '0.11.0',
  ready: true,
  problem: null,
  checks: [],
  gpus: [SEEN_5060, SEEN_4060],
  python: true,
  cublas: true,
  latest: null,
  updateAvailable: false,
  busy: null,
  outcome: null,
  ...over
})
const estimate = (over: Partial<MemoryEstimate> = {}, basalt: Partial<BasaltEstimate> | null = {}): MemoryEstimate => ({
  weightsBytes: 40 * GB,
  kvBytes: GB,
  overheadBytes: GB,
  gpuBytes: 14 * GB,
  totalBytes: 42 * GB,
  contextLength: 8192,
  freeVramBytes: 15 * GB,
  freeRamBytes: 60 * GB,
  verdict: 'partial',
  perGpu: [],
  cpuExpertBytes: 20 * GB,
  adapterBytes: 0,
  ...over,
  ...(basalt ? { basalt: { source: 'plan', kv: 'int8', expertBytes: 30 * GB, expertGpuBytes: 10 * GB, maxContext: 131072, ...basalt } } : {})
})
const adapter = (id: string, architecture: string): AdapterEntry => ({ id, name: id, path: id, sizeBytes: 1, architecture }) as AdapterEntry

const setModels = (list: ModelEntry[], instances: LoadedInstance[] = [], activeModelId: string | null = null): void => {
  h.models = {
    models: list,
    instances,
    activeModelId,
    adapters: [],
    labels: {},
    modeDefaults: {},
    moeBusy: [],
    scanned: true,
    hardware: { gpus: [TI5060, TI4060].map((g) => ({ ...g, utilPct: 0, memUsedMiB: 0, memTotalMiB: 16384 })), ramUsedBytes: 0, ramTotalBytes: GB }
  }
}

beforeEach(() => {
  h.numbers.length = h.selects.length = h.menus.length = h.buttons.length = 0
  h.app = { settings: DEFAULT_SETTINGS, updateSettings: async () => undefined, engine: null, info: null, page: 'models', theme: 'dark', pickerOpen: false, pickerModelId: null, pageTarget: null, closePicker: vi.fn(), setPage: vi.fn() }
  h.basalt = { status: status(), load: async () => undefined }
  setModels([basaltModel(), llamaModel])
})

describe('the cards a Basalt model can use', () => {
  it('goes by the name until Basalt has looked, and by what Basalt says after that', () => {
    expect(basaltCards([TI5060, TI4060], null).map((c) => [c.main, c.helper, !!c.note])).toEqual([
      [true, true, false],
      [false, false, true]
    ])
    // Basalt's word counts more than the name.
    const said = basaltCards([TI5060, TI4060], { source: 'app', gpus: [{ ...SEEN_5060, main: false }, SEEN_4060] })
    expect(said.map((c) => c.main)).toEqual([false, false])
    // Before the hardware is read, Basalt's own list is there.
    expect(basaltCards([], status()).map((c) => c.index)).toEqual([0, 1])
  })

  it('offers an older card as a helper only with a Basalt of your own, and says what it must be built with', () => {
    expect(basaltCards([TI5060, TI4060], status())[1]).toMatchObject({ helper: false, note: 'Basalt needs an RTX 50-series card' })
    expect(basaltCards([TI5060, TI4060], status({ source: 'own' }))[1]).toMatchObject({ main: false, helper: true, note: 'Only with a Basalt built with PEER_ADA=ON' })
  })

  it('takes the first card that can run it, which need not be GPU 0', () => {
    const swapped = basaltCards([{ ...TI4060, index: 0 }, { ...TI5060, index: 1 }], null)
    expect(mainCard(swapped, null)?.index).toBe(1)
    expect(mainCard(swapped, 0)?.index).toBe(0)
    expect(mainCard(swapped.slice(0, 1), null)).toBeUndefined()
  })

  it('never lets a card help itself, and keeps the other settings', () => {
    const b: BasaltLoad = { ...DEFAULT_LOAD_CONFIG.basalt, moreGpus: [0, 1], kv: 'nvfp4' }
    const cards = basaltCards([TI5060, { ...TI5060, index: 1 }], null)
    expect(withMainCard(b, cards, 1)).toEqual({ ...b, gpu: 1, moreGpus: [0] })
    expect(withMainCard(b, cards, null)).toEqual({ ...b, gpu: null, moreGpus: [1] })
    expect(withHelper({ ...b, moreGpus: [2] }, 0, true)).toEqual({ ...b, moreGpus: [0, 2] })
    expect(withHelper(b, 0, false)).toEqual({ ...b, moreGpus: [1] })
  })

  it('compares with the GPUs of a llama.cpp model', () => {
    const cards = basaltCards([TI5060, TI4060], null)
    const b = DEFAULT_LOAD_CONFIG.basalt
    expect(gpuHint(gpusOf(b, cards))).toBe('GPU 0')
    expect(gpuHint(gpusOf({ ...b, moreGpus: [1] }, cards))).toBe('all GPUs')
    expect(gpusOf(b, basaltCards([TI4060], null))).toBeNull()
    const single = (mainGpu: number): Pick<LoadConfig, 'splitMode' | 'mainGpu'> => ({ splitMode: 'single', mainGpu })
    expect(sameGpuWarning([{ name: 'Pack', cfg: gpusOf(b, cards) }, { name: 'File', cfg: single(0) }])).toContain('GPU 0')
    expect(sameGpuWarning([{ name: 'Pack', cfg: gpusOf(b, cards) }, { name: 'File', cfg: single(1) }])).toBeNull()
  })
})

describe('what a Basalt model takes, in words', () => {
  it('names the KV formats and compares int8 with fp16 only where the model has fp16', () => {
    expect(kvLabel('int8', 'qwen4exp')).toBe('int8: 8-bit, about half of fp16')
    expect(kvLabel('int8', 'mistral5')).toBe('int8: 8-bit')
    expect(kvLabel('new9', 'qwen4exp')).toBe('new9')
  })

  it('offers the CPU and a fixed place on the GPU for images only to the models whose encoder runs beside the engine', () => {
    expect(visionModesOf('qwen35moe')).toEqual(['dynamic', 'gpu', 'cpu', 'off'])
    expect(visionModesOf('gemma4')).toEqual(['dynamic', 'off'])
    expect(visionModesOf(undefined)).toEqual(['dynamic', 'off'])
  })

  it('knows the models that answer one request at a time, and a drafter that has no name here', () => {
    expect(['ernie55', 'glm5next', 'glm5-next', 'qwen4exp', undefined].map(oneRequestOnly)).toEqual([true, true, true, false, false])
    expect(hasDrafter(pack())).toBe(false)
    expect(hasDrafter(pack({ drafterBytes: 5 }))).toBe(true)
    expect(hasDrafter(undefined)).toBe(false)
  })

  it('shows what the pack holds, and never a missing chat template', () => {
    const rows = Object.fromEntries(packRows({ sizeBytes: 40 * GB, basalt: pack({ drafters: ['dmtp', 'mtp'], drafterBytes: GB, vision: true, visionBytes: 0, parts: 3 }) }))
    expect(rows).toMatchObject({ 'Pack size': '40.0 GB', 'Expert weights': '30.0 GB', Drafters: 'DMTP, MTP (1.0 GB)', Images: 'Vision encoder included', Files: '3 parts' })
    expect(rows['Chat template']).not.toMatch(/missing/i)
    const plain = Object.fromEntries(packRows({ sizeBytes: GB, basalt: pack({ expertBytes: 0 }) }))
    expect(plain).toMatchObject({ Images: 'Not in this pack', Drafters: undefined, Files: undefined, 'Expert weights': undefined })
    // A pack that could not be read says nothing about what it holds.
    expect(Object.fromEntries(packRows({ sizeBytes: GB })).Images).toBeUndefined()
  })
})

describe('sampling support', () => {
  it('has everything but DRY, with a reason that names Basalt', () => {
    const supports = supportsOf(basaltModel())
    expect(supports).toBe(BASALT_SAMPLERS)
    expect(Object.entries(supports!).filter(([, on]) => !on).map(([k]) => k)).toEqual(['dry'])
    expect(noDryText(supports)).toBe('Basalt has no DRY')
    expect(noDryText({ ...BASALT_SAMPLERS })).toBe(NOT_SUPPORTED)
    expect([onBasalt(supports), onBasalt(undefined), supportsOf(llamaModel), supportsOf(null)]).toEqual([true, false, undefined, undefined])
  })

  it('disables the DRY controls of the chat panel with that reason, and nothing else', async () => {
    const sampling = DEFAULT_SAMPLING
    const html = await draw('components/chat/InferencePanel.tsx', 'VarietyFields', { sampling, onChange: () => undefined, supports: BASALT_SAMPLERS })
    expect(html).toContain('Basalt has no DRY')
    expect(html).not.toContain(NOT_SUPPORTED)
    const off = (h.numbers as NumberProps[]).filter((n) => n.disabled).length
    expect(off).toBeGreaterThan(0)
    expect(off).toBeLessThan(h.numbers.length)
    h.numbers.length = 0
    expect(await draw('components/chat/InferencePanel.tsx', 'VarietyFields', { sampling, onChange: () => undefined })).not.toContain('Basalt')
    expect((h.numbers as NumberProps[]).some((n) => n.disabled)).toBe(false)
  })
})

describe('lists', () => {
  it('filters a pack that reads images under Vision, and finds packs by "basalt"', () => {
    expect(valuesOf(basaltModel('gemma4', { vision: true }), 'vision', {})).toEqual(['yes'])
    expect(valuesOf(basaltModel(), 'vision', {})).toEqual(['no'])
    expect(valuesOf(entry('a.gguf', { mmproj: { path: 'p', sizeBytes: 1 } }), 'vision', {})).toEqual(['yes'])
    expect([matchesSearch(basaltModel(), 'basalt', {}), matchesSearch(llamaModel, 'basalt', {})]).toEqual([true, false])
  })

  it('offers adapters only to the models Basalt can load them for, also under their name in .gguf files', () => {
    const all = [adapter('q', 'qwen4exp'), adapter('m', 'muse-glimmer'), adapter('g', 'gemma4')]
    expect(adapterChoices(basaltModel('qwen4exp'), all).map((a) => a.id)).toEqual(['q'])
    expect(adapterChoices(basaltModel('museglimmer'), all).map((a) => a.id)).toEqual(['m'])
    expect(adapterChoices(basaltModel('gemma4'), all)).toEqual([])
    expect(adapterChoices(entry('g.gguf', {}, 'gemma4'), all).map((a) => a.id)).toEqual(['g'])
    expect(adapterChoices(entry('m.gguf', {}, 'museglimmer'), all)).toEqual([])
  })

  it('marks the packs on the Models page, and quantizes only .gguf files', async () => {
    const html = await draw('pages/ModelsPage.tsx', 'ModelsPage')
    expect(html.match(/>Basalt</g)).toHaveLength(1)
    const labels = (h.menus as MenuProps[]).map((m) => m.items.map((i) => (i === 'sep' ? '' : i.label)))
    const withLoad = labels.filter((l) => l.some((x) => x.startsWith('Benchmark')))
    expect(withLoad).toHaveLength(2)
    expect(withLoad.filter((l) => l.some((x) => x.startsWith('Quantize')))).toHaveLength(1)
  })

  it('names both kinds of file when the folder has none', async () => {
    setModels([])
    expect(await draw('pages/ModelsPage.tsx', 'ModelsPage')).toContain('No .gguf or .basalt models found in this folder.')
  })

  it('leaves packs out of the models to quantize and to embed documents with', async () => {
    const options = (html: string): string[] => [...html.matchAll(/<option[^>]*>([^<]*)</g)].map((m) => m[1])
    for (const [path, name, props] of [
      ['components/models/QuantizeDialog.tsx', 'QuantizeDialog', { open: true, modelId: null, onClose: () => undefined }],
      ['components/settings/RagSection.tsx', 'RagSection', {}]
    ] as const) {
      const names = options(await draw(path, name, props)).join('|')
      expect(names, name).toContain('small')
      expect(names, name).not.toContain('qwen')
    }
  })

  it('marks a pack in the picker, and one that reads images', async () => {
    setModels([basaltModel('gemma4', { vision: true }), llamaModel])
    h.app = { ...h.app, pickerOpen: true }
    const html = await draw('components/models/ModelPicker.tsx', 'ModelPicker')
    expect(html.match(/>Basalt</g)).toHaveLength(1)
    expect(html.match(/aria-label="Takes images"/g)).toHaveLength(1)
  })

  it('says that chats with a Basalt model are not saved for fast resume, when there is such a model', async () => {
    const note = 'Chats with a Basalt model are not saved.'
    expect(await draw('components/settings/FastResumeSection.tsx', 'FastResumeSection')).toContain(note)
    setModels([llamaModel])
    expect(await draw('components/settings/FastResumeSection.tsx', 'FastResumeSection')).not.toContain(note)
  })

  it('marks a loaded Basalt model in the top bar and has no VRAM cache button for it', async () => {
    const cache = { state: 'active' as const, configuredMiB: 1024, reclaimedMiB: 0 }
    const pick = basaltModel()
    setModels([pick, llamaModel], [instanceOf(pick, { moeCache: cache }), instanceOf(llamaModel, { moeCache: cache })], llamaModel.id)
    const html = await draw('components/shell/TopBar.tsx', 'TopBar')
    expect(html.match(/aria-label="Runs on Basalt instead of llama.cpp"/g)).toHaveLength(1)
    expect(html.match(/Free VRAM \(1/g)).toHaveLength(1)
  })
})

describe('the load form of a Basalt model', () => {
  type Form = { model: ModelEntry | null; config?: LoadConfig; onChange?: (c: LoadConfig) => void; hideBasaltAdapters?: boolean }
  const form = ({ model, config = DEFAULT_LOAD_CONFIG, onChange = () => undefined, ...rest }: Form): Promise<string> =>
    draw('components/models/LoadSettingsForm.tsx', 'LoadSettingsForm', { model, config, onChange, ...rest })
  const selectWith = (option: string): SelectProps => {
    const found = (h.selects as SelectProps[]).find((s) => renderToStaticMarkup(createElement('select', null, s.children)).includes(`value="${option}"`))
    if (!found) throw new Error(`no select with ${option}`)
    return found
  }

  it('shows what Basalt uses and none of what only llama.cpp has', async () => {
    const text = textOf(await form({ model: basaltModel('qwen4exp', { drafters: ['dmtp', 'mtp'], drafterBytes: GB, vision: true }) }))
    for (const word of ['Context length', 'As long as fits', 'KV cache', 'Speculative decoding', 'Draft window', 'Reading images', 'Parallel requests', 'Reasoning effort', 'Adapters', 'Decensor', 'API server sampling', 'VRAM to leave free', 'RAM to leave free', 'Most RAM for experts', 'RAM for earlier chats', 'Seed', 'Extra Basalt arguments'])
      expect(text, word).toContain(word)
    for (const word of ['GPU offload', 'Flash attention', 'MoE', 'llama', 'DRY', 'emplate', 'mmap', 'hreads']) expect(text, word).not.toContain(word)
  })

  it('leaves out what the model or the pack does not have', async () => {
    const text = textOf(await form({ model: basaltModel('gemma4', { expertBytes: 0 }) }))
    for (const word of ['Speculative decoding', 'Draft window', 'Reading images', 'Adapters', 'Most RAM for experts']) expect(text, word).not.toContain(word)
    expect(textOf(await form({ model: basaltModel('something-new') }))).not.toContain('KV cache')
  })

  it('offers the decensor only where a refusal map can be made for the model', async () => {
    // Basalt applies a control vector to all four of these, but every map comes from llama.cpp, which has no mistral5.
    for (const arch of ['qwen4exp', 'museglimmer', 'deepseek41']) {
      expect(textOf(await form({ model: basaltModel(arch) })), arch).toContain('Decensor')
    }
    for (const arch of ['mistral5', 'gemma4']) {
      expect(textOf(await form({ model: basaltModel(arch) })), arch).not.toContain('Decensor')
    }
  })

  it('names the automatic KV format and the card that is used, and cannot choose a card that is too old', async () => {
    const html = await form({ model: basaltModel() })
    expect(html).toContain('Automatic (int8)')
    expect(html).toContain('Automatic (GPU0: NVIDIA GeForce RTX 5060 Ti)')
    expect(html).toMatch(/<option value="1" disabled="">GPU1: NVIDIA GeForce RTX 4060 Ti \(needs an RTX 50-series card\)/)
    // One card that can work and one that cannot: there is nothing to share.
    expect(html).not.toContain('More GPUs')
    expect(await form({ model: basaltModel('gemma4') })).toContain('Automatic (fp8)')
  })

  it('offers more GPUs when another card can help, and how they share the work once one is ticked', async () => {
    h.basalt = { ...h.basalt, status: status({ source: 'own' }) }
    const html = await form({ model: basaltModel() })
    expect(html).toContain('More GPUs')
    expect(html).toContain('PEER_ADA=ON')
    expect(html).not.toContain('How the GPUs share the work')
    expect(await form({ model: basaltModel(), config: { ...DEFAULT_LOAD_CONFIG, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, moreGpus: [1] } } })).toContain('How the GPUs share the work')
  })

  it('says so when no card of this PC can run it', async () => {
    h.basalt = { ...h.basalt, status: status({ gpus: [] }) }
    h.models = { ...h.models, hardware: { gpus: [TI4060] } }
    expect(await form({ model: basaltModel() })).toContain('No card in this PC can run this model')
  })

  it('writes its warnings in the colour that can be read in the light theme', async () => {
    /** The classes of the element that holds this text itself. */
    const classesOf = (html: string, words: string): string[] => (html.match(new RegExp(`class="([^"]*)"[^>]*>${words}`))?.[1] ?? '').split(' ')
    const onOld: LoadConfig = { ...DEFAULT_LOAD_CONFIG, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, gpu: 1 } }
    expect(classesOf(await form({ model: basaltModel(), config: onOld }), 'Basalt cannot run on the chosen GPU')).toContain('text-warn-text')
    h.basalt = { ...h.basalt, status: status({ gpus: [], ready: false, problem: 'Basalt is not installed.' }) }
    h.models = { ...h.models, hardware: { gpus: [TI4060] } }
    const html = await form({ model: basaltModel() })
    expect(classesOf(html, 'No card in this PC')).toContain('text-warn-text')
    // The sentence takes the colour of its box, and only the icon keeps the bright one.
    expect(html).toMatch(/<div class="[^"]*\btext-warn-text"><svg[^>]*text-warn[ "][^]*?Basalt is not installed\./)
  })

  it('has room for the longest place to read images in', async () => {
    await form({ model: basaltModel('qwen35moe', { vision: true }) })
    expect(selectWith('dynamic')).toMatchObject({ className: 'w-60' })
  })

  it('changes one Basalt setting and keeps the others', async () => {
    const config: LoadConfig = { ...DEFAULT_LOAD_CONFIG, basalt: { ...DEFAULT_LOAD_CONFIG.basalt, gpu: 0, kv: 'nvfp4', ramReserveMiB: 4096, vision: 'off' } }
    const seen: LoadConfig[] = []
    await form({ model: basaltModel('qwen4exp', { vision: true }), config, onChange: (c) => seen.push(c) })
    selectWith('k8v4').onChange({ target: { value: 'fp16' } })
    ;(h.numbers as NumberProps[]).find((n) => n.value === 4096)!.onChange(512.4)
    selectWith('dynamic').onChange({ target: { value: 'cpu' } })
    expect(seen).toEqual([
      { ...config, basalt: { ...config.basalt, kv: 'fp16' } },
      { ...config, basalt: { ...config.basalt, ramReserveMiB: 512 } },
      { ...config, basalt: { ...config.basalt, vision: 'cpu' } }
    ])
  })

  it('shows a saved choice the pack cannot follow as automatic', async () => {
    const basalt: BasaltLoad = { ...DEFAULT_LOAD_CONFIG.basalt, kv: 'f32', drafter: 'mtp', vision: 'cpu' }
    await form({ model: basaltModel('gemma4', { drafters: ['dflash2'], drafterBytes: 1, vision: true }), config: { ...DEFAULT_LOAD_CONFIG, basalt } })
    expect([selectWith('fp8').value, selectWith('dynamic').value]).toEqual(['auto', 'dynamic'])
    expect((h.selects as SelectProps[]).some((s) => s.value === 'mtp')).toBe(false)
  })

  it('fixes the parallel requests at 1 for a model that answers one at a time', async () => {
    const config = { ...DEFAULT_LOAD_CONFIG, parallel: 4 }
    await form({ model: basaltModel('ernie55'), config })
    const parallel = (h.numbers as NumberProps[]).filter((n) => n.min === 1 && n.max === 64)
    expect(parallel).toMatchObject([{ value: 1, disabled: true }])
    h.numbers.length = 0
    await form({ model: basaltModel(), config })
    expect((h.numbers as NumberProps[]).find((n) => n.min === 1 && n.max === 64)).toMatchObject({ value: 4, disabled: false })
  })

  it('leaves the adapters out where each request would need its own strengths', async () => {
    expect(await form({ model: basaltModel(), hideBasaltAdapters: true })).not.toContain('Adapters')
  })

  describe('its adapters', () => {
    const q = (id: string): AdapterEntry => adapter(id, 'qwen4exp')
    const withAdapters = (ids: string[], over: Partial<BasaltStatus>): Promise<string> => {
      h.basalt = { ...h.basalt, status: status(over) }
      return form({ model: basaltModel(), config: { ...DEFAULT_LOAD_CONFIG, adapters: ids.map((id) => ({ id, scale: 1 })) } })
    }
    beforeEach(() => void (h.models = { ...h.models, adapters: [q('Tide'), q('Reef')] }))

    it('are offered with a Basalt that can load them', async () => {
      const html = await withAdapters([], { adapters: true })
      for (const word of ['Tide', 'Reef', 'LoRA adapters are loaded with the model']) expect(html, word).toContain(word)
      expect(html).not.toMatch(/cannot load/)
    })

    it('name the versions that cannot load them while it is not known', async () => {
      expect(await withAdapters([], {})).toContain('Basalt 0.11.0 and older cannot load them.')
    })

    it('are not offered with a Basalt that cannot load them', async () => {
      const html = await withAdapters([], { adapters: false })
      expect(html).toContain('This version of Basalt cannot load adapters.')
      expect(html).not.toMatch(/Tide|Reef|Switch off/)
    })

    it('that are ticked already can still be switched off there', async () => {
      const html = await withAdapters(['Reef'], { adapters: false })
      expect(html).toContain('This version of Basalt cannot load adapters. Switch off the ones below, or the model does not load.')
      expect(html).toContain('Reef')
      expect(html).not.toContain('Tide')
    })

    it('can be unticked even when their path cannot be used', async () => {
      h.models = { ...h.models, adapters: [{ ...q('Tide'), path: 'a,b.gguf' }, { ...q('Reef'), path: 'c,d.gguf' }] }
      const boxes = (await withAdapters(['Reef'], {})).match(/<input type="checkbox"[^>]*>(?=<span class="min-w-0 truncate" title="(?:Tide|Reef)")/g)!
      expect(boxes.map((b) => b.includes('disabled'))).toEqual([true, false])
      // A llama.cpp model has its own way with those.
      h.models = { ...h.models, adapters: [{ ...adapter('Reef', 'llama'), path: 'c,d.gguf' }] }
      expect(await form({ model: llamaModel, config: { ...DEFAULT_LOAD_CONFIG, adapters: [{ id: 'Reef', scale: 1 }] } })).toMatch(/<input type="checkbox"[^>]*disabled=""[^>]*>(?=<span class="min-w-0 truncate" title="Reef")/)
    })

    it('of a llama.cpp model do not depend on Basalt', async () => {
      h.basalt = { ...h.basalt, status: status({ adapters: false }) }
      h.models = { ...h.models, adapters: [adapter('Tide', 'llama')] }
      const html = await form({ model: llamaModel })
      expect(html).toContain('Tide')
      expect(html).toContain('each chat can change it while the model stays loaded')
    })
  })

  it('says in one line why Basalt cannot load models now, with the way to Settings', async () => {
    expect(await form({ model: basaltModel() })).not.toContain('Open Settings')
    h.basalt = { ...h.basalt, status: status({ ready: false, problem: 'Basalt is not installed.' }) }
    const html = await form({ model: basaltModel() })
    expect(html).toContain('Basalt is not installed.')
    // On another page the click also takes the focus off, which needs a document.
    h.app.page = 'settings'
    ;(h.buttons as ButtonProps[]).find((x) => x.children === 'Open Settings')!.onClick!()
    // The load window closes, or it would cover the page.
    expect(h.app.closePicker).toHaveBeenCalledOnce()
    expect(h.app.pageTarget).toEqual({ page: 'settings', view: 'engine', id: 'basalt' })
    h.basalt = { ...h.basalt, status: status({ ready: false, busy: { step: 'Downloading', done: 1, total: 2 } }) }
    expect(await form({ model: basaltModel() })).toContain('Basalt is being set up: Downloading')
  })

  it('leaves the form of a llama.cpp model, and the one for all models, without a word about Basalt', async () => {
    h.basalt = { ...h.basalt, status: status({ ready: false, problem: 'Basalt is not installed.' }) }
    for (const model of [llamaModel, null]) {
      const text = textOf(await form({ model }))
      expect(text).toContain('GPU offload')
      expect(text).toContain('Auto (fit)')
      expect(text).toContain('DRY multiplier')
      expect(text).not.toContain('Basalt')
    }
  })
})

describe('the memory estimate of a Basalt model', () => {
  const view = (e: MemoryEstimate): Promise<string> => draw('components/models/EstimateView.tsx', 'EstimateView', { estimate: e })
  const badge = (e: MemoryEstimate): Promise<string> => draw('components/models/EstimateView.tsx', 'FitBadge', { estimate: e })

  it('says where the experts are and how long the context can be', async () => {
    const text = textOf(await view(estimate()))
    for (const part of ['Partly in RAM', 'Experts on the GPU 10.0 GB', 'of 30.0 GB', 'KV cache (int8)', '20.0 GB of experts stay in RAM', '131,072 tokens']) expect(text, part).toContain(part)
    expect(text).not.toContain('CPU')
  })

  it('says how much more lies in RAM with the whole context in use', () => {
    const notes = (cpuExpertBytes: number, expertRamFullBytes?: number, verdict: MemoryEstimate['verdict'] = 'partial'): string[] => planNotes(estimate({ verdict, cpuExpertBytes }, { maxContext: null, expertRamFullBytes }))
    expect(notes(0, 3 * GB)).toEqual(['All experts are on the GPU at first. Once the whole context is in use, 3.0 GB of them are in RAM, because the KV cache takes their room. That is slower.'])
    expect(notes(20 * GB, 23 * GB)).toEqual(['20.0 GB of experts stay in RAM, and 23.0 GB once the whole context is in use, because the KV cache takes their room. That is slower.'])
    // The same number twice says nothing.
    for (const full of [20 * GB, 20 * GB + 1, undefined]) expect(notes(20 * GB, full)).toEqual(['20.0 GB of experts stay in RAM, which is slower.'])
    expect(notes(0, 0, 'fits')).toEqual([])
  })

  it('has no numbers without a plan, only the reason', async () => {
    const none = estimate({ verdict: 'unknown', gpuBytes: 0, kvBytes: null, cpuExpertBytes: 0 }, { source: 'file', kv: null, expertGpuBytes: 0, maxContext: null })
    h.basalt = { ...h.basalt, status: status({ ready: false }) }
    const html = await view(none)
    expect(html).toContain('once it is installed')
    expect(html).not.toContain('0 B')
    expect(await badge(none)).toContain('Memory unknown')
    expect(await badge(none)).not.toContain('title=')
    expect(noPlanText(none, true)).not.toContain('installed')
    expect(noPlanText({ ...none, basalt: { ...none.basalt!, why: 'No plan for this one.' } }, true)).toBe('No plan for this one.')
  })

  it('gives the reason first, and the longest context only once', () => {
    const tight = estimate({ verdict: 'tight' }, { maxContext: 65536, why: 'Too big.' })
    expect(planNotes(tight)[0]).toBe('Too big.')
    expect(planNotes(tight)).toHaveLength(2)
    expect(planNotes(estimate({ verdict: 'tight' }, { maxContext: 65536, why: 'The longest context that starts is about 65,536 tokens.' }))).toHaveLength(1)
    expect(planNotes(estimate({ verdict: 'fits', cpuExpertBytes: 0 }, { maxContext: 0 }))).toEqual([])
    expect(planNotes(estimate({}, null))).toEqual([])
  })

  it('keeps the words of a llama.cpp estimate', async () => {
    const llama = estimate({}, null)
    expect(await badge(llama)).toContain('Partly on CPU')
    expect(await view(llama)).not.toContain('Basalt')
    expect(await badge(estimate())).toContain('Partly in RAM')
  })
})

describe('the memory estimate while Basalt works it out', () => {
  const WORKING = 'Working out the memory...'
  // The other tests draw on the server: they have no document, and a window that answers nothing.
  const plain = globalThis.window
  let unmount: (() => Promise<void>) | undefined
  afterEach(async () => {
    await unmount?.()
    unmount = undefined
    vi.useRealTimers()
    vi.stubGlobal('window', plain)
    vi.stubGlobal('document', undefined)
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', false)
  })

  /** The estimate and its badge as the load window shows them; `answer` gives the answer to the oldest request that has none. */
  async function open() {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
    const asked: ((e: MemoryEstimate) => void)[] = []
    vi.stubGlobal('window', { ...plain, rulz: { invoke: () => new Promise((answer) => asked.push(answer)), on: () => () => undefined } })
    const box = miniDom()
    const { createRoot } = await import('react-dom/client')
    const { useEstimate, EstimateView, FitBadge } = await load<{ useEstimate: (id: string, c: LoadConfig) => MemoryEstimate | null; EstimateView: ComponentType<{ estimate: MemoryEstimate | null }>; FitBadge: ComponentType<{ estimate: MemoryEstimate | null }> }>(
      'components/models/EstimateView.tsx'
    )
    const Shown = ({ modelId, config }: { modelId: string; config: LoadConfig }): ReactNode => {
      const e = useEstimate(modelId, config)
      return createElement('div', null, createElement(EstimateView, { estimate: e }), createElement('footer', null, createElement(FitBadge, { estimate: e })))
    }
    const root = createRoot(box as unknown as Element)
    unmount = () => act(async () => root.unmount())
    return {
      show: (modelId: string, context: number) => act(async () => root.render(createElement(Shown, { modelId, config: { ...DEFAULT_LOAD_CONFIG, contextLength: context } }))),
      pass: (ms: number) => act(async () => void vi.advanceTimersByTime(ms)),
      answer: (e: MemoryEstimate) => act(async () => asked.shift()!(e)),
      text: () => box.textContent,
      badge: () => box.querySelector('footer')!.textContent,
      dimmed: () => box.all((n) => (n.getAttribute('class') ?? '').includes('opacity-50')).length > 0
    }
  }
  const fits = estimate({ verdict: 'fits', cpuExpertBytes: 0 }, { kv: 'int8' })

  it('says so from the first moment on, without numbers', async () => {
    const at = await open()
    await at.show('qwen.basalt', 8192)
    expect(at.badge()).toBe(WORKING)
    expect(at.text()).toBe(`Estimated memory${WORKING}${WORKING}`)
    await at.pass(200)
    await at.answer(fits)
    expect(at.badge()).toBe('Fits in VRAM')
    expect(at.text()).toContain('KV cache (int8)')
    expect(at.text()).not.toContain(WORKING)
  })

  it('dims the numbers of the settings before until the newest request is answered', async () => {
    const at = await open()
    await at.show('qwen.basalt', 8192)
    await at.pass(200)
    await at.answer(fits)
    await at.pass(1000)
    await at.show('qwen.basalt', 16384)
    // An answer Basalt gave before comes at once, and nothing blinks for it.
    await at.pass(400)
    expect([at.badge(), at.dimmed()]).toEqual(['Fits in VRAM', false])
    await at.pass(100)
    expect([at.badge(), at.dimmed()]).toEqual([WORKING, true])
    expect(at.text()).toContain('KV cache (int8)')
    // Changed once more: the answer for the settings in between does not count, and it stays dimmed.
    await at.show('qwen.basalt', 32768)
    expect([at.badge(), at.dimmed()]).toEqual([WORKING, true])
    await at.pass(200)
    await at.answer(fits)
    expect([at.badge(), at.dimmed()]).toEqual([WORKING, true])
    await at.answer(estimate())
    expect([at.badge(), at.dimmed()]).toEqual(['Partly in RAM', false])
    await at.pass(1000)
    expect(at.badge()).toBe('Partly in RAM')
  })

  it('does not blink when the answer comes at once', async () => {
    const at = await open()
    await at.show('qwen.basalt', 8192)
    await at.pass(200)
    await at.answer(fits)
    for (const context of [16384, 32768]) {
      await at.show('qwen.basalt', context)
      await at.pass(200)
      await at.answer(fits)
      await at.pass(1000)
      expect(at.badge()).toBe('Fits in VRAM')
    }
  })

  it('never shows the numbers of another model', async () => {
    const other = { ...basaltModel(), id: 'other.basalt' }
    setModels([basaltModel(), other])
    const at = await open()
    await at.show('qwen.basalt', 8192)
    await at.pass(200)
    await at.answer(fits)
    await at.show('other.basalt', 8192)
    expect(at.badge()).toBe(WORKING)
    expect(at.text()).not.toContain('KV cache')
  })

  it('leaves the estimate of a llama.cpp model as it is until the new one is here', async () => {
    const at = await open()
    await at.show('small.gguf', 8192)
    expect(at.text()).toBe('')
    await at.pass(200)
    await at.answer(estimate({ verdict: 'fits' }, null))
    expect(at.badge()).toBe('Fits in VRAM')
    await at.show('small.gguf', 16384)
    await at.pass(5000)
    expect([at.badge(), at.dimmed()]).toEqual(['Fits in VRAM', false])
    await at.answer(estimate({}, null))
    expect(at.badge()).toBe('Partly on CPU (slower)')
  })
})

describe('adapters of a Basalt model outside the load form', () => {
  it('are not offered in a compare, which sets a strength per request', async () => {
    for (const [m, offered] of [[basaltModel(), false], [entry('q.gguf', {}, 'qwen4exp'), true]] as const) {
      setModels([m], [], m.id)
      h.models = { ...h.models, adapters: [adapter('Tide', 'qwen4exp')] }
      const html = await draw('components/compare/SetupForm.tsx', 'SetupForm', { onCancel: () => undefined })
      expect(html.includes('Tide')).toBe(offered)
      expect(html.includes('runs at 0')).toBe(offered)
    }
  })

  it('show the strengths the model was loaded with and no slider', async () => {
    const loaded = [{ id: 'a.gguf', name: 'Tide', path: 'a.gguf', scale: 0.7 }]
    for (const [m, sliders] of [[basaltModel(), false], [llamaModel, true]] as const) {
      setModels([m], [instanceOf(m, { adapters: loaded })], m.id)
      const html = await draw('components/chat/AdapterPanel.tsx', 'AdapterPanel')
      expect(html).toContain('Tide')
      expect(html.includes('type="range"') || html.includes('role="slider"')).toBe(sliders)
      expect(html.includes('load the model again')).toBe(!sliders)
    }
  })
})
