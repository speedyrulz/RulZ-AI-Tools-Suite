// Small flaws of 2026-12-31: merge warnings that contradicted each other, speed numbers called missing when the layers table
// showed them, a plain fact in the warning colour, a note about old rentals on a new install, buttons that wrapped beside a
// card's title, and a History sentence that left out two kinds. Renderer modules are loaded by a computed path, so this file
// is typechecked with the main process (tsconfig.node.json).
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { checkMerge, describeModelFile } from '../src/main/merge/inspect'
import type { SafetensorsHeader, SafetensorsTensor } from '../src/main/models/safetensors'

vi.setConfig({ testTimeout: 30_000 })

const R = '../src/renderer/src/'
const load = (path: string): Promise<Record<string, any>> => import(/* @vite-ignore */ R + path)

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

// ---- 1. merge warnings ----

function header(tensors: Record<string, [string, number[]]>): SafetensorsHeader {
  const t: Record<string, SafetensorsTensor> = {}
  for (const [k, [dtype, shape]] of Object.entries(tensors)) t[k] = { dtype, shape, offsets: [0, 0] }
  return { tensors: t, metadata: {}, headerBytes: 10, fileBytes: 1000, headerSha256: 'x' }
}
const BF16 = header({ 'blocks.0.weight': ['BF16', [4, 4]] })
const FP8 = header({ 'blocks.0.weight': ['F8_E4M3', [4, 4]], 'blocks.0.scale_weight': ['F32', [1]] })
const INT8 = header({ 'blocks.0.weight': ['I8', [4, 4]], 'blocks.0.weight_scale': ['F32', [1]] })

function warnings(a: SafetensorsHeader | null, b: SafetensorsHeader | null, c: SafetensorsHeader | null = null, mode: 'weighted' | 'addDifference' | 'bake' = 'weighted'): string[] {
  const src = (name: string, h: SafetensorsHeader | null) => ({ info: describeModelFile(name, h, h ? undefined : 'It is on a remote server.'), header: h })
  return checkMerge({
    kind: 'diffusion',
    mode,
    a: src('a.safetensors', a),
    b: mode === 'bake' ? null : src('b.safetensors', b),
    c: mode === 'addDifference' ? src('c.safetensors', c) : null,
    objectInfo: {},
    ramFreeBytes: null,
    loras: []
  } as Parameters<typeof checkMerge>[0]).warnings.filter((w) => /fp8|int8|format|stored/.test(w))
}

const own = (who: string, q: string): string => `${who} ${q}: weights are merged, then saved as ${q} again, which adds a little loss. Merging the bf16 originals is best.`

describe('merge warnings say what format is saved', () => {
  it('bf16 A with an fp8 B: B is not saved again', () => {
    expect(warnings(BF16, FP8)).toEqual(['B is fp8: the saved format comes from A, not from B. Merging the bf16 originals is best.'])
  })
  it('fp8 A with a bf16 B: one line, about A', () => {
    expect(warnings(FP8, BF16)).toEqual([own('A is', 'fp8')])
  })
  it('both fp8: one line', () => {
    expect(warnings(FP8, FP8)).toEqual([own('A and B are', 'fp8')])
  })
  it('int8 A with an fp8 B: A is saved again, B is not, the advice once', () => {
    expect(warnings(INT8, FP8)).toEqual([own('A is', 'int8'), 'B is fp8: the saved format comes from A, not from B.'])
  })
  it('difference mode: C like B is only read', () => {
    expect(warnings(BF16, BF16, FP8, 'addDifference')).toEqual(['C is fp8: the saved format comes from A, not from C. Merging the bf16 originals is best.'])
    expect(warnings(BF16, INT8, INT8, 'addDifference')).toEqual(['B and C are int8: the saved format comes from A, not from them. Merging the bf16 originals is best.'])
  })
  it('bake mode, and a file that cannot be read', () => {
    expect(warnings(FP8, null, null, 'bake')).toEqual([own('A is', 'fp8')])
    expect(warnings(BF16, null, null, 'bake')).toEqual([])
    expect(warnings(null, BF16).filter((w) => !/could not be read/.test(w))).toEqual([])
  })
})

// ---- the pages ----

/** Static markup reads a zustand store's first state, so the patch goes there too. */
type Store = { setState: (p: never) => void; getInitialState: () => object }
function seed(store: Store, patch: Record<string, unknown>): void {
  Object.assign(store.getInitialState(), patch)
  store.setState(patch as never)
}

function page(search = ''): void {
  vi.stubGlobal('window', {
    location: { search },
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    setTimeout,
    clearTimeout,
    rulz: { invoke: async () => undefined, on: () => () => undefined }
  })
  vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
}

async function draw(path: string, name: string, props: Record<string, unknown> = {}): Promise<string> {
  const { createElement } = await import('react')
  const { renderToStaticMarkup } = await import('react-dom/server')
  const ui = await load('components/ui')
  const mod = await load(path)
  return renderToStaticMarkup(createElement(ui.TooltipProvider, null, createElement(mod[name], props)))
}

const klass = (html: string, text: string): string => {
  const at = html.indexOf(text)
  expect(at).toBeGreaterThan(-1)
  return /class="([^"]*)"[^<]*$/.exec(html.slice(0, at))?.[1] ?? ''
}

// ---- 2. speed numbers ----

const FORMATS = ['bf16', 'int8_convrot', 'nvfp4']
const layer = (time_ms: Record<string, number>) => ({ name: 'blocks.0', kind: 'linear', allowed: FORMATS, time_ms })
const ALL = { bf16: 3, int8_convrot: 2, nvfp4: 1 }

describe('the report card says which speed numbers there are', () => {
  beforeEach(() => page())

  it('yes, no, per layer only, some layers, some formats', async () => {
    const { speedNumbers, reportFacts } = await load('lib/quantMix')
    const says = (layers: unknown[], hasTiming = false): string => speedNumbers({ hasTiming }, { layers })
    expect(says([layer(ALL)], true)).toBe('Yes')
    expect(says([layer({}), layer({ bf16: 3 })])).toBe('No')
    expect(says([layer(ALL), layer(ALL)])).toBe('Per layer only')
    // Only a missing or empty step time is "per layer only": with one, every time is there.
    expect(speedNumbers({ hasTiming: false }, { layers: [layer(ALL)], baseline_step_ms: 0 })).toBe('Per layer only')
    expect(speedNumbers({ hasTiming: false }, { layers: [layer(ALL)], baseline_step_ms: 9 })).toBe('Yes')
    expect(says([layer(ALL), layer({})])).toBe('Some layers')
    expect(says([layer({ bf16: 3, int8_convrot: 2 })])).toBe('Some formats')
    const meta = { modelName: 'm', layers: 1, origin: 'imported', hasTiming: false }
    expect(reportFacts(meta, { layers: [layer(ALL)] })).toBe('m, 1 layers, imported, speed numbers per layer only')
    expect(reportFacts(meta)).toBe('m, 1 layers, imported, no speed numbers')
  })

  it('on the card, with a line on why the speed weight is off', async () => {
    const { useMix } = await load('stores/quantMix')
    const meta = { id: 'r', name: 'm', origin: 'imported', source: null, modelName: 'm', layers: 1, createdAt: 0, hasTiming: false }
    seed(useMix as unknown as Store, { reports: [meta], reportId: 'r', meta, report: { non_quantizable_bytes: 0, layers: [{ ...layer(ALL), params: 1, bytes: { bf16: 2 } }] } })
    const html = await draw('components/quant/MixCards', 'ReportCard')
    expect(html).toContain('Per layer only')
    expect(html).toContain('Speed weight needs a time for every layer in every format and for a whole step.')
    // The speed weight's own line must not say there are none.
    expect(await draw('components/quant/MixCards', 'OptimizerCard')).toContain('This report has only some speed numbers, so speed is ignored.')
  })
})

// ---- 3. the memory guard note ----

describe('the memory guard note is a fact, not a warning', () => {
  it('is muted and comes after the real warnings', async () => {
    page()
    const { MEMORY_GUARD_NOTE } = await import('../src/main/quant/logic')
    const { useQuant } = await load('stores/quant')
    seed(useQuant as unknown as Store, { probe: { ok: true, problems: [], warnings: [MEMORY_GUARD_NOTE, 'lpips is missing.'] } })
    const html = await draw('components/quant/EngineCard', 'EngineCard')
    const guard = "Runs are protected by the engine&#x27;s memory guard"
    expect(klass(html, guard)).toContain('text-muted')
    expect(klass(html, guard)).not.toContain('text-warn-text')
    expect(klass(html, 'lpips is missing.')).toContain('text-warn-text')
    expect(html.indexOf('lpips is missing.')).toBeLessThan(html.indexOf(guard))
  })
})

// ---- 4. the note about old rentals ----

describe('a new install does not warn about rentals of old versions', () => {
  let dir: string
  beforeEach(() => (dir = mkdtempSync(join(tmpdir(), 'mm-fresh-'))))
  afterEach(() => rmSync(dir, { recursive: true, force: true }))
  const detect = async (folder: string): Promise<boolean> => (await import('../src/main/freshInstall')).detectFreshInstall(folder)

  it('a folder that is empty, missing or holds only the lock is new, and stays so', async () => {
    for (const name of ['empty', 'locked', 'missing']) {
      const data = join(dir, name)
      if (name !== 'missing') mkdirSync(data)
      if (name === 'locked') writeFileSync(join(data, 'lockfile'), '')
      expect(await detect(data)).toBe(true)
      writeFileSync(join(data, 'settings.json'), '{}') // the app ran
      expect(await detect(data)).toBe(true)
    }
  })

  it('an existing install is not new, on any start', async () => {
    for (const name of ['settings.json', 'queue.json', 'Local State', 'quant']) {
      const data = join(dir, name)
      mkdirSync(data)
      writeFileSync(join(data, name), '{}')
      expect(await detect(data)).toBe(false)
      expect(await detect(data)).toBe(false)
      expect(readdirSync(data)).toEqual([name])
    }
  })

  it('doubt is not proof', async () => {
    const file = join(dir, 'not-a-folder')
    writeFileSync(file, '')
    expect(await detect(file)).toBe(false)
  })

  it('the main process looks before anything is written and tells the window', () => {
    const main = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    const look = main.indexOf("isPrimaryInstance && detectFreshInstall(app.getPath('userData'))")
    expect(look).toBeGreaterThan(-1)
    expect(look).toBeLessThan(main.indexOf('new SettingsStore('))
    expect(main).toContain("freshInstall ? { theme, fresh: '1' } : { theme }")
  })

  it('the note is hidden only when the window was told so', async () => {
    const note = 'Rentals started by versions before 0.27.0'
    page('?theme=dark&fresh=1')
    expect(await draw('components/quant/EarlierRentalsNote', 'EarlierRentalsNote')).not.toContain(note)
    for (const search of ['?theme=dark', '']) {
      page(search)
      expect(await draw('components/quant/EarlierRentalsNote', 'EarlierRentalsNote')).toContain(note)
    }
  })
})

// ---- 5. actions under the title ----

// There is no layout engine here: what is pinned is that the actions are a row of their own, not beside the title. The
// widths (960 to 1920) were measured in the real app.
const ownRow = (html: string, button: string): void => {
  const at = html.indexOf(button)
  expect(at).toBeGreaterThan(-1)
  const header = html.lastIndexOf('<div class="mb-4 flex items-start justify-between gap-3">', at)
  // The title block and the header both close before the row of actions starts.
  expect(html.slice(header, at)).toMatch(/<\/p><\/div><\/div>/)
}

describe('the buttons of a result have their own row', () => {
  beforeEach(() => page())

  it('on the Sweeps tab', async () => {
    const { useGrid } = await load('stores/grid')
    const job = {
      id: 'g1',
      request: { recipe: { loras: [], kind: 'diffusion' }, axis: { kind: 'ratio', loraIndex: null, values: [0, 1] }, prompts: ['one'], seed: 7, templatePath: 'x.json' },
      templateName: 'flow.json',
      status: 'done',
      serverUrl: 'http://127.0.0.1:8188',
      own: true,
      createdAt: 1,
      finishedAt: 2,
      cells: [0, 1].map((col) => ({ col, row: 0, status: 'done', file: `c${col}.png`, error: null, seconds: 1 })),
      progress: null,
      error: null
    }
    seed(useGrid as unknown as Store, { grids: [job], selectedId: 'g1' })
    const html = await draw('pages/ResultsPage', 'ResultsPage')
    ownRow(html, 'Save this mix</button>')
    // Finish missing and Retry images have the line under these, which is hidden while neither shows.
    expect(html).toContain('Save this mix</button><div class="flex basis-full flex-wrap gap-2 empty:hidden"></div>')
  })

  it('on the Verifications tab', async () => {
    const { useVerify } = await load('stores/quantVerify')
    const stats = { label: 'x', sizeBytes: 1, stepMs: 1, vramBytes: 1, meanSsim: null, meanLpips: null }
    const job = {
      id: 'v1',
      kind: 'verify',
      request: { target: 'quantized/a-very-long-model-name_int8_mix.safetensors', steps: 4 },
      source: 'a.safetensors',
      targetLabel: null,
      status: 'done',
      createdAt: 1,
      result: { original: stats, reference: null, target: stats, samples: [], notes: [] }
    }
    seed(useVerify as unknown as Store, { jobs: [job] })
    ownRow(await draw('components/results/VerifyResults', 'VerifyResults'), 'Delete verification</button>')
  })
})

// ---- 6. History ----

describe('History says what it keeps', () => {
  beforeEach(() => page())

  it('names measure and verify runs, and the one run that is not started again', async () => {
    const { useHistory } = await load('stores/history')
    seed(useHistory as unknown as Store, { entries: [], loaded: true })
    const html = await draw('pages/HistoryPage', 'HistoryPage')
    expect(html).toContain('quantize run, measurement, verification and grid')
    expect(html).toContain('except for a rented measurement.')
    expect(html).toContain('<span class="whitespace-nowrap">Re-run</span>')
    expect(html).toContain('Nothing here yet. Finished jobs and grids show up in this list.')
  })
})
