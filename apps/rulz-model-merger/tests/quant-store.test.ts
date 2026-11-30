// Store tests of the Quantize page with a mocked window.rulz. Kept apart from quant-ui.test.ts because the stores
// need DOM types: this file is typechecked by tsconfig.web.json, not tsconfig.node.json.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../src/shared/history'
import type { QuantJob, QuantProbe, QuantSourceInfo } from '../src/shared/quant'

const probe = (over: Partial<QuantProbe> = {}): QuantProbe => ({
  ok: true,
  engineVersion: '1',
  engineCommit: null,
  installed: true,
  python: '3.12',
  torch: '2.9',
  cuda: false,
  comfyKitchen: '0.2',
  safetensors: '0.6',
  lpips: null,
  systemdRun: false,
  problems: [],
  warnings: [],
  ...over
})
const info = (over: Partial<QuantSourceInfo> = {}): QuantSourceInfo => ({
  name: 'merged/a.safetensors',
  sizeBytes: 1000,
  inspect: null,
  quantizableLayers: 10,
  keptLayers: [],
  estimates: { int8_convrot: 520, nvfp4: 280 },
  problems: [],
  warnings: [],
  ...over
})
const job = (id: string, status: QuantJob['status'], createdAt = 1, over: Partial<QuantJob> = {}): QuantJob => ({
  id,
  kind: 'quick',
  recipe: { source: 'f/a.safetensors', format: 'int8_convrot', outputName: 'a_int8' },
  status,
  stage: 'build',
  createdAt,
  finishedAt: status === 'running' ? null : createdAt + 5,
  progress: null,
  error: null,
  output: null,
  runDir: null,
  ...over
})

// ---- store, with a mocked window.rulz ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()

async function freshStore() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout,
    clearTimeout
  }
  const { useQuant } = await import('../src/renderer/src/stores/quant')
  const { useApp } = await import('../src/renderer/src/stores/app')
  const { useHistory } = await import('../src/renderer/src/stores/history')
  return { useQuant, useApp, useHistory }
}

const flush = () => new Promise((r) => setTimeout(r, 0))

describe('quant store', () => {
  beforeEach(() => undefined)

  it('openWithSource picks the file, opens the page and reads the file', async () => {
    const { useQuant, useApp } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:inspect' ? info() : undefined))
    useQuant.getState().openWithSource('merged/a.safetensors')
    expect(useApp.getState().page).toBe('quantize')
    expect(useQuant.getState().source).toBe('merged/a.safetensors')
    expect(useQuant.getState().inspecting).toBe(true)
    expect(useQuant.getState().outputName).toBe('a_int8')
    await flush()
    expect(invoke).toHaveBeenCalledWith('quant:inspect', 'merged/a.safetensors')
    expect(useQuant.getState().info?.quantizableLayers).toBe(10)
    expect(useQuant.getState().inspecting).toBe(false)
  })

  it('the default name follows the format until the user typed one', async () => {
    const { useQuant } = await freshStore()
    invoke.mockResolvedValue(info())
    useQuant.getState().setSource('a.safetensors')
    useQuant.getState().setFormat('nvfp4')
    expect(useQuant.getState().outputName).toBe('a_nvfp4')
    useQuant.getState().setOutputName('mine')
    useQuant.getState().setFormat('int8_convrot')
    expect(useQuant.getState().outputName).toBe('mine')
    useQuant.getState().setSource('b.safetensors')
    expect(useQuant.getState().outputName).toBe('mine')
  })

  it('a failed inspect shows its message and blocks the button', async () => {
    const { useQuant } = await freshStore()
    invoke.mockRejectedValue(new Error("Error invoking remote method 'quant:inspect': Error: not a safetensors file"))
    useQuant.getState().setSource('a.safetensors')
    await flush()
    expect(useQuant.getState().inspectError).toBe('not a safetensors file')
    useQuant.setState({ probe: probe() })
    expect(useQuant.getState().blockReason()).toContain('not a safetensors file')
  })

  it('a late answer for an earlier source is ignored', async () => {
    const { useQuant } = await freshStore()
    let first: (v: QuantSourceInfo) => void = () => undefined
    invoke.mockImplementationOnce(() => new Promise((r) => (first = r)))
    invoke.mockResolvedValueOnce(info({ name: 'b.safetensors', quantizableLayers: 2 }))
    useQuant.getState().setSource('a.safetensors')
    useQuant.getState().setSource('b.safetensors')
    await flush()
    first(info({ name: 'a.safetensors', quantizableLayers: 99 }))
    await flush()
    expect(useQuant.getState().info?.name).toBe('b.safetensors')
  })

  it('start sends the recipe and keeps the job', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string) => (ch === 'quant:start' ? job('j1', 'running', 3) : info()))
    useQuant.getState().setSource('merged/a.safetensors')
    useQuant.getState().setOutputName(' out ')
    await useQuant.getState().start()
    expect(invoke).toHaveBeenCalledWith('quant:start', { source: 'merged/a.safetensors', format: 'int8_convrot', outputName: 'out' })
    expect(useQuant.getState().jobs.map((j) => j.id)).toEqual(['j1'])
    expect(useQuant.getState().starting).toBe(false)
  })

  it('init follows job and log events and fills the log of a run that started earlier', async () => {
    const { useQuant } = await freshStore()
    invoke.mockImplementation(async (ch: string, id?: string) => {
      if (ch === 'quant:jobs') return [job('old', 'running', 1)]
      if (ch === 'quant:log') return id === 'old' ? 'line 1\nline 2\n' : ''
      return undefined
    })
    const off = useQuant.getState().init()
    await flush()
    await flush()
    expect(useQuant.getState().jobs.map((j) => j.id)).toEqual(['old'])
    expect(useQuant.getState().logs.old).toBe('line 1\nline 2\n')
    handlers.get('quant:log')?.({ jobId: 'old', text: 'line 3\n' })
    handlers.get('quant:log')?.({ jobId: 'other', text: 'x\n' })
    expect(useQuant.getState().logs.old).toBe('line 1\nline 2\nline 3\n')
    expect(useQuant.getState().logs.other).toBe('x\n')
    handlers.get('quant:job')?.(job('old', 'done', 1, { progress: { done: 5, total: 5 } }))
    expect(useQuant.getState().jobs[0].status).toBe('done')
    off()
    expect(handlers.size).toBe(0)
  })

  it('History > Reopen fills the Quantize page and Re-run starts it with the same checks as the button', async () => {
    const { useQuant, useApp, useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done', 1, { recipe: { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' } }) }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors' })
      if (ch === 'quant:probe') return probe()
      if (ch === 'quant:start') return job('n', 'running', 9)
      return undefined
    })
    await useHistory.getState().reopen(entry)
    expect(useApp.getState().page).toBe('quantize')
    const s = useQuant.getState()
    expect([s.source, s.format, s.outputName, s.nameTouched]).toEqual(['m/x.safetensors', 'nvfp4', 'x_custom', true])

    await useHistory.getState().rerun(entry)
    expect(invoke).toHaveBeenCalledWith('quant:start', { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' })
  })

  it('Re-run stops with the reason when a check fails', async () => {
    const { useQuant, useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done', 1, { recipe: { source: 'm/x.safetensors', format: 'nvfp4', outputName: 'x_custom' } }) }
    invoke.mockImplementation(async (ch: string) => {
      if (ch === 'quant:inspect') return info({ name: 'm/x.safetensors', problems: ['already quantized'] })
      if (ch === 'quant:probe') return probe()
      return undefined
    })
    await useHistory.getState().rerun(entry)
    expect(invoke).not.toHaveBeenCalledWith('quant:start', expect.anything())
    expect(useQuant.getState().blockReason()).toContain('problems with the source')
  })

  it('Remove calls history:remove with the quantize kind', async () => {
    const { useHistory } = await freshStore()
    const entry: HistoryEntry = { kind: 'quantize', job: job('h', 'done') }
    useHistory.setState({ entries: [entry] })
    invoke.mockResolvedValue(undefined)
    await useHistory.getState().remove(entry)
    expect(invoke).toHaveBeenCalledWith('history:remove', 'quantize', 'h')
    expect(useHistory.getState().entries).toHaveLength(0)
  })
})
