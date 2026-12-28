// w6a8 outside the optimizer (quant-optimizer.test.ts has that): how a w6a8 file is recognised from its header, its
// unpacked size, the quick-quantize names, the rental build target and what the Mixes page lists.
import { describe, expect, it } from 'vitest'
import { QUICK_QUANT_FORMATS, type QuantReportLayer } from '../src/shared/quant'
import { checkMerge, describeModelFile, isW6a8Weight } from '../src/main/merge/inspect'
import { extractSize } from '../src/main/extract/check'
import { defaultOutputName, layerCountsText, quantFormatLabel } from '../src/renderer/src/lib/quant'
import { FORMAT_CELL_CLASS, hasW6a8, nextPin, reportFormats, sensitivityOf, sortLayerIndexes, timeSavedMs, validPins } from '../src/renderer/src/lib/quantMix'
import type { QuantReport } from '../src/shared/quant'
import type { SafetensorsHeader, SafetensorsTensor } from '../src/main/models/safetensors'

function header(tensors: Record<string, [string, number[]]>): SafetensorsHeader {
  const out: Record<string, SafetensorsTensor> = {}
  for (const [k, [dtype, shape]] of Object.entries(tensors)) out[k] = { dtype, shape, offsets: [0, 0] }
  return { metadata: {}, tensors: out, fileBytes: 1000, headerBytes: 100, headerSha256: '' }
}

/** One linear layer [64, 512] as mqo writes it in w6a8. */
const w6a8Layer = (p: string, group = 32): Record<string, [string, number[]]> => ({
  [`${p}.weight`]: ['I8', [64, 384]],
  [`${p}.weight_s_rel`]: ['F8_E4M3', [64, 512 / group]],
  [`${p}.weight_s_channel`]: ['F32', [64]],
  [`${p}.comfy_quant`]: ['U8', [80]]
})
const plain = (p: string): Record<string, [string, number[]]> => ({ [`${p}.weight`]: ['BF16', [64, 512]] })

describe('w6a8 source files', () => {
  it('are called w6a8, not int8, also with groups of 16', () => {
    for (const group of [16, 32]) {
      const info = describeModelFile('x_int8.safetensors', header({ ...w6a8Layer('blocks.0', group), ...plain('blocks.1') }))
      expect([info.quantized, info.quantLabel]).toEqual([true, 'w6a8'])
    }
  })

  it('make a file mixed together with int8 or nvfp4 layers', () => {
    const int8 = { 'blocks.1.weight': ['I8', [64, 512]], 'blocks.1.weight_scale': ['F32', [64, 1]] } as const
    expect(describeModelFile('x', header({ ...w6a8Layer('blocks.0'), ...(int8 as unknown as Record<string, [string, number[]]>) })).quantLabel).toBe('mixed')
  })

  it('a codebook format with the same widths is not w6a8, and neither is 4 bit', () => {
    const three: Record<string, [string, number[]]> = { 'a.weight': ['I8', [64, 192]], 'a.weight_s_rel': ['F8_E4M3', [64, 16]], 'a.weight_codebook': ['F32', [8]] }
    const four: Record<string, [string, number[]]> = { 'a.weight': ['I8', [64, 256]], 'a.weight_s_rel': ['F8_E4M3', [64, 32]] }
    for (const t of [three, four]) {
      const h = header(t)
      expect(isW6a8Weight('a.weight', h.tensors['a.weight'], new Map(Object.entries(h.tensors)))).toBe(false)
      expect(describeModelFile('x', h).quantLabel).toBe('int8')
    }
  })

  it('merge with the plain original: the packed width is not another shape, and the label is in the warnings', () => {
    const src = (name: string, t: Record<string, [string, number[]]>) => {
      const h = header(t)
      return { info: describeModelFile(name, h), header: h }
    }
    const check = checkMerge({ kind: 'diffusion', mode: 'weighted', a: src('a', w6a8Layer('blocks.0')), b: src('b', plain('blocks.0')), c: null, objectInfo: {}, ramFreeBytes: null, loras: [] })
    expect(check.problems).toEqual([])
    expect(check.warnings.join(' ')).toContain('A is w6a8')
  })

  it('an extract sizes a w6a8 layer by its unpacked width', () => {
    const q = header(w6a8Layer('blocks.0'))
    expect(extractSize(q, q, 4).largest).toBe(64 * 512)
  })
})

describe('w6a8 in the Quantize page', () => {
  it('is a quick format between int8 and nvfp4, with its own name suffix', () => {
    expect(QUICK_QUANT_FORMATS).toEqual(['int8_convrot', 'w6a8', 'nvfp4'])
    expect(defaultOutputName('sub/model.safetensors', 'w6a8')).toBe('model_w6a8')
    expect(quantFormatLabel('w6a8')).toBe('w6a8')
    expect(layerCountsText({ int8_convrot: 2, w6a8: 3, bf16: 0 })).toBe('int8 2, w6a8 3')
  })

  const layer = (name: string, over: Partial<QuantReportLayer>): QuantReportLayer =>
    ({ name, block: 'b', kind: 'k', shape: [64, 512], params: 1, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: {}, error: {}, time_ms: null, ...over }) as QuantReportLayer

  it('shows nothing of w6a8 for a report without it', () => {
    const old = { layers: [layer('a', {})] }
    const now = { layers: [layer('a', { allowed: ['bf16', 'w6a8'] })] }
    expect([hasW6a8(old), hasW6a8(now)]).toEqual([false, true])
    expect(reportFormats(old)).toEqual(['bf16', 'int8_convrot', 'nvfp4'])
    expect(reportFormats(now)).toEqual(['bf16', 'int8_convrot', 'w6a8', 'nvfp4'])
  })

  it('has its own cell colour, sort, sensitivity fallback and time saved', () => {
    expect(new Set(Object.values(FORMAT_CELL_CLASS)).size).toBe(4)
    const layers = [layer('a', { error: { w6a8: { rel_mse: 0.001 } } }), layer('b', { error: { w6a8: { rel_mse: 0.01 } } })]
    expect(sortLayerIndexes(layers, [0, 1], 'w6a8Error')).toEqual([1, 0])
    expect(sensitivityOf(layers[1])).toBe(0.01)
    expect(timeSavedMs({ time_ms: { bf16: 10, int8_convrot: 6, w6a8: 4 } })).toBe(6)
  })

  it('can be pinned: the pin cycle passes through it, and only a layer that allows it keeps the pin', () => {
    const with6 = layer('a', { allowed: ['bf16', 'int8_convrot', 'w6a8', 'nvfp4'] })
    expect(nextPin(with6, 'int8_convrot')).toBe('w6a8')
    expect(nextPin(with6, 'w6a8')).toBe('nvfp4')
    const report = { layers: [with6, layer('b', {})] } as unknown as QuantReport
    expect(validPins(report, { a: 'w6a8', b: 'w6a8' })).toEqual({ a: 'w6a8' })
  })
})
