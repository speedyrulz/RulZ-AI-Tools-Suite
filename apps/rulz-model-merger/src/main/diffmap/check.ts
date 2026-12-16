// Pure checks for "Compare models": can the two files be compared, and how much memory does it take.
import type { DiffCheck } from '@shared/diffmap'
import type { MergeSourceKind, ModelFileInfo } from '@shared/merge'
import { comparableKeys, comparePair, QUANT_META_KEY } from '../merge/inspect'
import { extractSize, PACKING_KEY, ramNeeded, type ExtractSource } from '../extract/check'
import type { SafetensorsHeader } from '../models/safetensors'

const GIB = 1024 ** 3
const gib = (n: number): string => (n / GIB).toFixed(1)

export const SAME_FILE_PROBLEM = 'A and B are the same file. Choose two different models.'

export function checkDiff(input: { kind: MergeSourceKind; a: ExtractSource | null; b: ExtractSource | null; ramFreeBytes: number | null }): DiffCheck {
  const { a, b } = input
  const problems: string[] = []
  const warnings: string[] = []
  if (!a) problems.push('Choose model A.')
  if (!b) problems.push('Choose model B.')
  if (a && b && a.info.name === b.info.name) problems.push(SAME_FILE_PROBLEM)
  for (const [label, s] of [
    ['A', a],
    ['B', b]
  ] as const) {
    if (s && !s.header) problems.push(`Model ${label} could not be read${s.info.error ? ` (${s.info.error})` : ''}.`)
  }
  let layers: number | null = null
  let ram: number | null = null
  if (a?.header && b?.header) {
    // true: two "mixed" files can pack the same layer in different formats. The script compares the unpacked shapes.
    comparePair('A', a.header, 'B', b.header, problems, true)
    const size = extractSize(a.header, b.header, 1)
    // The weights both headers have, without the side tensors of the quantization (scale, comfy_quant and the like). This
    // is what the comparison measures; the layer count of extractSize is the LoRA's (matrices only).
    const kb = comparableKeys(b.header)
    layers = 0
    for (const key of comparableKeys(a.header).keys()) if (kb.has(key) && !QUANT_META_KEY.test(key) && !PACKING_KEY.test(key)) layers++
    ram = ramNeeded([a as { info: ModelFileInfo; header: SafetensorsHeader }, b as { info: ModelFileInfo; header: SafetensorsHeader }], { ...size, bytes: 0 })
    const packed = ([['A', a], ['B', b]] as const).filter(([, s]) => s.info.quantized || Object.keys(s.info.dtypes).some((d) => d.startsWith('F8')))
    if (packed.length > 0) {
      const name = (s: ExtractSource): string => (s.info.quantized ? (s.info.quantLabel ?? 'quantized') : 'fp8')
      const who =
        packed.length === 1
          ? `${packed[0][0]} is ${name(packed[0][1])}`
          : name(a) === name(b)
            ? `A and B are ${name(a)}`
            : `A is ${name(a)} and B is ${name(b)}`
      warnings.push(`${who}: the rounding of the stored weights counts as a change too, so small differences between a quantized and an unquantized copy are not real changes.`)
    }
  }
  if (input.kind === 'checkpoint') warnings.push('Only the diffusion model is compared.')
  const mem = input.ramFreeBytes
  if (ram !== null && mem !== null) {
    if (ram > mem) problems.push(`This needs about ${gib(ram)} GiB of memory and only ${gib(mem)} GiB is free. Close other programs.`)
    else if (ram > mem * 0.8) warnings.push(`This needs about ${gib(ram)} GiB of memory and only ${gib(mem)} GiB is free. It may fail if other programs take more.`)
  }
  return { a: a?.info ?? null, b: b?.info ?? null, problems, warnings, layers, ramNeededBytes: ram, ramFreeBytes: mem }
}
