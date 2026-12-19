// The first three functions are copied from RulZ LLM Suite (src/shared/split.ts) so both apps split GPUs the same way.
import type { FillEstimate, LoadSettings } from './types'

/** Reads a --tensor-split string ("3,1") as fractions for `count` GPUs; null when unset or invalid. */
export function parseTensorSplit(text: string, count: number): number[] | null {
  if (!text.trim() || count < 1) return null
  const nums = text.split(',').map((p) => Number(p.trim()))
  if (nums.length > count || nums.some((n) => !Number.isFinite(n) || n < 0)) return null
  // llama.cpp treats missing trailing entries as 0.
  const values = Array.from({ length: count }, (_, i) => nums[i] ?? 0)
  const sum = values.reduce((a, b) => a + b, 0)
  return sum > 0 ? values.map((v) => v / sum) : null
}

/** Whole percentages that add up to exactly 100. */
export function toPercents(fractions: number[]): number[] {
  const out = fractions.map((f) => Math.round(f * 100))
  const drift = 100 - out.reduce((a, b) => a + b, 0)
  if (drift && out.length) {
    const i = out.indexOf(Math.max(...out))
    out[i] += drift
  }
  return out
}

/** Sets GPU `index` to `percent` and rescales the others so the split still adds up to 100. */
export function rebalanceSplit(percents: number[], index: number, percent: number): number[] {
  if (percents.length < 2) return [100]
  const p = Math.max(0, Math.min(100, percent))
  const rest = percents.reduce((sum, v, i) => (i === index ? sum : sum + v), 0)
  const fractions = percents.map((v, i) => {
    if (i === index) return p / 100
    const share = rest > 0 ? v / rest : 1 / (percents.length - 1)
    return (share * (100 - p)) / 100
  })
  const out = toPercents(fractions)
  // Keep the GPU being dragged exactly where the user put it; rounding drift goes to the others.
  const drift = out[index] - Math.round(p)
  if (drift) {
    out[index] -= drift
    const j = out.findIndex((v, i) => i !== index && v + drift >= 0)
    if (j >= 0) out[j] += drift
  }
  return out
}

/** The range RulZ LLM Suite accepts for `fillLimitGb`. */
export const MIN_FILL_GB = 0.5
export const MAX_FILL_GB = 1024

type SplitSettings = Pick<LoadSettings, 'splitMode' | 'mainGpu' | 'tensorSplit' | 'fillLimitGb'>

/** The "GPU split" choice the settings stand for: 'auto', 'single', 'custom' or 'fill:<GPU>'. */
export function splitChoice(c: SplitSettings): string {
  return c.splitMode === 'fill' ? `fill:${c.mainGpu ?? 0}` : (c.splitMode ?? 'auto')
}

/**
 * The "Fill GPU n first" choices: none when RulZ LLM Suite doesn't know the mode (before 0.83.0 it sends no
 * `fillLimitGb`). A saved GPU that is not in the list still gets its choice: without one the menu would show its
 * first option, "All, automatically".
 */
export function fillChoices(c: SplitSettings, gpus: { index: number; name: string }[]): { value: string; label: string }[] {
  if (c.fillLimitGb === undefined && c.splitMode !== 'fill') return []
  const choices = gpus.map((g) => ({ value: `fill:${g.index}`, label: `Fill GPU${g.index} first: ${g.name}` }))
  const current = splitChoice(c)
  if (c.splitMode === 'fill' && !choices.some((o) => o.value === current)) choices.push({ value: current, label: `Fill GPU${c.mainGpu ?? 0} first (not found)` })
  return choices
}

/** The settings a "GPU split" choice changes. `percents` is the split a first custom split starts from. */
export function splitChoicePatch(choice: string, c: SplitSettings, percents: number[]): Partial<SplitSettings> {
  if (choice.startsWith('fill:')) return { splitMode: 'fill', mainGpu: Number(choice.slice(5)) }
  if (choice === 'custom') return c.tensorSplit?.trim() ? { splitMode: 'custom' } : { splitMode: 'custom', tensorSplit: percents.join(',') }
  return { splitMode: choice === 'single' ? 'single' : 'auto' }
}

/** A typed VRAM limit brought into the range RulZ LLM Suite accepts; null (an empty box) = automatic. */
export const clampFillLimit = (gb: number | null): number | null => (gb === null ? null : Math.min(MAX_FILL_GB, Math.max(MIN_FILL_GB, gb)))

/** The result of the fill in plain words, e.g. "28 layers on GPU0, 9 on GPU1, 4 in system RAM" (as in RulZ LLM Suite). */
export function fillSummary(fill: FillEstimate): string {
  const parts = fill.gpus
    .filter((g) => g.layers > 0)
    .map((g, i) => (i === 0 ? `${g.layers} ${g.layers === 1 ? 'layer' : 'layers'} on GPU${g.index}` : `${g.layers} on GPU${g.index}`))
  if (fill.cpuLayers > 0) parts.push(`${fill.cpuLayers} in system RAM`)
  return parts.length ? parts.join(', ') : 'Nothing goes on a GPU'
}
