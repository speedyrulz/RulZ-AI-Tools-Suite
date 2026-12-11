import { PROMPT_VARIATIONS_MAX, PROMPT_VARIATIONS_MIN, type PromptHelperModel } from '@shared/types'

// Pure parts of the prompt helper buttons (Create and Video pages).

export const CANCELLED = 'Cancelled.'

/** Electron wraps a main-process error as "Error invoking remote method '...': Error: <sentence>": keep the sentence. */
export function helperErrorText(e: unknown): string {
  const raw = e instanceof Error ? e.message : typeof e === 'string' ? e : 'The prompt helper failed.'
  return raw.replace(/^Error invoking remote method '[^']*':\s*(?:Error:\s*)?/, '').trim() || 'The prompt helper failed.'
}

export function isCancelled(e: unknown): boolean {
  return helperErrorText(e) === CANCELLED
}

export function clampVariations(n: number): number {
  if (!Number.isFinite(n)) return PROMPT_VARIATIONS_MIN
  return Math.min(PROMPT_VARIATIONS_MAX, Math.max(PROMPT_VARIATIONS_MIN, Math.round(n)))
}

let counter = 0
/** A request id that the main process accepts ('letters, digits, . _ -') and that no other request shares. */
export function newRequestId(): string {
  counter++
  return `ph-${Date.now().toString(36)}-${counter}`
}

export interface ModelOption {
  value: string
  label: string
}

/** The Settings model picker: local loaded models first, then local ones that are not loaded, then cloud ones. A
 *  model saved in Settings that LLM Suite no longer lists stays on the list so the choice is not lost silently. */
export function modelOptions(models: PromptHelperModel[], saved: string): ModelOption[] {
  const local = models.filter((m) => !m.cloud)
  const out: ModelOption[] = [
    ...local.filter((m) => m.loaded).map((m) => ({ value: m.id, label: m.id })),
    ...local.filter((m) => !m.loaded).map((m) => ({ value: m.id, label: `${m.id} (not loaded: LLM Suite loads it on first use)` })),
    ...models.filter((m) => m.cloud).map((m) => ({ value: m.id, label: `${m.id} (cloud: the prompt leaves this PC)` }))
  ]
  if (saved && !out.some((o) => o.value === saved)) out.unshift({ value: saved, label: `${saved} (not listed now)` })
  return out
}

/** Seeds of a variations batch, one per prompt. `random` rolls each, `fixed` repeats the first, `step` counts up. */
export function variationSeeds(mode: 'random' | 'fixed' | 'increment', first: number, n: number, maxSeed: number, rng: () => number = Math.random): number[] {
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    if (i === 0 || mode === 'fixed') out.push(first)
    // BigInt: first + i can pass Number.MAX_SAFE_INTEGER when maxSeed is that large, and a double would round it
    else if (mode === 'increment') out.push(Number((BigInt(first) + BigInt(i)) % (BigInt(maxSeed) + 1n)))
    else out.push(Math.min(maxSeed, Math.floor(rng() * (maxSeed + 1))))
  }
  return out
}
