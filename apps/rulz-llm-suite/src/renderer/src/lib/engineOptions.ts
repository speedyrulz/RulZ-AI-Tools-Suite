// What the load form says about the options only some llama.cpp builds have, and what the top bar says after Free VRAM.
// Pure; the hook that asks the build is in useEngineOptions.ts.
import { decensorExtraArg, moeCacheExtraArg, specTypeExtraArg } from '@shared/engineOptions'
import type { EngineOptionSupport, LoadConfig, MoeCacheResult } from '@shared/types'
import { formatBytes } from './format'

const MiB = 1024 ** 2

export const NO_SUCH_OPTION = 'Your llama.cpp build does not have this option.'

/** What to show for one option. */
export interface OptionState {
  /** The build does not have it: the choice is off, and a setting that is already on is ignored. */
  missing: boolean
  /** The extra argument that decides instead, when there is one. */
  extraArg: string | null
}

export function moeCacheState(cfg: Pick<LoadConfig, 'extraArgs'>, support: EngineOptionSupport | null): OptionState {
  return { missing: support?.moeCache === 'no', extraArg: moeCacheExtraArg(cfg.extraArgs) }
}

/** "Remember the cached experts": missing on a build of the fork from before it had --moe-cache-file. */
export function moeCacheKeepState(support: EngineOptionSupport | null): Pick<OptionState, 'missing'> {
  return { missing: support?.moeCache === 'yes' && support.moeCacheFile === 'no' }
}

export function ngramSuffixState(cfg: Pick<LoadConfig, 'extraArgs'>, support: EngineOptionSupport | null): OptionState {
  return { missing: support?.ngramSuffix === 'no', extraArg: specTypeExtraArg(cfg.extraArgs) }
}

/** The decensor: missing on a build without --decensor; an extra argument that sets or blocks it wins. */
export function decensorState(cfg: Pick<LoadConfig, 'extraArgs'>, support: EngineOptionSupport | null): OptionState {
  return { missing: support?.decensor === 'no', extraArg: decensorExtraArg(cfg.extraArgs) }
}

/** The one extra line under "Automatic GPU cache": what makes the cache small or leaves it out; '' when nothing applies. */
export function moeCacheAdvice(cfg: Pick<LoadConfig, 'contextLength' | 'batchSize' | 'ubatchSize' | 'gpuLayers'>): string {
  const lines: string[] = []
  if (cfg.contextLength === null) lines.push('Context length is Auto: set one, or the cache gets little room.')
  if (cfg.batchSize !== null || cfg.ubatchSize !== null || typeof cfg.gpuLayers === 'number') {
    lines.push('Batch size, micro-batch or a layer count for GPU offload is set: leave them on the default or Auto so the cache can use the free VRAM.')
  }
  return lines.join(' ')
}

/** The toast after Free VRAM or Take VRAM back. */
export function moeCacheToast(action: 'release' | 'restore', name: string, r: MoeCacheResult): { ok: boolean; text: string } {
  if (action === 'release') {
    if (!r.ok) return { ok: false, text: r.error ?? `Could not free the VRAM of ${name}.` }
    const mib = r.moeCache.reclaimedMiB || r.moeCache.configuredMiB
    return { ok: true, text: `Freed ${formatBytes(mib * MiB)} of VRAM from ${name}. Replies are slower until you take it back.` }
  }
  if (!r.ok) return { ok: false, text: `The VRAM is still in use by another program, so ${name} runs without its cache. Try again later.` }
  return { ok: true, text: `${name} has its GPU cache back. If replies stay slow, your llama.cpp build is older than b13413: its cache starts empty and fills as the model writes.` }
}
