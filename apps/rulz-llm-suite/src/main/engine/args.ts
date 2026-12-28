import { isBasalt } from '@shared/basalt'
import { draftTokensFor } from '@shared/draft'
import { effectiveKvTypes } from '@shared/kv'
import { planLoopSplit } from '@shared/loopSplit'
import type { LoadConfig, ModelEntry } from '@shared/types'
import { splitArgs } from './process'
import { explicitConfig, type FillPlan } from '../models/fillSplit'
import type { EngineOptionsPlan } from './engineOptions'
import { loadModeArgs, type LoadModeSupport } from './loadMode'
import { PROMPT_CACHE_MIN_TOKENS, type CacheGrant } from './promptCache'

/** "pattern=buffer" rules from the settings text: one per line or comma (llama.cpp splits on commas too), blanks dropped. */
export function overrideTensorRules(text: string): string[] {
  return text
    .split(/[\r\n,]+/)
    .map((l) => l.trim())
    .filter((l) => l.includes('='))
}

export interface ServerArgsInput {
  model: ModelEntry
  config: LoadConfig
  port: number
  alias: string
  /** LoRA adapters to load, in llama-server id order. */
  adapters?: { path: string }[]
  /** The GPUs in llama.cpp's device order with their free memory, when known. Inkling loop models with an automatic split use it. */
  gpus?: { index: number; freeBytes: number }[]
  /** Fast resume: where llama-server keeps long processed prompts on disk, when this load takes part. */
  cacheDisk?: CacheGrant | null
  /** The engine options this load gets (see engineOptionsFor); absent = none, as for rentals. */
  engineOptions?: Pick<EngineOptionsPlan, 'moeCache' | 'ngramSuffix'> & Partial<Pick<EngineOptionsPlan, 'decensor' | 'decensorFile' | 'decensorStrength'>>
  /** Where the server keeps which experts its GPU cache holds, for a load that gets the cache and remembers it (--moe-cache-file). */
  moeCacheFile?: string | null
  /**
   * "Fill one GPU first": the plan this load follows (planFill, worked out once from one reading of the free memory). Without
   * it a fill config passes no split at all, like Auto: that is what rentals and a failed reading get.
   */
  fillPlan?: FillPlan | null
  /** How the build takes the mmap and mlock settings (see loadMode.ts); absent = as current builds do. */
  loadMode?: LoadModeSupport
}

/** Turns a LoadConfig into llama-server arguments. Unset values are left to llama.cpp (incl. --fit). */
export function buildServerArgs({ model, config, port, alias, adapters = [], gpus, cacheDisk, engineOptions, fillPlan, moeCacheFile, loadMode = 'mode' }: ServerArgsInput): string[] {
  // llama-server must never be handed a .basalt pack: those go through buildBasaltArgs.
  if (isBasalt(model)) throw new Error('This model runs on Basalt, not llama-server.')
  // A fill plan is passed as the equivalent custom split, so the arguments are exactly what the plan's estimate rated.
  const c = config.splitMode === 'fill' ? (fillPlan ? explicitConfig(config, fillPlan) : { ...config, splitMode: 'auto' as const }) : config
  const args = [
    '--model', model.path,
    // A model whose per-layer embedding table ships as a file of its own (Qwen4) fails to load without it.
    ...(model.ple ? ['--ple', model.ple.path] : []),
    '--host', '127.0.0.1',
    '--port', String(port),
    '--alias', alias,
    '--no-webui',
    '--jinja',
    '--reasoning-format', 'deepseek',
    '--parallel', String(c.parallel),
    // Reuse cached chunks after the chat's head or middle changes (dropped turns, compacted tool
    // results) instead of processing the whole prompt again. llama-server switches it off by itself
    // where it can't work (vision projector loaded, contexts that can't shift).
    '--cache-reuse', '256'
  ] // prettier-ignore
  const kv = effectiveKvTypes(c)

  if (c.contextLength !== null) args.push('--ctx-size', String(c.contextLength))
  if (c.gpuLayers !== 'auto') args.push('--n-gpu-layers', String(c.gpuLayers))

  // The cache sizes itself from free memory and keeps the experts in RAM; --cpu-moe / --n-cpu-moe would fight it.
  // A fill plan that holds the whole model needs no cache, and the cache would not keep to the plan or its limit.
  if (engineOptions?.moeCache && !(config.splitMode === 'fill' && fillPlan?.cacheUnneeded)) {
    args.push('--moe-cache-fit', '--moe-cache-cpu-share', '0', '--endpoint-moe-cache')
    if (moeCacheFile) args.push('--moe-cache-file', moeCacheFile)
  } else if (c.cpuMoe === 'all') args.push('--cpu-moe')
  else if (typeof c.cpuMoe === 'number') args.push('--n-cpu-moe', String(c.cpuMoe))
  const rules = overrideTensorRules(c.overrideTensors)
  if (rules.length) args.push('--override-tensor', rules.join(','))

  // Inkling loop models: llama.cpp splits cache slots, not weights, so the split is converted (see shared/loopSplit.ts).
  const loop = planLoopSplit(model.info, c, gpus)
  if (loop) args.push('--split-mode', 'layer', '--tensor-split', loop.split)
  else if (c.splitMode === 'single') args.push('--split-mode', 'none', '--main-gpu', String(c.mainGpu))
  else if (c.splitMode === 'custom' && c.tensorSplit.trim()) {
    args.push('--split-mode', 'layer', '--tensor-split', c.tensorSplit.replace(/\s+/g, ''))
  }

  if (c.flashAttention !== 'auto') args.push('--flash-attn', c.flashAttention)
  if (kv.k !== 'f16') args.push('--cache-type-k', kv.k)
  if (kv.v !== 'f16') args.push('--cache-type-v', kv.v)
  if (c.threads !== null) args.push('--threads', String(c.threads))
  if (c.batchSize !== null) args.push('--batch-size', String(c.batchSize))
  if (c.ubatchSize !== null) args.push('--ubatch-size', String(c.ubatchSize))
  args.push(...loadModeArgs(c, loadMode))
  if (c.useMmproj && model.mmproj) {
    args.push('--mmproj', model.mmproj.path)
    if (c.mmprojOnCpu) args.push('--no-mmproj-offload')
  }
  if (c.useDraft && model.draft?.kind) {
    // Built-in MTP layers run on the main model's weights, so there is no file and no separate offload.
    // A second --spec-type would replace the first, so the types go in one comma-separated list.
    args.push('--spec-type', engineOptions?.ngramSuffix ? `draft-${model.draft.kind},ngram-suffix` : `draft-${model.draft.kind}`)
    if (!model.draft.builtIn) args.push('--spec-draft-model', model.draft.path)
    const draftTokens = draftTokensFor(c, model.draft.kind)
    if (draftTokens !== null) args.push('--spec-draft-n-max', String(draftTokens))
    if (c.draftMinTokens !== null) args.push('--spec-draft-n-min', String(c.draftMinTokens))
    if (c.draftPMin !== null) args.push('--spec-draft-p-min', String(c.draftPMin))
    if (c.draftSampling !== 'auto') args.push('--spec-draft-sampling', c.draftSampling)
    if (c.draftGpu !== 'auto' && !model.draft.builtIn) args.push('--spec-draft-ngl', c.draftGpu === 'gpu' ? 'all' : '0')
    if (kv.draftK !== 'f16') args.push('--spec-draft-type-k', kv.draftK)
    if (kv.draftV !== 'f16') args.push('--spec-draft-type-v', kv.draftV)
  } else if (engineOptions?.ngramSuffix) {
    args.push('--spec-type', 'ngram-suffix')
  }
  // The fork's decensor: only from the engine-options plan (so never on a rental), never --decensor-repo or pull.
  if (engineOptions?.decensor === 'auto') args.push('--decensor', 'auto')
  else if (engineOptions?.decensor === 'file' && engineOptions.decensorFile) args.push('--decensor', engineOptions.decensorFile)
  if (engineOptions?.decensor && engineOptions.decensor !== 'off' && engineOptions.decensorStrength !== undefined && engineOptions.decensorStrength !== 1) {
    args.push('--decensor-strength', String(engineOptions.decensorStrength))
  }
  // Plain --lora (scale 1): --lora-scaled splits on ':' and breaks on Windows paths. Scales are set after loading.
  for (const a of adapters) args.push('--lora', a.path)
  if (c.seed !== null) args.push('--seed', String(c.seed))
  if (c.chatTemplateFile.trim()) args.push('--chat-template-file', c.chatTemplateFile.trim())
  // The model's thinking defaults, before the extra arguments so those still win. With thinking off the effort and
  // budget are left out: templates such as Qwen4's refuse thinking off together with an effort.
  if (c.thinking !== 'auto') args.push('--reasoning', c.thinking)
  if (c.thinking !== 'off') {
    if (c.reasoningEffort !== 'default') args.push('--reasoning-effort', c.reasoningEffort)
    if (c.thinkingBudget !== null) args.push('--reasoning-budget', String(c.thinkingBudget))
  }
  const s = c.sampling
  if (s.temperature !== null) args.push('--temp', String(s.temperature))
  if (s.topK !== null) args.push('--top-k', String(s.topK))
  if (s.topP !== null) args.push('--top-p', String(s.topP))
  if (s.minP !== null) args.push('--min-p', String(s.minP))
  if (s.repeatPenalty !== null) args.push('--repeat-penalty', String(s.repeatPenalty))
  if (s.presencePenalty !== null) args.push('--presence-penalty', String(s.presencePenalty))
  if (s.dryMultiplier !== null) args.push('--dry-multiplier', String(s.dryMultiplier))
  if (s.dryBase !== null) args.push('--dry-base', String(s.dryBase))
  if (s.dryAllowedLength !== null) args.push('--dry-allowed-length', String(s.dryAllowedLength))
  // -1 (the whole context) is llama-server's own default, and some builds refuse it on the command line
  // ("invalid dry-penalty-last-n = -1"), so it is left out; requests still send -1, which the server accepts.
  if (s.dryPenaltyLastN !== null && s.dryPenaltyLastN >= 0) args.push('--dry-penalty-last-n', String(s.dryPenaltyLastN))
  // Breakers only matter while DRY is on, and a model with a multiplier of 0 or unset leaves them alone.
  if (s.drySequenceBreakers !== null && s.dryMultiplier !== null && s.dryMultiplier > 0) {
    for (const b of s.drySequenceBreakers) args.push('--dry-sequence-breaker', b)
  }
  if (s.xtcProbability !== null) args.push('--xtc-probability', String(s.xtcProbability))
  if (s.xtcThreshold !== null) args.push('--xtc-threshold', String(s.xtcThreshold))
  if (cacheDisk) {
    args.push('--cache-disk', cacheDisk.dir, '--cache-disk-min-tokens', String(PROMPT_CACHE_MIN_TOKENS), '--cache-disk-max-size', String(cacheDisk.maxMiB))
  }
  if (c.extraArgs.trim()) args.push(...splitArgs(c.extraArgs))
  return args
}
