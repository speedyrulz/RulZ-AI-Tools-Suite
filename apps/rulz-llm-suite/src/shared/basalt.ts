// Basalt (https://github.com/jesdga95/basalt, MIT): the second engine for models on this PC, beside llama.cpp. It runs
// .basalt packs on RTX 50-series cards. This file holds what the window and the main process both need: the engine's
// status and its channels, and the facts about models and settings that decide what the forms offer.
// docs/basalt-design.md describes the whole. (types.ts holds the load settings and must not import this file: the phone
// app copies types.ts.)
import { isLocalInstance, isLocalModel, type SamplerSupport } from './cloud'
import type { BasaltDrafter, LoadedInstance, ModelEntry, ReasoningEffort } from './types'

export const BASALT_REPO = 'jesdga95/basalt'
/** "owner/name" as GitHub allows it. */
export const GITHUB_REPO = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\/[A-Za-z0-9._-]{1,100}$/

/** Runs on Basalt. */
export const isBasalt = (m: { engine?: 'basalt' }): boolean => m.engine === 'basalt'
/** A model file on this PC that llama.cpp runs: what quantizing, refusal maps, LoRA conversion, embeddings and rentals need. */
export const isLlamaModel = (m: Pick<ModelEntry, 'engine' | 'remote' | 'cloud'>): boolean => isLocalModel(m) && !isBasalt(m)
/** A model loaded on this PC with llama.cpp. */
export const isLlamaInstance = (i: Pick<LoadedInstance, 'engine' | 'host' | 'cloud'>): boolean => isLocalInstance(i) && !isBasalt(i)
/** Whether the model can read images: a llama.cpp model with a projector, or a Basalt pack with a vision encoder. */
export const seesImages = (m: Pick<ModelEntry, 'mmproj' | 'basalt'>): boolean => !!m.mmproj || !!m.basalt?.vision

// ---------- What a model takes ----------

/** The KV cache formats of v0.11.0 per architecture (`general.architecture` of the pack), its own default first. */
const KV: Record<string, readonly string[]> = {
  qwen4exp: ['fp16', 'int8', 'nvfp4', 'k8v4', 'k8v5'],
  qwen35: ['fp16', 'int8', 'nvfp4', 'k8v5'],
  qwen35moe: ['fp16', 'int8', 'nvfp4', 'k8v5'],
  deepseek41: ['fp8', 'fp16'],
  ernie55: ['fp8', 'fp16'],
  hy_v4_flash: ['fp16', 'fp8', 'f32'],
  hy4flash: ['fp16', 'fp8', 'f32'],
  inkling2: ['fp16', 'fp8', 'int8', 'nvfp4'],
  museglimmer: ['fp16', 'fp8', 'int8', 'nvfp4'],
  gemma4: ['fp16', 'fp8'],
  mistral5: ['fp8', 'int8']
}

/** The models Basalt's list recommends fp8 for; the others get int8. */
const FP8_FIRST = new Set(['deepseek41', 'ernie55', 'hy_v4_flash', 'hy4flash', 'inkling2', 'gemma4', 'mistral5'])

/** The formats the load form offers; empty for a model that has no choice or is not known here. */
export const kvFormatsOf = (architecture: string | undefined): readonly string[] => KV[architecture ?? ''] ?? []

/**
 * The --kv value of a load: the chosen format when the model has it, else the 8-bit one Basalt's model list recommends
 * (int8, or fp8 where there is none). Null: pass nothing, the engine decides.
 */
export function kvOf(architecture: string | undefined, choice: string): string | null {
  const formats = kvFormatsOf(architecture)
  if (formats.includes(choice)) return choice
  if (FP8_FIRST.has(architecture ?? '')) return 'fp8'
  return formats.includes('int8') ? 'int8' : null
}

export const BASALT_DRAFTERS: Record<BasaltDrafter, string> = { dmtp: 'DMTP', dflash2: 'DFlash2', mtp: 'MTP' }

/**
 * The architectures that take --suffix-draft (prompt lookup, "Faster repeated text"), as Basalt's data/flags.toml lists
 * them: every model but GLM, Mistral 5 Nano and Muse Glimmer 1.5. Basalt has it on by default; another model refuses the
 * option, so it is only passed for these.
 */
export const BASALT_LOOKUP_ARCHS: readonly string[] = ['qwen4exp', 'deepseek41', 'qwen35', 'qwen35moe', 'hy4flash', 'inkling2', 'ernie55', 'gemma4']

/** The model has Basalt's prompt lookup. */
export const hasLookup = (architecture: string | undefined): boolean => !!architecture && BASALT_LOOKUP_ARCHS.includes(architecture)

/** The architectures whose adapters (LoRA) Basalt can load. */
export const BASALT_ADAPTER_ARCHS: readonly string[] = ['qwen4exp', 'museglimmer', 'mistral5', 'deepseek41']

/** The app's effort level as Basalt names it; null = none set. */
export const basaltEffort = (effort: ReasoningEffort): string | null => (effort === 'default' ? null : effort === 'minimal' ? 'low' : effort)

/**
 * What Basalt does with the app's samplers. DRY does not exist there; XTC works, but only over the 64 likeliest tokens
 * (src/main/basalt/api.ts limits top_k while it is on).
 */
export const BASALT_SAMPLERS: SamplerSupport = {
  temperature: true,
  topP: true,
  topK: true,
  minP: true,
  repeatPenalty: true,
  presencePenalty: true,
  frequencyPenalty: true,
  seed: true,
  stop: true,
  jsonSchema: true,
  dry: false,
  xtc: true,
  avoidWords: true,
  thinking: true,
  thinkingOff: true,
  reasoningEffort: true,
  thinkingBudget: true
}

/** Whether a card's name says it is one Basalt's release runs on (RTX 50-series, RTX PRO Blackwell). The doctor's answer is better where there is one. */
export const isBlackwellName = (name: string): boolean => /\bRTX\s*50[5-9]\d\b|\bRTX\s*PRO\s*\d{4}\b|Blackwell/i.test(name)

// ---------- The engine on this PC ----------

/** A card as Basalt sees it. */
export interface BasaltGpu {
  /** The app's number of the card, which is also Basalt's --gpu (engineEnv lists the cards in the app's order). */
  index: number
  /** nvidia-smi's number of the card, which can differ: what Basalt's --vision takes. Absent = not known. */
  smi?: number
  name: string
  /** CUDA compute capability: "12.0" = RTX 50-series, "8.9" = RTX 40-series. Null = not known. */
  arch: string | null
  vramMiB: number | null
  /** It can be the main card of this build. */
  main: boolean
}

export interface BasaltCheck {
  /** The doctor's id (driver, gpu, cublas, ram, commit, python, ...) or the app's own ('install', 'env'). */
  id: string
  status: 'ok' | 'warn' | 'fail'
  message: string
}

/** What the engine page shows. Main sends the whole of it with every change; `seq` grows. */
export interface BasaltStatus {
  seq: number
  /** The Basalt in use: installed by the app, or the folder set in Settings. Null = none. */
  source: 'app' | 'own' | null
  folder: string | null
  version: string | null
  /** Models can be loaded now. */
  ready: boolean
  /** Why not, in a sentence; null when ready. */
  problem: string | null
  /** The doctor's checks of the last look; empty = not looked yet. */
  checks: BasaltCheck[]
  gpus: BasaltGpu[]
  /** The Python environment is there (`uv sync` ran). */
  python: boolean
  /** The cuBLAS libraries were found. */
  cublas: boolean
  /** The newest release of the repository; null = not asked yet. */
  latest: { version: string; sizeBytes: number; minDriver: string | null } | null
  /** `latest` is newer than the installed one (never with a folder of your own). */
  updateAvailable: boolean
  /** This Basalt can load LoRA adapters (its --adapter option). Absent = not known. */
  adapters?: boolean
  /** No Basalt is installed, but parts of one are left from a stopped install or a folder set up earlier: `basalt:remove` deletes them. */
  leftovers?: boolean
  /** An install or set-up that is running. `total` null = no percentage. */
  busy: { step: string; done: number; total: number | null } | null
  /** How the last install or set-up ended; null = none ran since the app started. */
  outcome: { ok: boolean; message: string } | null
}

export interface BasaltIpcInvoke {
  /** The status as last known; looks at the engine first when that has not happened yet. */
  'basalt:status': () => BasaltStatus
  /** Looks at the engine again (files, version, doctor). */
  'basalt:refresh': () => BasaltStatus
  /** Asks GitHub for the newest release. Throws a sentence when that fails. */
  'basalt:check': () => BasaltStatus
  /** Installs the newest release with what it needs, or updates to it. Returns at once; progress comes as basalt:changed. */
  'basalt:install': () => BasaltStatus
  /** Sets up only what is missing (Python environment, cuBLAS) for the Basalt in use. Returns at once. */
  'basalt:prepare': () => BasaltStatus
  /** Stops a running install or set-up; what was in use stays. */
  'basalt:cancel': () => void
  /** Deletes the Basalt the app installed, or what a stopped install left of one. Refused while a Basalt model is loaded. */
  'basalt:remove': () => BasaltStatus
  /** The last lines of the running or last install, oldest first. */
  'basalt:log': () => string[]
}

export interface BasaltIpcEvents {
  'basalt:changed': BasaltStatus
  'basalt:logLine': string
}
