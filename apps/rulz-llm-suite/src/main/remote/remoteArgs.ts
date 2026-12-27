// llama-server arguments for a rental (docs/vast-design.md, section 7): paths on the instance, nothing that only means
// something on this PC. Built from the same pieces as a local load (buildServerArgs), then fixed up.
import { NINFER_DEFAULT_CONTEXT, ninferKvOf, type NinferArtifact } from '@shared/remote'
import type { LoadConfig, ModelEntry, SidecarFile } from '@shared/types'
import { buildServerArgs } from '../engine/args'
import { loadModeFromTag } from '../engine/loadMode'
import { splitArgs } from '../engine/process'

export interface RemotePaths {
  /** First part of the model. */
  main: string
  mmproj?: string
  /** The model's per-layer embedding (PLE) file. */
  ple?: string
  /** A separate draft file. */
  draft?: string
  /** In llama-server's adapter id order. */
  adapters: string[]
}

export interface RemoteArgsInput {
  /** The model's entry; its paths are ignored (`paths` has the ones on the instance). */
  model: ModelEntry
  config: LoadConfig
  /** A number, or the placeholder the start script replaces. */
  port: number | string
  alias: string
  paths: RemotePaths
  /** The draft this load uses (as InstanceManager's draftFor chooses it). */
  draft?: SidecarFile
  /** The rental's GPUs with their free memory, when known (Inkling loop models with an automatic split use it). */
  gpus?: { index: number; freeBytes: number }[]
  /** The llama.cpp release on the instance (b12407): older ones take the memory-map setting in another form. */
  engineTag?: string
}

/** Settings of the local server that name this PC; refused in the extra arguments. */
const REFUSED_FLAGS = new Map<string, string>([
  ['--host', 'The server always listens on the instance itself, so --host cannot be changed.'],
  ['--port', 'The port is chosen on the instance, so --port cannot be set.'],
  ['--model', 'The model file is set by the app, so --model cannot be used.'],
  ['-m', 'The model file is set by the app, so -m cannot be used.'],
  ['--alias', 'The alias is set by the app, so --alias cannot be used.'],
  ['--path', '--path points at a folder on this PC and has no meaning on the instance.']
])

const WINDOWS_PATH = /^(?:[A-Za-z]:[\\/]|\\\\|~[\\/])/

/** The sentence for the first extra argument that cannot be used on a rental; undefined when all can. */
export function extraArgsProblem(text: string): string | undefined {
  for (const tok of splitArgs(text)) {
    const [flag, ...rest] = tok.split('=')
    const why = REFUSED_FLAGS.get(flag)
    if (why) return why
    const value = rest.join('=')
    if (WINDOWS_PATH.test(tok) || (rest.length && WINDOWS_PATH.test(value))) {
      return `The extra argument ${tok.length > 60 ? `${tok.slice(0, 57)}...` : tok} is a path on this PC, which the instance cannot read.`
    }
  }
  return undefined
}

/**
 * llama-server arguments for a rental. Left out: threads (the instance has its own cores), the memory lock, the main
 * GPU index of a single-GPU setting (a local number), and the model's file paths on this PC. A custom tensor split is
 * kept (converted for Inkling loop models, see shared/loopSplit.ts). Throws a sentence for settings that cannot work
 * there (a local chat template file, local paths in the extra arguments, a projector or draft that is not on the
 * instance).
 */
export function buildRemoteArgs({ model, config, port, alias, paths, draft, gpus, engineTag }: RemoteArgsInput): string[] {
  // llama-server must never be handed a .ninfer file: those go through buildNinferArgs.
  if (model.remoteEngine === 'ninfer') throw new Error('This model runs on NInfer, not llama-server.')
  if (config.chatTemplateFile.trim()) {
    throw new Error('A chat template file on this PC cannot be used on a rental. Clear it in the load settings (the model\'s own template is used) or put the template text in the model.')
  }
  const problem = extraArgsProblem(config.extraArgs)
  if (problem) throw new Error(problem)

  // "Fill one GPU first" is worked out from this PC's free memory; a split computed here must never reach a rental, so it means Auto.
  const cfg: LoadConfig = { ...config, threads: null, useMlock: false, splitMode: config.splitMode === 'fill' ? 'auto' : config.splitMode }
  let mmproj: SidecarFile | undefined
  if (cfg.useMmproj && model.mmproj) {
    if (!paths.mmproj) throw new Error('The vision projector is not on the instance. Set the model up there again.')
    mmproj = { ...model.mmproj, path: paths.mmproj }
  }
  let ple: SidecarFile | undefined
  if (model.ple) {
    if (!paths.ple) throw new Error('The per-layer embedding (PLE) file is not on the instance. Set the model up there again.')
    ple = { ...model.ple, path: paths.ple }
  }
  let useDraft: SidecarFile | undefined
  if (cfg.useDraft && draft?.kind) {
    if (draft.builtIn) useDraft = { ...draft, path: paths.main }
    else if (paths.draft) useDraft = { ...draft, path: paths.draft }
    else throw new Error('The draft model is not on the instance. Set the model up there again.')
  }
  const remoteModel: ModelEntry = { ...model, path: paths.main, files: [paths.main], mmproj, ple, draft: useDraft, draftSidecar: undefined }
  const args = buildServerArgs({ model: remoteModel, config: cfg, port: 0, alias, adapters: paths.adapters.map((path) => ({ path })), gpus, loadMode: engineTag ? loadModeFromTag(engineTag) : undefined })

  const at = args.indexOf('--port')
  if (at >= 0) args[at + 1] = String(port)
  const gpu = args.indexOf('--main-gpu')
  if (gpu >= 0) args.splice(gpu, 2)
  return args
}

// ---------- NInfer (docs/ninfer-rental-plan.md, section 3.4) ----------

export { NINFER_DEFAULT_CONTEXT }
/** NInfer's prefill chunk in Phase 0 (a positive multiple of 128). */
const NINFER_PREFILL_CHUNK = 4096

/** NInfer flags the app sets itself, or that would break the app's connection to it. */
const NINFER_REFUSED = new Map<string, string>([
  ['--host', 'The server always listens on the instance itself, so --host cannot be changed.'],
  ['--port', 'The port is chosen on the instance, so --port cannot be set.'],
  ['--model-id', 'The model name is set by the app, so --model-id cannot be used.'],
  ['--api-key', 'The app reaches the server through its own tunnel, so --api-key cannot be set.'],
  ['--config', 'A NInfer config file on this PC cannot be used on a rental.'],
  ['--chat-template', 'A chat template file on this PC cannot be used on a rental.'],
  ['--request-log-jsonl', 'The request log file of NInfer cannot be set from the app.']
])

export interface NinferArgsInput {
  model: ModelEntry
  config: LoadConfig
  port: number | string
  alias: string
  /** The .ninfer file on the instance. */
  modelPath: string
  artifact: NinferArtifact
}

/** The KV cache type NInfer gets for the load settings' K and V types. */
function ninferKv(k: string, v: string): string {
  const kv = ninferKvOf(k, v)
  if (!kv) throw new Error(`NInfer has no KV cache type for ${k}/${v}. Set the KV cache to f16 or q8_0 (both K and V) in the load settings.`)
  return kv
}

/**
 * ninfer-serve arguments for a rental. The GPU layout settings of llama.cpp (layers, split, MoE offload, batch sizes,
 * flash attention, mmap, threads) have no NInfer counterpart and are left out: NInfer always runs the whole model on the
 * one GPU and plans its own memory. Throws a sentence for settings that would silently do something else: adapters,
 * a chat template file, custom tensor placement, a KV type it does not have, refused extra arguments.
 */
export function buildNinferArgs({ model, config, port, alias, modelPath, artifact }: NinferArgsInput): string[] {
  if (config.adapters.length) throw new Error('NInfer cannot load LoRA adapters. Remove them from the load settings of this model.')
  if (config.chatTemplateFile.trim()) throw new Error('NInfer uses the chat template inside the .ninfer file. Clear the chat template file in the load settings.')
  if (config.overrideTensors.trim()) throw new Error('NInfer places the model itself. Clear the tensor placement rules in the load settings.')
  const extra = splitArgs(config.extraArgs)
  for (const tok of extra) {
    const [flag, ...rest] = tok.split('=')
    const why = NINFER_REFUSED.get(flag)
    if (why) throw new Error(why)
    if (WINDOWS_PATH.test(tok) || (rest.length && WINDOWS_PATH.test(rest.join('=')))) {
      throw new Error(`The extra argument ${tok.length > 60 ? `${tok.slice(0, 57)}...` : tok} is a path on this PC, which the instance cannot read.`)
    }
  }
  const ctx = Math.min(config.contextLength ?? NINFER_DEFAULT_CONTEXT, artifact.maxContext)
  const args = [
    modelPath,
    '--host', '127.0.0.1',
    '--port', String(port),
    '--model-id', alias || model.name,
    '--max-context', String(ctx),
    '--max-concurrency', String(Math.max(1, Math.round(config.parallel || 1))),
    '--kv-dtype', ninferKv(config.cacheTypeK, config.cacheTypeV),
    '--prefill-chunk', String(NINFER_PREFILL_CHUNK),
    artifact.vision && config.useMmproj ? '--vision' : '--no-vision'
  ]
  if (config.useDraft) {
    // The draft length of the load settings is llama.cpp's (--spec-draft-n-max, 2 by default for MTP drafts); NInfer's
    // backends draft a block whose length goes with the model, so the model's own is used. --draft-tokens in the extra
    // arguments still overrides it (NInfer takes the last value).
    args.push('--spec', artifact.spec, '--draft-tokens', String(artifact.draftTokens), '--proposal-head', artifact.proposalHead)
  } else args.push('--spec', 'none')
  if (config.thinking === 'on') args.push('--thinking')
  else if (config.thinking === 'off') args.push('--no-thinking')
  if (config.thinking !== 'off' && config.thinkingBudget !== null) args.push('--thinking-budget', String(Math.max(0, Math.round(config.thinkingBudget))))
  if (config.seed !== null && config.seed >= 0) args.push('--seed', String(Math.round(config.seed)))
  args.push(...extra)
  return args
}
