// How much memory a workflow's job needs on a server, and whether Studio can know it. The model files named in the job
// are looked up in the server's own lists and their sizes added. When something in the job loads models Studio cannot
// see or measure, the job is 'exclusive': it runs only while no other Studio job is on that machine.
import type { ApiGraph } from '@shared/types'
import type { ServerHandle } from '../contracts'
import { getInputSpecs, isLink, isRecord } from '../recipes/objectInfo'
import { MODEL_FILE } from './roles'

export interface WorkflowNeed {
  /** Bytes of every model file whose size is known, and of the largest of them. */
  bytes: number
  largest: number
  /** Why the job must run alone: one plain part of a sentence ('it uses ...'). Undefined when the need is known. */
  exclusive?: string
}

/** Online models: their `model` choice names something that runs elsewhere. */
const API_NODES = new Set(['RulZOpenRouterVision', 'RulZLLMSuiteVision', 'RulZClaudeVision'])
/** Nodes that move models between cards or share work between servers: the usual figures do not hold. */
const DEVICE_NODE = /^(?:Distributed|Select(?:Model|CLIP|VAE)Device$)/

/** Output and input types that stand for a loaded model ('MODEL', 'CLIP', 'VAE', 'CONTROL_NET', 'WANVIDEOMODEL'...). */
const MODEL_TYPE = /MODEL(?!_STATE)|^(?:CLIP|VAE|GLIGEN|CONTROL_NET|CLIP_VISION|AUDIO_ENCODER|TEXT_ENCODER|GUIDER|PIPELINE)$|_(?:CLIP|VAE|PIPE|PIPELINE|ENCODER)$/
const MODEL_INPUT = /^(?:model|model_name|model_id|model_path|repo_id)$/i
/** Inputs of nodes that manage the memory of a model of their own. */
const OWN_MEMORY = /^(?:cpu_offload|offload|free_comfy_vram|blocks_to_swap|skip_ram_check|keep_model_loaded|unload_model)$/i

/** The nodes the server will run: everything that leads to an output node. All of them when the server did not say. */
function usedNodes(graph: ApiGraph, info: Record<string, unknown>): Set<string> {
  const used = new Set<string>()
  const stack = Object.keys(graph).filter((id) => {
    const def = info[graph[id].class_type]
    return !isRecord(def) || def.output_node === true
  })
  if (stack.length === 0) return new Set(Object.keys(graph))
  for (let id = stack.pop(); id !== undefined; id = stack.pop()) {
    if (used.has(id) || !graph[id]) continue
    used.add(id)
    for (const v of Object.values(graph[id].inputs)) if (isLink(v)) stack.push(v[0])
  }
  return used
}

/** Every text in a value that names a model file. */
function modelFiles(v: unknown): string[] {
  if (typeof v === 'string') return MODEL_FILE.test(v.trim()) ? [v.trim()] : []
  if (Array.isArray(v)) return v.flatMap(modelFiles)
  return isRecord(v) ? Object.values(v).flatMap(modelFiles) : []
}

const norm = (p: string): string => p.replace(/\\/g, '/').toLowerCase()

/** For one server: the folders each model file name is in. */
export type ModelIndex = Map<string, { folder: string; file: string }[]>

export function indexModels(lists: Record<string, string[]>): ModelIndex {
  const out: ModelIndex = new Map()
  for (const [folder, files] of Object.entries(lists)) {
    for (const file of files) {
      const key = norm(file)
      const have = out.get(key)
      if (have) have.push({ folder, file })
      else out.set(key, [{ folder, file }])
    }
  }
  return out
}

export async function workflowNeed(
  graph: ApiGraph,
  info: Record<string, unknown>,
  index: ModelIndex | undefined,
  sizeOf: (folder: string, file: string) => Promise<number | undefined>
): Promise<WorkflowNeed> {
  // per file name: the sizes of the files it can stand for, largest first, and the inputs that name it
  const sizes = new Map<string, { sizes: number[]; uses: Set<string> }>()
  let reason: string | undefined
  const title = (id: string): string => String(graph[id]._meta?.title ?? graph[id].class_type)
  for (const id of usedNodes(graph, info)) {
    const node = graph[id]
    const cls = node.class_type
    if (DEVICE_NODE.test(cls)) reason ??= `"${title(id)}" spreads the work over devices`
    const named = Object.entries(node.inputs).flatMap(([input, v]) => (isLink(v) ? [] : modelFiles(v).map((name) => ({ input, name }))))
    const names = [...new Set(named.map((n) => n.name))]
    let resolved = 0
    for (const name of names) {
      const at = index?.get(norm(name)) ?? []
      // a name can be in several lists (two files, or one folder listed twice)
      const found: number[] = []
      for (const m of at) {
        const s = await sizeOf(m.folder, m.file)
        if (s !== undefined) found.push(s)
      }
      if (found.length === 0) reason ??= at.length === 0 ? `"${title(id)}" names a model file the server does not list` : `the size of a model file in "${title(id)}" is not known`
      else {
        const entry = sizes.get(norm(name)) ?? { sizes: found.sort((a, b) => b - a), uses: new Set<string>() }
        for (const n of named) if (n.name === name) entry.uses.add(`${cls}|${n.input}`)
        sizes.set(norm(name), entry)
        resolved++
      }
    }
    if (resolved > 0 || names.length > 0 || API_NODES.has(cls)) continue
    const def = info[cls]
    const specs = getInputSpecs(info, cls)
    if (!isRecord(def) || !specs || def.api_node === true) continue
    const outputs = (Array.isArray(def.output) ? def.output : []).filter((t): t is string => typeof t === 'string')
    // only what is wired counts: an optional model input that is empty brings no model
    const takesModel = Object.entries(node.inputs).some(([name, v]) => {
      if (!isLink(v)) return false
      const from = info[graph[v[0]]?.class_type ?? '']
      const type = isRecord(from) && Array.isArray(from.output) ? from.output[v[1]] : undefined
      return MODEL_TYPE.test(specs[name]?.type ?? '') || (typeof type === 'string' && MODEL_TYPE.test(type))
    })
    if (takesModel) continue
    const literal = (test: RegExp): boolean => Object.entries(node.inputs).some(([name, v]) => test.test(name) && !isLink(v))
    if (outputs.some((t) => MODEL_TYPE.test(t))) reason ??= `"${title(id)}" loads a model RulZ Render cannot measure`
    else if (Object.entries(node.inputs).some(([name, v]) => MODEL_INPUT.test(name) && typeof v === 'string' && v !== '' && specs[name]?.type === 'COMBO')) {
      reason ??= `"${title(id)}" loads a model of its own`
    } else if (literal(OWN_MEMORY)) reason ??= `"${title(id)}" loads a model of its own`
    else if (literal(/^steps$/) && outputs.some((t) => t === 'IMAGE' || t === 'VIDEO' || t === 'LATENT' || t === 'AUDIO')) {
      // it samples, and no model is wired to it
      reason ??= `"${title(id)}" loads a model of its own`
    }
  }
  // Two kinds of loader that use one name ('diffusion_pytorch_model.safetensors') can mean two files: each kind counts
  // one of them, the largest first. One kind of loader reads one folder, so however often it runs it counts once.
  const all = [...sizes.values()].flatMap((e) => e.sizes.slice(0, Math.max(1, e.uses.size)))
  return { bytes: all.reduce((a, b) => a + b, 0), largest: Math.max(0, ...all), ...(reason ? { exclusive: reason } : {}) }
}

/** Node classes of the job the server does not have. */
export function missingNodes(graph: ApiGraph, info: Record<string, unknown>): string[] {
  return [...new Set(Object.values(graph).map((n) => n.class_type))].filter((c) => !Object.hasOwn(info, c)).sort()
}

const LISTS_MS = 60_000
const INFO_RETRY_MS = 30_000

/** Reads what the rules above need from the servers, and keeps it for a while: the queue asks for it every few seconds. */
export interface ServerFacts {
  info(server: ServerHandle): Promise<Record<string, unknown>>
  models(server: ServerHandle): Promise<ModelIndex | undefined>
  /** The node classes the server lacks. A server that was restarted with new nodes is asked again before any is named. */
  missing(server: ServerHandle, graph: ApiGraph): Promise<string[]>
}

export function createServerFacts(now: () => number = Date.now): ServerFacts {
  const lists = new WeakMap<object, { at: number; index: Promise<ModelIndex | undefined> }>()
  const asked = new WeakMap<object, number>()

  async function readLists(server: ServerHandle): Promise<ModelIndex | undefined> {
    const { client } = server
    const folders = await client.modelFolders?.()
    if (!folders) return undefined
    const out: Record<string, string[]> = {}
    await Promise.all(
      folders.map(async (f) => {
        out[f] = await client.listModels(f)
      })
    )
    return indexModels(out)
  }

  return {
    info: (server) => server.client.objectInfo(),
    models(server) {
      const hit = lists.get(server.client)
      if (hit && now() - hit.at < LISTS_MS) return hit.index
      const entry = { at: now(), index: readLists(server).catch(() => undefined) }
      lists.set(server.client, entry)
      void entry.index.then((i) => {
        // a failed read is not kept: the next look asks again
        if (i === undefined && lists.get(server.client) === entry) lists.delete(server.client)
      })
      return entry.index
    },
    async missing(server, graph) {
      const first = missingNodes(graph, await server.client.objectInfo())
      if (first.length === 0) return first
      if (now() - (asked.get(server.client) ?? -Infinity) < INFO_RETRY_MS) return first
      asked.set(server.client, now())
      server.client.refresh()
      return missingNodes(graph, await server.client.objectInfo())
    }
  }
}
