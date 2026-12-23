// A saved workflow in, a snapshot out (or the reasons why not). Pure: no server, no files. Nothing it returns holds a
// value from a workflow it refused, because a refused workflow may hold a key.
import type { ApiGraph } from '@shared/types'
import { nameWidgets, parseWorkflow, WorkflowFormatException, type NodeDefinitions } from './convert'
import { convertKept, findFields, primitiveNotes } from './fields'
import { findKeys, holdsKey, keyProblem, safeText } from './keys'
import { assignRoles } from './roles'
import { PREFIX_INPUT, findSavers } from './savers'
import type { Snapshot } from './store'

export type Refusal = { ok: false; reason: 'key' | 'no-output' | 'convert'; problems: string[] }
export type Opened = { ok: true; snapshot: Snapshot } | Refusal

export interface OpenInfo {
  name: string
  path: string
  origin: string
  comfyVersion: string
  now?: () => Date
}

const refuse = (reason: Refusal['reason'], problems: string[]): Refusal => ({ ok: false, reason, problems: [...new Set(problems.map(safeText))] })

/** The file names of Studio's own savers are Studio's: empty in the snapshot, set per job when it is built. */
function withoutPrefixes(graph: ApiGraph, nodes: string[]): ApiGraph {
  const out = { ...graph }
  for (const id of nodes) out[id] = { ...out[id], inputs: { ...out[id].inputs, [PREFIX_INPUT]: '' } }
  return out
}

export function openWorkflow(json: unknown, defs: NodeDefinitions, info: OpenInfo): Opened {
  let workflow
  try {
    workflow = parseWorkflow(nameWidgets(json, defs))
  } catch (e) {
    // only the converter's own sentences: they name nodes and counts, never a value
    return refuse('convert', [e instanceof WorkflowFormatException ? e.message : 'This file is not a workflow ComfyUI saved.'])
  }
  const probe = convertKept(workflow, defs)
  if (!probe.ok) return refuse('convert', probe.problems.map((p) => p.message))
  const { savers, notes } = findSavers(probe.graph, defs)
  const probeGraph = withoutPrefixes(probe.graph, savers.map((s) => s.node))

  const keys = findKeys(probeGraph)
  if (keys.length > 0) return refuse('key', keys.map(keyProblem))
  if (savers.length === 0) {
    return refuse('no-output', [
      'This workflow has no node whose picture or video RulZ Render can bring to the gallery. Add a Save Image or Save Video node in ComfyUI and save the workflow.',
      ...notes
    ])
  }

  // the same conversion with today's date, for the file names of the other save nodes
  const real = convertKept(workflow, defs, info.now ?? (() => new Date()))
  if (!real.ok) return refuse('convert', real.problems.map((p) => p.message))
  const fields = findFields(workflow, defs, probeGraph, savers)
  assignRoles(fields, probeGraph, defs)

  const all = [...notes, ...primitiveNotes(workflow, probeGraph)]
  for (const node of Object.values(probeGraph)) {
    if (node.class_type !== 'LoadImageBatchHEIC') continue
    all.push(`"${String(node._meta?.title ?? node.class_type)}" keeps its own list of pictures, which has no field here. The list saved in ComfyUI is used.`)
  }
  const snapshot: Snapshot = {
    version: 1,
    name: info.name,
    path: info.path,
    origin: info.origin,
    comfyVersion: info.comfyVersion,
    graph: withoutPrefixes(real.graph, savers.map((s) => s.node)),
    fields,
    dynamic: real.dynamic.filter((d) => real.graph[d.node] !== undefined),
    outputs: savers,
    notes: [...new Set(all)]
  }
  // the last line of defence: whatever is written to disk is looked at as a whole, titles and labels included
  if (holdsKey(snapshot)) {
    return refuse('key', ['A name or a text in this workflow looks like an API key. Remove it in ComfyUI and save the workflow. RulZ Render never stores or sends keys.'])
  }
  return { ok: true, snapshot }
}
