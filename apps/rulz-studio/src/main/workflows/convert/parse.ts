// A workflow in ComfyUI's graph format: what the desktop saves under userdata/workflows and embeds in generated
// images. This is not the API format that POST /prompt takes; prompt.ts produces that.
// Port of comfy-core's Workflow.kt (without the canvas positions and groups, which only the layout code reads).
import { isObject, objectsIn, own, scalar, str, toInt, type JsonObject } from './json'

/** The `mode` numbers litegraph stores on a node. */
export const NodeMode = {
  ALWAYS: 0,
  /** Muted: the node does not run and gives nothing to the nodes after it. */
  NEVER: 2,
  /** Bypassed: the node does not run and its inputs are passed straight to the nodes after it. */
  BYPASS: 4
} as const

/** An input socket on a node, as saved. A socket that belongs to a widget carries widgetName. */
export interface InputSlot {
  name: string
  type: string
  linkId: string | null
  widgetName: string | null
  label: string | null
}

export interface OutputSlot {
  name: string
  type: string
}

export interface GraphLink {
  id: string
  originId: string
  originSlot: number
  targetId: string
  targetSlot: number
  type: string
}

export interface GraphNode {
  id: string
  /** A node class name such as `KSampler`, or the id of a subgraph definition. */
  type: string
  mode: number
  /** Only present when the user renamed the node. */
  title: string | null
  inputs: InputSlot[]
  outputs: OutputSlot[]
  /** Widget values in widget order. Old files have only this form. */
  widgetValues: unknown[] | null
  /** Widget values by widget name, written by current frontends. */
  namedWidgetValues: JsonObject | null
  properties: JsonObject
}

export interface Graph {
  nodes: GraphNode[]
  links: Map<string, GraphLink>
  /** By id. When an id is used twice the later node wins, as in the Kotlin map. */
  byId: Map<string, GraphNode>
}

/** One input or output of a subgraph, as seen from outside it. */
export interface SubgraphPort {
  name: string
  type: string
  linkIds: string[]
}

export interface SubgraphDefinition {
  id: string
  name: string
  inputs: SubgraphPort[]
  outputs: SubgraphPort[]
  graph: Graph
}

/** Node id that interior links use for "comes from a subgraph input". */
export const SUBGRAPH_INPUT_NODE = '-10'
/** Node id that interior links use for "goes to a subgraph output". */
export const SUBGRAPH_OUTPUT_NODE = '-20'

export interface Workflow {
  root: Graph
  subgraphs: Map<string, SubgraphDefinition>
  /** The file as parsed, for sending back as `extra_pnginfo.workflow`. Never changed by this code. */
  source: JsonObject
}

export class WorkflowFormatException extends Error {}

/** The last input with this name, which is the one the desktop keeps when a file lists a name twice. */
export function lastInput(node: GraphNode, name: string): InputSlot | undefined {
  for (let i = node.inputs.length - 1; i >= 0; i--) if (node.inputs[i].name === name) return node.inputs[i]
  return undefined
}

/** Every graph in the file: the root, then each subgraph definition. */
export function graphsOf(workflow: Workflow): Graph[] {
  return [workflow.root, ...[...workflow.subgraphs.values()].map((s) => s.graph)]
}

/** Node class names used anywhere in the file, sorted. These are the definitions a converter needs. */
export function nodeTypes(workflow: Workflow): string[] {
  const types = new Set<string>()
  for (const graph of graphsOf(workflow)) {
    for (const node of graph.nodes) if (!workflow.subgraphs.has(node.type)) types.add(node.type)
  }
  return [...types].sort()
}

/** Widgets the author pinned for App Mode (`extra.linearData.inputs`), as (node id, widget name). */
export function appModePins(workflow: Workflow): Array<[string, string]> {
  const extra = own(workflow.source, 'extra')
  const inputs = isObject(extra) ? own(extra, 'linearData') : undefined
  const rows = isObject(inputs) ? own(inputs, 'inputs') : undefined
  const pins: Array<[string, string]> = []
  for (const row of Array.isArray(rows) ? rows : []) {
    if (!Array.isArray(row)) continue
    const node = scalar(row[0])
    const widget = scalar(row[1])
    if (node !== null && widget !== null) pins.push([node, widget])
  }
  return pins
}

/** An API-format job: node id -> { class_type, inputs }. */
function looksLikeApiFormat(json: JsonObject): boolean {
  const values = Object.values(json)
  return values.length > 0 && values.some((v) => isObject(v) && typeof v.class_type === 'string' && isObject(v.inputs))
}

export function parseWorkflow(json: unknown): Workflow {
  if (!isObject(json)) throw new WorkflowFormatException('A workflow must be a JSON object.')
  if (!Array.isArray(own(json, 'nodes'))) {
    throw new WorkflowFormatException(
      looksLikeApiFormat(json)
        ? 'This is a job in API format (what is sent to the server), not a saved workflow. Open the workflow in ComfyUI and save it instead.'
        : 'This is not a graph-format workflow (it has no "nodes" list). It may already be in API format.'
    )
  }
  const subgraphs = new Map<string, SubgraphDefinition>()
  const definitions = own(json, 'definitions')
  const list = isObject(definitions) ? own(definitions, 'subgraphs') : undefined
  for (const entry of Array.isArray(list) ? list : []) {
    if (!isObject(entry)) continue
    const definition = parseSubgraph(entry)
    subgraphs.set(definition.id, definition)
  }
  return { root: parseGraph(json), subgraphs, source: json }
}

function parseSubgraph(json: JsonObject): SubgraphDefinition {
  const id = str(own(json, 'id'))
  if (id === null) throw new WorkflowFormatException('A subgraph definition has no id.')
  return {
    id,
    name: str(own(json, 'name')) ?? '',
    inputs: objectsIn(own(json, 'inputs')).map(parsePort),
    outputs: objectsIn(own(json, 'outputs')).map(parsePort),
    graph: parseGraph(json)
  }
}

function parsePort(json: JsonObject): SubgraphPort {
  const ids = own(json, 'linkIds')
  return {
    name: str(own(json, 'name')) ?? '',
    type: slotType(own(json, 'type')),
    linkIds: (Array.isArray(ids) ? ids : []).map(scalar).filter((id): id is string => id !== null)
  }
}

/** The nodes, links and ids of one graph object: the file's root, or one entry of `definitions.subgraphs`. */
export function parseGraph(json: JsonObject): Graph {
  const links = new Map<string, GraphLink>()
  const rows = own(json, 'links')
  for (const entry of Array.isArray(rows) ? rows : []) {
    const link = parseLink(entry)
    if (link) links.set(link.id, link)
  }
  const nodes = objectsIn(own(json, 'nodes')).map(parseNode)
  const byId = new Map<string, GraphNode>()
  for (const node of nodes) byId.set(node.id, node)
  return { nodes, links, byId }
}

/** Links are `[id, origin, originSlot, target, targetSlot, type]` at the root, objects in subgraphs. */
function parseLink(json: unknown): GraphLink | null {
  let fields: unknown[]
  if (Array.isArray(json)) fields = [0, 1, 2, 3, 4, 5].map((i) => json[i])
  else if (isObject(json)) fields = ['id', 'origin_id', 'origin_slot', 'target_id', 'target_slot', 'type'].map((k) => own(json, k))
  else return null
  const id = scalar(fields[0])
  const originId = scalar(fields[1])
  const originSlot = toInt(fields[2])
  const targetId = scalar(fields[3])
  const targetSlot = toInt(fields[4])
  if (id === null || originId === null || originSlot === null || targetId === null || targetSlot === null) return null
  return { id, originId, originSlot, targetId, targetSlot, type: slotType(fields[5]) }
}

function parseNode(json: JsonObject): GraphNode {
  const id = scalar(own(json, 'id'))
  if (id === null) throw new WorkflowFormatException('A node has no id.')
  const values = own(json, 'widgets_values')
  const named = own(json, 'widgets_values_named')
  const properties = own(json, 'properties')
  return {
    id,
    type: str(own(json, 'type')) ?? '',
    mode: toInt(own(json, 'mode')) ?? NodeMode.ALWAYS,
    title: str(own(json, 'title')),
    inputs: objectsIn(own(json, 'inputs')).map((slot) => {
      const widget = own(slot, 'widget')
      return {
        name: str(own(slot, 'name')) ?? '',
        type: slotType(own(slot, 'type')),
        linkId: scalar(own(slot, 'link')),
        widgetName: isObject(widget) ? str(own(widget, 'name')) : null,
        label: str(own(slot, 'label'))
      }
    }),
    outputs: objectsIn(own(json, 'outputs')).map((o) => ({ name: str(own(o, 'name')) ?? '', type: slotType(own(o, 'type')) })),
    widgetValues: Array.isArray(values) ? values : null,
    // A few node packs save their values as an object in the positional field instead.
    namedWidgetValues: isObject(named) ? named : isObject(values) ? values : null,
    properties: isObject(properties) ? properties : {}
  }
}

/** Slot types are strings, but litegraph also allows numbers and (in old files) option lists. */
function slotType(json: unknown): string {
  if (Array.isArray(json)) return json.map(scalar).filter((s): s is string => s !== null).join(',')
  return scalar(json) ?? ''
}
