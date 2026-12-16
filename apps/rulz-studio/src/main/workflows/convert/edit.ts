// Reading and writing values in a workflow file without touching anything else in it (port of comfy-core's
// WorkflowEditor), plus the step that gives positional-only nodes their widget names.
//
// Nothing here changes its argument: a changed node, graph or list is a new object and everything else is shared.
import type { NodeDefinitions } from './definitions'
import { isObject, orderIsKnown, own, sameJson, scalar, type JsonObject } from './json'
import { FRONTEND_ONLY } from './known'
import { parseFieldId, type ValueKey } from './form'
import { parseGraph, parseWorkflow, type GraphNode, type Workflow } from './parse'
import { positionalNaming } from './prompt'

function nodeOf(workflow: Workflow, key: ValueKey): GraphNode | undefined {
  const graph = key.graph === null ? workflow.root : workflow.subgraphs.get(key.graph)?.graph
  return graph?.byId.get(key.nodeId)
}

/** Whether the node `key` points at is in the file. */
export function hasNode(workflow: Workflow, key: ValueKey): boolean {
  return nodeOf(workflow, key) !== undefined
}

/** The value stored under `key`, or undefined when the node or value is not in the file. */
export function valueOf(workflow: Workflow, key: ValueKey): unknown {
  const node = nodeOf(workflow, key)
  if (node === undefined) return undefined
  switch (key.kind) {
    case 'widget':
      return own(node.namedWidgetValues, key.name)
    case 'property':
      return own(node.properties, key.name)
    case 'mode':
      return node.mode
  }
}

/** JSON equality, except that numbers compare by value: `7` and `7.0` are the same seed. */
export function sameValue(a: unknown, b: unknown): boolean {
  return sameJson(a, b)
}

/**
 * A copy of `json` with `values` written in. A widget value goes into `widgets_values_named` and, when the positional
 * list lines up with it (the desktop writes both in the same order), into `widgets_values` too, so the desktop shows the
 * same value if the file is opened there. Keys whose node is not in the file are ignored; a text that is not a field id
 * is an error, because the value would be lost without a trace.
 */
export function applyValues(json: JsonObject, values: Map<string, unknown>): JsonObject {
  if (values.size === 0) return json
  const byGraph = new Map<string | null, Array<[ValueKey, unknown]>>()
  for (const [id, value] of values) {
    const key = parseFieldId(id)
    if (key === null) throw new Error('A value was given for something that is not a field of the workflow.')
    const list = byGraph.get(key.graph)
    if (list === undefined) byGraph.set(key.graph, [[key, value]])
    else list.push([key, value])
  }
  let result = json
  const root = byGraph.get(null)
  if (root !== undefined) result = withNodes(result, root)

  const definitions = own(result, 'definitions')
  if (!isObject(definitions)) return result
  const subgraphs = own(definitions, 'subgraphs')
  if (!Array.isArray(subgraphs)) return result
  const changed = subgraphs.map((entry) => {
    if (!isObject(entry)) return entry
    const id = own(entry, 'id')
    const list = typeof id === 'string' ? byGraph.get(id) : undefined
    return list === undefined ? entry : withNodes(entry, list)
  })
  return replaceKey(result, 'definitions', replaceKey(definitions, 'subgraphs', changed))
}

/** A copy of the object with one key set; a key that is already there keeps its place. */
function replaceKey(obj: JsonObject, key: string, value: unknown): JsonObject {
  const entries = new Map(Object.entries(obj))
  entries.set(key, value)
  return Object.fromEntries(entries)
}

function withNodes(graph: JsonObject, values: Array<[ValueKey, unknown]>): JsonObject {
  const nodes = own(graph, 'nodes')
  if (!Array.isArray(nodes)) return graph
  const byNode = new Map<string, Array<[ValueKey, unknown]>>()
  for (const entry of values) {
    const list = byNode.get(entry[0].nodeId)
    if (list === undefined) byNode.set(entry[0].nodeId, [entry])
    else list.push(entry)
  }
  const changed = nodes.map((entry) => {
    if (!isObject(entry)) return entry
    const text = scalar(own(entry, 'id'))
    const list = text === null ? undefined : byNode.get(text)
    return list === undefined ? entry : withValues(entry, list)
  })
  return replaceKey(graph, 'nodes', changed)
}

function withValues(node: JsonObject, values: Array<[ValueKey, unknown]>): JsonObject {
  const fields = new Map(Object.entries(node))
  const originalNamed = own(node, 'widgets_values_named')
  const named = isObject(originalNamed) ? new Map(Object.entries(originalNamed)) : null
  const rawValues = own(node, 'widgets_values')
  const positional = Array.isArray(rawValues) ? [...rawValues] : null
  const packObject = isObject(rawValues) ? new Map(Object.entries(rawValues)) : null
  const rawProperties = own(node, 'properties')
  let properties = isObject(rawProperties) ? new Map(Object.entries(rawProperties)) : null
  const keys = isObject(originalNamed) ? Object.keys(originalNamed) : null
  // The two lists line up when they are the same length. With a whole-number widget name JSON.parse has moved that key
  // to the front, so the position of any key is unknown and the positional list is left alone.
  const aligned = keys !== null && positional !== null && keys.length === positional.length && orderIsKnown(keys)

  for (const [key, value] of values) {
    if (key.kind === 'property') {
      if (properties === null) properties = new Map()
      properties.set(key.name, value)
    } else if (key.kind === 'mode') {
      fields.set('mode', value)
    } else if (named !== null) {
      named.set(key.name, value)
      const index = keys === null ? -1 : keys.indexOf(key.name)
      if (aligned && positional !== null && index >= 0) positional[index] = value
    } else if (packObject !== null) {
      packObject.set(key.name, value)
    }
  }
  if (named !== null) fields.set('widgets_values_named', Object.fromEntries(named))
  if (positional !== null) fields.set('widgets_values', positional)
  if (packObject !== null) fields.set('widgets_values', Object.fromEntries(packObject))
  if (properties !== null) fields.set('properties', Object.fromEntries(properties))
  return Object.fromEntries(fields)
}

/**
 * A copy of a saved workflow in which each node that has only a positional `widgets_values` list gets
 * `widgets_values_named` too, when the converter's rule for that node class is certain (see `positionalNaming`). Other
 * nodes are left as they are, and nothing is guessed. Throws when `json` is not a saved workflow.
 */
export function nameWidgets(json: unknown, definitions: NodeDefinitions): JsonObject {
  const workflow = parseWorkflow(json)
  const source = workflow.source
  const named = nameGraph(source, parseGraph(source), workflow, definitions)
  let result = named === source ? { ...source } : named
  const dev = own(source, 'definitions')
  const list = isObject(dev) ? own(dev, 'subgraphs') : undefined
  if (!isObject(dev) || !Array.isArray(list)) return result
  let touched = false
  const subgraphs = list.map((entry) => {
    if (!isObject(entry)) return entry
    const after = nameGraph(entry, parseGraph(entry), workflow, definitions)
    if (after !== entry) touched = true
    return after
  })
  if (touched) result = replaceKey(result, 'definitions', replaceKey(dev, 'subgraphs', subgraphs))
  return result
}

/** One graph object (the file or a subgraph definition), returned itself when no node of it needs naming. */
function nameGraph(graphJson: JsonObject, graph: ReturnType<typeof parseGraph>, workflow: Workflow, definitions: NodeDefinitions): JsonObject {
  const raw = own(graphJson, 'nodes')
  if (!Array.isArray(raw)) return graphJson
  // parseGraph reads the nodes that are objects, in order, so the n-th parsed node is the n-th object.
  let touched = false
  let position = 0
  const changed = raw.map((entry) => {
    if (!isObject(entry)) return entry
    const parsed = graph.nodes[position++]
    if (parsed === undefined || parsed.namedWidgetValues !== null || FRONTEND_ONLY.has(parsed.type) || workflow.subgraphs.has(parsed.type)) return entry
    const definition = definitions.get(parsed.type)
    if (definition === undefined) return entry
    const naming = positionalNaming(parsed, definition)
    if (naming.kind !== 'named') return entry
    touched = true
    return replaceKey(entry, 'widgets_values_named', Object.fromEntries(naming.named))
  })
  return touched ? replaceKey(graphJson, 'nodes', changed) : graphJson
}
