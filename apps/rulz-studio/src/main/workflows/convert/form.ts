// Every widget of a workflow that ends up in the prompt and is not fed by a link, grouped by node, in file order (port of
// comfy-core's WorkflowForm.kt, without the image-batch bookkeeping that belongs to the Android app).
//
// Which nodes count follows prompt.ts: muted and bypassed nodes are left out, a muted or bypassed subgraph instance at
// the top level is not opened, and nested instances always are. A node inside a subgraph is listed once even when
// several instances use that subgraph, because its values are stored once, in the subgraph definition.
import {
  BOOLEAN,
  COMBO,
  FLOAT,
  INT,
  STRING,
  type InputSpec,
  type NodeDefinition,
  type NodeDefinitions
} from './definitions'
import { orderIsKnown, own } from './json'
import { FRONTEND_ONLY, isDisplayOnly } from './known'
import { NodeMode, SUBGRAPH_INPUT_NODE, lastInput, type Graph, type GraphNode, type SubgraphDefinition, type Workflow } from './parse'

export type ValueKind = 'widget' | 'property' | 'mode'

/** Where one value is stored in the saved workflow file. */
export interface ValueKey {
  /** The subgraph definition the node is in, or null for the top level of the workflow. */
  graph: string | null
  nodeId: string
  name: string
  /** A widget value (in `widgets_values_named` and `widgets_values`), an entry of `properties`, or the node's `mode`. */
  kind: ValueKind
}

export const CONTROL = 'control_after_generate'
const CONTROL_FILTER = 'control_filter_list'
const MAX_DEPTH = 32

export function widgetKey(graph: string | null, nodeId: string, name: string): ValueKey {
  return { graph, nodeId, name, kind: 'widget' }
}

export function modeKey(graph: string | null, nodeId: string): ValueKey {
  return { graph, nodeId, name: 'mode', kind: 'mode' }
}

const KINDS: readonly string[] = ['widget', 'property', 'mode']

// A part of an id that holds the separator is escaped, so that the text can always be taken apart again.
const escapePart = (part: string): string => part.replaceAll('%', '%25').replaceAll('|', '%7C')
const unescapePart = (part: string): string => part.replaceAll('%7C', '|').replaceAll('%25', '%')

/** A stable text form of a key, `<graph>|<nodeId>|<name>|<kind>` (graph empty for the top level). Used as the field id. */
export function fieldId(key: ValueKey): string {
  return [key.graph ?? '', key.nodeId, key.name, key.kind].map(escapePart).join('|')
}

/** The key a field id stands for, or null when the text is not one. */
export function parseFieldId(id: string): ValueKey | null {
  const parts = id.split('|')
  if (parts.length !== 4 || !KINDS.includes(parts[3])) return null
  const [graph, nodeId, name] = parts.slice(0, 3).map(unescapePart)
  return { graph: graph === '' ? null : graph, nodeId, name, kind: parts[3] as ValueKind }
}

/** A node the form walked through: one that sends something to the server, or a bypassed or muted node that could be switched back on. */
export interface FormNode {
  /** Where the node's mode is stored. */
  key: ValueKey
  /** Node class, or the subgraph definition id for a subgraph instance. */
  type: string
  /** The title the desktop shows: the user's title, else the class's display name or subgraph name. */
  title: string
  /** Titles from the top level down to this node, for subgraph interiors. */
  titlePath: string[]
  serverId: string
  mode: number
  isSubgraph: boolean
  /** The node itself and the subgraph instances it sits in, top level first. */
  chain: ValueKey[]
  definition: NodeDefinition | null
}

export function isNodeActive(node: { mode: number }): boolean {
  return node.mode !== NodeMode.NEVER && node.mode !== NodeMode.BYPASS
}

/** The control a form field needs. */
export type FieldKind = 'int' | 'float' | 'boolean' | 'text' | 'multiline' | 'combo' | 'readonly'

/**
 * An input inside a subgraph that a value typed on the instance feeds. `path` is the node ids below the instance (more
 * than one when it goes through nested instances); on the server the node is `<instance id>:<path joined by ":">`.
 * `names` are the input's name and its widget name.
 */
export interface Feed {
  path: string[]
  names: string[]
}

/** One value the user can see, and usually change, before running the workflow. */
export interface FormField {
  key: ValueKey
  /** The widget name, which is also the input name the server knows. (For a promoted value, the label of the instance's input.) */
  name: string
  kind: FieldKind
  /** The server's definition of the input, which gives limits, steps and combo choices. */
  spec: InputSpec | null
  savedValue: unknown
  /**
   * The `control_after_generate` value that changes this field after each run (seeds, mostly). For a value typed on a
   * subgraph instance this lives on the node inside the subgraph.
   */
  control: ValueKey | null
  /** The value is typed on a subgraph instance and feeds one or more nodes inside it. */
  promoted: boolean
  /** The node the value is stored on (the subgraph instance, for a promoted value). */
  node: FormNode | null
  /** The class of the node that uses the value: the node's class, or for a promoted value the inner node's. */
  targetType: string | null
  /** For a promoted value: every input inside the subgraph that it feeds. */
  feeds: Feed[]
}

/** The choices of a combo field, when the definition lists them. */
export function fieldChoices(field: FormField): unknown[] {
  return field.spec?.choices ?? []
}

/** The server marks the input as one most people leave alone. */
export function isAdvanced(field: FormField): boolean {
  return field.spec?.flag('advanced') === true
}

/** The value belongs to a node inside a subgraph definition rather than to the top level. */
export function isInterior(field: FormField): boolean {
  return field.key.graph !== null
}

/** The fields of one node, or of one subgraph instance (the values typed on the instance itself). */
export interface FormSection {
  title: string
  /** The node's id on the server, once per subgraph instance it sits in (`7:2`, `9:2`, ...). */
  nodeIds: string[]
  fields: FormField[]
}

export class WorkflowForm {
  constructor(
    readonly sections: FormSection[],
    readonly nodes: FormNode[] = []
  ) {}

  get fields(): FormField[] {
    return this.sections.flatMap((section) => section.fields)
  }

  /**
   * The field that sets input `input` of the node the server calls `serverNodeId` (`7:2` inside subgraphs): where a
   * problem the server reports for that input (`node_errors`) is shown. For an input fed by a value typed on a subgraph
   * instance, that is the instance's field. Null when the input is fed by a link or is not on the run screen.
   */
  fieldFor(serverNodeId: string, input: string | null): FormField | null {
    if (input === null) return null
    for (const section of this.sections) {
      if (!section.nodeIds.includes(serverNodeId)) continue
      const field = section.fields.find((f) => !f.promoted && f.key.name === input)
      if (field !== undefined) return field
    }
    for (const section of this.sections) {
      for (const field of section.fields) {
        if (field.feeds.length === 0) continue
        for (const instance of section.nodeIds) {
          if (field.feeds.some((feed) => feed.names.includes(input) && `${instance}:${feed.path.join(':')}` === serverNodeId)) return field
        }
      }
    }
    return null
  }
}

interface Target {
  spec: InputSpec
  control: ValueKey | null
  type: string
}

class Builder {
  private readonly sections = new Map<string, { title: string; fields: FormField[]; nodeIds: string[] }>()
  private readonly nodes = new Map<string, FormNode>()

  constructor(
    private readonly workflow: Workflow,
    private readonly definitions: NodeDefinitions
  ) {}

  run(): WorkflowForm {
    this.walk(this.workflow.root, null, [], [], [], new Set())
    return new WorkflowForm(
      [...this.sections.values()].filter((s) => s.fields.length > 0),
      [...this.nodes.values()]
    )
  }

  private walk(graph: Graph, graphId: string | null, path: string[], names: string[], chain: ValueKey[], enclosing: Set<string>): void {
    if (path.length > MAX_DEPTH) return
    for (const node of graph.nodes) {
      const serverId = [...path, node.id].join(':')
      const subgraph = this.workflow.subgraphs.get(node.type)
      const key = modeKey(graphId, node.id)
      if (subgraph !== undefined) {
        if (enclosing.has(subgraph.id)) continue // the converter refuses this workflow anyway
        const title = node.title ?? subgraph.name
        const formNode = this.record(key, node, title, [...names, title], serverId, [...chain, key], null, true)
        if (path.length === 0 && !isNodeActive(node)) continue
        this.add(graphId, node, serverId, [...names, title], () => this.promotedFields(node, graphId, subgraph, formNode))
        this.walk(subgraph.graph, subgraph.id, [...path, node.id], [...names, title], [...chain, key], new Set(enclosing).add(subgraph.id))
        continue
      }
      if (FRONTEND_ONLY.has(node.type)) continue
      const definition = this.definitions.get(node.type)
      if (definition === undefined) continue
      const title = node.title ?? definition.defaultTitle
      const formNode = this.record(key, node, title, [...names, title], serverId, [...chain, key], definition, false)
      if (!isNodeActive(node)) continue
      this.add(graphId, node, serverId, [...names, title], () => this.widgetFields(node, graphId, definition, formNode))
    }
  }

  private record(
    key: ValueKey,
    node: GraphNode,
    title: string,
    titles: string[],
    serverId: string,
    chain: ValueKey[],
    definition: NodeDefinition | null,
    isSubgraph: boolean
  ): FormNode {
    const id = fieldId(key)
    let formNode = this.nodes.get(id)
    if (formNode === undefined) {
      formNode = { key, type: node.type, title, titlePath: titles, serverId, mode: node.mode, isSubgraph, chain, definition }
      this.nodes.set(id, formNode)
    }
    return formNode
  }

  private add(graphId: string | null, node: GraphNode, serverId: string, titles: string[], fields: () => FormField[]): void {
    // The key says which graph and node; a subgraph's own id can never be mistaken for the top level.
    const id = `${graphId === null ? 'root' : `in:${graphId}`}|${node.id}`
    let section = this.sections.get(id)
    if (section === undefined) {
      section = { title: titles.join(' › '), fields: fields(), nodeIds: [] }
      this.sections.set(id, section)
    }
    section.nodeIds.push(serverId)
  }

  private widgetFields(node: GraphNode, graphId: string | null, definition: NodeDefinition, formNode: FormNode): FormField[] {
    // Old files without named values are not offered fields here; the converter's nameWidgets step names them first.
    const named = node.namedWidgetValues
    if (named === null) return []
    const names = Object.keys(named)
    // JSON.parse lists whole-number keys first, so with such a name the saved order is lost and "the control widget is
    // saved right after the widget it drives" cannot be read. No control is then claimed for any widget of the node.
    const knowsOrder = orderIsKnown(names)
    const fields: FormField[] = []
    names.forEach((name, index) => {
      if (name === CONTROL || name === CONTROL_FILTER) return
      const spec = definition.widget(name, (other) => own(named, other))
      if (spec === undefined) return
      if (isLinked(node, name) || isDisplayOnly(node.type, name)) return
      // The control widget is saved right after the widget it drives.
      const control = knowsOrder && names[index + 1] === CONTROL ? widgetKey(graphId, node.id, CONTROL) : null
      fields.push({
        key: widgetKey(graphId, node.id, name),
        name,
        kind: kindOf(spec),
        spec,
        savedValue: own(named, name),
        control,
        promoted: false,
        node: formNode,
        targetType: node.type,
        feeds: []
      })
    })
    return fields
  }

  /** The values typed on a subgraph instance for inputs that nothing is wired to. */
  private promotedFields(instance: GraphNode, graphId: string | null, subgraph: SubgraphDefinition, formNode: FormNode): FormField[] {
    const fields: FormField[] = []
    subgraph.inputs.forEach((port, index) => {
      const slot = lastInput(instance, port.name)
      if (slot === undefined || slot.widgetName === null || slot.linkId !== null) return
      const widget = slot.widgetName
      const named = own(instance.namedWidgetValues, widget)
      let value = named
      if (value === undefined) {
        const position = instance.inputs.filter((s) => s.widgetName !== null).indexOf(slot)
        value = instance.widgetValues !== null && position >= 0 && position < instance.widgetValues.length ? instance.widgetValues[position] : undefined
      }
      if (value === undefined) return
      // A value that is only in the positional list (an old file) can be shown but not written back by name, so a
      // change would be shown and then not sent. It is listed without a definition, which every control treats as read-only.
      const target = named === undefined ? null : this.promotedTarget(subgraph, index, new Set())
      const spec = target?.spec ?? null
      const feeds: Feed[] = []
      this.promotedFeeds(subgraph, index, [], feeds)
      fields.push({
        key: widgetKey(graphId, instance.id, widget),
        name: slot.label ?? port.name,
        kind: spec === null ? 'readonly' : kindOf(spec),
        spec,
        savedValue: value,
        control: target?.control ?? null,
        promoted: true,
        node: formNode,
        targetType: target?.type ?? null,
        feeds
      })
    })
    return fields
  }

  /** Every input that the subgraph's input number `port` is wired to, through nested instances. `path` is how to get to `subgraph` from the instance. */
  private promotedFeeds(subgraph: SubgraphDefinition, port: number, path: string[], out: Feed[]): void {
    if (path.length > MAX_DEPTH) return
    const graph = subgraph.graph
    for (const link of graph.links.values()) {
      if (link.originId !== SUBGRAPH_INPUT_NODE || link.originSlot !== port) continue
      const node = graph.byId.get(link.targetId)
      if (node === undefined) continue
      const slot = node.inputs.find((s) => s.linkId === link.id) ?? node.inputs[link.targetSlot]
      if (slot === undefined) continue
      const nested = this.workflow.subgraphs.get(node.type)
      if (nested !== undefined) {
        const inner = nested.inputs.findIndex((p) => p.name === slot.name)
        if (inner >= 0) this.promotedFeeds(nested, inner, [...path, node.id], out)
        continue
      }
      out.push({ path: [...path, node.id], names: [slot.name, ...(slot.widgetName === null ? [] : [slot.widgetName])].filter((n, i, all) => all.indexOf(n) === i) })
    }
  }

  /** The widget inside a subgraph that the subgraph's input number `port` feeds, through nested instances. */
  private promotedTarget(subgraph: SubgraphDefinition, port: number, visited: Set<string>): Target | null {
    const visit = `${subgraph.id}:${port}`
    if (visited.has(visit)) return null
    visited.add(visit)
    const graph = subgraph.graph
    for (const link of graph.links.values()) {
      if (link.originId !== SUBGRAPH_INPUT_NODE || link.originSlot !== port) continue
      const node = graph.byId.get(link.targetId)
      if (node === undefined) continue
      const slot = node.inputs.find((s) => s.linkId === link.id) ?? node.inputs[link.targetSlot]
      if (slot === undefined) continue
      const nested = this.workflow.subgraphs.get(node.type)
      if (nested !== undefined) {
        const inner = nested.inputs.findIndex((p) => p.name === slot.name)
        if (inner >= 0) {
          const found = this.promotedTarget(nested, inner, visited)
          if (found !== null) return found
        }
        continue
      }
      const definition = this.definitions.get(node.type)
      if (definition === undefined) continue
      const name = slot.widgetName ?? slot.name
      const named = node.namedWidgetValues
      const spec = definition.widget(name, (other) => own(named, other))
      if (spec === undefined) continue
      const names = named === null ? [] : Object.keys(named)
      const at = names.indexOf(name)
      const hasControl = orderIsKnown(names) && at >= 0 && names[at + 1] === CONTROL
      return { spec, control: hasControl ? widgetKey(subgraph.id, node.id, CONTROL) : null, type: node.type }
    }
    return null
  }
}

function isLinked(node: GraphNode, widget: string): boolean {
  return node.inputs.some((slot) => (slot.name === widget || slot.widgetName === widget) && slot.linkId !== null)
}

function kindOf(spec: InputSpec): FieldKind {
  switch (spec.type) {
    case INT:
      return 'int'
    case FLOAT:
      return 'float'
    case BOOLEAN:
      return 'boolean'
    case STRING:
      return spec.flag('multiline') ? 'multiline' : 'text'
    // An empty choice list (no files of that kind on the server) leaves nothing to pick.
    case COMBO:
      return spec.choices === null || spec.choices.length === 0 ? 'readonly' : 'combo'
    // Changing a dynamic combo changes which inputs exist, so those are shown but not changed.
    default:
      return 'readonly'
  }
}

export function buildForm(workflow: Workflow, definitions: NodeDefinitions): WorkflowForm {
  return new Builder(workflow, definitions).run()
}
