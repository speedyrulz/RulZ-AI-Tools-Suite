// Turns a graph-format workflow into the API prompt the server runs, the way the desktop frontend does when you press
// Queue (frontend `graphToPrompt`; the recorded cases come from 1.61.17). Port of comfy-core's PromptBuilder.kt.
//
// In short: every active node becomes one entry holding its widget values and, for each connected input, the id and
// output slot of the node that feeds it. Getting there means flattening subgraph instances (inner node 2 of instance 7
// becomes `7:2`), passing links through bypassed nodes and reroutes, dropping links from muted nodes, and using the
// value typed on a subgraph instance for inputs it exposes.
//
// The converter does not guess. When it meets something it has no verified rule for, the result is a refusal with the
// node and the reason. No message here holds a widget value (a prompt, a file name, a key): only names, ids and counts.
import type { ApiGraph, ApiNode } from '@shared/types'
import { InputSpec, DYNAMIC_COMBO, COMBO, type NodeDefinition, type NodeDefinitions } from './definitions'
import { isObject, isTruthy, own, primContent, str } from './json'
import {
  FRONTEND_ONLY,
  NEEDS_DESKTOP,
  PRIMITIVE,
  PRIMITIVE_REPLACE_PROPERTY,
  SAVE_NODES,
  isDisplayOnly,
  isSentAsSaved,
  outgoingExtension,
  serializedValue,
  unsavedValues
} from './known'
import {
  NodeMode,
  SUBGRAPH_INPUT_NODE,
  SUBGRAPH_OUTPUT_NODE,
  graphsOf,
  lastInput,
  type Graph,
  type GraphLink,
  type GraphNode,
  type SubgraphDefinition,
  type SubgraphPort,
  type Workflow
} from './parse'
import { PackMetadata, SlotTypes, replacePlaceholders, resolveDynamicPrompt } from './text'

export type IssueKind =
  /** The node's class is not installed on the server, and it is not a known frontend-only node. */
  | 'UNKNOWN_NODE_TYPE'
  /** The node gets its value from something only the desktop UI can do, such as a webcam capture. */
  | 'NEEDS_DESKTOP'
  /** A link, slot or subgraph that the file refers to does not exist. */
  | 'BROKEN_LINK'
  /** Following the links leads back to where it started. */
  | 'CIRCULAR_REFERENCE'
  /** A construct this converter has no verified rule for. */
  | 'UNSUPPORTED'
  /** An old file whose widget values cannot be matched to inputs with certainty. */
  | 'AMBIGUOUS_WIDGET_VALUES'
  /** A saved widget the server does not declare. Sent as saved, which is the frontend's default. */
  | 'UNDECLARED_WIDGET'
  /** An input added to the node class after the workflow was saved. The class default is sent. */
  | 'DEFAULT_USED'

/** Whether a kind of issue stops the conversion. */
export const BLOCKING: Record<IssueKind, boolean> = {
  UNKNOWN_NODE_TYPE: true,
  NEEDS_DESKTOP: true,
  BROKEN_LINK: true,
  CIRCULAR_REFERENCE: true,
  UNSUPPORTED: true,
  AMBIGUOUS_WIDGET_VALUES: true,
  UNDECLARED_WIDGET: false,
  DEFAULT_USED: false
}

/** Something the converter noticed about one node while building a prompt. */
export interface ConversionIssue {
  kind: IssueKind
  /** The node's id in the prompt, for example `7` or `7:2` for a node inside subgraph instance 7. */
  nodeId: string | null
  nodeType: string | null
  /** A full sentence that can be shown to the user as it is. */
  message: string
}

/** An input whose value is text that goes through the frontend's dynamic prompt rule (`{a|b}`). */
export interface DynamicInput {
  node: string
  input: string
}

export type ConversionResult =
  | {
      ok: true
      /** What the desktop frontend would send as `prompt` in `POST /prompt`. */
      graph: ApiGraph
      /** Notes that do not stop a run. */
      warnings: ConversionIssue[]
      /** Every input of the graph that still holds text which goes through the dynamic prompt rule. */
      dynamic: DynamicInput[]
    }
  | {
      /** The workflow contains something the converter cannot translate with certainty, so no prompt is produced. */
      ok: false
      problems: ConversionIssue[]
      warnings: ConversionIssue[]
    }

export interface ConvertOptions {
  /** Picks the option for `{a|b|c}` dynamic prompts. Math.random by default. */
  random?: () => number
  /** Local time for `%date:...%` in file name prefixes. */
  now?: () => Date
  /**
   * 'resolve' (default) picks an option and strips comments, as the frontend does when it queues. 'keep' leaves the
   * text as saved, so a caller can resolve it later (per job, or never).
   */
  dynamic?: 'resolve' | 'keep'
}

/** Raised while following one input's links; the input is skipped and the issue recorded. */
class Refusal extends Error {
  constructor(readonly issue: ConversionIssue) {
    super(issue.message)
  }
}

/** One graph being walked: the root, or the inside of one particular subgraph instance. */
interface Scope {
  graph: Graph
  /** Ids of the subgraph instances entered to get here, outermost first. */
  path: string[]
  definition: SubgraphDefinition | null
  instance: PNode | null
}

/** An input as it exists on the live node in the desktop, which is not always how it was saved. */
interface LiveInput {
  index: number
  name: string
  type: string
  linkId: string | null
}

/** Where an input gets its data from once every bypass, reroute and subgraph border is resolved. */
type Source = { kind: 'output'; nodeId: string; slot: number } | { kind: 'value'; value: unknown }

class PNode {
  /** The id the server knows the node by. */
  readonly id: string
  inputs: LiveInput[] = []

  constructor(
    readonly saved: GraphNode,
    readonly scope: Scope,
    readonly subgraph: SubgraphDefinition | null,
    readonly definition: NodeDefinition | null
  ) {
    this.id = [...scope.path, saved.id].join(':')
  }

  get isFrontendOnly(): boolean {
    return this.subgraph !== null || FRONTEND_ONLY.has(this.saved.type)
  }

  get isActive(): boolean {
    return this.saved.mode !== NodeMode.NEVER && this.saved.mode !== NodeMode.BYPASS
  }

  get title(): string {
    return this.saved.title ?? this.definition?.defaultTitle ?? this.saved.type
  }

  describe(): string {
    return `Node ${this.id} (${this.subgraph !== null ? `subgraph "${this.subgraph.name}"` : this.title})`
  }
}

/** In a prompt a two-item list means "output N of node X", so a widget whose value is itself a list is wrapped. The server unwraps it. */
function boxed(value: unknown): unknown {
  return Array.isArray(value) ? { __value__: value } : value
}

/** Upload buttons the stock frontend adds next to a combo; `*_upload` options on an input name them. */
function uploadInputs(definition: NodeDefinition): InputSpec[] {
  return definition.inputs.filter((spec) => Object.keys(spec.options).some((key) => key.endsWith('_upload') && spec.flag(key)))
}

export type PositionalNaming =
  /** No positional list to read (none saved, or an empty one). */
  | { kind: 'none' }
  | { kind: 'named'; named: Map<string, unknown> }
  /** There is a list and it cannot be matched to inputs with certainty. */
  | { kind: 'ambiguous'; count: number }

/**
 * Old files have widget values only as a list in widget order. That order can be rebuilt for plain node classes;
 * anything less certain is not guessed.
 */
export function positionalNaming(node: GraphNode, definition: NodeDefinition): PositionalNaming {
  const values = node.widgetValues
  if (values === null || values.length === 0) return { kind: 'none' }
  const names: string[] = []
  let certain = !definition.inputs.some((spec) => spec.isDynamic)
  for (const spec of definition.inputs.filter((s) => s.isCoreWidget)) {
    names.push(spec.name)
    if (spec.flag('control_after_generate')) {
      names.push('control_after_generate')
      if (spec.type === COMBO) certain = false // may or may not be followed by a filter box
    }
  }
  // Upload buttons were not saved by older frontends, so allow the list with and without them.
  const uploadAfter = uploadInputs(definition)
  const withUploads = names.flatMap((name) => (uploadAfter.some((s) => s.name === name) ? [name, 'upload'] : [name]))
  const match = [names, withUploads].find((candidate) => candidate.length === values.length)
  if (!certain || match === undefined) return { kind: 'ambiguous', count: values.length }
  const named = new Map<string, unknown>()
  match.forEach((name, i) => named.set(name, values[i]))
  return { kind: 'named', named }
}

/** The names of the widgets of a node saved with a positional list only, when the match is certain; otherwise null. */
export function namedFromPositional(node: GraphNode, definition: NodeDefinition): Map<string, unknown> | null {
  const result = positionalNaming(node, definition)
  return result.kind === 'named' ? result.named : null
}

class Conversion {
  private readonly nodes = new Map<string, PNode>()
  private readonly issues: ConversionIssue[] = []
  private readonly dynamic: DynamicInput[] = []
  private readonly random: () => number
  private readonly now: () => Date
  private readonly keepDynamic: boolean

  constructor(
    private readonly workflow: Workflow,
    private readonly definitions: NodeDefinitions,
    options: ConvertOptions
  ) {
    this.random = options.random ?? Math.random
    this.now = options.now ?? (() => new Date())
    this.keepDynamic = options.dynamic === 'keep'
  }

  run(): ConversionResult {
    const root: Scope = { graph: this.workflow.root, path: [], definition: null, instance: null }
    for (const saved of this.workflow.root.nodes) {
      const node = this.register(saved, root)
      // A muted or bypassed instance at the top level is not opened at all. Nested instances are always opened; that
      // asymmetry is the frontend's, and it is kept on purpose.
      if (node.isActive) this.expand(node, new Set())
    }

    const prompt = new Map<string, ApiNode>()
    for (const node of this.nodes.values()) {
      if (node.isFrontendOnly || !node.isActive) continue
      const entry = this.emit(node)
      if (entry === null) continue
      prompt.set(node.id, entry)
    }
    this.dropLinksToMissingNodes(prompt)

    const seen = new Set<string>()
    const problems: ConversionIssue[] = []
    const warnings: ConversionIssue[] = []
    for (const issue of this.issues) {
      const key = JSON.stringify([issue.kind, issue.nodeId, issue.nodeType, issue.message])
      if (seen.has(key)) continue
      seen.add(key)
      ;(BLOCKING[issue.kind] ? problems : warnings).push(issue)
    }
    if (problems.length > 0) return { ok: false, problems, warnings }
    // A JavaScript object lists whole-number keys first, in numeric order, then the rest in the order they were added.
    // The frontend's prompt is such an object, and so is this one, so top-level nodes come before nodes inside
    // subgraphs without any extra work.
    return { ok: true, graph: Object.fromEntries(prompt), warnings, dynamic: this.dynamic }
  }

  private register(saved: GraphNode, scope: Scope): PNode {
    const subgraph = this.workflow.subgraphs.get(saved.type) ?? null
    const node = new PNode(saved, scope, subgraph, subgraph === null ? (this.definitions.get(saved.type) ?? null) : null)
    node.inputs = this.liveInputs(node)
    this.nodes.set(node.id, node)
    return node
  }

  private expand(instance: PNode, enclosing: Set<string>): void {
    const definition = instance.subgraph
    if (definition === null) return
    if (enclosing.has(definition.id)) {
      this.report('CIRCULAR_REFERENCE', instance, `${instance.describe()} contains itself.`)
      return
    }
    const proxies = own(instance.saved.properties, 'proxyWidgets')
    if (Array.isArray(proxies) && proxies.length > 0) {
      this.report(
        'UNSUPPORTED',
        instance,
        `${instance.describe()} exposes inner widgets in the old "proxyWidgets" form. ` +
          'Open and save the workflow on the desktop to convert it to the current form.'
      )
    }
    const scope: Scope = { graph: definition.graph, path: [...instance.scope.path, instance.saved.id], definition, instance }
    const inside = new Set(enclosing).add(definition.id)
    for (const saved of definition.graph.nodes) this.expand(this.register(saved, scope), inside)
  }

  // region Inputs as the live node has them

  /**
   * The desktop rebuilds a node's inputs from its class definition when it loads a workflow: every declared input in
   * definition order, sockets and widget sockets mixed, then whatever else was saved. The order matters only for
   * bypassed nodes, where "the input opposite this output" is a position. Rebuilding it here also restores inputs that
   * the frontend strips from the copy of the workflow it embeds in images and history.
   *
   * Frontend 1.58.5 put the plain sockets first and the widget sockets after them; 1.61.17 keeps definition order.
   * Evidence (1.61.17, private recordings): two PreviewAny nodes fed through a bypassed RulZOpenRouterVision, whose
   * saved file lists its `image` socket first (the old way) while the frontend passed nothing on, because its input at
   * the output's position (0) is the unconnected `model` widget socket. Taking the definition order fixes both and
   * changes no other result in the 42 saved workflows, 12 queued jobs and 8 public cases. The saved order is therefore
   * never used for declared inputs; it only decides the order of the extra ones.
   */
  private liveInputs(node: PNode): LiveInput[] {
    const saved = node.saved.inputs
    const { subgraph, definition } = node
    let inputs: Array<[string, string, string | null]>
    if (subgraph !== null) {
      // An instance has exactly the inputs its definition declares, matched by name.
      inputs = subgraph.inputs.map((port) => [port.name, port.type, lastInput(node.saved, port.name)?.linkId ?? null])
    } else if (definition !== null) {
      // Autogrow and match-type inputs make their own sockets; they count as "whatever else".
      const declared = definition.inputs.filter((spec) => !spec.isDynamic || spec.type === DYNAMIC_COMBO)
      const names = new Set(declared.map((spec) => spec.name))
      inputs = [
        ...declared.map((spec): [string, string, string | null] => [spec.name, spec.type, lastInput(node.saved, spec.name)?.linkId ?? null]),
        ...saved.filter((slot) => !names.has(slot.name)).map((slot): [string, string, string | null] => [slot.name, slot.type, slot.linkId])
      ]
    } else {
      inputs = saved.map((slot) => [slot.name, slot.type, slot.linkId])
    }
    return inputs.map(([name, type, linkId], index) => ({ index, name, type, linkId }))
  }

  // endregion
  // region Following links

  private resolveInput(node: PNode, input: LiveInput, visited: Set<string>, wantedType: string | null): Source | null {
    const scope = node.scope
    this.guard(visited, `${scope.definition?.id ?? 'null'}:${node.saved.id}[I]${input.index}`, node)
    if (input.linkId === null) return null
    const link = scope.graph.links.get(input.linkId)
    if (link === undefined) {
      this.refuse('BROKEN_LINK', node, `${node.describe()}: input "${input.name}" uses link ${input.linkId}, which is not in the file.`)
    }
    if (link.targetId !== node.saved.id) {
      this.refuse('BROKEN_LINK', node, `${node.describe()}: input "${input.name}" uses link ${input.linkId}, which belongs to node ${link.targetId}.`)
    }

    // The link comes from the subgraph's input node: continue outside, on the instance.
    const instance = scope.instance
    if (instance !== null && link.originId === SUBGRAPH_INPUT_NODE) {
      const port = scope.definition?.inputs[link.originSlot]
      if (port === undefined) {
        this.refuse('BROKEN_LINK', node, `${node.describe()}: input "${input.name}" uses subgraph input ${link.originSlot}, which does not exist.`)
      }
      const outer = instance.inputs.find((candidate) => candidate.name === port.name)
      if (outer === undefined) throw new Error('A subgraph instance lacks an input its own definition declares.')
      if (outer.linkId === null) return this.promotedValue(instance, port)
      return this.resolveInput(instance, outer, visited, null)
    }

    const originSaved = scope.graph.byId.get(link.originId)
    const origin = originSaved === undefined ? undefined : this.nodes.get([...scope.path, originSaved.id].join(':'))
    if (origin === undefined) {
      this.refuse('BROKEN_LINK', node, `${node.describe()}: input "${input.name}" is linked to node ${link.originId}, which is not in the file.`)
    }
    return this.resolveOutput(origin, link.originSlot, wantedType ?? input.type, visited)
  }

  /**
   * The value typed on a subgraph instance for an input nobody is wired to. Null when the instance has no widget for
   * that input; the inner node then keeps its own value.
   */
  private promotedValue(instance: PNode, port: SubgraphPort): Source | null {
    const saved = instance.saved
    const slot = lastInput(saved, port.name)
    const named = saved.namedWidgetValues
    if (named !== null) {
      // The embedded copy of a workflow leaves out unconnected widget inputs, so a missing slot with a saved value is a
      // widget too.
      const isWidget = (slot?.widgetName ?? null) !== null || (slot === undefined && Object.hasOwn(named, port.name))
      if (!isWidget) return null
      const value = own(named, slot?.widgetName ?? port.name)
      return value === undefined ? null : { kind: 'value', value }
    }
    // Old files: values are in the order of the instance's widget inputs.
    if (slot === undefined || slot.widgetName === null) return null
    const position = saved.inputs.filter((s) => s.widgetName !== null).indexOf(slot)
    const value = saved.widgetValues !== null && position >= 0 && position < saved.widgetValues.length ? saved.widgetValues[position] : undefined
    return value === undefined ? null : { kind: 'value', value }
  }

  private resolveOutput(node: PNode, slot: number, wantedType: string, visited: Set<string>): Source | null {
    this.guard(visited, `${node.scope.definition?.id ?? 'null'}:${node.saved.id}[O]${slot}`, node)
    if (node.saved.mode === NodeMode.NEVER) return null
    if (node.saved.mode === NodeMode.BYPASS) {
      const through = this.bypassInput(node, slot, wantedType)
      if (through === null) return null
      return this.resolveInput(node, through, visited, null)
    }

    const subgraph = node.subgraph
    if (subgraph !== null) {
      const port = subgraph.outputs[slot]
      if (port === undefined) this.refuse('BROKEN_LINK', node, `${node.describe()} has no output ${slot}.`)
      let inner: GraphLink | undefined
      for (const id of port.linkIds) {
        inner = subgraph.graph.links.get(id)
        if (inner !== undefined) break
      }
      if (inner === undefined) {
        inner = [...subgraph.graph.links.values()].find((l) => l.targetId === SUBGRAPH_OUTPUT_NODE && l.targetSlot === slot)
      }
      if (inner === undefined) return null
      if (inner.originId === SUBGRAPH_INPUT_NODE) {
        this.refuse(
          'UNSUPPORTED',
          node,
          `${node.describe()} wires its input straight to its output "${port.name}". ` + 'The desktop cannot queue that either; put a node in between.'
        )
      }
      const innerSaved = subgraph.graph.byId.get(inner.originId)
      const origin = innerSaved === undefined ? undefined : this.nodes.get(`${node.id}:${innerSaved.id}`)
      if (origin === undefined) {
        this.refuse('BROKEN_LINK', node, `${node.describe()}: output "${port.name}" comes from node ${inner.originId}, which is not in the subgraph.`)
      }
      return this.resolveOutput(origin, inner.originSlot, wantedType, visited)
    }

    if (FRONTEND_ONLY.has(node.saved.type)) {
      // A reroute hands on whatever arrives at the input with the same number.
      const candidate = node.inputs[slot]
      if (candidate === undefined || candidate.linkId === null) return null
      return this.resolveInput(node, candidate, visited, wantedType)
    }
    return { kind: 'output', nodeId: node.id, slot }
  }

  /**
   * Which input of a bypassed node stands in for output `slot`. The input opposite the output is preferred when its
   * type fits; otherwise the first input of exactly the wanted type, then the first compatible one. Returning an
   * unconnected input is a real outcome: nothing is passed on.
   */
  private bypassInput(node: PNode, slot: number, wantedType: string): LiveInput | null {
    const inputs = node.inputs
    const outputType = node.saved.outputs[slot]?.type ?? node.subgraph?.outputs[slot]?.type
    if (outputType === undefined) this.refuse('BROKEN_LINK', node, `${node.describe()} has no output ${slot}.`)
    if (wantedType === '*' || wantedType === '') return inputs[inputs.length > slot ? slot : 0] ?? null

    const opposite = inputs[slot]
    if (opposite !== undefined && SlotTypes.isValidConnection(opposite.type, outputType) && SlotTypes.isValidConnection(opposite.type, wantedType)) {
      return opposite
    }
    return (
      inputs.find((i) => i.type === wantedType) ??
      inputs.find((i) => SlotTypes.isValidConnection(i.type, outputType) && SlotTypes.isValidConnection(i.type, wantedType)) ??
      null
    )
  }

  private guard(visited: Set<string>, key: string, node: PNode): void {
    if (visited.has(key)) {
      this.refuse('CIRCULAR_REFERENCE', node, `${node.describe()} is part of a loop of links that leads back to itself.`)
    }
    visited.add(key)
  }

  // endregion
  // region Building one node's entry

  private emit(node: PNode): ApiNode | null {
    const type = node.saved.type
    const definition = node.definition
    if (definition === null) {
      this.report(
        'UNKNOWN_NODE_TYPE',
        node,
        `${node.describe()} has type "${type}", which is not installed on the server and is not a node this app knows how to skip.`
      )
      return null
    }
    if (NEEDS_DESKTOP.has(type)) {
      this.report('NEEDS_DESKTOP', node, `${node.describe()} takes its input from the desktop interface when the job is queued, so it cannot be run from here.`)
      return null
    }

    const inputs = new Map<string, unknown>()
    // The inputs that still hold text for the dynamic prompt rule once the links are in.
    const dynamicNames = new Set<string>()
    // Widgets first, links second: a connected input replaces the widget value, and when the link leads nowhere (a
    // muted source, say) the widget value is what the desktop sends.
    this.addWidgetValues(node, definition, inputs, dynamicNames)
    for (const input of node.inputs) {
      let source: Source | null
      try {
        source = this.resolveInput(node, input, new Set(), null)
      } catch (refusal) {
        if (!(refusal instanceof Refusal)) throw refusal
        this.issues.push(refusal.issue)
        source = null
      }
      if (source === null) continue
      dynamicNames.delete(input.name)
      inputs.set(input.name, source.kind === 'value' ? boxed(source.value) : [source.nodeId, source.slot])
    }
    for (const name of dynamicNames) this.dynamic.push({ node: node.id, input: name })

    const properties = node.saved.properties
    const meta: { title: string; [k: string]: unknown } = { title: node.title }
    const cnr = PackMetadata.cnrId(str(own(properties, 'cnr_id')))
    if (cnr !== null) meta.cnr_id = cnr
    const aux = PackMetadata.auxId(str(own(properties, 'aux_id')))
    if (aux !== null) meta.aux_id = aux
    const ver = PackMetadata.version(str(own(properties, 'ver')))
    if (ver !== null) meta.ver = ver

    return { inputs: Object.fromEntries(inputs) as ApiNode['inputs'], class_type: type, _meta: meta }
  }

  private addWidgetValues(node: PNode, definition: NodeDefinition, inputs: Map<string, unknown>, dynamicNames: Set<string>): void {
    const saved = node.saved
    let named: Map<string, unknown> | null = null
    if (saved.namedWidgetValues !== null) {
      named = new Map(Object.entries(saved.namedWidgetValues))
    } else {
      const positional = positionalNaming(saved, definition)
      if (positional.kind === 'named') named = positional.named
      else if (positional.kind === 'ambiguous') {
        this.report(
          'AMBIGUOUS_WIDGET_VALUES',
          node,
          `${node.describe()} was saved by an old version of ComfyUI, and its ${positional.count} widget values cannot be matched to inputs with certainty. ` +
            'Open and save the workflow on the desktop once.'
        )
      }
    }
    const fromPrimitives = this.legacyPrimitiveValues(node)

    for (const [name, savedValue] of named ?? []) {
      const value = fromPrimitives.has(name) ? fromPrimitives.get(name) : savedValue
      const spec = definition.widget(name, (other) => named?.get(other))
      if (spec !== undefined) {
        inputs.set(name, this.outgoing(node, spec, name, value, dynamicNames))
      } else if (this.isFrontendControl(saved, definition, name) || isDisplayOnly(saved.type, name)) {
        continue
      } else {
        // An extension's own widget. The frontend sends these unless the extension opts out.
        inputs.set(name, boxed(outgoingExtension(saved.type, name, value)))
        if (!isSentAsSaved(saved.type, name)) {
          this.report(
            'UNDECLARED_WIDGET',
            node,
            `${node.describe()}: widget "${name}" is not an input the server declares for ${saved.type}. ` +
              'It is sent as saved, which the server ignores unless the node reads extra inputs.'
          )
        }
      }
    }
    for (const [name, value] of unsavedValues(saved.type)) if (!inputs.has(name)) inputs.set(name, value)

    // A widget the class has but the file does not: the class gained an input after the save.
    for (const spec of definition.inputs) {
      if (!spec.isCoreWidget || spec.type === DYNAMIC_COMBO || inputs.has(spec.name)) continue
      const primitive = fromPrimitives.has(spec.name)
      const fallback = spec.widgetDefault()
      const value = primitive ? fromPrimitives.get(spec.name) : fallback
      if (value === undefined) continue
      inputs.set(spec.name, this.outgoing(node, spec, spec.name, value, dynamicNames))
      if ((lastInput(saved, spec.name)?.linkId ?? null) === null) {
        // The default comes from the server's definition. A value from a primitive node is the user's own: not quoted.
        this.report(
          'DEFAULT_USED',
          node,
          primitive || fallback === undefined
            ? `${node.describe()}: the workflow has no value for "${spec.name}", so the value of the primitive node wired to it is used. ` +
                'Saving the workflow on the desktop stores a value.'
            : `${node.describe()}: the workflow has no value for "${spec.name}", so the default ${JSON.stringify(fallback)} is used. ` +
                'Saving the workflow on the desktop stores a value.'
        )
      }
    }
  }

  /** Applies what the frontend does to a widget's value at queue time. */
  private outgoing(node: PNode, spec: InputSpec, name: string, value: unknown, dynamicNames: Set<string>): unknown {
    let result = serializedValue(node.saved, name, value)
    if (typeof result === 'string') {
      if (name === 'filename_prefix' && SAVE_NODES.has(node.saved.type)) {
        result = replacePlaceholders(result, this.now(), (n, w) => this.widgetText(n, w))
      } else if (spec.flag('dynamicPrompts')) {
        dynamicNames.add(name)
        if (!this.keepDynamic) result = resolveDynamicPrompt(result, this.random)
      }
    }
    if (spec.type === 'CURVE' && result !== null) return { __type__: 'CURVE', __value__: result }
    return boxed(result)
  }

  /** Widgets the stock frontend adds next to a declared one and never sends. */
  private isFrontendControl(saved: GraphNode, definition: NodeDefinition, name: string): boolean {
    if (name === 'control_after_generate' || name === 'control_filter_list') return true
    if (lastInput(saved, name)?.type.endsWith('UPLOAD') === true) return true
    return name === 'upload' && uploadInputs(definition).length > 0
  }

  /** Values pushed into this node's widgets by legacy primitive nodes wired to them. */
  private legacyPrimitiveValues(node: PNode): Map<string, unknown> {
    const result = new Map<string, unknown>()
    for (const slot of node.saved.inputs) {
      if (slot.linkId === null) continue
      const link = node.scope.graph.links.get(slot.linkId)
      if (link === undefined) continue
      const primitive = node.scope.graph.byId.get(link.originId)
      if (primitive === undefined || primitive.type !== PRIMITIVE) continue
      let value: unknown = own(primitive.namedWidgetValues, 'value')
      if (value === undefined) value = primitive.widgetValues !== null ? primitive.widgetValues[0] : undefined
      if (value === undefined) continue
      if (typeof value === 'string' && isTruthy(own(primitive.properties, PRIMITIVE_REPLACE_PROPERTY))) {
        value = replacePlaceholders(value, this.now(), (n, w) => this.widgetText(n, w))
      }
      result.set(slot.widgetName ?? slot.name, value)
    }
    return result
  }

  /** Looks up `%Node.widget%`: by "Node name for S&R" first, then by title; the first node found wins. */
  private widgetText(nodeName: string, widget: string): string | null {
    const all = graphsOf(this.workflow).flatMap((graph) => graph.nodes)
    const node =
      all.find((n) => str(own(n.properties, 'Node name for S&R')) === nodeName) ??
      all.find((n) => (n.title ?? this.definitions.get(n.type)?.defaultTitle ?? n.type) === nodeName)
    if (node === undefined) return null
    const value = own(node.namedWidgetValues, widget)
    if (value === undefined) return null
    if (value === null) return ''
    if (Array.isArray(value)) return value.map((item) => primContent(item) ?? '[object Object]').join(',')
    if (isObject(value)) return '[object Object]'
    return primContent(value)
  }

  // endregion

  /** Inputs that point at a node that did not make it into the prompt are removed, as the frontend does. */
  private dropLinksToMissingNodes(prompt: Map<string, ApiNode>): void {
    for (const [id, entry] of [...prompt]) {
      const entries = Object.entries(entry.inputs)
      // Widget values that are lists were boxed above, so a bare two-item list is always a link.
      const kept = entries.filter(([, value]) => !Array.isArray(value) || value.length !== 2 || prompt.has(primContent(value[0]) ?? ''))
      if (kept.length !== entries.length) prompt.set(id, { ...entry, inputs: Object.fromEntries(kept) })
    }
  }

  private report(kind: IssueKind, node: PNode, message: string): void {
    this.issues.push({ kind, nodeId: node.id, nodeType: node.saved.type, message })
  }

  private refuse(kind: IssueKind, node: PNode, message: string): never {
    throw new Refusal({ kind, nodeId: node.id, nodeType: node.saved.type, message })
  }
}

/** Converts a workflow to the job the server runs. The same inputs always give the same result, given `random` and `now`. */
export function convert(workflow: Workflow, definitions: NodeDefinitions, options: ConvertOptions = {}): ConversionResult {
  return new Conversion(workflow, definitions, options).run()
}

