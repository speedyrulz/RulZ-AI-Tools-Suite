// Small builders so each converter test can state its graph in a few lines. They produce the same JSON shapes the desktop
// saves and go through the real parser (a port of comfy-core's TestGraphs.kt).
import {
  applyValues,
  buildForm,
  convert,
  fieldId,
  parseDefinitions,
  parseWorkflow,
  type ConversionIssue,
  type ConversionResult,
  type FormField,
  type NodeDefinitions,
  type Workflow
} from '../../src/main/workflows/convert'

type Row = Record<string, unknown>

/** A plain input socket. */
export function socket(name: string, type: string, link: number | null = null): Row {
  return { name, type, link }
}

/** The input socket that belongs to a widget. */
export function widgetSocket(name: string, type: string, link: number | null = null): Row {
  return { name, type, widget: { name }, link }
}

export function output(name: string, type: string): Row {
  return { name, type }
}

export interface NodeOptions {
  inputs?: Row[]
  outputs?: Row[]
  /** Become `widgets_values_named` (and the positional list, in the same order). */
  widgets?: Record<string, unknown>
  /** Writes only the old list form. */
  positional?: unknown[]
  mode?: number
  title?: string
  properties?: Row
}

interface LinkRow {
  id: number
  from: number
  fromSlot: number
  to: number
  toSlot: number
  type: string
}

export class GraphBuilder {
  private readonly nodes: Row[] = []
  private readonly links: LinkRow[] = []
  private readonly subgraphs: Row[] = []

  constructor(private readonly insideSubgraph = false) {}

  node(id: number, type: string, options: NodeOptions = {}): void {
    const node: Row = {
      id,
      type,
      mode: options.mode ?? 0,
      ...(options.title !== undefined ? { title: options.title } : {}),
      inputs: options.inputs ?? [],
      outputs: options.outputs ?? [],
      properties: options.properties ?? {}
    }
    if (options.widgets !== undefined) {
      node.widgets_values = Object.values(options.widgets)
      node.widgets_values_named = options.widgets
    }
    if (options.positional !== undefined) node.widgets_values = options.positional
    this.nodes.push(node)
  }

  link(id: number, from: number, fromSlot: number, to: number, toSlot: number, type: string): void {
    this.links.push({ id, from, fromSlot, to, toSlot, type })
  }

  /** Declares a subgraph. Inside it, link from node -10 for its inputs and to node -20 for its outputs. */
  subgraph(id: string, inputs: Array<[string, string]>, outputs: Array<[string, string]>, build: (inner: GraphBuilder) => void): void {
    const inner = new GraphBuilder(true)
    build(inner)
    this.subgraphs.push({
      id,
      name: id,
      inputs: inputs.map(([name, type], slot) => ({
        name,
        type,
        linkIds: inner.links.filter((l) => l.from === -10 && l.fromSlot === slot).map((l) => l.id)
      })),
      outputs: outputs.map(([name, type], slot) => ({
        name,
        type,
        linkIds: inner.links.filter((l) => l.to === -20 && l.toSlot === slot).map((l) => l.id)
      })),
      nodes: inner.nodes,
      links: inner.linkJson()
    })
  }

  /** The root saves links as rows; subgraphs save them as objects. */
  private linkJson(): unknown[] {
    return this.links.map((l) =>
      this.insideSubgraph
        ? { id: l.id, origin_id: l.from, origin_slot: l.fromSlot, target_id: l.to, target_slot: l.toSlot, type: l.type }
        : [l.id, l.from, l.fromSlot, l.to, l.toSlot, l.type]
    )
  }

  json(): Row {
    return { nodes: this.nodes, links: this.linkJson(), definitions: { subgraphs: this.subgraphs }, version: 0.4 }
  }

  build(): Workflow {
    return parseWorkflow(this.json())
  }
}

export function workflow(build: (g: GraphBuilder) => void): Workflow {
  const g = new GraphBuilder()
  build(g)
  return g.build()
}

/** An input spec as `/object_info` gives it: `[type, options]`. */
export function spec(type: string, options: Row = {}): unknown[] {
  return [type, options]
}

/** A legacy combo: `[[choices], options]`. */
export function combo(...choices: string[]): unknown[] {
  return [choices, {}]
}

export interface ClassOptions {
  required?: Array<[string, unknown[]]>
  optional?: Array<[string, unknown[]]>
  displayName?: string | null
  category?: string
  outputs?: string[]
}

/** Node definitions the way the server reports them; `displayName` defaults to the class name. */
export function definitions(build: (add: (name: string, options?: ClassOptions) => void) => void): NodeDefinitions {
  const classes: Row = {}
  build((name, options = {}) => {
    const required = options.required ?? []
    const optional = options.optional ?? []
    classes[name] = {
      name,
      display_name: options.displayName === undefined ? name : options.displayName,
      input: { required: Object.fromEntries(required), optional: Object.fromEntries(optional) },
      input_order: { required: required.map(([n]) => n), optional: optional.map(([n]) => n) },
      output_node: false,
      category: options.category ?? '',
      output: options.outputs ?? []
    }
  })
  return parseDefinitions(classes)
}

export function promptOrFail(result: ConversionResult): Record<string, { inputs: Record<string, unknown>; class_type: string; _meta?: unknown }> {
  if (!result.ok) throw new Error('Expected a prompt, but the conversion was refused:\n' + result.problems.map((p) => `${p.kind}: ${p.message}`).join('\n'))
  return result.graph
}

export function problemsOrFail(result: ConversionResult): ConversionIssue[] {
  if (result.ok) throw new Error('Expected a refusal, but got a prompt')
  return result.problems
}

export function inputsOf(graph: Record<string, { inputs: unknown }>, nodeId: string): unknown {
  const node = graph[nodeId]
  if (node === undefined) throw new Error(`Node ${nodeId} is not in the prompt; it has ${Object.keys(graph).join(', ')}`)
  return node.inputs
}

/** A connection as it appears in a prompt: `["<node id>", <output slot>]`. */
export function from(nodeId: string, slot: number): [string, number] {
  return [nodeId, slot]
}

/** A value for a field that differs from its saved one, or null for a field that cannot be edited. */
export function differentValue(field: FormField): unknown {
  const value = field.savedValue
  switch (field.kind) {
    case 'int':
    case 'float': {
      if (typeof value !== 'number') return null
      const max = field.spec?.options.max
      const step = field.kind === 'int' ? 1 : 0.25
      return typeof max === 'number' && value + step > max ? value - step : value + step
    }
    case 'boolean':
      return typeof value === 'boolean' ? !value : null
    case 'text':
    case 'multiline':
      return typeof value === 'string' ? value + ' changed' : null
    case 'combo':
      return field.spec?.choices?.find((choice) => choice !== value) ?? null
    case 'readonly':
      return null
  }
}

/**
 * For each editable field, writes a different value and converts again. The prompt must change, and for a plain node
 * only in that node's own entries under that input name. A field that changes nothing would be a control that silently
 * does nothing. Returns what is wrong, by workflow, section and field name (never a value).
 */
export function checkForms(
  source: Record<string, unknown>,
  defs: NodeDefinitions,
  options: { dynamic: 'keep'; now: () => Date }
): string[] {
  const workflow = parseWorkflow(source)
  const baseline = promptOrFail(convert(workflow, defs, options))
  if (JSON.stringify(promptOrFail(convert(parseWorkflow(applyValues(source, new Map())), defs, options))) !== JSON.stringify(baseline)) return ['writing no values changes the prompt']
  const failures: string[] = []
  for (const section of buildForm(workflow, defs).sections) {
    for (const field of section.fields) {
      const other = differentValue(field)
      if (other === null) continue
      const edited = promptOrFail(convert(parseWorkflow(applyValues(source, new Map([[fieldId(field.key), other]]))), defs, options))
      const changed = changedInputs(baseline, edited)
      const where = `${section.title} / ${field.name}`
      if (changed.length === 0) {
        failures.push(`${where} changes nothing in the prompt`)
        continue
      }
      // A value typed on an instance may feed several inner nodes, under their own input names. A save node's file name
      // can quote other widgets (`%KSampler.seed%`), so it may change too.
      // Likewise the batch loader of the RulZ pack sends its image list only while output_mode is on.
      const coupled = (node: string, input: string): boolean =>
        input === 'filename_prefix' || (input === 'image_list' && baseline[node]?.class_type === 'LoadImageBatchHEIC')
      const stray = field.promoted
        ? changed.filter(([node, input]) => !coupled(node, input) && !section.nodeIds.some((id) => node.startsWith(`${id}:`)))
        : changed.filter(([node, input]) => !coupled(node, input) && (!section.nodeIds.includes(node) || input !== field.name))
      if (stray.length > 0) failures.push(`${where} also changes ${JSON.stringify(stray)}`)
    }
  }
  return failures
}

function changedInputs(a: Record<string, { inputs: Record<string, unknown> }>, b: Record<string, { inputs: Record<string, unknown> }>): Array<[string, string]> {
  const result = new Map<string, [string, string]>()
  for (const id of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const inA = a[id]?.inputs ?? {}
    const inB = b[id]?.inputs ?? {}
    for (const name of new Set([...Object.keys(inA), ...Object.keys(inB)])) {
      if (JSON.stringify(inA[name]) !== JSON.stringify(inB[name])) result.set(JSON.stringify([id, name]), [id, name])
    }
  }
  return [...result.values()]
}
