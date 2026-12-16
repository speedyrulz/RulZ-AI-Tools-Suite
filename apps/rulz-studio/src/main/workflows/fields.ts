// The fields of a workflow's form, with the places in the job each one is written to. The places are found by trying,
// not by reasoning: the value is set to a marker, the workflow is converted again, and the inputs that now hold exactly
// the marker are the field's targets. So a value reaches the job only where the converter itself would put it.
import type { ApiGraph, NodeInputRef, SeedMode } from '@shared/types'
import type { WorkflowField, WorkflowFieldKind, WorkflowValue } from '@shared/workflows'
import {
  CONTROL,
  buildForm,
  convert,
  fieldId,
  type FormField,
  type InputSpec,
  type NodeDefinitions,
  type ValueKey,
  type Workflow,
  type ConversionResult
} from './convert'
import { sameJson } from './convert/json'
import { PRIMITIVE, SAVE_NODES } from './convert/known'
import { PREFIX_INPUT, isStudioInput, isVideoFormat, playableFormat, type Saver } from './savers'

/** A marker no workflow holds. No '%', '{' or '/', which the converter treats specially in some texts. */
const TEXT_MARK = 'rulz-studio-target-mark-7f3a91'
const INT_MARK = 918273641
const FLOAT_MARK = 918273.640625

/** One fixed time for every conversion of a probe: a date in a file name must not look like an effect of the field. */
export const PROBE_TIME = new Date(2026, 0, 1, 12, 0, 0)

export function convertKept(workflow: Workflow, defs: NodeDefinitions, now: () => Date = () => PROBE_TIME): ConversionResult {
  return convert(workflow, defs, { dynamic: 'keep', now })
}

/** Inputs whose value differs between two jobs, or null when the jobs differ in more than values. The file names of
 *  save nodes are passed over: Studio sets its own savers' names, and the others can quote another node's value. */
function changedInputs(before: ApiGraph, after: ApiGraph, owned: Set<string>): NodeInputRef[] | null {
  const isFileName = (id: string, name: string): boolean => name === PREFIX_INPUT && (owned.has(id) || SAVE_NODES.has(before[id].class_type))
  const ids = Object.keys(before)
  if (ids.length !== Object.keys(after).length) return null
  const out: NodeInputRef[] = []
  for (const id of ids) {
    const a = before[id]
    const b = after[id]
    if (b === undefined || a.class_type !== b.class_type) return null
    const names = Object.keys(a.inputs)
    if (names.length !== Object.keys(b.inputs).length) return null
    for (const name of names) {
      if (!Object.hasOwn(b.inputs, name)) return null
      if (!sameJson(a.inputs[name], b.inputs[name]) && !isFileName(id, name)) out.push({ node: id, input: name })
    }
  }
  return out
}

/** Runs `work` with one saved widget value replaced. The parsed workflow is put back afterwards, so it is parsed once
 *  for all fields; the converter reads named widget values only. */
function withValue<T>(workflow: Workflow, key: ValueKey, value: unknown, work: () => T): T | undefined {
  const graph = key.graph === null ? workflow.root : workflow.subgraphs.get(key.graph)?.graph
  const node = graph?.byId.get(key.nodeId)
  const named = node?.namedWidgetValues
  if (node === undefined || named === null || named === undefined || !Object.hasOwn(named, key.name)) return undefined
  node.namedWidgetValues = Object.fromEntries(Object.entries(named).map(([k, v]) => [k, k === key.name ? value : v]))
  try {
    return work()
  } finally {
    node.namedWidgetValues = named
  }
}

const isNumberChoice = (spec: InputSpec | null): boolean => (spec?.choices ?? []).length > 0 && (spec?.choices ?? []).every((c) => typeof c === 'number')

function marker(field: FormField): unknown {
  switch (field.kind) {
    case 'int':
      return INT_MARK
    case 'float':
      return FLOAT_MARK
    case 'boolean':
      return field.savedValue !== true
    case 'combo':
      return isNumberChoice(field.spec) ? INT_MARK : TEXT_MARK
    default:
      return TEXT_MARK
  }
}

const scalar = (v: unknown): WorkflowValue | null =>
  typeof v === 'string' || typeof v === 'boolean' || (typeof v === 'number' && Number.isFinite(v)) ? v : null

/** The field's kind for the page. A saved value of another type than the field's makes it read-only: Studio would
 *  have to guess how ComfyUI reads it. */
function kindOf(field: FormField): WorkflowFieldKind {
  const v = field.savedValue
  switch (field.kind) {
    case 'int':
    case 'float':
      return typeof v === 'number' && Number.isFinite(v) ? field.kind : 'readonly'
    case 'boolean':
      return typeof v === 'boolean' ? 'boolean' : 'readonly'
    case 'text':
    case 'multiline':
      return typeof v === 'string' ? field.kind : 'readonly'
    case 'combo':
      if (typeof v !== 'string' && typeof v !== 'number') return 'readonly'
      return field.spec?.flag('image_upload') && typeof v === 'string' ? 'image' : 'choice'
    default:
      return 'readonly'
  }
}

const numberOption = (spec: InputSpec | null, name: string): number | undefined => {
  const v = spec?.options[name]
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined
}

const safeInt = (n: number | undefined): number | undefined =>
  n === undefined ? undefined : Math.min(Number.MAX_SAFE_INTEGER, Math.max(Number.MIN_SAFE_INTEGER, n))

/** How the workflow itself changes a seed after each run. ComfyUI's 'decrement' has no counterpart: it stays fixed. */
function seedModeOf(workflow: Workflow, control: ValueKey): SeedMode {
  const graph = control.graph === null ? workflow.root : workflow.subgraphs.get(control.graph)?.graph
  const value = graph?.byId.get(control.nodeId)?.namedWidgetValues?.[CONTROL]
  return value === 'randomize' ? 'random' : value === 'increment' ? 'increment' : 'fixed'
}

const targetKey = (t: NodeInputRef): string => JSON.stringify([t.node, t.input])

/**
 * Every field of the form, in the workflow's own order. `graph` is the converted job with the same fixed time.
 * Roles are 'other' here; roles.ts sets them.
 */
export function findFields(workflow: Workflow, defs: NodeDefinitions, graph: ApiGraph, savers: Saver[]): WorkflowField[] {
  const owned = new Set(savers.map((s) => s.node))
  const out: WorkflowField[] = []
  /** Per group name: the nodes that carry it. Two Load LoRA nodes must not read as one. */
  const nodesOf = new Map<string, Set<string>>()
  const nodeOf = new Map<string, { key: string; id: string }>()
  for (const section of buildForm(workflow, defs).sections) {
    for (const field of section.fields) {
      let kind = kindOf(field)
      let targets: NodeInputRef[] = []
      if (field.kind !== 'readonly') {
        // probed for a read-only value too: a value that goes nowhere is not shown at all
        const mark = marker(field)
        const after = withValue(workflow, field.key, mark, () => convertKept(workflow, defs))
        const changed = after?.ok ? changedInputs(graph, after.graph, owned) : null
        if (changed === null) kind = 'readonly'
        else if (changed.length === 0) continue
        else if (!changed.every((t) => after?.ok && after.graph[t.node].inputs[t.input] === mark)) kind = 'readonly'
        else targets = changed
      }
      // what decides where a file of the gallery goes is Studio's, not the form's
      if (targets.some((t) => owned.has(t.node) && isStudioInput(graph[t.node].class_type, t.input))) {
        if (targets.every((t) => owned.has(t.node) && isStudioInput(graph[t.node].class_type, t.input))) continue
        kind = 'readonly'
      }
      const f: WorkflowField = {
        id: fieldId(field.key),
        label: field.name,
        group: section.title,
        kind,
        role: 'other',
        value: scalar(field.savedValue),
        targets: kind === 'readonly' ? [] : targets
      }
      if (kind === 'int' || kind === 'float') {
        const min = numberOption(field.spec, 'min')
        const max = numberOption(field.spec, 'max')
        const step = numberOption(field.spec, 'step')
        if (min !== undefined) f.min = kind === 'int' ? safeInt(min) : min
        if (max !== undefined) f.max = kind === 'int' ? safeInt(max) : max
        if (step !== undefined && step > 0) f.step = step
        if (kind === 'int' && field.control !== null) f.seedMode = seedModeOf(workflow, field.control)
      }
      const key = JSON.stringify([field.key.graph, field.key.nodeId])
      nodeOf.set(f.id, { key, id: field.key.nodeId })
      const same = nodesOf.get(f.group)
      if (same) same.add(key)
      else nodesOf.set(f.group, new Set([key]))
      out.push(f)
    }
  }
  // the number ComfyUI shows on the node tells nodes of one name apart
  for (const f of out) if ((nodesOf.get(f.group)?.size ?? 0) > 1) f.group = `${f.group} #${nodeOf.get(f.id)?.id}`
  // two fields writing one input would fight: the later one is shown only
  const taken = new Set<string>()
  for (const f of out) {
    if (f.targets.some((t) => taken.has(targetKey(t)))) {
      f.kind = 'readonly'
      f.targets = []
      delete f.seedMode
    }
    for (const t of f.targets) taken.add(targetKey(t))
  }
  return out
}

/** A sentence for each value of an active node that comes from an old primitive node: it has no field. */
export function primitiveNotes(workflow: Workflow, graph: ApiGraph): string[] {
  const out: string[] = []
  const seen = new Set<string>()
  const look = (g: Workflow['root'], prefix: string | null): void => {
    for (const node of g.nodes) {
      for (const slot of node.inputs) {
        const link = slot.linkId === null ? undefined : g.links.get(slot.linkId)
        if (link === undefined || g.byId.get(link.originId)?.type !== PRIMITIVE) continue
        // inside a subgraph the node's id in the job has the instance in front of it
        const id = Object.keys(graph).find((k) => (prefix === null ? k === node.id : k.endsWith(`:${node.id}`) && graph[k].class_type === node.type))
        if (id === undefined) continue
        const title = graph[id]._meta?.title ?? node.type
        const text = `"${slot.widgetName ?? slot.name}" of "${String(title)}" comes from a primitive node, which has no field here. The saved value is used.`
        if (!seen.has(text)) out.push(text)
        seen.add(text)
      }
    }
  }
  look(workflow.root, null)
  for (const sub of workflow.subgraphs.values()) look(sub.graph, sub.id)
  return out
}

/** The values a 'choice' or 'image' field may take on a server right now: what every input it is written to allows. */
export function choicesOf(field: WorkflowField, graph: ApiGraph, defs: NodeDefinitions): (string | number)[] {
  let out: (string | number)[] | undefined
  for (const t of field.targets) {
    const node = graph[t.node]
    const spec = node && defs.get(node.class_type)?.widget(t.input, (name) => (Object.hasOwn(node.inputs, name) ? node.inputs[name] : undefined))
    if (!spec) continue // the server lacks the node: the form says so in `servers`
    let list = (spec.choices ?? []).filter((c): c is string | number => typeof c === 'string' || typeof c === 'number')
    if (isVideoFormat(node.class_type, t.input)) list = list.filter(playableFormat)
    if (out === undefined) out = list
    else {
      const also = new Set(list)
      out = out.filter((c) => also.has(c))
    }
  }
  return out ?? []
}
