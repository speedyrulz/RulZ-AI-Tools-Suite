// The converter against the owner's own workflows and jobs, recorded from the real frontend. Private: runs only when the
// STUDIO_WORKFLOW_RECORDINGS environment variable names a folder with workflows/, prompts/, history/ (each {graph,
// prompt}) and object_info.json, and is skipped otherwise. The recordings hold private prompts and file names (and keys),
// so nothing here prints a value: a difference is named by workflow, node id, class and input name only.
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { buildForm, convert, nameWidgets, parseDefinitions, parseWorkflow, type ConversionIssue, type ConversionResult } from '../src/main/workflows/convert'
import { checkForms } from './helpers/workflowGraphs'

const dir = process.env.STUDIO_WORKFLOW_RECORDINGS
const enabled = dir !== undefined && dir !== '' && existsSync(join(dir, 'object_info.json'))

type Graph = Record<string, { class_type: string; inputs: Record<string, unknown>; _meta?: unknown }>

interface Outcome {
  kind: 'workflow' | 'history'
  name: string
  status: 'matches' | 'differs' | 'refused'
  differences: string[]
  refusals: string[]
  warnings: string[]
  tolerated: number
  orderDiffers: boolean
}

const outcomes: Outcome[] = []
const formNotes: string[] = []

const readJson = (...parts: string[]): unknown => JSON.parse(readFileSync(join(dir ?? '', ...parts), 'utf8'))
const jsonFiles = (folder: string): string[] => (existsSync(join(dir ?? '', folder)) ? readdirSync(join(dir ?? '', folder)).filter((f) => f.endsWith('.json')).sort() : [])

function sameJson(a: unknown, b: unknown): boolean {
  return JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b))
}

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys)
  if (typeof value === 'object' && value !== null) {
    return Object.fromEntries(Object.entries(value).sort(([x], [y]) => (x < y ? -1 : x > y ? 1 : 0)).map(([k, v]) => [k, sortKeys(v)]))
  }
  return value
}

const maskDigits = (text: string): string => text.replace(/\d/g, '#')

/**
 * Names every difference between two prompts by node id, class and input name, never by value. A text input that goes
 * through the dynamic prompt rule is chosen at random by the frontend on every run, and a file name prefix with a date
 * holds the day of the recording, so those two cases are compared as far as can be told (a date prefix with its digits
 * masked) and counted as tolerated, as the Kotlin golden test does for history pairs.
 *
 * Two more things are not compared, because the file cannot hold them:
 *  - The order of the nodes: the frontend lists the nodes inside subgraph instances in its own execution order, the
 *    converter in file order. The server does not depend on it. Counted in `orderDiffers`.
 *  - `_meta` pack details (cnr_id, ver, aux_id) that the frontend filled in at load for a node whose saved properties
 *    lack them (the installed pack's version, the server's version for core nodes). The server ignores `_meta`. Counted
 *    in `tolerated` when that is the only difference.
 */
function compare(actual: Graph, expected: Graph, dynamic: Set<string>): { differences: string[]; tolerated: number; orderDiffers: boolean } {
  const differences: string[] = []
  let tolerated = 0
  let orderDiffers = false
  if (JSON.stringify(Object.keys(actual)) !== JSON.stringify(Object.keys(expected))) orderDiffers = true
  for (const id of new Set([...Object.keys(expected), ...Object.keys(actual)])) {
    const want = expected[id]
    const got = actual[id]
    if (want === undefined) differences.push(`node ${id} (${got?.class_type}) should not be in the prompt`)
    else if (got === undefined) differences.push(`node ${id} (${want.class_type}) is missing`)
    else {
      if (got.class_type !== want.class_type) differences.push(`node ${id} (${want.class_type}) has another class_type`)
      if (!sameJson(got._meta, want._meta)) {
        if (onlyPackDetailsAdded(got._meta, want._meta)) tolerated++
        else differences.push(`node ${id} (${want.class_type}) _meta differs`)
      }
      for (const name of new Set([...Object.keys(want.inputs), ...Object.keys(got.inputs)])) {
        const a = got.inputs[name]
        const b = want.inputs[name]
        if (sameJson(a, b)) continue
        const bothText = typeof a === 'string' && typeof b === 'string'
        if (bothText && dynamic.has(JSON.stringify([id, name]))) tolerated++
        else if (bothText && name === 'filename_prefix' && maskDigits(a) === maskDigits(b)) tolerated++
        else if (a === undefined) differences.push(`node ${id} (${want.class_type}) input "${name}" is missing`)
        else if (b === undefined) differences.push(`node ${id} (${want.class_type}) input "${name}" should not be there`)
        else differences.push(`node ${id} (${want.class_type}) input "${name}" differs`)
      }
    }
  }
  return { differences, tolerated, orderDiffers }
}

const PACK_DETAILS = ['cnr_id', 'aux_id', 'ver']

/** True when `want` is `got` plus some of the pack details the frontend adds at load. */
function onlyPackDetailsAdded(got: unknown, want: unknown): boolean {
  if (typeof got !== 'object' || got === null || typeof want !== 'object' || want === null) return false
  const have = got as Record<string, unknown>
  const wanted = want as Record<string, unknown>
  return Object.keys(have).every((k) => sameJson(have[k], wanted[k])) && Object.keys(wanted).every((k) => k in have || PACK_DETAILS.includes(k))
}

const describeIssue = (issue: ConversionIssue): string => `${issue.kind} at node ${issue.nodeId} (${issue.nodeType}): ${issue.message}`

function record(kind: Outcome['kind'], name: string, workflowJson: unknown, expected: Graph, defs: ReturnType<typeof parseDefinitions>): Outcome {
  const options = { now: () => new Date(2026, 11, 15, 12, 0, 0) }
  const workflow = parseWorkflow(workflowJson)
  const result: ConversionResult = convert(workflow, defs, options)
  const warnings = result.warnings.map((w) => `${w.kind} at node ${w.nodeId} (${w.nodeType})`)
  if (!result.ok) {
    return { kind, name, status: 'refused', differences: [], refusals: result.problems.map(describeIssue), warnings, tolerated: 0, orderDiffers: false }
  }
  const kept = convert(workflow, defs, { ...options, dynamic: 'keep' })
  const dynamic = new Set((kept.ok ? kept.dynamic : []).map((d) => JSON.stringify([d.node, d.input])))
  const { differences, tolerated, orderDiffers } = compare(result.graph as Graph, expected, dynamic)
  return { kind, name, status: differences.length === 0 ? 'matches' : 'differs', differences, refusals: [], warnings, tolerated, orderDiffers }
}

describe.skipIf(!enabled)('private recordings', () => {
  const defs = enabled ? parseDefinitions(readJson('object_info.json') as Record<string, unknown>) : parseDefinitions({})

  describe('saved workflows convert like the frontend', () => {
    for (const file of jsonFiles('workflows')) {
      it(file.replace(/\.json$/, ''), () => {
        const name = file.replace(/\.json$/, '')
        if (!existsSync(join(dir ?? '', 'prompts', file))) throw new Error(`${name}: the frontend's prompt was not recorded`)
        const outcome = record('workflow', name, readJson('workflows', file), readJson('prompts', file) as Graph, defs)
        outcomes.push(outcome)
        expect(outcome.differences).toEqual([])
      })
    }
  })

  describe('queued jobs convert like the frontend', () => {
    for (const file of jsonFiles('history')) {
      it(file.replace(/\.json$/, ''), () => {
        const pair = readJson('history', file) as { graph: unknown; prompt: Graph }
        const outcome = record('history', file.replace(/\.json$/, ''), pair.graph, pair.prompt, defs)
        outcomes.push(outcome)
        expect(outcome.differences).toEqual([])
      })
    }
  })

  describe('the form of each workflow that converts', () => {
    for (const file of jsonFiles('workflows')) {
      it(file.replace(/\.json$/, ''), () => {
        const name = file.replace(/\.json$/, '')
        const source = readJson('workflows', file) as Record<string, unknown>
        const options = { dynamic: 'keep' as const, now: () => new Date(2026, 0, 2, 3, 4, 5) }
        if (!convert(parseWorkflow(source), defs, options).ok) return // refused: no form to check
        // Naming the positional-only nodes must not change the prompt, and only adds fields.
        const named = nameWidgets(source, defs)
        const before = convert(parseWorkflow(source), defs, options)
        const after = convert(parseWorkflow(named), defs, options)
        expect(after.ok && before.ok && JSON.stringify(sortKeys(after.graph)) === JSON.stringify(sortKeys(before.graph))).toBe(true)
        const gained = buildForm(parseWorkflow(named), defs).fields.length - buildForm(parseWorkflow(source), defs).fields.length
        if (gained !== 0) formNotes.push(`${name}: naming the positional widgets adds ${gained} fields`)
        const failures = checkForms(named, defs, options)
        if (failures.length > 0) formNotes.push(`${name}: ${failures.length} fields misbehave`)
        expect(failures).toEqual([])
      })
    }
  })

  afterAll(() => {
    const lines: string[] = []
    for (const kind of ['workflow', 'history'] as const) {
      const list = outcomes.filter((o) => o.kind === kind).sort((a, b) => (a.name < b.name ? -1 : 1))
      const count = (status: Outcome['status']): number => list.filter((o) => o.status === status).length
      lines.push(`${kind}: ${list.length} checked, ${count('matches')} match, ${count('differs')} differ, ${count('refused')} refused`)
      for (const o of list) {
        const detail = o.status === 'matches' ? '' : ' | ' + [...o.differences, ...o.refusals].join(' ; ')
        const extra = (o.warnings.length > 0 ? ` | warnings: ${o.warnings.join(', ')}` : '') + (o.tolerated > 0 ? ` | tolerated ${o.tolerated}` : '') + (o.orderDiffers ? ' | node order differs' : '')
        lines.push(`  ${o.status.toUpperCase().padEnd(8)} ${o.name}${detail}${extra}`)
      }
    }
    for (const note of formNotes) lines.push(`  form: ${note}`)
    console.log('\n' + lines.join('\n'))
  })
})
