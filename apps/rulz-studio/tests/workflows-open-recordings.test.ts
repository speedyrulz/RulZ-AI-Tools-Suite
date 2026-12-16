// Studio's own half of the workflow path (open, targets, memory, build) against the owner's recorded workflows. Private:
// runs only when STUDIO_WORKFLOW_RECORDINGS names the folder (see workflows-convert-recordings.test.ts). The recordings
// hold private prompts and file names, so nothing here prints a value or a workflow's file name: workflows are numbered
// in file name order, and a difference is named by node id, class and input name only. STUDIO_WORKFLOW_REPORT names a
// file for a table with the names in it, for the owner's own eyes.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import type { ApiGraph } from '../src/shared/types'
import { buildWorkflow } from '../src/main/workflows/build'
import { parseDefinitions } from '../src/main/workflows/convert'
import { SAVE_NODES } from '../src/main/workflows/convert/known'
import { indexModels, workflowNeed } from '../src/main/workflows/needs'
import { openWorkflow } from '../src/main/workflows/open'
import { MODEL_FILE } from '../src/main/workflows/roles'
import { canonicalJson, compareKey } from '../src/main/workflows/store'

const dir = process.env.STUDIO_WORKFLOW_RECORDINGS ?? ''
const enabled = dir !== '' && existsSync(join(dir, 'object_info.json'))
const read = (...parts: string[]): unknown => JSON.parse(readFileSync(join(dir, ...parts), 'utf8'))
const rows: string[] = []

describe.skipIf(!enabled)('the owner\'s recorded workflows', () => {
  const info = enabled ? (read('object_info.json') as Record<string, unknown>) : {}
  const defs = parseDefinitions(info)
  const files = enabled ? readdirSync(join(dir, 'workflows')).filter((f) => f.endsWith('.json')).sort() : []
  // every model file some node offers counts as a known file of 4 GiB: the memory rule is then about the nodes alone
  const names = new Set<string>()
  const collect = (v: unknown): void => {
    if (typeof v === 'string') {
      if (MODEL_FILE.test(v)) names.add(v)
    } else if (typeof v === 'object' && v !== null) Object.values(v).forEach(collect)
  }
  collect(info)
  const index = indexModels({ all: [...names] })

  it.each(files.map((f, i) => [i + 1, f] as const))('workflow %i', async (n, file) => {
    const json = read('workflows', file)
    const t0 = performance.now()
    const r = openWorkflow(json, defs, { name: file.replace(/\.json$/i, ''), path: file, origin: 'test', comfyVersion: 'x' })
    const ms = Math.round(performance.now() - t0)
    if (!r.ok) {
      rows.push(`| ${file} | refused (${r.reason}) | | | | | ${ms} ms |`)
      expect(r.problems.length).toBeGreaterThan(0)
      return
    }
    const s = r.snapshot
    const need = await workflowNeed(s.graph, info, index, async () => 4 * 1024 ** 3)
    const readonly = s.fields.filter((f) => f.kind === 'readonly').length
    const outs = s.outputs.map((o) => o.kind).join(', ')
    const roles = ['prompt', 'negative', 'picture', 'seed', 'size', 'model', 'lora', 'loraStrength'].map((k) => s.fields.filter((f) => f.role === k).length).join('/')
    rows.push(`| ${file} | opens | ${s.fields.length} | ${readonly} | ${outs} | ${need.exclusive ?? 'no'} | ${ms} ms | ${roles} | ${s.notes.length} |`)

    // saved values written to their targets give the job that was recorded
    const values = Object.fromEntries(s.fields.filter((f) => f.kind !== 'readonly' && f.value !== null).map((f) => [f.id, f.value as string | number | boolean]))
    const built = buildWorkflow(s, values, '20260101-120000-abcd')
    expect(canonicalJson(buildWorkflow(s, values, '20260101-120000-abcd'))).toBe(canonicalJson(built))
    const want = read('prompts', file) as ApiGraph | { prompt: ApiGraph }
    const expected = ('prompt' in want && !('class_type' in want.prompt) ? want.prompt : want) as ApiGraph
    const dynamic = new Set(s.dynamic.map((d) => JSON.stringify([d.node, d.input])))
    const seeds = new Set(s.fields.filter((f) => f.seedMode).flatMap((f) => f.targets.map((t) => JSON.stringify([t.node, t.input]))))
    const different: string[] = []
    for (const id of new Set([...Object.keys(expected), ...Object.keys(built.graph)])) {
      const a = built.graph[id]
      const b = expected[id]
      if (!a || !b || a.class_type !== b.class_type) {
        different.push(`node ${id}`)
        continue
      }
      for (const name of new Set([...Object.keys(a.inputs), ...Object.keys(b.inputs)])) {
        const key = JSON.stringify([id, name])
        if (dynamic.has(key) || seeds.has(key) || (name === 'filename_prefix' && (SAVE_NODES.has(a.class_type) || a.class_type === 'VHS_VideoCombine'))) continue
        if (canonicalJson(a.inputs[name]) !== canonicalJson(b.inputs[name])) different.push(`node ${id} (${a.class_type}) ${name}`)
      }
    }
    expect(different, `workflow ${n}`).toEqual([])

    // opening it again finds nothing changed, and tomorrow's date is no change either
    const again = openWorkflow(json, defs, { name: 'other', path: file, origin: 'test', comfyVersion: 'y', now: () => new Date(2030, 5, 5) })
    expect(again.ok && compareKey(again.snapshot)).toBe(compareKey(s))
  })

  afterAll(() => {
    const to = process.env.STUDIO_WORKFLOW_REPORT
    if (to) writeFileSync(to, rows.join('\n'))
  })
})
