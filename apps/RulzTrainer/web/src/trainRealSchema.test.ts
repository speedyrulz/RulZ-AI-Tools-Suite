// The model against the repository's real settings list (apps/RulzTrainer/rulztrainer/app/settings_schema.json), shaped
// as GET /api/v1/schema serves it (schema.py build(): each entry plus form_keys from settings_form_keys.json and
// form_key; sections from the entries; no `controls` on a server of draft version 1).
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { buildLayout } from './trainModel'
import type { Schema, SchemaSetting } from './trainTypes'

const read = (name: string) => JSON.parse(readFileSync(new URL(`../../rulztrainer/app/${name}`, import.meta.url), 'utf8'))
const entries = read('settings_schema.json').settings as Omit<SchemaSetting, 'form_keys' | 'form_key'>[]
const keysOf = read('settings_form_keys.json').form_keys as Record<string, string[]>

/** schema.form_key(): the control of the same name, else the only one, else none. */
const formKey = (field: string, keys: string[]) => (keys.includes(field) ? field : keys.length === 1 ? keys[0] : null)

function served(): Schema {
  const settings = [...entries]
    .sort((a, b) => a.section_order - b.section_order || a.order - b.order)
    .map((e) => ({ ...e, form_keys: keysOf[e.key] ?? [], form_key: formKey(e.key, keysOf[e.key] ?? []) }))
  const used = new Map<number, string>()
  for (const e of entries) used.set(e.section_order, e.section)
  const sections = [...used.entries()].sort((a, b) => a[0] - b[0]).map(([order, name]) => ({ name, order }))
  return { version: 1, sections, settings }
}

describe('the real settings list', () => {
  const schema = served()
  const layout = buildLayout(schema)

  it('has the eight sections, in order', () => {
    expect(layout.sections.map((s) => s.order)).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
    expect(layout.sections.map((s) => s.name)).toEqual(['Goal and model', 'Dataset', 'Training', 'Adapter', 'Likeness', 'Previews and saving', 'Experiment', 'Where to run'])
  })

  // Read from the JSON's own `level`, not from the production levelShows.
  const shown = schema.settings.filter((s) => s.level !== 'config')
  const items = [...layout.sections.flatMap((s) => s.groups.flatMap((g) => g.items)), ...layout.summaryItems]
  const TOOLS = ['soup_files', 'soup_run', 'soup_rank', 'soup_strengths', 'noise_files', 'noise_run', 'noise_seeds'] // section 9, "Tool (not a setting)": not on this page by design
  const SHARED_PAIRS = ['datasets', 'sample_height'] // second setting of a pair that edits one control (dataset_dir + datasets, sample_width + sample_height)

  it('draws every control of every setting that is not level config by exactly one item', () => {
    expect(shown.length).toBe(395)
    const wrong: string[] = []
    for (const s of shown) {
      for (const k of s.form_keys) {
        if (TOOLS.includes(k)) continue
        const n = items.filter((it) => it.controls.includes(k)).length
        if (n !== 1) wrong.push(`${s.key}: ${k} drawn ${n} times`)
      }
    }
    expect(wrong).toEqual([])
  })

  it('leaves out only the five tool settings and the second of two settings that share a control: seven in all', () => {
    const own = new Set(items.map((it) => it.id))
    const left = shown.filter((s) => !own.has(s.key)).map((s) => s.key).sort()
    expect(left.length).toBe(7)
    expect(left.filter((k) => SHARED_PAIRS.includes(k))).toEqual(['datasets', 'sample_height'])
    expect(left.filter((k) => !SHARED_PAIRS.includes(k)).every((k) => shown.find((s) => s.key === k)!.section_order === 9)).toBe(true)
  })

  it('claims no control key twice', () => {
    const claims = new Map<string, string[]>()
    for (const sec of layout.sections) for (const g of sec.groups) for (const it of g.items) for (const k of it.controls) claims.set(k, [...(claims.get(k) ?? []), it.id])
    for (const it of layout.summaryItems) for (const k of it.controls) claims.set(k, [...(claims.get(k) ?? []), it.id])
    expect([...claims.entries()].filter(([, v]) => v.length > 1)).toEqual([])
  })
})
