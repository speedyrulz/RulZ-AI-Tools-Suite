// The helper buttons' anchors against the repository's real settings list (shaped as GET /api/v1/schema serves it, as in
// trainRealSchema.test.ts): a setting whose control an earlier setting claims has no item, and a button anchored only to
// it would silently never appear.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { buildLayout } from './trainModel'
import { HELPERS, PRESET_ANCHORS } from './trainHelpersModel'
import type { ControlSpec, Schema, SchemaSetting } from './trainTypes'

const read = (name: string) => JSON.parse(readFileSync(new URL(`../../rulztrainer/app/${name}`, import.meta.url), 'utf8'))
const entries = read('settings_schema.json').settings as Omit<SchemaSetting, 'form_keys' | 'form_key'>[]
const keysOf = read('settings_form_keys.json').form_keys as Record<string, string[]>
const CONTROL_MEMBERS = ['label', 'min', 'max', 'step', 'placeholder', 'multiple', 'rows_of']
const controls = Object.fromEntries(
  (read('form_controls.json').controls as Record<string, unknown>[]).map((c) => [c.key as string, { kind: c.ui_kind, ...Object.fromEntries(CONTROL_MEMBERS.filter((m) => m in c).map((m) => [m, c[m]])) } as unknown as ControlSpec])
)
const formKey = (field: string, keys: string[]) => (keys.includes(field) ? field : keys.length === 1 ? keys[0] : null)

function served(): Schema {
  const settings = [...entries]
    .sort((a, b) => a.section_order - b.section_order || a.order - b.order)
    .map((e) => ({ ...e, form_keys: keysOf[e.key] ?? [], form_key: formKey(e.key, keysOf[e.key] ?? []) }))
  const used = new Map<number, string>()
  for (const e of entries) used.set(e.section_order, e.section)
  const sections = [...used.entries()].sort((a, b) => a[0] - b[0]).map(([order, name]) => ({ name, order }))
  return { version: 1, sections, settings, controls }
}

const layout = buildLayout(served())
const places = layout.sections.flatMap((s) => s.groups.map((g) => ({ section: s.name, group: g, ids: g.items.map((i) => i.id) })))
const where = (id: string) => places.filter((p) => p.ids.includes(id))

const SECTION: Record<string, string> = {
  scan: 'Dataset', crops: 'Dataset', faces: 'Likeness', body: 'Likeness', regions: 'Likeness', model: 'Goal and model', files: 'Goal and model'
}

describe('the helper anchors are real items of the real page', () => {
  for (const h of HELPERS) {
    it(`${h.label}: its anchors are items in ${SECTION[h.id]}, all in one card`, () => {
      const real = h.anchors.filter((a) => where(a).length === 1)
      expect(real.length, `no anchor of ${h.id} is an item (${h.anchors.join(', ')})`).toBeGreaterThan(0)
      const sections = new Set(real.flatMap((a) => where(a).map((p) => p.section)))
      expect([...sections]).toEqual([SECTION[h.id]])
      // in one card, so the button is drawn once (it goes after the first anchor that card shows)
      const cards = new Set(real.flatMap((a) => where(a).map((p) => p.group)))
      expect(cards.size).toBe(1)
      // the first anchor the card holds is one of the real ones: nothing is drawn before it that is not an item
      expect(where(h.anchors.find((a) => where(a).length > 0)!)).toHaveLength(1)
    })
  }

  it('both probe prompts are items in Likeness', () => {
    for (const id of Object.values(PRESET_ANCHORS)) {
      expect(where(id).map((p) => p.section), id).toEqual(['Likeness'])
    }
  })
})
