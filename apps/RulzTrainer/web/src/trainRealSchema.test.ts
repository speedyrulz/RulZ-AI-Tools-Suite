// The model against the repository's real settings list (apps/RulzTrainer/rulztrainer/app/settings_schema.json), shaped
// as GET /api/v1/schema serves it (schema.py build(): each entry plus form_keys from settings_form_keys.json and
// form_key; sections from the entries; `controls` from form_controls.json, schema.controls()).
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { buildLayout, raceSpecs } from './trainModel'
import { draftFixture } from './trainFixtures'
import type { ControlSpec, Schema, SchemaSetting } from './trainTypes'

const read = (name: string) => JSON.parse(readFileSync(new URL(`../../rulztrainer/app/${name}`, import.meta.url), 'utf8'))
const entries = read('settings_schema.json').settings as Omit<SchemaSetting, 'form_keys' | 'form_key'>[]
const keysOf = read('settings_form_keys.json').form_keys as Record<string, string[]>

const CONTROL_MEMBERS = ['label', 'min', 'max', 'step', 'placeholder', 'multiple', 'rows_of']
/** schema.controls(): {key: {kind: ui_kind, ...CONTROL_MEMBERS present}}. */
const controls = Object.fromEntries(
  (read('form_controls.json').controls as Record<string, unknown>[]).map((c) => [c.key as string, { kind: c.ui_kind, ...Object.fromEntries(CONTROL_MEMBERS.filter((m) => m in c).map((m) => [m, c[m]])) } as unknown as ControlSpec])
)

/** schema.form_key(): the control of the same name, else the only one, else none. */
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
    expect(shown.length).toBe(441) // 440 before 5.32.0's preview_recipe; 439 before 5.30.0's guidance_lora; 437 before 5.29.0's skip_unreadable_images and sample_sigmas; 436 before 5.21.0's signal_correction_noise; 435 before 5.20.0's cep_gamma; 434 before 4.170.0's automagic_momentum; 432 before 4.169.0's automagic_taper and automagic_taper_to; 430 before 4.168.0's keel_history and automagic_depth_rates; 434 before 4.159.0 removed Automagic 4's four settings (automagic_sensitivity_quantile, automagic_vote, automagic_max_lr_change, automagic_compile_slabs); 431 before 4.158.0's ffn_chunk_rows, audio_preservation_weight and audio_preservation_every; 426 before 4.149.0's six units of their own (save_, save_state_, sample_, probe_, training_maps_ and region_sweep_every_unit) in place of every_unit; 425 before 4.141.0's step_up_holdout; 420 before 4.127.0's nvfp4_stabilizer_rank, nvfp4_fused_lora and three high_noise_ settings; 417 before 4.126.0's keel_lookahead_step_up, keel_lookahead_holdout_band and holdout_percent; 416 before 4.124.0's every_unit; 411 before 4.122.0's five mgit_ settings (Ostris MGIT); 410 before 4.120.0's module_dropout; 406 before 4.119.0's four keel_lookahead_stage1 / stage2 _min / _max settings; 401 before 4.118.0's five keel_lookahead_holdout / _switch settings; 395, + automagic_compile_slabs (4.80.0), + the model link (transformer_link),
    // + sample_sampler, sample_lcm_noise, sample_lcm_noise_end and sample_downscale (4.81.0)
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
    // (an interval's steps-or-epochs setting is drawn inside the interval's tile, as its unit)
    const units = new Set(items.flatMap((it) => (it.unit ? [it.unit] : [])))
    expect([...units].sort()).toEqual(['probe_every_unit', 'region_sweep_every_unit', 'sample_every_unit', 'save_every_unit', 'save_state_every_unit', 'training_maps_every_unit'])
    const left = shown.filter((s) => !own.has(s.key) && !units.has(s.key)).map((s) => s.key).sort()
    expect(left.length).toBe(7)
    expect(left.filter((k) => SHARED_PAIRS.includes(k))).toEqual(['datasets', 'sample_height'])
    expect(left.filter((k) => !SHARED_PAIRS.includes(k)).every((k) => shown.find((s) => s.key === k)!.section_order === 9)).toBe(true)
  })

  it('describes every control it draws, with a kind the page knows', () => {
    const kinds = new Set(['number', 'text', 'textarea', 'select', 'radio', 'switch', 'checkbox', 'datasets', 'race_rows', 'merge_rows', 'file', 'folder'])
    const drawn = items.flatMap((it) => it.controls)
    expect(drawn.filter((k) => !controls[k])).toEqual([])
    expect(drawn.filter((k) => !kinds.has(controls[k].kind))).toEqual([])
    expect(controls.transformer_link.kind).toBe('text')
  })

  it('gives the race editor a control or a plain type for every setting a configuration may change', () => {
    const rows = controls.race_configs.rows_of!
    expect(rows.name?.kind).toBe('text')
    const members = Object.entries(rows.settings!)
    expect(members.length).toBeGreaterThan(100)
    const specs = raceSpecs(schema, draftFixture())
    // every setting with a control of a kind the pair editor can hold is offered; a few with other kinds are not
    const missing = members.filter(([k]) => !specs.has(k)).map(([k]) => k)
    expect(missing).toEqual([])
  })

  it('claims no control key twice', () => {
    const claims = new Map<string, string[]>()
    for (const sec of layout.sections) for (const g of sec.groups) for (const it of g.items) for (const k of it.controls) claims.set(k, [...(claims.get(k) ?? []), it.id])
    for (const it of layout.summaryItems) for (const k of it.controls) claims.set(k, [...(claims.get(k) ?? []), it.id])
    expect([...claims.entries()].filter(([, v]) => v.length > 1)).toEqual([])
  })
})
