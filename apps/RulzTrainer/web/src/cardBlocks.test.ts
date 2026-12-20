// The folding blocks of the big cards (cardBlocks.ts): the map against the repository's real settings list, and the rules
// of drawing a block (hidden ones, the owner's switch, "More", the lines of a folded block).
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import {
  CARD_BLOCKS, MORE_ID, blockDefs, blockIdOf, blockKey, blockNeed, blockNeedsFixing, blockSummary, blockYours, layoutBlocks
} from './cardBlocks'
import { buildLayout, controlKind, type Group, type Item } from './trainModel'
import { draftFixture, schemaFixture, setting } from './trainFixtures'
import type { ControlSpec, Draft, Schema, SchemaSetting } from './trainTypes'

// ---------------------------------------------------------------- the real settings list (as trainRealSchema.test.ts serves it)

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

describe('the block map against the real settings list', () => {
  const schema = served()
  const layout = buildLayout(schema)
  const groups = new Map<string, Group>(layout.sections.flatMap((s) => s.groups).map((g) => [g.id, g]))

  it('names only cards that exist', () => {
    expect(Object.keys(CARD_BLOCKS).filter((id) => !groups.has(id))).toEqual([])
  })

  it('has blocks for every card of more than eight settings, and the seventeen the owner asked for', () => {
    const big = [...groups.values()].filter((g) => g.items.length > 8).map((g) => g.id)
    expect(big.filter((id) => !(id in CARD_BLOCKS))).toEqual([])
    const asked = ['optimizer', 'regions-and-loss-watch', 'probes', 'controller', 'type-and-size', 'samples', 'memory-and-speed', 'timesteps-and-noise', 'pictures', 'race-settings', 'family-options', 'start-and-resume', 'references', 'gpus', 'isolation', 'length-and-learning-rate', 'model-files-and-downloads']
    expect(asked.filter((id) => !(id in CARD_BLOCKS))).toEqual([])
  })

  it('lists no setting twice, and no setting that does not exist (the filter is buildLayout\'s own)', () => {
    const wrong: string[] = []
    for (const [id, defs] of Object.entries(CARD_BLOCKS)) {
      const g = groups.get(id)!
      const have = new Set(g.items.map((it) => it.id))
      const seen = new Map<string, string>()
      for (const d of defs) {
        for (const k of d.keys) {
          if (!have.has(k)) wrong.push(`${id}/${d.id}: ${k} is not a setting of the card`)
          if (seen.has(k)) wrong.push(`${id}: ${k} is in ${seen.get(k)} and in ${d.id}`)
          seen.set(k, d.id)
        }
      }
    }
    expect(wrong).toEqual([])
  })

  it('leaves no setting for "More": every setting of every card with blocks is in a block', () => {
    const left: string[] = []
    for (const id of Object.keys(CARD_BLOCKS)) {
      const defs = blockDefs(groups.get(id)!, layout)!
      const more = defs.find((d) => d.id === MORE_ID)
      if (more) left.push(...more.keys.map((k) => `${id}: ${k}`))
    }
    expect(left).toEqual([])
  })

  it('has a main block of two to six settings first, unique block ids per card, and a name for every folded block', () => {
    const wrong: string[] = []
    for (const [id, defs] of Object.entries(CARD_BLOCKS)) {
      if (defs[0].id !== 'main') wrong.push(`${id}: the first block is not main`)
      if (defs[0].keys.length < 2 || defs[0].keys.length > 6) wrong.push(`${id}: main has ${defs[0].keys.length}`)
      if (defs[0].owner) wrong.push(`${id}: main has an owner`)
      if (new Set(defs.map((d) => d.id)).size !== defs.length) wrong.push(`${id}: a block id twice`)
      for (const d of defs.slice(1)) if (!d.name.trim() || d.keys.length === 0) wrong.push(`${id}/${d.id}: no name or no settings`)
    }
    expect(wrong).toEqual([])
  })

  it('has owners that are switches of the same card, each owning one block', () => {
    const wrong: string[] = []
    const owned = new Set<string>()
    for (const [id, defs] of Object.entries(CARD_BLOCKS)) {
      const g = groups.get(id)!
      for (const d of defs) {
        if (!d.owner) continue
        const it = layout.byControl.get(d.owner)
        if (!it || !g.items.includes(it)) wrong.push(`${id}/${d.id}: owner ${d.owner} is not drawn by this card`)
        else if (it.controls.length !== 1 || controlKind(d.owner, schema) !== 'switch') wrong.push(`${id}/${d.id}: owner ${d.owner} is not a single switch`)
        if (d.keys.includes(it?.id ?? '')) wrong.push(`${id}/${d.id}: the owner's own setting is also listed`)
        if (owned.has(d.owner)) wrong.push(`${d.owner} owns two blocks`)
        owned.add(d.owner)
      }
    }
    expect(wrong).toEqual([])
  })

  it('puts the experimental extras that wait for a switch in the block that switch owns', () => {
    const wrong: string[] = []
    for (const [id, defs] of Object.entries(CARD_BLOCKS)) {
      const g = groups.get(id)!
      for (const it of g.items) {
        if (!it.owner) continue
        const ownerItem = layout.byControl.get(it.owner)
        const def = defs.find((d) => d.owner === it.owner)
        const mine = defs.find((d) => d.keys.includes(it.id))
        // when a block is owned by that switch the extra must sit in it; else it may sit anywhere in its card
        if (def && ownerItem && g.items.includes(ownerItem) && mine !== def) wrong.push(`${id}: ${it.id} waits for ${it.owner} but is in ${mine?.id}`)
      }
    }
    expect(wrong).toEqual([])
  })

  it('draws every setting of the card once when the draft shows everything', () => {
    const base = draftFixture()
    const draft: Draft = { ...base, values: Object.fromEntries(entries.flatMap((e) => (keysOf[e.key] ?? []).map((k) => [k, true]))), fields: {} }
    const wrong: string[] = []
    for (const [id, g] of groups) {
      const views = layoutBlocks(g, draft, layout)
      if (!views) continue
      const drawn = views.flatMap((v) => [...v.items, ...(v.owner ? [v.owner] : [])]).map((it) => it.id)
      const itemsShown = g.items.map((it) => it.id).sort()
      if ([...drawn].sort().join() !== itemsShown.join()) wrong.push(`${id}: drawn ${drawn.length}, card has ${itemsShown.length}`)
    }
    expect(wrong).toEqual([])
  })
})

// ---------------------------------------------------------------- the rules, on the small fixture

function fixture(extra: SchemaSetting[] = []): { schema: Schema; layout: ReturnType<typeof buildLayout>; group: (id: string) => Group } {
  const base = schemaFixture()
  const schema = { ...base, settings: [...base.settings, ...extra] }
  const layout = buildLayout(schema)
  const all = layout.sections.flatMap((s) => s.groups)
  return { schema, layout, group: (id) => all.find((g) => g.id === id)! }
}

describe('drawing the blocks of a card', () => {
  it('draws none for a card without blocks (rows only)', () => {
    const f = fixture()
    expect(layoutBlocks(f.group('datasets'), draftFixture(), f.layout)).toBeNull()
  })

  it('draws the main block first, then the folded ones that have something shown', () => {
    const f = fixture()
    const g = f.group('type-and-size')
    const views = layoutBlocks(g, draftFixture(), f.layout)!
    expect(views.map((v) => v.def.id)).toEqual(['main'])
    expect(views[0].items.map((it) => it.id)).toEqual(['network_type', 'lora_rank', 'lora_alpha', 'dora'])
    expect(views[0].main).toBe(true)
  })

  it('leaves out a block whose settings the draft hides, and a hidden setting inside a block', () => {
    const f = fixture([
      setting({ key: 'lokr_factor', section: 'Adapter', section_order: 4, subgroup: 'Type and size', label: 'LoKr factor' }),
      setting({ key: 'oft_block_size', section: 'Adapter', section_order: 4, subgroup: 'Type and size', label: 'OFT block size' })
    ])
    const g = f.group('type-and-size')
    const d = draftFixture()
    d.values = { ...d.values, lokr_factor: 4, oft_block_size: 8 }
    d.fields = { ...d.fields, lokr_factor: { visible: false }, oft_block_size: { visible: false } }
    expect(layoutBlocks(g, d, f.layout)!.map((v) => v.def.id)).toEqual(['main'])
    d.fields = { ...d.fields, oft_block_size: { visible: true } }
    const views = layoutBlocks(g, d, f.layout)!
    expect(views.map((v) => v.def.id)).toEqual(['main', 'lokr-and-oft'])
    expect(views[1].items.map((it) => it.id)).toEqual(['oft_block_size'])
  })

  it('keeps a block that has only its owner switch shown (it can be turned on), with the owner left out of its settings', () => {
    const f = fixture()
    const g = f.group('regions-and-loss-watch')
    const d = draftFixture() // element_boost is off: its weight waits for it
    const views = layoutBlocks(g, d, f.layout)!
    const eb = views.find((v) => v.def.id === 'element-boost')!
    expect(eb.owner?.id).toBe('element_boost')
    expect(eb.items).toEqual([])
    expect(views.some((v) => v.main)).toBe(false) // none of this fixture's settings is in the main block
    d.values = { ...d.values, element_boost: true }
    const on = layoutBlocks(g, d, f.layout)!.find((v) => v.def.id === 'element-boost')!
    expect(on.items.map((it) => it.id)).toEqual(['element_boost_weight'])
    expect(on.items).not.toContain(on.owner)
  })

  it('puts a setting that no block lists into a last block called More', () => {
    const f = fixture([setting({ key: 'brand_new', section: 'Likeness', section_order: 5, subgroup: 'Controller', label: 'Brand new' })])
    const g = f.group('controller')
    const defs = blockDefs(g, f.layout)!
    expect(defs[defs.length - 1]).toMatchObject({ id: MORE_ID, name: 'More', keys: ['brand_new'] })
    const d = draftFixture()
    d.values = { ...d.values, brand_new: 1 }
    expect(layoutBlocks(g, d, f.layout)!.map((v) => v.def.id)).toContain(MORE_ID)
  })
})

describe('where a setting is', () => {
  const f = fixture([setting({ key: 'brand_new', section: 'Likeness', section_order: 5, subgroup: 'Controller', label: 'Brand new' })])
  it('finds the block of a setting, of an owner switch, and of one that is in no block', () => {
    const reg = f.group('regions-and-loss-watch')
    const find = (g: Group, k: string): Item => g.items.find((it) => it.id === k)!
    expect(blockIdOf(reg, find(reg, 'element_boost_weight'), f.layout)).toBe('element-boost')
    expect(blockIdOf(reg, find(reg, 'element_boost'), f.layout)).toBe('element-boost')
    const c = f.group('controller')
    expect(blockIdOf(c, find(c, 'reward_steps'), f.layout)).toBe('reward-stage')
    expect(blockIdOf(c, find(c, 'brand_new'), f.layout)).toBe(MORE_ID)
    expect(blockIdOf(f.group('datasets'), f.group('datasets').items[0], f.layout)).toBeNull()
    expect(blockKey('controller', 'reward-stage')).toBe('controller/reward-stage')
  })
})

describe('the line of a folded block', () => {
  const f = fixture()
  const g = f.group('regions-and-loss-watch')
  const view = (on: boolean) => {
    const d = draftFixture()
    d.values = { ...d.values, element_boost: on, element_boost_weight: 9 }
    return { d, v: layoutBlocks(g, d, f.layout)!.find((x) => x.def.id === 'element-boost')! }
  }

  it('says Off while its switch is off, and lists its values while it is on', () => {
    const off = view(false)
    expect(blockSummary(off.v, off.d, f.layout, f.schema)).toBe('Off')
    const on = view(true)
    expect(blockSummary(on.v, on.d, f.layout, f.schema)).toBe('Boost weight 9')
  })

  it('counts the settings that are the owner\'s own, the switch included', () => {
    const on = view(true)
    expect(blockYours(on.v, new Set())).toBe(0)
    expect(blockYours(on.v, new Set(['element_boost_weight']))).toBe(1)
    expect(blockYours(on.v, new Set(['element_boost', 'element_boost_weight']))).toBe(2)
  })

  it('needs fixing when a setting of it holds unsent text or has a failed or skipped mark, not for an overridden one', () => {
    const on = view(true)
    expect(blockNeedsFixing(on.v, {}, {})).toBe(false)
    expect(blockNeedsFixing(on.v, { element_boost_weight: 'Weight' }, {})).toBe(true)
    expect(blockNeedsFixing(on.v, {}, { element_boost: [{ kind: 'failed' }] })).toBe(true)
    expect(blockNeedsFixing(on.v, {}, { element_boost_weight: [{ kind: 'skipped' }] })).toBe(true)
    expect(blockNeedsFixing(on.v, {}, { element_boost_weight: [{ kind: 'overridden' }] })).toBe(false)
    expect(blockNeedsFixing(on.v, { somewhere_else: 'x' }, { somewhere_else: [{ kind: 'failed' }] })).toBe(false)
  })
})

describe('a block that needs a switch of another card (4.138.0)', () => {
  const schema = served()
  const layout = buildLayout(schema)
  const groups = new Map<string, Group>(layout.sections.flatMap((s) => s.groups).map((g) => [g.id, g]))
  const def = CARD_BLOCKS['timesteps-and-noise'].find((b) => b.id === 'timestep-switches')!
  const withLookahead = (on: boolean): Draft => {
    const d = draftFixture()
    d.values = { ...d.values, keel_lookahead: on }
    return d
  }

  it('keeps the timestep switches with the timestep settings, not with the optimizer', () => {
    expect(def.keys).toEqual(['keel_lookahead_switch1', 'keel_lookahead_switch1_lr', 'keel_lookahead_stage1_min', 'keel_lookahead_stage1_max', 'keel_lookahead_switch2', 'keel_lookahead_switch2_lr', 'keel_lookahead_stage2_min', 'keel_lookahead_stage2_max'])
    expect(CARD_BLOCKS.optimizer.flatMap((b) => b.keys).filter((k) => def.keys.includes(k))).toEqual([])
    const inCard = new Set(groups.get('timesteps-and-noise')!.items.map((it) => it.id))
    expect(def.keys.filter((k) => !inCard.has(k))).toEqual([])
    // the switch it needs stays an optimizer setting
    expect(groups.get('optimizer')!.items.some((it) => it.controls.includes('keel_lookahead'))).toBe(true)
    expect(def.needs?.control).toBe('keel_lookahead')
  })

  it('says that it needs Lookahead, where that is, and whether it is on now', () => {
    expect(blockNeed(def, withLookahead(false))).toEqual({ on: false, text: 'These only work with Lookahead (the pull back), in Training > Optimizer. It is off now, so they do nothing: turn it on there first.' })
    expect(blockNeed(def, withLookahead(true))).toEqual({ on: true, text: 'These are used at each pull of Lookahead (the pull back), in Training > Optimizer. It is on.' })
    expect(blockNeed(CARD_BLOCKS.optimizer[0], withLookahead(false))).toBeNull()
  })

  it('folds to "Needs Lookahead on" while Lookahead is off, and to its values once it is on', () => {
    const view = { def, main: false, owner: null, items: [] }
    expect(blockSummary(view, withLookahead(false), layout, schema)).toBe('Needs Lookahead on')
    expect(blockSummary(view, withLookahead(true), layout, schema)).not.toBe('Needs Lookahead on')
  })
})
