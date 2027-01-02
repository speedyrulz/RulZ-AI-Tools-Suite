import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { buildLayout } from './trainModel'
import { Ctx, type TrainCtx } from './trainCtx'
import { ItemView } from './TrainControls'
import { DatasetsBody } from './TrainComposite'
import { gate, PhoneSummary, SummaryBar, SummaryPanel, type Actions } from './TrainSummary'
import { draftFixture, optionsFixture, schemaFixture, setting, summaryFixture } from './trainFixtures'

const schema = schemaFixture()
const layout = buildLayout(schema)

function ctx(over: Partial<TrainCtx> = {}): TrainCtx {
  return { schema, layout, draft: draftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(['lora_rank']), unsent: {}, epochs: {}, resetting: {}, ...over }
}

const html = (el: ReturnType<typeof createElement>, c: TrainCtx = ctx()) => renderToStaticMarkup(createElement(Ctx.Provider, { value: c }, el))
const item = (k: string) => layout.byControl.get(k)!

describe('a setting', () => {
  it('draws label, hint, control and the yours mark for a changed setting', () => {
    const out = html(createElement(ItemView, { item: item('lora_rank') }))
    expect(out).toContain('Rank')
    expect(out).toContain('hint of lora_rank')
    expect(out).toContain('inputMode="decimal"')
    expect(out).toContain('min="1"')
    expect(out).toContain('max="4096"')
    expect(out).toContain('yours')
    expect(out).toContain('Reset Rank')
  })
  it('says an unset alpha follows rank and offers to follow again once it is yours', () => {
    expect(html(createElement(ItemView, { item: item('lora_alpha') }))).toContain('Follows rank')
    const d = draftFixture()
    d.fields.lora_alpha.yours = true
    const out = html(createElement(ItemView, { item: item('lora_alpha') }), ctx({ draft: d }))
    expect(out).toContain('Follow rank again')
    expect(out).not.toContain('Follows rank')
  })
  it('greys a disabled setting out and shows the engine note as the reason', () => {
    const out = html(createElement(ItemView, { item: item('learning_rate') }))
    expect(out).toContain('tf--off')
    expect(out).toContain('prodigyplus sets it')
    expect(out).toContain('disabled=""')
    expect(out).toContain('Learning rate')
  })
  it('draws nothing for a hidden control', () => {
    expect(html(createElement(ItemView, { item: item('model_path') }))).toBe('')
  })
  it('draws a select by the draft options and a switch as a switch', () => {
    const sel = html(createElement(ItemView, { item: item('network_type') }))
    expect(sel).toContain('<option value="0" selected="">LoRA</option>')
    expect(sel).toContain('LoKr')
    const sw = html(createElement(ItemView, { item: item('dora') }))
    expect(sw).toContain('role="switch"')
    expect(sw).toContain('aria-checked="false"')
    expect(sw).toContain('Experimental')
  })
  it('shows what a waiting change says, and the reason an answer gave', () => {
    const out = html(createElement(ItemView, { item: item('lora_rank') }), ctx({ shown: { lora_rank: 64 }, marks: { lora_rank: [{ kind: 'skipped', text: 'Not changed: that is not a number.' }] } }))
    expect(out).toContain('value="64"')
    expect(out).toContain('Not changed: that is not a number.')
  })
  it('draws the layer boxes as one group and the GPU names from this machine', () => {
    const t = html(createElement(ItemView, { item: item('target_q') }))
    expect(t).toContain('role="group"')
    expect(t).toContain('aria-label="q"')
    expect(t).toContain('aria-label="k"')
    const g = html(createElement(ItemView, { item: item('device') }), ctx())
    expect(g).toContain('>cuda:0<') // the server's gpus carry the picker's id as the label
  })
  it('draws the composites', () => {
    const d = draftFixture()
    d.values.datasets = [{ path: 'D:/x/elena', resolutions: [1], repeats: 2 }]
    d.values.race_configs = [{ name: 'c1', learning_rate: 0.0002 }, { name: 'c2' }]
    d.values.race = true
    const c = ctx({ draft: d })
    const ds = html(createElement(ItemView, { item: item('datasets') }), c)
    expect(ds).toContain('elena')
    expect(ds).toContain('Add folder')
    expect(ds).toContain('Picture sizes')
    const race = html(createElement(ItemView, { item: item('race_configs') }), c)
    expect(race).toContain('aria-label="Learning rate of configuration 1"')
    expect(race).toContain('value="0.0002"')
    expect(race).toContain('Add configuration')
    expect(race).toContain('Add a setting that differs')
  })
})

const actions: Actions = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined }

describe('the buttons', () => {
  it('follows start.can and queue.can and shows the reason', () => {
    const g = gate(summaryFixture(), false, [])
    expect(g).toMatchObject({ startCan: false, startWhy: 'Dataset folder not found: D:/x', queueCan: true })
    expect(g.issues.map((i) => i.level)).toEqual(['error', 'warning', 'info'])
  })
  it('falls back to the draft issues and says the server is too old', () => {
    const g = gate(null, true, [{ message: 'No dataset' }])
    expect(g.startCan).toBe(false)
    expect(g.startWhy).toContain('too old')
    expect(g.issues).toEqual([{ level: 'error', message: 'No dataset', blocks: ['start', 'queue'], fix: null, said: [] }])
    expect(gate(null, false, []).startWhy).toBe('Checking the settings...')
  })
})

describe('the summary panel', () => {
  const st = (over = {}) => ({ summary: summaryFixture(over), unsupported: false, loading: false })
  it('shows the rows, notes, issues sorted, changes and the disabled Start with its reason', () => {
    const out = html(createElement(SummaryPanel, { st: st(), a: actions }))
    expect(out).toContain('elena_v4')
    expect(out).toContain('About 96 epochs')
    expect(out.indexOf('Dataset folder not found')).toBeLessThan(out.indexOf('Rank is high'))
    expect(out.indexOf('Rank is high')).toBeLessThan(out.indexOf('A note'))
    expect(out).toContain('Stops Start')
    expect(out).toContain('Your changes')
    expect(out).toContain('Reset Rank to 32')
    expect(out).toMatch(/<button[^>]*class="rz-btn rz-btn--primary[^>]*disabled=""[^>]*>/)
    expect(out).toContain('Add to queue')
    expect(out).not.toMatch(/<button[^>]*sp-queue[^>]*disabled/)
    expect(out).toContain('Job name')
  })
  it('shows four changes and "Show N more"', () => {
    const changes = Array.from({ length: 6 }, (_, i) => ({ key: `k${i}`, label: `Label ${i}`, value: i, app: 0 }))
    const out = html(createElement(SummaryPanel, { st: st({ changes }), a: actions }))
    expect(out).toContain('Label 3')
    expect(out).not.toContain('Label 4')
    expect(out).toContain('Show 2 more')
  })
  it('shows a refusal under the buttons', () => {
    const out = html(createElement(SummaryPanel, { st: st({ start: { can: true, why: '' } }), a: { ...actions, refusal: 'A job is already running.' } }))
    expect(out).toContain('A job is already running.')
    expect(out).toContain('role="alert"')
  })
  it('has a phone bar with the first issue and Start', () => {
    const out = html(createElement(SummaryBar, { st: st(), a: actions, onOpen: () => undefined }))
    expect(out).toContain('Dataset folder not found')
    expect(out).toContain('and 2 more')
    const ready = html(createElement(SummaryBar, { st: st({ issues: [], start: { can: true, why: '' } }), a: actions, onOpen: () => undefined }))
    expect(ready).toContain('Ready')
  })
})

describe('the fix round', () => {
  it('greys the dataset rows out with the datasets control', () => {
    const d = draftFixture()
    d.values.datasets = [{ path: 'D:/x/elena', resolutions: [1], repeats: 2 }]
    const fields = (enabled: boolean) => {
      const out = html(createElement(DatasetsBody, { enabled }), ctx({ draft: d }))
      return [...(out.match(/<(?:input|textarea|select)\b[^>]*>/g) ?? []), ...(out.match(/<button[^>]*tf-chip[^>]*>/g) ?? [])]
    }
    const off = fields(false)
    expect(off.length).toBeGreaterThan(8)
    expect(off.filter((e) => !e.includes('disabled=""'))).toEqual([])
    expect(fields(true).some((e) => !e.includes('disabled=""'))).toBe(true)
  })

  it('draws exactly one primary button on the phone, with the sheet shut and open', () => {
    const st = { summary: summaryFixture({ start: { can: true, why: '' } }), unsupported: false, loading: false }
    const count = (open: boolean) => (html(createElement(PhoneSummary, { st, a: actions, open, onOpen: () => undefined, onClose: () => undefined })).match(/rz-btn--primary/g) ?? []).length
    expect(count(false)).toBe(1)
    expect(count(true)).toBe(1)
  })

  it('disables Start and Add to queue while the summary is not the draft\'s, with the reason', () => {
    const g = gate(summaryFixture({ start: { can: true, why: '' }, queue: { can: true, why: '' } }), false, [], 'Checking the settings...')
    expect(g).toMatchObject({ startCan: false, queueCan: false, startWhy: 'Checking the settings...', queueWhy: 'Checking the settings...' })
    const failed = gate(null, false, [], 'The summary could not be read')
    expect(failed.startWhy).toBe('The summary could not be read')
    expect(gate(summaryFixture({ start: { can: true, why: '' } }), false, [], null).startCan).toBe(true)
  })
})

describe('fix round 5, markup', () => {
  const idsOf = (out: string, attr: string) => (out.match(new RegExp(`${attr}="([^"]*)"`)) ?? [])[1]?.split(' ') ?? []

  it('puts a composite in the dimmed control box, and greys a layer box with its reason for a screen reader', () => {
    const d = draftFixture()
    d.values.race = true
    d.fields.race_configs = { enabled: false, visible: true, yours: false }
    const race = html(createElement(ItemView, { item: item('race_configs') }), ctx({ draft: d }))
    expect(race).toContain('tf--off')
    expect(race.indexOf('tf__ctl')).toBeGreaterThan(-1)
    expect(race.indexOf('tf__ctl')).toBeLessThan(race.indexOf('tf-race'))
    const e = draftFixture()
    e.fields.target_q = { enabled: false, visible: true, yours: false, note: 'q is fixed here' }
    const layers = html(createElement(ItemView, { item: item('target_q') }), ctx({ draft: e }))
    expect(layers).toContain('tf-multi__row tf-multi__row--off')
    const noteId = (layers.match(/role="checkbox"[^>]*aria-describedby="([^"]*)"/) ?? [])[1]
    expect(noteId).toBeTruthy()
    expect(layers).toContain(`id="${noteId}" class="rz-sr">q is fixed here`)
  })

  it('names a layer box by its key in code style while the server gives it no label', () => {
    const sc = schemaFixture()
    sc.controls!.target_q = { kind: 'checkbox' }
    const out = html(createElement(ItemView, { item: item('target_q') }), ctx({ schema: sc }))
    expect(out).toContain('<code class="tf-key">target_q</code>')
    expect(out).not.toContain('ffn')
  })

  it('gives a setting with several controls a group role, and the mark shows for a change to the second control', () => {
    const sc = schemaFixture()
    sc.settings.push(setting({ key: 'pair', type: 'float', section: 'Adapter', section_order: 4, subgroup: 'Type and size', label: 'Pair', form_keys: ['pa', 'pb'], form_key: null }))
    sc.controls = { ...sc.controls, pa: { kind: 'number', label: 'First' }, pb: { kind: 'number', label: 'Second' } }
    const lay = buildLayout(sc)
    const d = draftFixture()
    d.values.pa = 1
    d.values.pb = 2
    const out = html(createElement(ItemView, { item: lay.byControl.get('pa')! }), ctx({ schema: sc, layout: lay, draft: d, changed: new Set(['pb']) }))
    expect(out).toContain('role="group"')
    expect(out).toContain('aria-labelledby=')
    expect(out).toContain('aria-label="First"')
    expect(out).toContain('aria-label="Second"')
    expect(out).toContain('Reset Pair')
  })

  it('ties the hint and the note to a single control, and names each dataset\'s fields', () => {
    const rank = html(createElement(ItemView, { item: item('lora_rank') }))
    const [hintId] = idsOf(rank, 'aria-describedby')
    expect(rank).toContain(`id="${hintId}"`)
    const lr = html(createElement(ItemView, { item: item('learning_rate') }))
    const both = idsOf(lr, 'aria-describedby')
    expect(both).toHaveLength(2)
    for (const id of both) expect(lr).toContain(`id="${id}"`)
    const d = draftFixture()
    d.values.datasets = [{ path: 'D:/x/elena', resolutions: [1], repeats: 2 }]
    expect(html(createElement(DatasetsBody, { enabled: true }), ctx({ draft: d }))).toContain('role="group" aria-label="Settings of elena"')
  })

  it('says why Start is off when an editor holds unsent text, on the panel and on the phone bar', () => {
    const c = ctx({ unsent: { race_configs: 'Race configurations' } })
    const st = { summary: summaryFixture({ issues: [], start: { can: true, why: '' }, queue: { can: true, why: '' } }), unsupported: false, loading: false }
    const panel = html(createElement(SummaryPanel, { st, a: actions }), c)
    expect(panel).toContain('Fix Race configurations first')
    expect(panel).toMatch(/<button[^>]*sp-queue[^>]*disabled/)
    const bar = html(createElement(SummaryBar, { st, a: actions, onOpen: () => undefined }), c)
    expect(bar).toContain('Fix Race configurations first')
    expect(bar).toMatch(/<button[^>]*rz-btn--primary[^>]*disabled=""/)
  })

  it('keeps "and N more" in its own span on the phone bar, and the cut value in the title of a change', () => {
    const st = { summary: summaryFixture(), unsupported: false, loading: false }
    const bar = html(createElement(SummaryBar, { st, a: actions, onOpen: () => undefined }))
    expect(bar).toContain('<span class="tp-bar__more">and 2 more</span>')
    expect(bar).not.toMatch(/tp-bar__line[^>]*>[^<]*and 2 more/)
    const panel = html(createElement(SummaryPanel, { st, a: actions }))
    expect(panel).toContain('title="64 (the app would use 32)"')
  })
})
