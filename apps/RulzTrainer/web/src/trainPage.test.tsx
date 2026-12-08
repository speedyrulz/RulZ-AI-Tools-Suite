import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { buildLayout } from './trainModel'
import { Ctx, type TrainCtx } from './trainCtx'
import { ItemView } from './TrainControls'
import { DatasetsBody } from './TrainComposite'
import { gate, PhoneSummary, SummaryBar, SummaryPanel, type Actions } from './TrainSummary'
import { draftFixture, optionsFixture, schemaFixture, summaryFixture } from './trainFixtures'

const schema = schemaFixture()
const layout = buildLayout(schema)

function ctx(over: Partial<TrainCtx> = {}): TrainCtx {
  return { schema, layout, draft: draftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(['lora_rank']), ...over }
}

const html = (el: ReturnType<typeof createElement>, c: TrainCtx = ctx()) => renderToStaticMarkup(createElement(Ctx.Provider, { value: c }, el))
const item = (k: string) => layout.byControl.get(k)!

describe('a setting', () => {
  it('draws label, hint, control and the yours mark for a changed setting', () => {
    const out = html(createElement(ItemView, { item: item('lora_rank') }))
    expect(out).toContain('Rank')
    expect(out).toContain('hint of lora_rank')
    expect(out).toContain('type="number"')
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
    expect(out).toContain('per step')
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
    expect(g).toContain('RTX 5090 (32 GB)')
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
    expect(race).toContain('learning_rate=0.0002')
    expect(race).toContain('Add configuration')
    expect(race).toContain('What a configuration may change')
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
    expect(g.issues).toEqual([{ level: 'error', message: 'No dataset', blocks: ['start', 'queue'] }])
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
  it('shows four changes and "and N more"', () => {
    const changes = Array.from({ length: 6 }, (_, i) => ({ key: `k${i}`, label: `Label ${i}`, value: i, app: 0 }))
    const out = html(createElement(SummaryPanel, { st: st({ changes }), a: actions }))
    expect(out).toContain('Label 3')
    expect(out).not.toContain('Label 4')
    expect(out).toContain('and 2 more')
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
