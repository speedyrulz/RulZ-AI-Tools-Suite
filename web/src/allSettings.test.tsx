// Train > All settings as board B2 of docs/new-ui-overhaul-plan.md (phase 3): the pure rules of the drawn controls, the
// drawings, where a drawn control is used and where the plain one stays, and the width rules of allSettings.css. The
// page itself (the strip, the tabs, a jump, a step sent) is driven in trainInteract.test.tsx.
// @vitest-environment happy-dom
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { draftStore } from './trainData'
import { EVERY_UNIT, buildLayout, isStepper, stepFloor, stepValue } from './trainModel'
import { Ctx, type TrainCtx } from './trainCtx'
import { ControlView, ItemView, UnitToggle } from './TrainControls'
import { RampArt, SCHEDULE_ART, ScheduleArt, canDrawSchedule, rampShare } from './SettingArt'
import { SECTION_LOOK } from './trainParts'
import { draftFixture, optionsFixture, schemaFixture, setting } from './trainFixtures'
import type { ControlSpec, Schema, SchemaSetting } from './trainTypes'

const int = (d: unknown, over: Partial<SchemaSetting> = {}) => setting({ key: 'x', type: 'int', default: d, ...over })
const num: ControlSpec = { kind: 'number' }

describe('which numbers get a stepper', () => {
  it('a whole-number setting whose own value is 1 to 12 and whose control steps by 1 or does not say', () => {
    expect(isStepper(int(1), num)).toBe(true)
    expect(isStepper(int(12), { kind: 'number', step: 1, min: 1, max: 64 })).toBe(true)
  })
  it('not a count (Steps, Rank), an "every N" that is off at 0, a fraction, a control that steps otherwise, a setting with no value of its own, or no number box', () => {
    expect(isStepper(int(16), num)).toBe(false) // Rank: its usual values are 8, 16, 32, 64
    expect(isStepper(int(32), num)).toBe(false)
    expect(isStepper(int(0), num)).toBe(false) // 0 is "off": Probe every N, Save state every N
    expect(isStepper(int(3000), num)).toBe(false)
    expect(isStepper(int(-1), num)).toBe(false)
    expect(isStepper(int(1.5), num)).toBe(false)
    expect(isStepper(int(undefined), num)).toBe(false)
    expect(isStepper(setting({ key: 'x', type: 'float', default: 1 }), num)).toBe(false)
    expect(isStepper(int(4), { kind: 'number', step: 0.5 })).toBe(false)
    expect(isStepper(int(4), { kind: 'select' })).toBe(false)
    expect(isStepper(int(4), undefined)).toBe(false)
    expect(isStepper(undefined, num)).toBe(false)
  })
  it('a step stays inside the control\'s range; with no range the floor is 0; an empty box starts at the floor', () => {
    expect(stepValue(4, 1, num)).toBe(5)
    expect(stepValue(4, -1, num)).toBe(3)
    expect(stepValue(0, -1, num)).toBe(0)
    expect(stepValue(4, 1, { kind: 'number', min: 1, max: 4 })).toBe(4)
    expect(stepValue(1, -1, { kind: 'number', min: 1, max: 4 })).toBe(1)
    expect(stepValue(null, 1, { kind: 'number', min: 1 })).toBe(1)
    expect(stepValue('', -1, num)).toBe(0)
    expect(stepValue(2.6, 1, num)).toBe(4)
    // the buttons' own floor (stepFloor): 1 when the control gives no lowest value, 0 only where the setting's words give 0 a meaning
    expect(stepValue(1, -1, num, 1)).toBe(1)
    expect(stepValue('', 1, num, 1)).toBe(1)
    expect(stepFloor(setting({ key: 'batch_size', type: 'int', default: 1, label: 'Batch size', hint: 'Pictures per pass of the model; more uses more memory.' }), num)).toBe(1)
    expect(stepFloor(setting({ key: 'keep_states', type: 'int', default: 1, label: 'States to keep (rolling, 0 = all)', hint: 'How many state folders to keep; 0 keeps all.' }), num)).toBe(0)
    expect(stepFloor(setting({ key: 'x', type: 'int', default: 8, label: 'Seeds', hint: 'Use 10 or 0.5 times as many.' }), num)).toBe(1)
    expect(stepFloor(setting({ key: 'x', type: 'int', default: 2, label: 'Stages', hint: '' }), { kind: 'number', min: 2 })).toBe(2)
    expect(stepFloor(undefined, { kind: 'number', min: 0 })).toBe(0)
    expect(stepFloor(setting({ key: 'region_feather_cells', type: 'int', default: 1, label: 'Feather (cells)', hint: 'Soften the edges of the weight map by this many 16 px cells.' }), num)).toBe(0) // 0 is hard edges
  })
})

describe('the drawings', () => {
  it('there is a curve for each schedule the trainer offers today, and only a full set is drawn', () => {
    const fields = JSON.parse(readFileSync(join(__dirname, '..', '..', 'rulztrainer', 'app', 'form_controls.json'), 'utf8')).controls as { key: string; options?: unknown[] }[]
    const real = fields.find((c) => c.key === 'lr_scheduler')?.options ?? []
    expect(real.length).toBeGreaterThan(0)
    expect(canDrawSchedule(real)).toBe(true)
    expect(Object.keys(SCHEDULE_ART)).toEqual(['constant', 'cosine', 'linear', 'rex', 'cosine_restarts'])
    expect(canDrawSchedule(['constant', 'cosine'])).toBe(true)
    expect(canDrawSchedule(['constant', 'polynomial'])).toBe(false)
    expect(canDrawSchedule([])).toBe(false)
    expect(canDrawSchedule([1, 2])).toBe(false)
  })
  it('are hidden from screen readers and take their colour from the text colour: no colour of their own', () => {
    const out = renderToStaticMarkup(createElement('div', null, ...Object.keys(SCHEDULE_ART).map((v) => createElement(ScheduleArt, { key: v, value: v })), createElement(RampArt, { share: 0.1 })))
    expect(out.match(/<svg/g)).toHaveLength(6)
    expect(out.match(/aria-hidden="true"/g)).toHaveLength(6)
    expect(out).not.toMatch(/#[0-9a-f]{3,8}\b|rgb\(|hsl\(/i)
    expect([...out.matchAll(/stroke="([^"]+)"/g)].every((m) => m[1] === 'currentColor')).toBe(true)
    expect(renderToStaticMarkup(createElement(ScheduleArt, { value: 'polynomial' }))).toBe('')
  })
  it('the ramp\'s knee follows the share of the run, and stays readable at both ends', () => {
    expect(rampShare(300, 3000)).toBeCloseTo(0.1)
    expect(rampShare(5000, 3000)).toBe(1)
    expect(rampShare(0, 3000)).toBeNull()
    expect(rampShare(300, 0)).toBeNull()
    expect(rampShare('300', 3000)).toBeNull()
    const knee = (share: number | null) => Number(/L(\d+) 8H84/.exec(renderToStaticMarkup(createElement(RampArt, { share })))![1])
    expect(knee(0.001)).toBe(knee(0.12))
    expect(knee(0.3)).toBeGreaterThan(knee(0.12))
    expect(knee(1)).toBe(knee(0.75))
    expect(knee(null)).toBe(knee(0.25))
  })
})

describe('where a drawn control is used', () => {
  const at = { section: 'Training', section_order: 3, subgroup: 'Length and learning rate' }
  const base = schemaFixture()
  const schema: Schema = {
    ...base,
    settings: [...base.settings, setting({ key: 'batch_size', type: 'int', label: 'Batch size', default: 1, ...at }), setting({ key: 'lr_scheduler', type: 'str', label: 'LR schedule', ...at })],
    controls: { ...base.controls, batch_size: { kind: 'number', label: 'Batch size' }, lr_scheduler: { kind: 'select', label: 'LR schedule' } }
  }
  const layout = buildLayout(schema)
  const d = draftFixture()
  const draft = { ...d, values: { ...d.values, batch_size: 2, lr_scheduler: 'cosine' }, fields: { ...d.fields, lr_scheduler: { options: [['constant', 'constant'], ['cosine', 'cosine']] as [string, string][] } } }
  const ctx: TrainCtx = { schema, layout, draft, shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
  const html = (el: ReturnType<typeof createElement>) => renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx }, el))
  const item = (k: string) => layout.byControl.get(k)!

  it('a tile of All settings draws the stepper and the curves', () => {
    const step = html(createElement(ItemView, { item: item('batch_size'), rows: true }))
    expect(step).toContain('class="tf-step"')
    expect(step).toContain('aria-label="One less: Batch size"')
    expect(step).toContain('aria-label="One more: Batch size"')
    const curves = html(createElement(ItemView, { item: item('lr_scheduler'), rows: true }))
    expect(curves).toContain('role="radiogroup"')
    expect(curves).toMatch(/role="radio" aria-checked="true"[^>]*>.*?Cosine/)
    expect(curves).not.toContain('<select')
  })
  it('a Guided card, and a control drawn on its own (the extras, a run\'s Settings view), keep the plain box and list', () => {
    const step = html(createElement(ItemView, { item: item('batch_size') }))
    expect(step).not.toContain('tf-step')
    expect(step).toContain('inputMode="decimal"')
    const list = html(createElement(ItemView, { item: item('lr_scheduler') }))
    expect(list).toContain('<select')
    expect(list).not.toContain('role="radiogroup"')
    expect(html(createElement(ControlView, { k: 'lr_scheduler', label: 'LR schedule' }))).toContain('<select')
    expect(html(createElement(ControlView, { k: 'batch_size', label: 'Batch size' }))).not.toContain('tf-step')
  })
})

describe('an "every N" setting and its own steps-or-epochs choice (4.149.0)', () => {
  const at = { section: 'Likeness', section_order: 5, subgroup: 'Probes' }
  const base = schemaFixture()
  const schema: Schema = {
    ...base,
    settings: [
      ...base.settings,
      setting({ key: 'probe_every', type: 'int', label: 'Probe every N (0 = off)', default: 0, ...at }),
      setting({ key: 'probe_every_unit', type: 'str', label: 'Probe every: counted in', default: 'steps', ...at })
    ],
    controls: { ...base.controls, probe_every: { kind: 'number', label: 'Probe every N (0 = off)' }, probe_every_unit: { kind: 'select', label: 'Counted in' } }
  }
  const layout = buildLayout(schema)
  const d = draftFixture()
  const draftOf = (unit: string, yours = false) => ({
    ...d,
    values: { ...d.values, probe_every: 5, probe_every_unit: unit },
    fields: { ...d.fields, probe_every: { enabled: true, visible: true, yours: false }, probe_every_unit: { enabled: true, visible: true, yours } }
  })
  const ctxOf = (draft: ReturnType<typeof draftOf>): TrainCtx => ({ schema, layout, draft, shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {} })
  const html = (ctx: TrainCtx, el: ReturnType<typeof createElement>) => renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx }, el))

  it('every interval has its own unit setting, and the unit is drawn inside the interval\'s tile, not as a tile of its own', () => {
    expect(EVERY_UNIT).toEqual({ save_every: 'save_every_unit', save_state_every: 'save_state_every_unit', sample_every: 'sample_every_unit', probe_every: 'probe_every_unit', training_maps_every: 'training_maps_every_unit', region_sweep_every: 'region_sweep_every_unit' })
    const item = layout.byControl.get('probe_every')!
    expect(item.unit).toBe('probe_every_unit')
    expect(layout.byControl.get('probe_every_unit')).toBe(item)
    // a control of the tile: the counts, the tile's reset, a jump to it and the changed lists see it
    expect(item.controls).toEqual(['probe_every', 'probe_every_unit'])
    const items = layout.sections.flatMap((s) => s.groups.flatMap((g) => g.items))
    expect(items.filter((it) => it.id === 'probe_every_unit')).toEqual([])
  })
  it('the tile shows the number box and two buttons, the one in use pressed', () => {
    const item = layout.byControl.get('probe_every')!
    for (const [unit, pressed] of [['steps', 'Steps'], ['epochs', 'Epochs']]) {
      const out = html(ctxOf(draftOf(unit)), createElement(ItemView, { item, rows: true }))
      expect(out).toContain('class="tf-every"')
      expect(out).toContain('inputMode="decimal"')
      expect(out).toMatch(/role="group" aria-label="[^"]*: counted in" data-key="probe_every_unit"/)
      expect(out).toMatch(new RegExp(`aria-pressed="true"[^>]*>${pressed}<`))
      expect(out.match(/aria-pressed="true"/g)!.length).toBe(1)
    }
  })
  it('the unit being the owner\'s marks the setting as theirs', () => {
    const item = layout.byControl.get('probe_every')!
    expect(html(ctxOf(draftOf('steps')), createElement(ItemView, { item, rows: true }))).not.toContain('yours')
    expect(html(ctxOf(draftOf('epochs', true)), createElement(ItemView, { item, rows: true }))).toContain('yours')
  })
  it('a press sends the new unit at once; pressing the one in use sends nothing', async () => {
    const set = vi.spyOn(draftStore, 'set').mockImplementation(() => undefined as never)
    const box = document.createElement('div')
    document.body.append(box)
    const root = createRoot(box)
    await act(async () => root.render(createElement(Ctx.Provider, { value: ctxOf(draftOf('steps')) }, createElement(UnitToggle, { k: 'probe_every_unit', of: 'Probe every N' }))))
    const [steps, epochs] = [...box.querySelectorAll('button')]
    await act(async () => steps.click())
    expect(set).not.toHaveBeenCalled()
    await act(async () => epochs.click())
    expect(set).toHaveBeenCalledWith('probe_every_unit', 'epochs')
    await act(async () => root.unmount())
    box.remove()
    set.mockRestore()
  })
})

describe('every section has a look', () => {
  it('an icon, a tint, a short name and one line on what it holds', () => {
    for (const [id, look] of Object.entries(SECTION_LOOK)) {
      expect(look.icon, id).toBeTruthy()
      expect(look.short.length, id).toBeGreaterThan(0)
      expect(look.about, id).toMatch(/^[A-Z].*\.$/)
    }
  })
})

describe('allSettings.css: the widths', () => {
  const css = readFileSync(join(__dirname, 'allSettings.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
  const block = (query: string): string => {
    const at = css.indexOf(`@media ${query} {`)
    expect(at, query).toBeGreaterThan(-1)
    let depth = 0
    for (let i = css.indexOf('{', at); i < css.length; i++) {
      if (css[i] === '{') depth++
      else if (css[i] === '}' && --depth === 0) return css.slice(at, i + 1)
    }
    return ''
  }
  const top = css.slice(0, css.indexOf('@media'))
  it('the strip is eight tiles in a row, four and four in a page too narrow for them, and a list on a phone', () => {
    expect(top).toMatch(/\.tp-outline \{[^}]*grid-template-columns: repeat\(8, minmax\(0, 1fr\)\)/)
    expect(block('(max-width: 899.98px) and (min-width: 700px)')).toMatch(/\.tp-outline \{ grid-template-columns: repeat\(4, minmax\(0, 1fr\)\); \}/)
    expect(block('(max-width: 699.98px)')).toMatch(/\.tp-outline \{ display: flex; flex-direction: column;/)
  })
  it('the section stands beside the ticket from a 1240 px window up, and alone below (the ticket is the bar and the sheet)', () => {
    expect(top).toMatch(/\.tp-cols--all \{ grid-template-columns: minmax\(0, 1fr\) 380px;/)
    expect(block('(max-width: 1239.98px) and (min-width: 700px)')).toMatch(/\.tp-cols--all \{ grid-template-columns: minmax\(0, 1fr\);/)
  })
  it('a window lower than 900 px shows the short names on the strip and no counts', () => {
    const low = block('(max-height: 899.98px) and (min-width: 700px)')
    expect(low).toMatch(/\.tp-sec__c, \.tp-sec__t \{ display: none; \}/)
    expect(low).toMatch(/\.tp-sec__short \{ display: block;/)
    expect(top).toMatch(/\.tp-sec__short \{ display: none; \}/)
  })
  it('the tiles are two or more to a row where 260 px each fit, and a wide tile takes the row', () => {
    expect(top).toMatch(/\.tf-rows \{ display: grid; grid-template-columns: repeat\(auto-fill, minmax\(min\(100%, 260px\), 1fr\)\);/)
    expect(top).toMatch(/\.tf--row\.tf--wide \{ grid-column: 1 \/ -1; \}/)
  })
  it('the settings column is the box its screen-reader-only texts are placed in (else they make the page taller than the window)', () => {
    expect(readFileSync(join(__dirname, 'train.css'), 'utf8')).toMatch(/\n\.tp-main \{ position: relative; \}/)
  })
  it('a setting and what hangs under it are one cell: a readout under its tile, a helper with its setting across the row', () => {
    expect(top).toMatch(/\.tf-cell \{ display: contents; \}/)
    expect(top).toMatch(/\.tf-cell:has\(> \.se\), \.tf-cell:has\(> \.th\) \{ display: flex; flex-direction: column;/)
    expect(top).toMatch(/\.tf-cell:has\(> \.th\), \.tf-cell:has\(> \.tf--row\.tf--wide\) \{ grid-column: 1 \/ -1; \}/)
  })
})
