// The parts of a run (trainParts.ts), the Guided path (GuidedPath.tsx) and the "Your run" ticket's states
// (TrainSummary.tsx): overhaul phase 2, board B1 of docs/new-ui-overhaul-plan.md.
// @vitest-environment happy-dom
import { createElement, createRef } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'
import { buildLayout, sectionCounts } from './trainModel'
import { Ctx, type TrainCtx } from './trainCtx'
import { extrasOn, folderName, noDataset, partValue, pathSteps, runParts, SECTION_LOOK } from './trainParts'
import { GuidedPath, goToStep, stepInView, START_TEXT } from './GuidedPath'
import { FocusArt, GoalArt, OfferArt, OFFER_ART, hasFocusArt, hasGoalArt } from './GuidedArt'
import { PhoneSummary, SummaryPanel, type Actions } from './TrainSummary'
import { draftFixture, guideCatalogFixture, guidedDraftFixture, guidedSchemaFixture, optionsFixture, summaryFixture } from './trainFixtures'
import type { Draft } from './trainTypes'

const schema = guidedSchemaFixture()
const layout = buildLayout(schema)
const cat = guideCatalogFixture()
const withData = (d: Draft, more: Record<string, unknown> = {}): Draft => ({ ...d, values: { ...d.values, datasets: [{ path: 'D:/sets/elena', resolutions: [1], repeats: 2 }], ...more } })

function ctx(over: Partial<TrainCtx> = {}): TrainCtx {
  return { schema, layout, draft: guidedDraftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {}, ...over }
}
const html = (el: ReturnType<typeof createElement>, c: TrainCtx = ctx()) => renderToStaticMarkup(createElement(Ctx.Provider, { value: c }, el))
const actions: Actions = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined }

describe('the value of a part', () => {
  it('reads the model, the photos, the steps, the adapter and the saving from the draft', () => {
    const d = withData(guidedDraftFixture(), { save_every: 250, save_every_unit: 'steps' })
    expect(partValue('goal', d, cat)).toBe('Krea-2-Raw')
    expect(partValue('dataset', d, cat)).toBe('elena')
    expect(partValue('training', d, cat)).toBe('3,000 steps')
    expect(partValue('adapter', d, cat)).toBe('LoRA, rank 32')
    expect(partValue('previews', d, cat)).toBe('Every 250 steps')
    expect(partValue('experiment', d, cat)).toBe('One run')
    expect(partValue('where', d, cat)).toBe('')
  })
  it('says the photos are not picked yet, counts several folders, and names one by its last folder with either slash', () => {
    expect(partValue('dataset', guidedDraftFixture())).toBe('Not picked yet')
    expect(noDataset(guidedDraftFixture())).toBe(true)
    expect(partValue('dataset', withData(guidedDraftFixture(), { datasets: ['a', 'b', 'c'] }))).toBe('3 folders')
    expect(partValue('dataset', withData(guidedDraftFixture(), { datasets: ['C:\\sets\\anna\\'] }))).toBe('anna')
    expect(folderName('/data/sets/anna/')).toBe('anna')
    expect(noDataset(withData(guidedDraftFixture()))).toBe(false)
  })
  it('says nothing for a control the form does not have, instead of guessing', () => {
    const bare = draftFixture({ values: {}, fields: {} })
    for (const id of ['goal', 'dataset', 'training', 'adapter', 'likeness', 'previews'] as const) expect(partValue(id, bare, cat)).toBe('')
    expect(noDataset(bare)).toBe(false)
  })
  it('names the likeness by the focus once a character is set up, else by the probes', () => {
    expect(partValue('likeness', guidedDraftFixture({}, { set_up: true }), cat)).toBe('Face focus')
    expect(partValue('likeness', guidedDraftFixture({}, { set_up: true, goal: 'style' }), cat)).toBe('')
    const d = guidedDraftFixture()
    expect(partValue('likeness', { ...d, values: { ...d.values, probe_every: 0 } }, cat)).toBe('No probes')
    expect(partValue('likeness', { ...d, values: { ...d.values, probe_every: 250 } }, cat)).toBe('Probes every 250')
  })
  it('counts saves in epochs when the draft counts in epochs, and one seed set as several seeds', () => {
    const d = guidedDraftFixture()
    expect(partValue('previews', { ...d, values: { ...d.values, save_every: 1, save_every_unit: 'epochs' } })).toBe('Every 1 epoch')
    expect(partValue('experiment', { ...d, run_as: { mode: 'seeds', seeds: '1-4' } })).toBe('Several seeds')
  })
})

describe('the rows of the ticket', () => {
  it('lists the six parts in the order of the sections, with a mark on the photos while none is picked', () => {
    const rows = runParts(guidedDraftFixture(), layout, {}, cat)
    expect(rows.map((r) => r.id)).toEqual(layout.sections.map((s) => s.id).filter((id) => ['goal', 'dataset', 'training', 'adapter', 'likeness', 'previews'].includes(id)))
    expect(rows.find((r) => r.id === 'dataset')).toMatchObject({ name: 'Dataset', value: 'Not picked yet', state: 'warn' })
    expect(rows.find((r) => r.id === 'adapter')).toMatchObject({ name: 'Adapter', state: 'ok' })
    expect(runParts(withData(guidedDraftFixture()), layout, {}, cat).every((r) => r.state === 'ok')).toBe(true)
  })
  it('marks a part whose section holds an issue, and adds Experiment or Where to run only while they hold one', () => {
    const d = withData(guidedDraftFixture({ issues: [{ key: 'lora_rank', message: 'Rank must be at least 1' }, { key: 'device', message: 'No such GPU' }] }))
    const counts = sectionCounts(d, [], layout, [])
    const rows = runParts(d, layout, counts, cat)
    expect(rows.find((r) => r.id === 'adapter')!.state).toBe('warn')
    expect(rows.find((r) => r.id === 'where')).toMatchObject({ name: 'Where to run', state: 'warn' })
    expect(runParts(withData(guidedDraftFixture()), layout, {}, cat).some((r) => r.id === 'where' || r.id === 'experiment')).toBe(false)
  })
})

describe('the steps of the path', () => {
  it('is the goal, one step per section with Guided settings (numbered as the cards are), then the extras', () => {
    const steps = pathSteps(guidedDraftFixture(), layout, {}, cat)
    expect(steps[0]).toMatchObject({ id: 'what', n: 1, name: 'What', value: 'Not picked yet', state: 'ok' })
    expect(steps.map((s) => s.n)).toEqual(steps.map((_, i) => i + 1))
    expect(steps.slice(1, -1).map((s) => s.name)).toEqual(steps.slice(1, -1).map((s) => SECTION_LOOK[s.id as keyof typeof SECTION_LOOK].short))
    expect(steps.at(-1)).toMatchObject({ id: 'extras', name: 'Extras', value: 'None' })
    expect(steps.find((s) => s.id === 'dataset')).toMatchObject({ value: 'Not picked yet', state: 'warn', tint: 'amber', icon: 'Image' })
    expect(steps.find((s) => s.id === 'training')).toMatchObject({ value: '3,000 steps', state: 'ok', tint: 'orange' })
  })
  it('names the goal once it is set up, and counts the extras that are on', () => {
    const d = guidedDraftFixture({}, { set_up: true, goal: 'style', extras: { dora: { shown: true, on: true, off: false }, race: { shown: false, on: true, off: false } } })
    const steps = pathSteps(d, layout, {}, cat)
    expect(steps[0]).toMatchObject({ value: 'Style', icon: 'Palette' })
    expect(steps.at(-1)!.value).toBe('1 on')
    expect(extrasOn(d)).toBe(1)
  })
})

describe('the path', () => {
  afterEach(() => { document.body.innerHTML = '' })
  const path = (c: TrainCtx, start: 'ready' | 'blocked' | 'checking' = 'blocked') => html(createElement(GuidedPath, { cat, scroller: createRef<HTMLElement>(), start, onStart: () => undefined }), c)

  it('draws a node per step with its number, name and value, the first one current, and the Start flag last', () => {
    const out = path(ctx())
    document.body.innerHTML = out
    const nodes = Array.from(document.querySelectorAll<HTMLElement>('.gp__step'))
    const steps = pathSteps(guidedDraftFixture(), layout, {}, cat)
    expect(nodes.map((n) => n.dataset.node)).toEqual([...steps.map((s) => s.id), 'start'])
    expect(nodes[0].querySelector('.gp__name')!.textContent).toBe('1 What')
    expect(nodes[0].querySelector('button')!.getAttribute('aria-current')).toBe('step')
    expect(document.querySelectorAll('[aria-current="step"]')).toHaveLength(1)
    const training = document.querySelector('.gp__step[data-node="training"]')!
    expect(training.querySelector('.gp__val')!.textContent).toBe('3,000 steps')
    expect(training.querySelector('.gp__node')!.className).toContain('rz-tint--orange')
    expect(document.querySelector('nav.gp')!.getAttribute('aria-label')).toBe('Steps')
    expect(document.querySelector('.gp__now')!.textContent).toBe(`Step 1 of ${steps.length}: What, Not picked yet`)
  })
  it('marks the step that holds Start back in amber, in words for a screen reader too, and no other', () => {
    document.body.innerHTML = path(ctx())
    const warn = Array.from(document.querySelectorAll<HTMLElement>('.gp__step[data-state="warn"]'))
    expect(warn.map((n) => n.dataset.node)).toEqual(['dataset'])
    expect(warn[0].querySelector('.gp__flag')).not.toBeNull()
    expect(warn[0].querySelector('.gp__val')!.textContent).toBe('Needs attention: Not picked yet')
    document.body.innerHTML = path(ctx({ draft: withData(guidedDraftFixture()) }), 'ready')
    expect(document.querySelector('.gp__step[data-state="warn"]')).toBeNull()
    expect(document.querySelector('.gp__flag')).toBeNull()
  })
  it('says on the flag whether Start is ready, held back or still being checked', () => {
    for (const s of ['ready', 'blocked', 'checking'] as const) {
      document.body.innerHTML = path(ctx(), s)
      const flag = document.querySelector<HTMLElement>('.gp__step--start')!
      expect(flag.dataset.state).toBe(s)
      expect(flag.querySelector('.gp__val')!.textContent).toBe(START_TEXT[s])
    }
    expect(START_TEXT).toEqual({ ready: 'Ready', blocked: 'Not ready', checking: 'Checking' })
  })
  it('a node is a button that moves the focus to its step\'s card (not a link: the address is the Help panel\'s)', () => {
    document.body.innerHTML = `${path(ctx())}<section class="gv-card" data-step="training" tabindex="-1"></section>`
    expect(document.querySelectorAll('.gp a')).toHaveLength(0)
    expect(document.querySelectorAll('.gp__step > button[type="button"]')).toHaveLength(document.querySelectorAll('.gp__step').length)
    goToStep('training')
    expect(document.activeElement).toBe(document.querySelector('.gv-card[data-step="training"]'))
    expect(() => goToStep('nowhere')).not.toThrow()
  })
  it('takes the first step as the one in view where nothing is laid out yet', () => {
    expect(stepInView(['what', 'dataset'], null)).toBe('what')
    expect(stepInView(['what', 'dataset'], document.createElement('div'))).toBe('what')
  })
})

describe('the pictures', () => {
  it('has one for each goal and each focus the Guide sends, and none for one it does not know', () => {
    for (const g of cat.goals) expect(hasGoalArt(g.id)).toBe(true)
    for (const f of cat.focuses) expect(hasFocusArt(f.id)).toBe(true)
    expect(hasGoalArt('vehicle')).toBe(false)
    expect(GoalArt({ goal: 'vehicle' })).toBeNull()
    expect(FocusArt({ focus: 'hands' })).toBeNull()
    expect(renderToStaticMarkup(createElement(GoalArt, { goal: 'character' }))).toContain('aria-label="Three photos of the same person"')
  })
  it('draws the six common recommendations and leaves every other to its two values', () => {
    expect([...OFFER_ART]).toEqual(['resolutions', 'crop_augment', 'lora_rank', 'steps', 'learning_rate', 'batch_size'])
    const values: Record<string, [unknown, unknown]> = { resolutions: [[1], [0.25, 0.5, 1]], crop_augment: ['none', 'face+bust'], lora_rank: [16, 32], steps: [3000, 4000], learning_rate: [0.0002, 0.0001], batch_size: [1, 2] }
    for (const k of OFFER_ART) expect(OfferArt({ k, now: values[k][0], value: values[k][1] })).not.toBeNull()
    expect(OfferArt({ k: 'optimizer', now: 'adamw', value: 'prodigy' })).toBeNull()
    expect(OfferArt({ k: 'lora_rank', now: 'auto', value: 32 })).toBeNull()
    expect(OfferArt({ k: 'learning_rate', now: 0.0001, value: 0 })).toBeNull()
  })
  it('colours every picture from the tokens: no colour value is typed into a drawing', () => {
    const all = [
      ...cat.goals.map((g) => renderToStaticMarkup(createElement(GoalArt, { goal: g.id }))),
      ...cat.focuses.map((f) => renderToStaticMarkup(createElement(FocusArt, { focus: f.id }))),
      renderToStaticMarkup(createElement(OfferArt, { k: 'learning_rate', now: 0.0002, value: 0.0001 }))
    ].join('')
    const paints = Array.from(all.matchAll(/(?:fill|stroke)="([^"]*)"/g)).map((m) => m[1])
    expect(paints.length).toBeGreaterThan(20)
    expect(paints.filter((p) => p !== 'none' && !/^var\(--[a-z0-9-]+\)$/.test(p))).toEqual([])
  })
})

describe('the ticket', () => {
  const st = (over = {}) => ({ summary: summaryFixture(over), unsupported: false, loading: false })
  const ready = { issues: [], start: { can: true, why: '' }, queue: { can: true, why: '' } }

  it('with no photos: the Dataset row is marked, the status line says why in the server\'s words, and Start is off', () => {
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(), a: actions }))
    const row = document.querySelector<HTMLElement>('.sp-part[data-part="dataset"]')!
    expect(row.dataset.state).toBe('warn')
    expect(row.querySelector('.sp-part__v')!.textContent).toBe('Needs attention: Not picked yet')
    expect(document.querySelectorAll('.sp-part[data-state="ok"]').length).toBeGreaterThan(0)
    expect(document.querySelector('.sp-status')!.textContent).toBe('Dataset folder not found: D:/x')
    expect(document.querySelector('.sp-status')!.className).toContain('sp-why')
    expect(document.querySelector('.sp-status--ok')).toBeNull()
    expect(document.querySelector<HTMLButtonElement>('.sp-start')!.disabled).toBe(true)
    expect(document.querySelector<HTMLButtonElement>('.sp-queue')!.disabled).toBe(false)
  })
  it('ready: every row has a tick, the status line says "Ready to start", and Start is the one red button', () => {
    const out = html(createElement(SummaryPanel, { st: st(ready), a: actions }), ctx({ draft: withData(guidedDraftFixture()) }))
    document.body.innerHTML = out
    expect(document.querySelector('.sp-part[data-state="warn"]')).toBeNull()
    expect(document.querySelector('.sp-status--ok')!.textContent).toBe('Ready to start')
    expect(document.querySelector('.sp-why')).toBeNull()
    expect(document.querySelector<HTMLButtonElement>('.sp-start')!.disabled).toBe(false)
    expect(out.match(/rz-btn--primary/g)).toHaveLength(1)
  })
  it('checking: the status line is calm (not a warning) and both Start and Add to queue wait', () => {
    document.body.innerHTML = html(createElement(SummaryPanel, { st: { ...st(ready), wait: 'Checking the settings...' }, a: actions }))
    const line = document.querySelector('.sp-status')!
    expect(line.textContent).toBe('Checking the settings...')
    expect(line.className).toContain('sp-status--wait')
    expect(document.querySelector<HTMLButtonElement>('.sp-start')!.disabled).toBe(true)
    expect(document.querySelector<HTMLButtonElement>('.sp-queue')!.disabled).toBe(true)
    // before the first summary is in, the same
    document.body.innerHTML = html(createElement(SummaryPanel, { st: { summary: null, unsupported: false, loading: true }, a: actions }))
    expect(document.querySelector('.sp-status')!.className).toContain('sp-status--wait')
    // a setting that still holds unsent text is a warning, not a wait
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(ready), a: actions }), ctx({ unsent: { race_configs: 'Race configurations' } }))
    expect(document.querySelector('.sp-status')!.className).not.toContain('sp-status--wait')
  })
  it('sending: Start says it is starting, and no button can be pressed twice', () => {
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(ready), a: { ...actions, busy: 'start' } }), ctx({ draft: withData(guidedDraftFixture()) }))
    expect(document.querySelector('.sp-start')!.textContent).toBe('Starting...')
    // (the two that act are off with aria-disabled, so the pressed one keeps the focus; useActions takes one press at a time)
    for (const sel of ['.sp-start', '.sp-queue']) expect(document.querySelector(sel)!.getAttribute('aria-disabled')).toBe('true')
    for (const sel of ['.sp-send', '.sp-colab']) expect(document.querySelector<HTMLButtonElement>(sel)!.disabled).toBe(true)
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(ready), a: { ...actions, busy: 'queue' } }), ctx({ draft: withData(guidedDraftFixture()) }))
    expect(document.querySelector('.sp-queue')!.textContent).toBe('Adding...')
  })
  it('has Add to queue, Config, Send to vast.ai and Google Colab as labelled buttons under Start', () => {
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(ready), a: actions }))
    const labels = Array.from(document.querySelectorAll('.sp-pair button')).map((b) => b.textContent)
    expect(labels).toEqual(['Add to queue', 'Config', 'Send to vast.ai', 'Google Colab'])
    const kids = Array.from(document.querySelector('.sp-btns')!.children).map((e) => e.className)
    expect(kids.findIndex((c) => c.includes('sp-start'))).toBeLessThan(kids.findIndex((c) => c.includes('sp-pair')))
  })
  it('folds the output folder under the name and the full list under the rows, and opens the folder while it needs an eye', () => {
    const out = html(createElement(SummaryPanel, { st: st(), a: actions }))
    document.body.innerHTML = out
    const folder = document.querySelector<HTMLDetailsElement>('details.sp-out')
    const all = document.querySelector<HTMLDetailsElement>('details.sp-all')!
    expect(all.hasAttribute('open')).toBe(false)
    expect(all.querySelector('summary')!.textContent).toBe('Show everything that will run')
    expect(all.querySelectorAll('.sp-row')).toHaveLength(summaryFixture().rows.length)
    // the fixture's layout has the job name only: no folder to fold
    expect(layout.summaryItems.map((i) => i.id)).toEqual(['job_name'])
    expect(folder).toBeNull()
    expect(out).toContain('About 96 epochs: 3,000 steps')
  })
  it('the other summary settings fold under the name, and open by themselves while one is unsent, was not saved or has an issue', () => {
    const item = [...layout.byControl.values()].find((it) => !layout.summaryItems.includes(it))!
    const key = item.controls[0]
    const two = { ...layout, summaryItems: [...layout.summaryItems, item] }
    const fold = (over: Partial<TrainCtx> = {}) => {
      document.body.innerHTML = html(createElement(SummaryPanel, { st: st(), a: actions }), ctx({ layout: two, ...over }))
      return document.querySelector<HTMLDetailsElement>('details.sp-out')!
    }
    expect(fold().hasAttribute('open')).toBe(false)
    expect(fold().querySelector('.sp-fold__do')!.textContent).toBe('Change')
    expect(fold({ unsent: { [key]: 'A setting' } }).hasAttribute('open')).toBe(true)
    expect(fold({ marks: { [key]: [{ kind: 'failed', text: 'Not saved: offline' }] } }).hasAttribute('open')).toBe(true)
    const d = guidedDraftFixture()
    expect(fold({ draft: { ...d, issues: [...d.issues, { key, message: 'Too long.' }] as Draft['issues'] } }).hasAttribute('open')).toBe(true)
    // a value that is merely yours does not open it
    expect(fold({ changed: new Set([key]) }).hasAttribute('open')).toBe(false)
  })
  it('a row is a button to its part where the page gives the way, and plain text where it does not', () => {
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(), a: actions, onPart: () => undefined }))
    expect(document.querySelectorAll('.sp-part > button.sp-part__b').length).toBe(document.querySelectorAll('.sp-part').length)
    document.body.innerHTML = html(createElement(SummaryPanel, { st: st(), a: actions }))
    expect(document.querySelectorAll('.sp-part button')).toHaveLength(0)
  })
  it('the sheet is the same ticket under the title "Your run", with one Start', () => {
    const out = html(createElement(PhoneSummary, { st: st(ready), a: actions, open: true, onOpen: () => undefined, onClose: () => undefined }))
    document.body.innerHTML = out
    expect(document.querySelector('.tp-sheet__t')!.textContent).toBe('Your run')
    expect(document.querySelector('.tp-sheet')!.getAttribute('aria-label')).toBe('Summary')
    expect(document.querySelectorAll('.sp-part').length).toBeGreaterThan(0)
    expect(out.match(/rz-btn--primary/g)).toHaveLength(1)
  })
  it('the bar says Ready when the run can start with only notes to read, and keeps a warning in view', () => {
    const bar = (issues: { level: 'info' | 'warning'; message: string; blocks: string[] }[]) => {
      document.body.innerHTML = html(createElement(PhoneSummary, { st: st({ ...ready, issues }), a: actions, open: false, onOpen: () => undefined, onClose: () => undefined }))
      return [document.querySelector('.tp-bar__line')!.textContent, document.querySelector('.tp-bar__more')?.textContent ?? '']
    }
    expect(bar([{ level: 'info', message: 'Downloads on start.', blocks: [] }])).toEqual(['Ready', 'and 1 note'])
    expect(bar([{ level: 'info', message: 'A.', blocks: [] }, { level: 'info', message: 'B.', blocks: [] }])).toEqual(['Ready', 'and 2 notes'])
    expect(bar([{ level: 'info', message: 'A.', blocks: [] }, { level: 'warning', message: 'Rank is high.', blocks: [] }])).toEqual(['Rank is high.', 'and 1 more'])
    expect(bar([])).toEqual(['Ready', ''])
  })
})
