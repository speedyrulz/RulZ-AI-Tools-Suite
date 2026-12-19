// @vitest-environment happy-dom
// What holds a run back, as the ticket says it (blockers.ts): the table against the server's own source, the folding,
// and the links on the ticket.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { fixFor, fixLink, fixPart, RULES, shownIssues, shownWhy } from './blockers'
import { nowText } from './guideModel'
import { findSetting } from './settingJump'
import { buildLayout, itemLabel, valueText } from './trainModel'
import { Ctx, type TrainCtx } from './trainCtx'
import { ItemView } from './TrainControls'
import { changeText, PhoneSummary, SummaryBar, SummaryPanel, type Actions } from './TrainSummary'
import { draftFixture, optionsFixture, schemaFixture, setting, summaryFixture } from './trainFixtures'
import type { Offer, SummaryIssue } from './trainTypes'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const APP = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
/** A file of the app as the tests read source: a Windows checkout has CRLF line ends. */
const source = (f: string) => readFileSync(join(APP, f), 'utf8').replace(/\r\n/g, '\n')

const NONE = 'Dataset folder not found: (none picked)'
const VALIDATE = 'No dataset: pick at least one (datasets), or set dataset_dir'
const REVIEW = 'No dataset picked: pick one or more (Photos page), or create one on the Dataset tab.'
const RUNNING = 'A training job is already running.'
const RUNNING_REVIEW = 'A training job is already running. Stop it (Monitor tab) before starting another.'
const NO_REFS = 'No face or body references: likeness scores, the best checkpoint and early stop need them (Photos page, Advanced).'

describe('the table of known blockers', () => {
  it('names only wordings the server still has: every piece is in the Python source as written', () => {
    const files = new Map<string, string>()
    const missing: string[] = []
    for (const r of RULES) {
      expect(r.from.length, r.id).toBeGreaterThan(0)
      for (const [file, piece] of r.from) {
        if (!files.has(file)) files.set(file, source(file))
        if (!files.get(file)!.includes(piece)) missing.push(`${r.id}: ${file} no longer holds ${JSON.stringify(piece)}`)
      }
    }
    expect(missing).toEqual([])
  })

  it('knows each wording, whole, and nothing that only starts like one', () => {
    const rule = (t: string) => fixFor(t)?.rule ?? null
    expect([NONE, VALIDATE, REVIEW].map(rule)).toEqual(['no-dataset', 'no-dataset', 'no-dataset'])
    expect(rule('Dataset folder not found: D:/x')).toBe('dataset-missing')
    expect(rule('Dataset folder not found: (none picked), D:/x')).toBe('dataset-missing')
    expect(rule('The datasets have no images (png, jpg, webp or bmp).')).toBe('no-images')
    expect([RUNNING, RUNNING_REVIEW].map(rule)).toEqual(['running', 'running'])
    expect(rule('Not started: LoRA test t1 is running and uses the GPUs. Wait for it or stop it first.')).toBe('lora-test')
    expect(rule('Regularisation folder not found: D:/reg')).toBe('reg-missing')
    expect(rule("vae_file not found: 'D:/m/vae.safetensors'")).toBe('model-file')
    expect(rule('Text encoder file not found: D:/m/te.safetensors')).toBe('model-file-named')
    expect(rule(NO_REFS)).toBe('no-refs')
    expect(rule('1 of 4 images have no caption: they train on an empty prompt.')).toBe('no-caption')
    // a text the table does not know is no one's: it is printed as it came
    for (const t of ['A setting is invalid: rank must be over 0', 'A training job is already running. Wait.', `${VALIDATE} (x)`, 'Rank is high', '']) expect(rule(t)).toBeNull()
  })

  it('sends a file that is not found to its own setting', () => {
    expect(fixFor("text_encoder_file not found: 'x'")!.go).toEqual({ key: 'text_encoder_file' })
    expect(fixFor('Low-noise expert file not found: x')!.go).toEqual({ key: 'transformer_file_2' })
    expect(fixFor('VAE file not found: x')!.go).toEqual({ key: 'vae_file' })
  })

  it('has a line of its own only where the server has several wordings or names a classic place', () => {
    expect(RULES.filter((r) => r.say != null).map((r) => r.id)).toEqual(['no-dataset', 'running', 'no-refs'])
    const lines = RULES.filter((r) => r.say != null).flatMap((r) => (typeof r.say === 'function' ? [r.say({ queue: true }), r.say({ queue: false })] : [r.say as string]))
    expect(lines.length).toBe(4)
    for (const l of lines) expect(l).not.toMatch(/Photos page|Monitor tab|Dataset tab|dataset_dir|wizard/i)
  })
})

describe('the issues as the ticket lists them', () => {
  const issues: SummaryIssue[] = [
    { level: 'error', message: NONE, blocks: ['start'] },
    { level: 'error', message: VALIDATE, blocks: ['start', 'queue'] },
    { level: 'error', message: REVIEW, blocks: [] },
    { level: 'warning', message: 'Rank is high', blocks: [] },
    { level: 'info', message: 'A note', blocks: [] }
  ]

  it('makes one line of the three ways the checks say "no dataset", with every button they stop and their own words kept', () => {
    const out = shownIssues(issues)
    expect(out.map((i) => i.message)).toEqual(['No dataset picked yet. Add or tick one under Dataset.', 'Rank is high', 'A note'])
    expect(out[0]).toEqual({ level: 'error', message: 'No dataset picked yet. Add or tick one under Dataset.', blocks: ['start', 'queue'], fix: { rule: 'no-dataset', go: { part: 'dataset' } }, said: [NONE, VALIDATE, REVIEW] })
    expect(out[1]).toEqual({ level: 'warning', message: 'Rank is high', blocks: [], fix: null, said: [] })
  })

  it('keeps the place of the first wording, the gravest level and the order start, queue', () => {
    const out = shownIssues([
      { level: 'info', message: 'A note', blocks: [] },
      { level: 'warning', message: RUNNING_REVIEW, blocks: ['queue'] },
      { level: 'error', message: 'Dataset folder not found: D:/x', blocks: ['start'] },
      { level: 'error', message: RUNNING, blocks: ['start'] }
    ])
    expect(out.map((i) => [i.level, i.message, i.blocks])).toEqual([
      ['info', 'A note', []],
      ['error', 'A run is going on this PC. Add this one to the queue, or stop that run first.', ['start', 'queue']],
      ['error', 'Dataset folder not found: D:/x', ['start']]
    ])
    // a known wording with no line of the page's own stays the server's, with the way to its fix
    expect(out[2].fix).toEqual({ rule: 'dataset-missing', go: { part: 'dataset' } })
    expect(out[2].said).toEqual([])
  })

  it('says one text the same way (the status line, a button\'s hint)', () => {
    expect(shownWhy(NONE)).toEqual({ text: 'No dataset picked yet. Add or tick one under Dataset.', fix: { rule: 'no-dataset', go: { part: 'dataset' } } })
    expect(shownWhy(VALIDATE).text).toBe(shownWhy(NONE).text)
    expect(shownWhy('Checking the settings...')).toEqual({ text: 'Checking the settings...', fix: null })
    expect(shownWhy('')).toEqual({ text: '', fix: null })
  })
})

const schema = schemaFixture()
const layout = buildLayout(schema)

describe('where a fix is', () => {
  it('is a part of the run, the part that holds a setting, or a page', () => {
    expect(fixPart({ part: 'dataset' }, layout)).toBe('dataset')
    expect(fixLink({ part: 'dataset' }, layout)).toBe('Go to Dataset')
    expect(fixPart({ key: 'learning_rate' }, layout)).toBe('training')
    expect(fixLink({ key: 'learning_rate' }, layout)).toBe('Go to Training')
    expect(fixLink({ href: '/app/runs', link: 'Open Runs' }, layout)).toBe('Open Runs')
    expect(fixPart({ href: '/app/runs', link: 'Open Runs' }, layout)).toBeNull()
  })
  it('gives no link for a setting the form has no place for, or before the settings list is there', () => {
    expect(fixLink({ key: 'no_such_setting' }, layout)).toBeNull()
    expect(fixLink({ key: 'learning_rate' }, null)).toBeNull()
  })
})

function ctx(over: Partial<TrainCtx> = {}): TrainCtx {
  return { schema, layout, draft: draftFixture(), shown: {}, marks: {}, options: optionsFixture, changed: new Set(), unsent: {}, epochs: {}, resetting: {}, ...over }
}
const actions: Actions = { busy: null, refusal: null, start: () => undefined, queue: () => undefined, clear: () => undefined }
const noDataset = () => ({
  summary: summaryFixture({
    issues: [
      { level: 'error', message: NONE, blocks: ['start'] },
      { level: 'error', message: VALIDATE, blocks: ['start', 'queue'] },
      { level: 'error', message: REVIEW, blocks: [] },
      { level: 'info', message: 'A note', blocks: [] }
    ],
    start: { can: false, why: NONE },
    queue: { can: false, why: VALIDATE }
  }),
  unsupported: false,
  loading: false
})

let root: Root | null = null
let host: HTMLElement | null = null
async function mount(el: ReturnType<typeof createElement>, c: TrainCtx = ctx()): Promise<HTMLElement> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(Ctx.Provider, { value: c }, el)) })
  return host
}
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  host?.remove()
  root = null
  host = null
})

describe('the ticket with no dataset picked', () => {
  it('lists one issue with a link to the Dataset part, and says the same in the status line', async () => {
    const onPart = vi.fn()
    const el = await mount(createElement(SummaryPanel, { st: noDataset(), a: actions, onPart }))
    const rows = Array.from(el.querySelectorAll<HTMLElement>('.sp-issue'))
    expect(rows.map((r) => r.dataset.rule ?? '')).toEqual(['no-dataset', ''])
    expect(rows[0].textContent).toContain('Error: No dataset picked yet. Add or tick one under Dataset.')
    expect(rows[0].querySelector('.sp-issue__blocks')!.textContent).toBe('Stops Start, Stops Add to queue')
    // the checks' own words: there, folded
    const said = rows[0].querySelector<HTMLDetailsElement>('details.sp-said')!
    expect(said.open).toBe(false)
    expect(said.querySelector('summary')!.textContent).toBe('What the 3 checks said')
    expect(Array.from(said.querySelectorAll('li')).map((l) => l.textContent)).toEqual([NONE, VALIDATE, REVIEW])
    // the status line over Start: the same line, the same link; Add to queue's own reason is the same, so it is not said twice
    const status = el.querySelector<HTMLElement>('.sp-foot .sp-status')!
    expect(status.textContent).toBe('No dataset picked yet. Add or tick one under Dataset.Go to Dataset')
    expect(el.querySelector('.sp-why--queue')).toBeNull()
    expect(el.querySelector<HTMLButtonElement>('.sp-queue')!.title).toBe('No dataset picked yet. Add or tick one under Dataset.')
    const links = Array.from(el.querySelectorAll<HTMLButtonElement>('button.sp-go'))
    expect(links.map((b) => [b.textContent, b.dataset.fix, b.type])).toEqual([['Go to Dataset', 'no-dataset', 'button'], ['Go to Dataset', 'no-dataset', 'button']])
    for (const b of links) await act(async () => { b.click() })
    expect(onPart.mock.calls).toEqual([['dataset', undefined], ['dataset', undefined]])
  })

  it('draws no link to a part where the page gives no way there, and none while it is still checking', async () => {
    const el = await mount(createElement(SummaryPanel, { st: noDataset(), a: actions }))
    expect(el.querySelector('button.sp-go')).toBeNull()
    expect(el.querySelector('.sp-foot .sp-status')!.textContent).toBe('No dataset picked yet. Add or tick one under Dataset.')
    const wait = await mount(createElement(SummaryPanel, { st: { ...noDataset(), wait: 'Checking the settings...' }, a: actions, onPart: () => undefined }))
    expect(wait.querySelector('.sp-foot .sp-status')!.textContent).toBe('Checking the settings...')
    expect(wait.querySelector('.sp-foot button.sp-go')).toBeNull()
  })

  it('says it in the phone\'s bar, counts the folded issues, and its sheet closes on the way to the part', async () => {
    const bar = renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx() }, createElement(SummaryBar, { st: noDataset(), a: actions, onOpen: () => undefined })))
    expect(bar).toContain('aria-label="Open the summary: No dataset picked yet. Add or tick one under Dataset. and 1 more"')
    expect(bar).not.toContain('none picked')
    const onPart = vi.fn()
    const onClose = vi.fn()
    const sheet = (open: boolean) => createElement(Ctx.Provider, { value: ctx() }, createElement(PhoneSummary, { st: noDataset(), a: actions, open, onOpen: () => undefined, onClose, onPart }))
    const el = await mount(createElement(PhoneSummary, { st: noDataset(), a: actions, open: true, onOpen: () => undefined, onClose, onPart }))
    await act(async () => { el.querySelector<HTMLButtonElement>('.sp-issue button.sp-go')!.click() })
    // the sheet is asked to close first: the page behind it is inert while it is open, and the part's card could not take the focus
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onPart).not.toHaveBeenCalled()
    await act(async () => { root!.render(sheet(false)) })
    expect(onPart.mock.calls).toEqual([['dataset', undefined]])
    // the focus goes with the part, not back to the bar; a plain close gives it back to the bar's button
    expect(document.activeElement?.classList.contains('tp-bar__txt')).toBe(false)
    await act(async () => { root!.render(sheet(true)) })
    await act(async () => { root!.render(sheet(false)) })
    expect(onPart).toHaveBeenCalledTimes(1)
    expect(document.activeElement?.classList.contains('tp-bar__txt')).toBe(true)
  })
})

describe('other blockers on the ticket', () => {
  it('hands the page the setting a fix is about, so the page can open it where a step\'s card does not draw it', async () => {
    const onPart = vi.fn()
    const text = 'Regularisation folder not found: D:/reg'
    const sch = { ...schema, settings: [...schema.settings, setting({ key: 'reg_dir', type: 'str', section: 'Dataset', section_order: 2, subgroup: 'Regularisation', label: 'Regularisation folder' })] }
    const st = { summary: summaryFixture({ issues: [{ level: 'error', message: text, blocks: ['start', 'queue'] }, { level: 'error', message: NONE, blocks: ['start'] }], start: { can: false, why: text } }), unsupported: false, loading: false }
    const el = await mount(createElement(SummaryPanel, { st, a: actions, onPart }), ctx({ schema: sch, layout: buildLayout(sch) }))
    const links = Array.from(el.querySelectorAll<HTMLButtonElement>('.sp-issue button.sp-go'))
    expect(links.map((b) => [b.dataset.fix, b.textContent])).toEqual([['reg-missing', 'Go to Dataset'], ['no-dataset', 'Go to Dataset']])
    for (const b of links) await act(async () => { b.click() })
    // a fix about one setting names it; a fix about a part of the run does not
    expect(onPart.mock.calls).toEqual([['dataset', 'reg_dir'], ['dataset', undefined]])
  })

  it('keeps the server\'s words for a folder that is not found and adds the way to the Dataset part', async () => {
    const el = await mount(createElement(SummaryPanel, { st: { summary: summaryFixture(), unsupported: false, loading: false }, a: actions, onPart: () => undefined }))
    const row = el.querySelector<HTMLElement>('.sp-issue[data-rule="dataset-missing"]')!
    expect(row.textContent).toContain('Dataset folder not found: D:/x')
    expect(row.querySelector('details')).toBeNull()
    expect(row.querySelector('button.sp-go')!.textContent).toBe('Go to Dataset')
    expect(el.querySelector('.sp-foot .sp-status')!.textContent).toBe('Dataset folder not found: D:/xGo to Dataset')
  })

  it('says a run is going once, sends to Runs, and leaves Add to queue on', async () => {
    const st = { summary: summaryFixture({ issues: [{ level: 'error', message: RUNNING, blocks: ['start'] }, { level: 'error', message: RUNNING_REVIEW, blocks: [] }], start: { can: false, why: RUNNING } }), unsupported: false, loading: false }
    const el = await mount(createElement(SummaryPanel, { st, a: actions }))
    const rows = el.querySelectorAll('.sp-issue')
    expect(rows.length).toBe(1)
    expect(rows[0].textContent).toContain('A run is going on this PC. Add this one to the queue, or stop that run first.')
    // a page is a way out the ticket always has, with or without a way to a part
    expect(Array.from(el.querySelectorAll('button.sp-go')).map((b) => b.textContent)).toEqual(['Open Runs', 'Open Runs'])
    expect(el.querySelector<HTMLButtonElement>('.sp-queue')!.disabled).toBe(false)
  })

  it('does not send the reader to the queue while Add to queue is off too', async () => {
    const other = 'A setting is invalid: rank must be over 0'
    const st = { summary: summaryFixture({ issues: [{ level: 'error', message: RUNNING, blocks: ['start'] }, { level: 'error', message: other, blocks: ['queue'] }], start: { can: false, why: RUNNING }, queue: { can: false, why: other } }), unsupported: false, loading: false }
    const el = await mount(createElement(SummaryPanel, { st, a: actions }))
    expect(el.querySelector('.sp-issue[data-rule="running"]')!.textContent).toContain('A run is going on this PC. Start is off until it ends or is stopped.')
    expect(el.querySelector('.sp-foot .sp-status')!.textContent).toBe('A run is going on this PC. Start is off until it ends or is stopped.Open Runs')
    expect(el.textContent).not.toContain('Add this one to the queue')
    expect(shownIssues([{ level: 'error', message: RUNNING, blocks: ['start'] }], false)[0].message).toBe('A run is going on this PC. Start is off until it ends or is stopped.')
    expect(shownWhy(RUNNING, false).text).toBe('A run is going on this PC. Start is off until it ends or is stopped.')
    expect(shownWhy(NONE, false).text).toBe(shownWhy(NONE, true).text)
  })

  it('prints an issue it does not know exactly as it came, with no link', async () => {
    const text = 'A setting is invalid: rank must be over 0'
    const st = { summary: summaryFixture({ issues: [{ level: 'error', message: text, blocks: ['start', 'queue'] }], start: { can: false, why: text }, queue: { can: false, why: text } }), unsupported: false, loading: false }
    const el = await mount(createElement(SummaryPanel, { st, a: actions, onPart: () => undefined }))
    expect(el.querySelector('.sp-issue')!.textContent).toBe(`Error: ${text}Stops Start, Stops Add to queue`)
    expect(el.querySelector('.sp-foot .sp-status')!.textContent).toBe(text)
    expect(el.querySelector('button.sp-go')).toBeNull()
    expect(el.querySelector('details.sp-said')).toBeNull()
  })
})

describe('a recommendation\'s current value', () => {
  const offer = (over: Partial<Offer>): Offer => ({ key: 'resolutions', value: [0.25, 0.5, 1], text: '0.25 MP, 0.5 MP, 1 MP', reason: '', applied: false, auto: false, visible: true, ...over })
  it('is worded by the server as the recommendation is, and falls back to the bare value for a server that sends none', () => {
    const d = draftFixture()
    d.values.resolutions = [0.25]
    expect(nowText(offer({ now: '0.25 MP' }), d)).toBe('0.25 MP')
    expect(nowText(offer({}), d)).toBe('0.25')
    expect(nowText(offer({ now: '' }), d)).toBe('0.25')
  })
  it('never reads "1 item" for a short list of plain values; rows are still counted', () => {
    expect(valueText([0.25])).toBe('0.25')
    expect(valueText([0.25, 0.5, 1])).toBe('0.25, 0.5, 1')
    expect(valueText(['a', 'b'])).toBe('a, b')
    expect(valueText([])).toBe('none')
    expect(valueText([1, 2, 3, 4, 5])).toBe('5 items')
    expect(valueText([{ path: 'D:/x' }])).toBe('1 item')
    expect(valueText([true])).toBe('1 item')
  })
  it('names a changed list of datasets by its folders in Your changes', () => {
    expect(changeText([{ path: 'D:/data/anna', repeats: 1 }])).toBe('anna')
    expect(changeText([{ path: 'D:\\data\\anna\\' }])).toBe('anna')
    expect(changeText([{ path: 'D:/a' }, { path: 'D:/b' }, { path: 'D:/c' }])).toBe('3 folders')
    expect(changeText([])).toBe('none')
    expect(changeText([{ name: 'x' }])).toBe('1 item')
    expect(changeText(64)).toBe('64')
    const st = { summary: summaryFixture({ changes: [{ key: 'datasets', label: 'Datasets', value: [{ path: 'D:/data/anna' }], app: [] }] }), unsupported: false, loading: false }
    const out = renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx() }, createElement(SummaryPanel, { st, a: actions })))
    expect(out).toContain('title="anna (the app would use none)">anna</span>')
    expect(out).toContain('aria-label="Reset Datasets to none"')
  })
})

describe('a row with one of its two controls showing', () => {
  // the server's own shape for the model: one setting (the custom path), drawn with the Model list first
  const base = schemaFixture()
  const own = setting({ key: 'model_path', type: 'str', section: 'Goal and model', section_order: 1, subgroup: 'Model', label: 'Custom path or HF repo id', hint: 'A custom repo id.', form_keys: ['model_preset', 'model_path'], form_key: 'model_path' })
  const sch = { ...base, settings: [own, ...base.settings.filter((x) => x.key !== 'model_preset' && x.key !== 'model_path')], controls: { ...base.controls, model_path: { kind: 'text' as const, label: 'Custom path or HF repo id' } } }
  const lay = buildLayout(sch)
  const row = (visible: boolean) => {
    const d = draftFixture()
    d.fields.model_path = { visible }
    return renderToStaticMarkup(createElement(Ctx.Provider, { value: ctx({ schema: sch, layout: lay, draft: d }) }, createElement(ItemView, { item: lay.byControl.get('model_preset')! })))
  }
  it('takes the name of the control that shows: "Model", not the hidden box\'s "Custom path or HF repo id", and not its hint', () => {
    const out = row(false)
    expect(out).toMatch(/<span class="tf__label"[^>]*>Model<\/span>/)
    expect(out).not.toContain('Custom path or HF repo id')
    expect(out).not.toContain('A custom repo id.')
    expect(out).toContain('The model this run trains on.')
  })
  it('keeps the setting\'s own name and hint over the two once both show', () => {
    const out = row(true)
    expect(out).toContain('A custom repo id.')
    expect(out).not.toContain('The model this run trains on.')
    expect(out).toMatch(/<span class="tf__label"[^>]*>Custom path or HF repo id<\/span>/)
    expect(out).toMatch(/<span class="tf__sublabel">Model<\/span>/)
  })
})

describe('the datasets picker\'s name', () => {
  it('is its own setting\'s ("Datasets"), not the first setting that writes to it ("Dataset folder")', () => {
    const base = schemaFixture()
    const settings = base.settings.filter((x) => x.key !== 'datasets' && x.key !== 'dataset_dir')
    const mk = (key: string, label: string, hint: string, order: number) => setting({ key, type: 'str', section: 'Dataset', section_order: 2, subgroup: 'Datasets', label, hint, order, form_keys: ['datasets'], form_key: 'datasets', level: 'guided' })
    const lay = buildLayout({ ...base, settings: [mk('dataset_dir', 'Dataset folder', 'The folder of pictures when only one dataset is used.', 1), mk('datasets', 'Datasets', 'The folders you train on.', 2), ...settings] })
    const item = lay.byControl.get('datasets')!
    expect(itemLabel(item, null)).toBe('Datasets')
    expect(item.setting.hint).toBe('The folders you train on.')
    // one item for the one control; either setting's key still leads to it
    expect(lay.sections.find((x) => x.id === 'dataset')!.groups.flatMap((g) => g.items).filter((i) => i.controls.includes('datasets')).length).toBe(1)
    expect(findSetting(lay, 'dataset_dir')?.item).toBe(item)
    expect(findSetting(lay, 'datasets')?.item).toBe(item)
    // a setting with no namesake in its card keeps its own name
    expect(itemLabel(lay.byControl.get('learning_rate')!, null)).toBe('Learning rate')
  })
})

describe('the picker with no dataset on this PC', () => {
  it('says how to get one, with the way to the Datasets page', () => {
    const src = source('web/src/TrainComposite.tsx')
    expect(src).toContain('No datasets yet. Add a folder that already holds pictures below, or make one on the <AppLink href={DATASETS_HREF} className="rz-link">Datasets page</AppLink>')
  })
})

describe('a toast keeps clear of the ticket', () => {
  it('counts in the margin of the centred Guided page, by the page\'s own width', () => {
    const css = source('web/src/guided.css')
    const page = /\.tp-page \{ max-width: (\d+)px; margin: 0 auto;/.exec(css)
    expect(page).not.toBeNull()
    // measured before this rule: at 1920 wide a toast lay 165 px over the ticket, at 2560 over Start
    expect(css).toContain(`body:has(.tp-cols--guided .tp-sum) .rz-toasts { right: calc(max(0px, (100% - var(--frame-left) - ${page![1]}px) / 2) + 380px + var(--space-8) + var(--space-4)); }`)
    expect(css).toContain('body:has(.tp-sum) .rz-toasts { right: calc(380px + var(--space-8) + var(--space-4)); }')
    expect(css).toMatch(/\.tp-two \{ display: grid; grid-template-columns: minmax\(0, 1fr\) 380px;/)
  })
})
