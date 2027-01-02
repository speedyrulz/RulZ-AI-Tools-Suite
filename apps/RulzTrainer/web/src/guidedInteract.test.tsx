// @vitest-environment happy-dom
// The Guided view through the real components, with a fake server in place of the app: the Guided / All settings switch, the
// Guide's routes (set-up, focus, Use, Apply recommended, extras), recipes, and the probe noise check.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { dismissNote } from './trainActions'
import { forgetRecipes } from './guideCalls'
import { VIEW_KEY } from './guideModel'
import { TrainPage } from './TrainPage'
import { draftStore, forgetFetched } from './trainData'
import { guidedDraftFixture, guidedSchemaFixture, optionsFixture, recipesFixture, setting, summaryFixture } from './trainFixtures'
import type { Draft, RecipeList, Summary } from './trainTypes'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

interface Reply { status: number; body: unknown }
type Handler = (body: Record<string, unknown>, method: string) => Reply | Promise<Reply>

class Server {
  posts: { path: string; method: string; body: Record<string, unknown> }[] = []
  routes: Record<string, Handler> = {}
  recipes: RecipeList = JSON.parse(JSON.stringify(recipesFixture))
  summary: Summary
  gets: string[] = []
  /** The sample prompts setting on the page (slice L): off unless a test asks. */
  withPrompts = false
  constructor(public draft: Draft) {
    this.summary = summaryFixture({ id: draft.id, rev: draft.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] })
  }

  /** The draft after a write: one rev on, the Undo text set, and what the test changed. */
  bump(what: string, edit: (d: Draft) => void = () => undefined): Draft {
    const next: Draft = JSON.parse(JSON.stringify(this.draft))
    next.rev += 1
    next.undo = { what, rev: next.rev - 1 }
    edit(next)
    this.draft = next
    this.summary = { ...this.summary, rev: next.rev }
    return next
  }

  async handle(path: string, method: string, body: Record<string, unknown>): Promise<Reply> {
    if (method === 'GET') {
      this.gets.push(path)
      if (path === '/api/v1/draft') return { status: 200, body: this.draft }
      if (path === '/api/v1/schema') return { status: 200, body: this.schema() }
      if (path === '/api/v1/train/options') return { status: 200, body: optionsFixture }
      if (path === '/api/v1/draft/summary') return { status: 200, body: this.summary }
      if (path === '/api/v1/recipes') return { status: 200, body: this.recipes }
      return { status: 404, body: { error: 'not_found', message: 'not found' } }
    }
    this.posts.push({ path, method, body })
    const h = this.routes[`${method} ${path}`]
    if (h) return h(body, method)
    return { status: 200, body: { draft: this.bump(path.split('/').pop() ?? 'change') } }
  }

  schema() {
    const s = guidedSchemaFixture()
    if (!this.withPrompts) return s
    return {
      ...s,
      settings: [...s.settings,
        setting({ key: 'sample_prompts', type: 'list[str]', section: 'Previews and saving', section_order: 6, subgroup: 'Samples', label: 'Sample prompts', level: 'guided', form_keys: ['sample_prompts'] }),
        setting({ key: 'trigger_word', type: 'str', section: 'Dataset', section_order: 2, subgroup: 'Captions', label: 'Trigger word', level: 'guided', form_keys: ['trigger_word'] })],
      controls: { ...s.controls, sample_prompts: { kind: 'textarea', label: 'Sample prompts' }, trigger_word: { kind: 'text', label: 'Trigger word' } }
    }
  }

  posted(path: string) {
    return this.posts.filter((p) => p.path === path)
  }
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const r = await server.handle(String(url).split('?')[0], init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : {})
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
let ids = 0

async function mount(s: Server, ready = '.gv', keep = false): Promise<void> {
  install(s)
  // most tests open Guided; the ones about the default pass `keep`
  if (!keep && ready === '.gv') localStorage.setItem(VIEW_KEY, 'guided')
  history.replaceState(null, '', '/app/train')
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TrainPage)) })
  await until(() => document.querySelector(ready) != null, `the page (${ready})`)
}

beforeEach(() => {
  // a desktop window: beside the rail the Train page keeps its ticket column from 1240 px up (happy-dom starts at 1024)
  ;(window as unknown as { happyDOM: { setViewport(v: { width: number; height: number }): void } }).happyDOM.setViewport({ width: 1280, height: 800 })
  forgetFetched()
  forgetRecipes()
  dismissNote()
  localStorage.clear()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  await draftStore.settle()
  held.state = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const fresh = (guide = {}, over: Partial<Draft> = {}) => new Server(guidedDraftFixture({ id: `g${++ids}`, ...over }, guide))
const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const all = <T extends Element>(sel: string): T[] => Array.from(document.querySelectorAll<T>(sel))
const byText = (sel: string, text: string | RegExp): HTMLElement => {
  const e = all<HTMLElement>(sel).find((x) => (typeof text === 'string' ? x.textContent?.includes(text) : text.test(x.textContent ?? '')))
  if (!e) throw new Error(`no ${sel} with ${text}`)
  return e
}
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const goal = (id: string) => q<HTMLButtonElement>(`.gv-goal[data-goal="${id}"]`)
const offer = (key: string) => q<HTMLElement>(`.gv-offer[data-offer="${key}"]`)
const dialog = () => document.querySelector<HTMLElement>('.rz-dialog')
const summaryIn = async () => { await advance(300); await flush() }

describe('the Guided / All settings switch', () => {
  it('opens Guided on a draft that is not set up, and reads the GPU rows once', async () => {
    const s = fresh()
    await mount(s, '.gv', true)
    expect(q('.gv-seg__b[data-view="guided"]').getAttribute('aria-pressed')).toBe('true')
    expect(q('.gv-seg__b[data-view="all"]').getAttribute('aria-pressed')).toBe('false')
    expect(document.querySelector('.tp-outline')).toBeNull()
    await until(() => s.posted('/api/v1/draft/guide/refresh').length > 0, 'the refresh')
    expect(s.posted('/api/v1/draft/guide/refresh')).toHaveLength(1)
    expect(s.posted('/api/v1/draft/guide/refresh')[0].body).toMatchObject({ id: s.draft.id })
    expect(document.body.textContent).toContain('GPU 0: RTX 5090, 32 GB')
    expect(document.body.textContent).toContain('Recommendations are for:')
  })
  it('opens All settings on a set-up draft, and keeps what the person picked', async () => {
    const s = fresh({ set_up: true })
    await mount(s, '.tp-outline', true)
    expect(q('.gv-seg__b[data-view="all"]').getAttribute('aria-pressed')).toBe('true')
    expect(document.querySelector('.gv')).toBeNull()
    await click(q('.gv-seg__b[data-view="guided"]'))
    expect(localStorage.getItem(VIEW_KEY)).toBe('guided')
    expect(document.querySelector('.gv')).not.toBeNull()
    await click(q('.gv-seg__b[data-view="all"]'))
    expect(localStorage.getItem(VIEW_KEY)).toBe('all')
    expect(document.querySelector('.tp-outline')).not.toBeNull()
  })
  it('uses the remembered choice before the default', async () => {
    localStorage.setItem(VIEW_KEY, 'guided')
    const s = fresh({ set_up: true })
    await mount(s, '.gv', true)
    expect(q('.gv-seg__b[data-view="guided"]').getAttribute('aria-pressed')).toBe('true')
  })
  it('has no switch on a server that sends no Guide', async () => {
    const s = fresh()
    delete s.draft.guide
    await mount(s, '.tp-outline', true)
    expect(document.querySelector('.gv-seg')).toBeNull()
    expect(document.querySelector('.gv')).toBeNull()
  })
})

describe('the goal and its focus', () => {
  it('sets up the goal, takes the answer as the draft and says what was done, with Undo', async () => {
    const s = fresh()
    s.routes['POST /api/v1/draft/guide/setup'] = (b) => ({ status: 200, body: { draft: s.bump(`Set up: ${b.goal}`, (d) => { d.guide!.set_up = true; d.guide!.goal = String(b.goal); d.values.lora_rank = 16 }) } })
    await mount(s)
    expect(all('.gv-goal')).toHaveLength(3)
    expect(goal('character').getAttribute('aria-pressed')).toBe('false')
    await click(goal('character'))
    const post = s.posted('/api/v1/draft/guide/setup')
    expect(post).toHaveLength(1)
    expect(post[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev - 1, goal: 'character' })
    await until(() => goal('character').getAttribute('aria-pressed') === 'true', 'the goal picked')
    expect(draftStore.current()!.values.lora_rank).toBe(16)
    expect(q('.tp-note').textContent).toContain('Set up: character')
    expect(q('.tp-note').textContent).toContain('Undo')
    expect(localStorage.getItem(VIEW_KEY)).toBe('guided')
  })
  it('asks first when the draft is set up already, and sends nothing when the person keeps their settings', async () => {
    const s = fresh({ set_up: true })
    localStorage.setItem(VIEW_KEY, 'guided')
    await mount(s)
    await click(goal('style'))
    expect(dialog()!.textContent).toContain("This puts the goal's recommended settings over yours, for the ones it sets. Undo takes it back.")
    expect(s.posted('/api/v1/draft/guide/setup')).toHaveLength(0)
    await click(byText('.rz-dialog button', 'Keep my settings'))
    expect(dialog()).toBeNull()
    expect(s.posted('/api/v1/draft/guide/setup')).toHaveLength(0)
    await click(goal('style'))
    expect(dialog()!.textContent).toContain('Set up for Style?')
    await click(byText('.rz-dialog button', 'Set up'))
    expect(s.posted('/api/v1/draft/guide/setup').map((p) => p.body.goal)).toEqual(['style'])
  })
  it('shows the five focuses for a set-up character only, and sends the one picked', async () => {
    const s = fresh({ set_up: true })
    localStorage.setItem(VIEW_KEY, 'guided')
    await mount(s)
    expect(all('.gv-opt')).toHaveLength(5)
    expect(q('[data-focus-text]').textContent).toContain('face focus: face 3 / person 1.5')
    expect(q('.gv-opt[data-focus="face_focus"]').getAttribute('aria-pressed')).toBe('true')
    await click(q('.gv-opt[data-focus="body_only"]'))
    expect(s.posted('/api/v1/draft/guide/focus').map((p) => p.body.focus)).toEqual(['body_only'])
    const style = fresh({ set_up: true, goal: 'style' })
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    await mount(style)
    expect(document.querySelector('.gv-opt')).toBeNull()
  })
  it('shows a refusal under the lede', async () => {
    const s = fresh()
    s.routes['POST /api/v1/draft/guide/setup'] = () => ({ status: 409, body: { error: 'not_set_up', message: 'Set up the goal first.', keys: [] } })
    await mount(s)
    await click(goal('object'))
    expect(q('.gv-err').textContent).toContain('Set up the goal first.')
  })
})

describe('the recommendations', () => {
  it('lists the visible offers with the value now, the recommendation and the reason; Use is hidden once it is in use', async () => {
    const s = fresh({ set_up: true })
    await mount(s)
    expect(all('.gv-offer').map((e) => e.getAttribute('data-offer'))).toEqual(['steps', 'lora_rank', 'learning_rate'])
    const steps = offer('steps').textContent!
    expect(steps).toContain('Steps')
    expect(steps).toContain('Now 3000')
    expect(steps).toContain('recommended 4000')
    expect(steps).toContain('Small dataset: more steps.')
    expect(offer('steps').querySelector('button')).not.toBeNull()
    expect(offer('learning_rate').querySelector('button')).toBeNull()
    expect(offer('learning_rate').textContent).toContain('In use')
    expect(document.querySelector('.gv-offer[data-offer="dora"]')).toBeNull()
  })
  it('Use sends the one key and takes the answer', async () => {
    const s = fresh({ set_up: true })
    s.routes['POST /api/v1/draft/guide/use'] = (b) => ({ status: 200, body: { draft: s.bump('Use: Steps', (d) => { d.values.steps = 4000; d.offers!.find((o) => o.key === (b.keys as string[])[0])!.applied = true }) } })
    await mount(s)
    await click(q('button[aria-label="Use the recommendation for Steps"]'))
    expect(s.posted('/api/v1/draft/guide/use')[0].body).toMatchObject({ keys: ['steps'] })
    await until(() => offer('steps').querySelector('button') === null, 'the offer in use')
    expect(offer('steps').textContent).toContain('In use')
  })
  it('Apply recommended sends every shown offer that is not in use, in one request', async () => {
    const s = fresh({ set_up: true })
    s.draft.fields.lora_rank = { ...s.draft.fields.lora_rank, yours: false } // (the shared fixture's rank is the owner's)
    await mount(s)
    const btn = byText('button', 'Apply recommended')
    expect(btn.textContent).toContain('(2)')
    expect(btn.className).not.toContain('primary')
    await click(btn)
    expect(s.posted('/api/v1/draft/guide/use')).toHaveLength(1)
    expect(s.posted('/api/v1/draft/guide/use')[0].body.keys).toEqual(['steps', 'lora_rank'])
  })
  it('says a value of the owner is theirs and asks before Apply recommended puts the recommendation over it', async () => {
    const s = fresh({ set_up: true })
    s.draft.fields.lora_rank = { ...s.draft.fields.lora_rank, yours: true }
    await mount(s)
    expect(offer('lora_rank').querySelector('.tf-yours')).not.toBeNull()
    expect(offer('lora_rank').textContent).toContain('You set this value')
    expect(offer('steps').querySelector('.tf-yours')).toBeNull()
    await click(byText('button', 'Apply recommended'))
    expect(dialog()!.textContent).toContain('You set Rank')
    expect(s.posted('/api/v1/draft/guide/use')).toHaveLength(0)
    await click(byText('.rz-dialog button', 'Apply anyway'))
    expect(s.posted('/api/v1/draft/guide/use')[0].body.keys).toEqual(['steps', 'lora_rank'])
  })
  it('shows the server\'s no_offer message and asks for the draft again', async () => {
    const s = fresh({ set_up: true })
    s.routes['POST /api/v1/draft/guide/use'] = () => ({ status: 409, body: { error: 'no_offer', message: 'Steps has no recommendation now.', keys: ['steps'] } })
    await mount(s)
    const before = s.gets.filter((p) => p === '/api/v1/draft').length
    await click(q('button[aria-label="Use the recommendation for Steps"]'))
    expect(q('.gv-err').textContent).toContain('Steps has no recommendation now.')
    await until(() => s.gets.filter((p) => p === '/api/v1/draft').length > before, 'the draft read again')
  })
  it('takes the newer draft of a 409 rev', async () => {
    const s = fresh({ set_up: true })
    s.routes['POST /api/v1/draft/guide/use'] = () => {
      const newer = s.bump('Someone else', (d) => { d.values.steps = 123 })
      return { status: 409, body: { error: 'rev', message: 'The settings changed.', draft: newer } }
    }
    await mount(s)
    await click(q('button[aria-label="Use the recommendation for Steps"]'))
    expect(draftStore.current()!.values.steps).toBe(123)
    expect(draftStore.current()!.rev).toBe(s.draft.rev)
    expect(q('.gv-err').textContent).toContain('settings changed')
  })
})

describe('the experimental extras', () => {
  it('asks yes or no first, and sends the answer', async () => {
    const s = fresh({ set_up: true })
    s.routes['POST /api/v1/draft/guide/extras'] = (b) => ({ status: 200, body: { draft: s.bump('Extras', (d) => { d.guide!.extras_yes = b.yes as boolean; d.guide!.extras_open = b.yes as boolean }) } })
    await mount(s)
    expect(document.querySelector('.gv-extra')).toBeNull()
    await click(byText('button', 'Yes, show them'))
    expect(s.posted('/api/v1/draft/guide/extras')[0].body).toMatchObject({ yes: true })
    await until(() => document.querySelector('.gv-extra') != null, 'the extras')
  })
  it('lists the extras the draft shows, grouped, each with its evidence badge in a status colour and its control', async () => {
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true })
    await mount(s)
    expect(all('.gv-extra').map((e) => e.getAttribute('data-extra'))).toEqual(['dora', 'element_boost'])
    expect(all('.gv-group__h').map((e) => e.textContent)).toEqual(['Adapter and optimizer', 'Likeness boosters'])
    const dora = q('.gv-extra[data-extra="dora"]')
    expect(dora.textContent).toContain('Splits each weight into size and direction.')
    expect(dora.querySelector('.gv-badge')!.className).toContain('rz-badge--ok')
    expect(dora.querySelector('.gv-badge')!.textContent).toBe('Measured gain')
    expect(dora.querySelector('[role="switch"]')).not.toBeNull()
    const eb = q('.gv-extra[data-extra="element_boost"]')
    expect(eb.querySelector('.gv-badge')!.className).not.toMatch(/rz-badge--(ok|warn)/)
    expect(document.querySelector('.gv-extra[data-extra="race"]')).toBeNull()
    // the extra's own settings show only while it is on
    expect(eb.querySelector('.tf-grid')).toBeNull()
  })
  it('draws the settings of an extra that is on', async () => {
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true, extras: { dora: { shown: true, on: false, off: false }, element_boost: { shown: true, on: true, off: false }, race: { shown: false, on: false, off: false } } })
    s.draft.values.element_boost = true
    await mount(s)
    expect(q('.gv-extra[data-extra="element_boost"] .tf-grid').textContent).toContain('Boost weight')
  })
  it('opens What is this? with what it does, what was tested and what it costs, and closes it', async () => {
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true })
    await mount(s)
    await click(byText('.gv-extra[data-extra="dora"] button', 'What is this?'))
    const d = q('.gv-what')
    expect(d.getAttribute('role')).toBe('dialog')
    expect(d.textContent).toContain('DoRA trains a size and a direction apart.')
    expect(d.textContent).toContain('Two seeds of one set: +2 points.')
    expect(d.textContent).toContain('About 12% slower.')
    expect(d.textContent).toContain('Measured gain')
    await click(byText('.gv-what button', 'Close'))
    expect(document.querySelector('.gv-what')).toBeNull()
  })
  it('asks before No switches every extra off, and then sends it', async () => {
    const s = fresh({ set_up: true, extras_yes: true, extras_open: true })
    await mount(s)
    await click(byText('button', 'No extras'))
    expect(dialog()!.textContent).toContain('switches every experimental extra off')
    expect(s.posted('/api/v1/draft/guide/extras')).toHaveLength(0)
    await click(byText('.rz-dialog button', 'Switch them off'))
    expect(s.posted('/api/v1/draft/guide/extras')[0].body).toMatchObject({ yes: false })
  })
})

describe('recipes', () => {
  it('lists the built-in three first and the owner\'s with their count, and notes the files that are not recipes', async () => {
    const s = fresh({ set_up: true })
    await mount(s)
    await until(() => document.querySelectorAll('select[aria-label="Recipe"] option').length > 1, 'the recipes')
    const groups = all<HTMLOptGroupElement>('select[aria-label="Recipe"] optgroup').map((g) => [g.label, Array.from(g.querySelectorAll('option')).map((o) => o.textContent)])
    expect(groups).toEqual([['Built in', ['Character / person', 'Style', 'Object']], ['Yours', ['Fast face (7 settings)', 'One (1 setting)']]])
    expect(q('.gv-quiet').textContent).toContain('broken.yaml')
  })
  async function pick(id: string) {
    const sel = q<HTMLSelectElement>('select[aria-label="Recipe"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(sel, id)
      sel.dispatchEvent(new Event('change', { bubbles: true }))
    })
  }
  it('asks, then applies the recipe and takes the answer', async () => {
    const s = fresh({ set_up: true })
    s.routes['POST /api/v1/draft/recipe/apply'] = () => ({ status: 200, body: { draft: s.bump('Recipe: Fast face') } })
    await mount(s)
    await until(() => document.querySelectorAll('select[aria-label="Recipe"] option').length > 1, 'the recipes')
    expect(byText('button', 'Apply recipe').hasAttribute('disabled')).toBe(true)
    await pick('fast-face')
    await click(byText('button', 'Apply recipe'))
    expect(dialog()!.textContent).toContain("sets its 7 settings and puts every other setting back to the app's value")
    expect(dialog()!.textContent).toContain('Your job, folders, datasets, trigger word and files stay. Undo takes it back.')
    expect(s.posted('/api/v1/draft/recipe/apply')).toHaveLength(0)
    await click(byText('.rz-dialog button', 'Apply the recipe'))
    expect(s.posted('/api/v1/draft/recipe/apply')[0].body).toMatchObject({ recipe: 'fast-face' })
    expect(q('.tp-note').textContent).toContain('Recipe: Fast face')
  })
  it('deletes an own recipe after asking, and never offers it for a built-in one', async () => {
    const s = fresh({ set_up: true })
    s.routes['DELETE /api/v1/recipes/one'] = () => {
      s.recipes.recipes = s.recipes.recipes.filter((r) => r.id !== 'one')
      return { status: 200, body: { deleted: 'one' } }
    }
    await mount(s)
    await until(() => document.querySelectorAll('select[aria-label="Recipe"] option').length > 1, 'the recipes')
    await pick('style')
    expect(document.querySelector('button[aria-label^="Delete the recipe"]')).toBeNull()
    await pick('one')
    await click(q('button[aria-label="Delete the recipe One"]'))
    expect(dialog()!.textContent).toContain('cannot be undone')
    expect(s.posts.filter((p) => p.method === 'DELETE')).toHaveLength(0)
    await click(byText('.rz-dialog button', 'Delete the recipe'))
    expect(s.posts.filter((p) => p.method === 'DELETE').map((p) => p.path)).toEqual(['/api/v1/recipes/one'])
    await until(() => !all('select[aria-label="Recipe"] option').some((o) => o.textContent?.startsWith('One')), 'the list without it')
  })
  it('saves the draft as a recipe from the config menu; a name that exists asks Replace? and sends replace', async () => {
    const s = fresh({ set_up: true })
    let n = 0
    s.routes['POST /api/v1/recipes'] = (b) => {
      n++
      if (n === 1) return { status: 409, body: { error: 'exists', message: 'A recipe named Fast face already exists. Replace it?' } }
      return { status: 200, body: { recipe: { id: 'fast-face', name: String(b.name), builtin: false, count: 3 }, message: `Saved the recipe ${String(b.name)}` } }
    }
    await mount(s)
    await summaryIn()
    await click(q('button[aria-label="Config files"]'))
    await click(byText('[role="menuitem"]', 'Save as a recipe'))
    const input = q<HTMLInputElement>('input[aria-label="Recipe name"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, 'Fast face')
      input.dispatchEvent(new Event('input', { bubbles: true }))
    })
    await click(byText('.rz-dialog button', 'Save'))
    expect(dialog()!.textContent).toContain('Replace it?')
    await click(byText('.rz-dialog button', 'Replace'))
    const posts = s.posted('/api/v1/recipes')
    expect(posts).toHaveLength(2)
    expect(posts[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev, name: 'Fast face' })
    expect(posts[1].body).toEqual({ id: s.draft.id, rev: s.draft.rev, name: 'Fast face', replace: true })
    expect(dialog()).toBeNull()
    expect(q('.tp-note').textContent).toContain('Saved the recipe Fast face')
  })
})

describe('review fixes', () => {
  it('says a built-in recipe is the goal\'s set-up', async () => {
    const s = fresh({ set_up: true })
    await mount(s)
    await until(() => document.querySelectorAll('select[aria-label="Recipe"] option').length > 1, 'the recipes')
    const sel = q<HTMLSelectElement>('select[aria-label="Recipe"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(sel, 'style')
      sel.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await click(byText('button', 'Apply recipe'))
    expect(dialog()!.textContent).toContain("This is the goal's set-up")
    expect(dialog()!.textContent).not.toContain('every other setting back')
  })
  it('closes an open question when the draft moves on, and sends nothing for it', async () => {
    const s = fresh({ set_up: true })
    s.draft.fields.lora_rank = { ...s.draft.fields.lora_rank, yours: true }
    await mount(s)
    await click(byText('button', 'Apply recommended'))
    expect(dialog()).not.toBeNull()
    // another tab replaced the draft
    s.bump('Replaced elsewhere', (d) => { d.offers = [] })
    await act(async () => { await draftStore.load() })
    await flush()
    expect(dialog()).toBeNull()
    expect(q('.gv-err').textContent).toContain('so it was closed')
    expect(s.posted('/api/v1/draft/guide/use')).toHaveLength(0)
  })
  it('retries the opening refresh once after a 409 rev and shows its notice in the page note', async () => {
    const s = fresh()
    let n = 0
    s.routes['POST /api/v1/draft/guide/refresh'] = () => {
      n++
      if (n === 1) return { status: 409, body: { error: 'rev', message: 'moved', draft: s.bump('Elsewhere') } }
      const d = s.bump('refresh')
      d.notices = [{ type: null, message: 'The photo scan set steps to 2400.' }]
      s.draft = d
      return { status: 200, body: { draft: d } }
    }
    await mount(s)
    await until(() => s.posted('/api/v1/draft/guide/refresh').length >= 2, 'the retry')
    await flush()
    const posts = s.posted('/api/v1/draft/guide/refresh')
    expect(posts).toHaveLength(2)
    expect(posts[1].body.rev).toBe(posts[0].body.rev as number + 1)
    expect(q('.tp-note').textContent).toContain('The photo scan set steps to 2400.')
    expect(q('.tp-note').textContent).not.toContain('Undo')
  })
})

describe('the probe noise check', () => {
  it('is enabled by its own rule: LoRA files listed, even when the normal Start is blocked', async () => {
    const s = fresh({ set_up: true })
    s.draft.values.noise_files = 'a.safetensors'
    s.summary = { ...s.summary, start: { can: false, why: 'No dataset: pick at least one.' } }
    s.routes['POST /api/v1/draft/start'] = () => ({ status: 200, body: { started: true, run: 'live:n2', message: 'Started the noise check.' } })
    await mount(s)
    await summaryIn()
    expect(q<HTMLButtonElement>('.sp-start').disabled).toBe(true)
    expect(q<HTMLButtonElement>('.sp-noise').disabled).toBe(false)
    await click(q('.sp-noise'))
    expect(s.posted('/api/v1/draft/start')[0].body).toMatchObject({ noise_check: true })
  })
  const sumBtn = () => q<HTMLButtonElement>('.sp-noise')
  it('shows only while LoRA files are listed, and not where the switch is hidden', async () => {
    const none = fresh({ set_up: true })
    await mount(none)
    await summaryIn()
    expect(document.querySelector('.sp-noise')).toBeNull()
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    const listed = fresh({ set_up: true })
    listed.draft.values.noise_files = 'a.safetensors\nb.safetensors'
    await mount(listed)
    await summaryIn()
    expect(sumBtn().textContent).toContain('Check probe noise')
    expect(sumBtn().className).not.toContain('primary')
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    const hidden = fresh({ set_up: true })
    hidden.draft.values.noise_files = 'a.safetensors'
    hidden.draft.fields.noise_run = { visible: false }
    await mount(hidden)
    await summaryIn()
    expect(document.querySelector('.sp-noise')).toBeNull()
  })
  it('sends Start with noise_check true and opens the run page; Start stays the only red button', async () => {
    const s = fresh({ set_up: true })
    s.draft.values.noise_files = 'a.safetensors'
    s.routes['POST /api/v1/draft/start'] = () => ({ status: 200, body: { started: true, run: 'live:n1', message: 'Started the noise check.' } })
    await mount(s)
    await summaryIn()
    expect(all('.rz-btn--primary')).toHaveLength(1)
    await click(sumBtn())
    const post = s.posted('/api/v1/draft/start')
    expect(post).toHaveLength(1)
    expect(post[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev, noise_check: true })
    expect(location.pathname).toBe('/app/runs/live%3An1')
  })
  it('a plain Start sends no noise_check, and a refusal is shown like Start\'s', async () => {
    const s = fresh({ set_up: true })
    s.draft.values.noise_files = 'a.safetensors'
    s.routes['POST /api/v1/draft/start'] = () => ({ status: 409, body: { error: 'refused', message: 'Not started: no LoRA file is listed.' } })
    await mount(s)
    await summaryIn()
    await click(q('.sp-start'))
    expect(s.posted('/api/v1/draft/start')[0].body).toEqual({ id: s.draft.id, rev: s.draft.rev })
    await click(sumBtn())
    expect(s.posted('/api/v1/draft/start')[1].body).toMatchObject({ noise_check: true })
    expect(q('.sp-refusal').textContent).toContain('Not started: no LoRA file is listed.')
  })
})

describe('Suggest prompts (slice L)', () => {
  const prompts = () => q<HTMLTextAreaElement>('[data-step] textarea')
  const suggestAnswer = { status: 200, body: { prompts: ['p1', 'p2', 'p3'], text: 'p1\np2\np3' } }

  it('is in the step with the sample prompts, sends the goal, focus and trigger word, and writes the answer into the box', async () => {
    const s = fresh({ set_up: true, goal: 'character', focus: 'face_only' })
    s.withPrompts = true
    s.draft.values.trigger_word = 'ohwx'
    s.draft.values.sample_prompts = ''
    s.routes['POST /api/v1/suggested-prompts'] = () => suggestAnswer
    s.routes['PATCH /api/v1/draft'] = (body) => ({ status: 200, body: s.bump('Set', (d) => { Object.assign(d.values, body.set as object) }) })
    await mount(s)
    await click(q('[data-act="suggest-prompts"]'))
    expect(s.posted('/api/v1/suggested-prompts')[0].body).toEqual({ goal: 'character', focus: 'face_only', trigger: 'ohwx' })
    await until(() => prompts().value === 'p1\np2\np3', 'the prompts in the box')
    await advance(500)
    await until(() => s.draft.values.sample_prompts === 'p1\np2\np3', 'the draft holding them')
  })

  it('sends the first trigger word set on a dataset when the run has none of its own', async () => {
    const s = fresh({ set_up: true, goal: 'character', focus: 'face_only' })
    s.withPrompts = true
    s.draft.values.trigger_word = ' '
    s.draft.values.sample_prompts = ''
    s.draft.values.datasets = [{ path: 'data/places', resolutions: [], repeats: 1 }, { path: 'data/anna', resolutions: [], repeats: 1, trigger: 'anna1' }]
    s.routes['POST /api/v1/suggested-prompts'] = () => suggestAnswer
    await mount(s)
    await click(q('[data-act="suggest-prompts"]'))
    expect(s.posted('/api/v1/suggested-prompts')[0].body).toEqual({ goal: 'character', focus: 'face_only', trigger: 'anna1' })
  })

  it('asks before it replaces prompts the person typed, and keeps them on Keep mine', async () => {
    const s = fresh({ set_up: true, goal: 'style', focus: 'face_focus' })
    s.withPrompts = true
    s.draft.values.sample_prompts = 'my own'
    s.routes['POST /api/v1/suggested-prompts'] = () => suggestAnswer
    s.routes['PATCH /api/v1/draft'] = (body) => ({ status: 200, body: s.bump('Set', (d) => { Object.assign(d.values, body.set as object) }) })
    await mount(s)
    await click(q('[data-act="suggest-prompts"]'))
    expect(q('[role="dialog"]').textContent).toContain('Replace your sample prompts?')
    expect(prompts().value).toBe('my own')
    await click(byText('[role="dialog"] button', 'Keep mine'))
    expect(prompts().value).toBe('my own')
    await click(q('[data-act="suggest-prompts"]'))
    await click(q('[data-act="suggest-replace"]'))
    await until(() => prompts().value === 'p1\np2\np3', 'the replaced prompts')
  })
})
describe('the ticket\'s way to a fix (first-time pass, 4.145.0)', () => {
  const NONE = 'Dataset folder not found: (none picked)'
  const NO_REFS = 'No face or body references: likeness scores, the best checkpoint and early stop need them (Photos page, Advanced).'
  /** Guided, with no dataset ticked and no reference pictures; the reference boxes are a setting only All settings draws. */
  const blocked = () => {
    const s = fresh({ set_up: true })
    s.draft.values.face_refs = ''
    s.summary = { ...s.summary!, issues: [{ level: 'error', message: NONE, blocks: ['start'] }, { level: 'warning', message: NO_REFS, blocks: [] }], start: { can: false, why: NONE } }
    const base = s.schema()
    const more = {
      ...base,
      settings: [...base.settings, setting({ key: 'face_refs', type: 'str', section: 'Likeness', section_order: 5, subgroup: 'References', label: 'Face references', form_keys: ['face_refs'] })],
      controls: { ...base.controls, face_refs: { kind: 'textarea', label: 'Face references' } }
    }
    s.schema = () => more as ReturnType<Server['schema']>
    return s
  }
  const fixLink = (rule: string) => q<HTMLButtonElement>(`.tp-sum .sp-issue[data-rule="${rule}"] button.sp-go`)

  it('goes to the step\'s card for a part of the run, and stays in Guided', async () => {
    const s = blocked()
    await mount(s)
    await summaryIn()
    await until(() => document.querySelector('.tp-sum .sp-issue[data-rule="no-dataset"]') != null, 'the issue')
    expect(q('.tp-sum .sp-foot .sp-status').textContent).toBe('No dataset picked yet. Add or tick one under Dataset.Go to Dataset')
    await click(fixLink('no-dataset'))
    expect(document.activeElement).toBe(q('.gv-card[data-step="dataset"]'))
    expect(document.querySelector('.gv')).not.toBeNull()
    expect(location.pathname).toBe('/app/train')
  })

  it('opens a setting Guided does not draw in All settings, at the setting, and leaves the remembered view Guided', async () => {
    const s = blocked()
    await mount(s)
    await summaryIn()
    await until(() => document.querySelector('.tp-sum .sp-issue[data-rule="no-refs"]') != null, 'the warning')
    expect(document.querySelector('.gv-card[data-step="likeness"] [data-key="face_refs"]')).toBeNull()
    expect(fixLink('no-refs').textContent).toBe('Go to Likeness')
    await click(fixLink('no-refs'))
    await until(() => document.querySelector('.tp-outline') != null && document.querySelector('[data-key="face_refs"]') != null, 'All settings at the setting')
    expect(location.pathname).toBe('/app/train/likeness')
    await until(() => q('[data-key="face_refs"]').contains(document.activeElement), 'the focus')
    // shown for this visit; what the browser remembers is still Guided
    expect(q('.gv-seg__b[data-view="all"]').getAttribute('aria-pressed')).toBe('true')
    expect(localStorage.getItem(VIEW_KEY)).toBe('guided')
  })
})
