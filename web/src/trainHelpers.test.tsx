// @vitest-environment happy-dom
// The Train page's helper buttons (parity release 4.105.0): the model's pure rules, the store's jobs, and the real
// components over a fake fetch standing in for the server.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { HelperButton, HelpersAfter, PresetBar } from './TrainHelpers'
import { Ctx, type TrainCtx } from './trainCtx'
import { draftStore, forgetFetched } from './trainData'
import { draftFixture, schemaFixture } from './trainFixtures'
import {
  FILE_SOURCE, HELPERS, LOCAL_REASON, helperById, helperStore, helpersAfter, jobLine, jobPercent, latestByKind, pictureUrl, presetsAfter, usesFiles,
  type JobView
} from './trainHelpersModel'
import { buildLayout } from './trainModel'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const job = (over: Partial<JobView> = {}): JobView => ({ id: 'j1', kind: 'scan', state: 'running', progress: 0, text: 'Scanning...', ...over })

describe('where the buttons sit', () => {
  const d = draftFixture()
  it('puts a helper after the first of its anchors that the card shows, and only once', () => {
    expect(helpersAfter('trigger_word', ['datasets', 'trigger_word'], d).map((h) => h.id)).toEqual(['scan'])
    expect(helpersAfter('datasets', ['datasets', 'trigger_word'], d)).toEqual([])
    // face: Preview reference faces goes after the face model setting, else the next anchor the card shows
    const faces = ['face_refs', 'face_provider', 'face_det_size', 'face_model']
    expect(helpersAfter('face_model', faces, d).map((h) => h.id)).toEqual(['faces'])
    expect(helpersAfter('face_det_size', faces, d)).toEqual([])
    expect(helpersAfter('face_det_size', faces.slice(0, 3), d).map((h) => h.id)).toEqual(['faces'])
    // body: after the device, else the backend, else the score
    expect(helpersAfter('body_device', ['body_refs', 'body_score', 'body_backend', 'body_device'], d).map((h) => h.id)).toEqual(['body'])
    expect(helpersAfter('body_backend', ['body_refs', 'body_score', 'body_backend'], d).map((h) => h.id)).toEqual(['body'])
    expect(helpersAfter('crop_augment', ['crop_augment', 'crop_face_scale'], d).map((h) => h.id)).toEqual(['crops'])
    expect(helpersAfter('background_loss_weight', ['region_weights', 'face_loss_weight', 'background_loss_weight'], d).map((h) => h.id)).toEqual(['regions'])
    expect(helpersAfter('region_weights', ['region_weights'], d).map((h) => h.id)).toEqual(['regions'])
    expect(helpersAfter('lora_rank', ['lora_rank'], d)).toEqual([])
  })

  it('shows the download that matches the model source, as the classic page does', () => {
    const hf = draftFixture({ values: { ...d.values, model_source: 'Hugging Face repo / diffusers folder' } })
    const files = draftFixture({ values: { ...d.values, model_source: FILE_SOURCE } })
    expect(usesFiles(hf)).toBe(false)
    expect(usesFiles(files)).toBe(true)
    expect(usesFiles(d)).toBe(false) // (no choice of source: a repo)
    expect(helpersAfter('model_path', ['model_path'], hf).map((h) => h.id)).toEqual(['model'])
    expect(helpersAfter('model_path', ['model_path'], files)).toEqual([])
    expect(helpersAfter('model_file_quant', ['model_file_quant', 'transformer_file'], files).map((h) => h.id)).toEqual(['files'])
    expect(helpersAfter('model_file_quant', ['model_file_quant'], hf)).toEqual([])
  })

  it('puts the preset select under its own probe prompt', () => {
    expect(presetsAfter('probe_face_prompt', ['probe_face_prompt', 'probe_body_prompt'])).toEqual(['face'])
    expect(presetsAfter('probe_body_prompt', ['probe_face_prompt', 'probe_body_prompt'])).toEqual(['body'])
    expect(presetsAfter('probe_body_prompt', ['probe_face_prompt'])).toEqual([])
    expect(presetsAfter('probe_seeds', ['probe_seeds'])).toEqual([])
  })

  it('names every helper once, with a route under the helpers path', () => {
    expect(new Set(HELPERS.map((h) => h.id)).size).toBe(HELPERS.length)
    expect(HELPERS.every((h) => h.route.startsWith('/api/v1/train/checks/'))).toBe(true)
    expect(helperById('faces')?.label).toBe('Preview reference faces')
    expect(helperById('nope')).toBeUndefined()
  })
})

describe('what a job says', () => {
  it('reads the line from its state', () => {
    expect(jobLine(job())).toBe('Scanning...')
    expect(jobLine(job({ state: 'done', result: { text: '2 images.', pictures: [], ok: true } }))).toBe('2 images.')
    expect(jobLine(job({ state: 'failed', error: 'Error: no folder', text: 'Error: no folder' }))).toBe('Error: no folder')
    expect(jobPercent(job({ progress: 0.456 }))).toBe(46)
    expect(jobPercent(job({ progress: 0 }))).toBeNull()
    expect(jobPercent(job({ state: 'done', progress: 1 }))).toBeNull()
  })

  it('keeps the first (newest) job of each kind of the server list', () => {
    const list = [job({ id: 'a', kind: 'crops' }), job({ id: 'b', kind: 'scan' }), job({ id: 'c', kind: 'crops' })]
    expect(Object.fromEntries(Object.entries(latestByKind(list)).map(([k, v]) => [k, v.id]))).toEqual({ crops: 'a', scan: 'b' })
  })

  it('names a picture by the job and its number', () => {
    expect(pictureUrl('ab12', 3)).toBe('/api/v1/train/checks/jobs/ab12/picture/3')
  })
})

// ---------------------------------------------------------------- the components over a fake server

interface Reply { status: number; body: unknown }

class Fake {
  jobs: JobView[] = []
  local = true
  posts: { path: string; body: unknown }[] = []
  gets: string[] = []
  onPost: (path: string, body: unknown) => Reply = () => ({ status: 200, body: { job: job() } })
  presets = { face: [{ key: 'portrait_plain', label: 'Portrait, plain background (classic)', mine: false }], body: [{ key: 'standing_plain', label: 'Standing, plain background (classic)', mine: true }] }
  patches: Record<string, unknown>[] = []
  draft = draftFixture({ id: 'h1' })
  /** Holds the answer to the jobs list / to a POST until a test lets it go. */
  holdJobs: Promise<void> | null = null
  holdPost: Promise<void> | null = null

  handle(path: string, method: string, body: unknown): Reply {
    this.gets.push(`${method} ${path}`)
    if (path === '/api/v1/draft' && method === 'PATCH') {
      const b = body as { set: Record<string, unknown> }
      this.patches.push(b.set)
      this.draft = { ...this.draft, rev: this.draft.rev + 1, values: { ...this.draft.values, ...b.set } }
      return { status: 200, body: this.draft }
    }
    if (path === '/api/v1/draft') return { status: 200, body: this.draft }
    if (path === '/api/v1/train/checks/jobs') return { status: 200, body: { jobs: this.jobs, local: this.local } }
    const one = /^\/api\/v1\/train\/checks\/jobs\/([^/]+)$/.exec(path)
    if (one) {
      const j = this.jobs.find((x) => x.id === one[1])
      return j ? { status: 200, body: { job: j } } : { status: 404, body: { error: 'job', message: 'No such job' } }
    }
    if (path === '/api/v1/train/checks/probe-presets' && method === 'GET') return { status: 200, body: { presets: this.presets } }
    if (method === 'POST') {
      this.posts.push({ path, body })
      return this.onPost(path, body)
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(f: Fake): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const path = String(url).split('?')[0]
    const r = f.handle(path, init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
    if (f.holdJobs && path === '/api/v1/train/checks/jobs') await f.holdJobs
    if (f.holdPost && (init?.method ?? 'GET') === 'POST') await f.holdPost
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 400; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null

async function mount(el: ReturnType<typeof createElement>): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
}

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const button = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent?.trim() === label)!

function ctxOf(f: Fake): TrainCtx {
  const schema = schemaFixture()
  return { schema, layout: buildLayout(schema), draft: f.draft, shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
}

beforeEach(() => {
  forgetFetched()
  helperStore.reset()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] })
})

afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  helperStore.reset()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('a helper button', () => {
  const scan = helperById('scan')!

  it('starts the job on a click, follows it, and shows the result with its pictures; Clear takes it off the page', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => {
      f.jobs = [job()]
      return { status: 200, body: { job: job() } }
    }
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => f.gets.includes('GET /api/v1/train/checks/jobs'), 'the first look at the jobs')
    await act(async () => { button('Scan dataset').click() })
    await until(() => f.posts.length === 1, 'the start')
    expect(f.posts[0]).toEqual({ path: '/api/v1/train/checks/scan', body: {} })
    await until(() => button('Scan dataset').disabled, 'the button greyed while it runs')
    expect(q('.th__run').textContent).toContain('Scanning...')
    f.jobs = [job({ state: 'running', progress: 0.5, text: 'Scanning 3 of 6' })]
    await advance(1000)
    await until(() => q('.th__run').textContent?.includes('Scanning 3 of 6') === true, 'the progress')
    expect(q('.th__run').textContent).toContain('50%')
    f.jobs = [job({ state: 'done', progress: 1, text: '', result: { text: '6 images. Buckets: {}. Images without caption: 1.', ok: true, pictures: [{ n: 0, caption: 'a woman', has: true }, { n: 1, caption: '(no caption)', has: false }] } })]
    await advance(1000)
    await until(() => document.querySelector('.th__res') != null, 'the result')
    expect(q('.th__line').textContent).toBe('6 images. Buckets: {}. Images without caption: 1.')
    const img = q<HTMLImageElement>('.th__pic img')
    expect(img.getAttribute('src')).toBe('/api/v1/train/checks/jobs/j1/picture/0')
    expect(img.alt).toBe('a woman')
    expect(document.querySelectorAll('.th__pic')).toHaveLength(2)
    expect(button('Scan dataset').disabled).toBe(false)
    await act(async () => { button('Clear').click() })
    expect(document.querySelector('.th__res')).toBeNull()
  })

  it('finds a job again after a reload: a running one is followed, a finished one shown', async () => {
    const f = new Fake()
    f.jobs = [job({ id: 'r1', kind: 'scan', state: 'running', text: 'Scanning 1 of 9' })]
    install(f)
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => document.querySelector('.th__run') != null, 'the running job')
    expect(q('.th__run').textContent).toContain('Scanning 1 of 9')
    expect(button('Scan dataset').disabled).toBe(true)
    f.jobs = [job({ id: 'r1', state: 'done', progress: 1, result: { text: 'Done: 9 images.', ok: true, pictures: [] } })]
    await advance(1000)
    await until(() => document.querySelector('.th__line')?.textContent === 'Done: 9 images.', 'the end')
  })

  it('follows a running job again when its card is closed and opened again', async () => {
    const f = new Fake()
    f.jobs = [job({ id: 'u1', kind: 'scan', state: 'running', text: 'Scanning 1 of 9' })]
    install(f)
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => document.querySelector('.th__run') != null, 'the running job')
    await act(async () => { root!.unmount() })
    host?.remove()
    f.jobs = [job({ id: 'u1', state: 'done', progress: 1, result: { text: 'Done: 9 images.', ok: true, pictures: [] } })]
    await advance(3000) // (nothing is watching: the timer is off)
    await mount(createElement(HelperButton, { def: scan }))
    await advance(1000)
    await until(() => document.querySelector('.th__line')?.textContent === 'Done: 9 images.', 'the end, after the card came back')
    expect(button('Scan dataset').disabled).toBe(false)
  })

  it('shows what a refused start says, and nothing runs', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => ({ status: 409, body: { error: 'gpu_busy', message: 'Not started: cuda:0 is busy (training). Pick another GPU, or the CPU.' } })
    await mount(createElement(HelperButton, { def: helperById('faces')! }))
    await act(async () => { button('Preview reference faces').click() })
    await until(() => document.querySelector('.th__err') != null, 'the refusal')
    expect(q('[role="alert"]').textContent).toContain('Not started: cuda:0 is busy')
    expect(button('Preview reference faces').disabled).toBe(false)
    expect(document.querySelector('.th__run')).toBeNull()
  })

  it('follows the job that is already running when the server says busy', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => {
      f.jobs = [job({ id: 'b1', kind: 'crops', text: 'Analysing faces 2/9' })]
      return { status: 409, body: { error: 'busy', message: 'That check is already running.', job: f.jobs[0] } }
    }
    await mount(createElement(HelperButton, { def: helperById('crops')! }))
    await act(async () => { button('Analyse faces & preview crops').click() })
    await until(() => document.querySelector('.th__run')?.textContent?.includes('Analysing faces 2/9') === true, 'the running job')
    expect(document.querySelector('.th__err')).toBeNull()
  })

  it('is greyed out, with the reason, on a device other than this PC', async () => {
    const f = new Fake()
    f.local = false
    install(f)
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => button('Scan dataset').disabled, 'the grey button')
    expect(button('Scan dataset').title).toBe(LOCAL_REASON)
    expect(q('.th__about').textContent).toBe(LOCAL_REASON)
    await act(async () => { button('Scan dataset').click() })
    expect(f.posts).toHaveLength(0)
  })

  it('learns it is not on this PC from the 403 of a start', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => ({ status: 403, body: { error: 'local_only', message: LOCAL_REASON } })
    await mount(createElement(HelperButton, { def: scan }))
    await act(async () => { button('Scan dataset').click() })
    await until(() => button('Scan dataset').disabled, 'the button greyed')
    expect(q('.th__err').textContent).toContain(LOCAL_REASON)
  })

  it('says a job the server forgot is gone', async () => {
    const f = new Fake()
    f.jobs = [job({ id: 'old' })]
    install(f)
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => document.querySelector('.th__run') != null, 'the job')
    f.jobs = []
    await advance(1000)
    await until(() => document.querySelector('.th__res .th__err') != null, 'the gone message')
    expect(q('.th__res .th__err').textContent).toContain('no longer knows')
  })

  it('sends what waits in the draft before it starts (the snapshot is the click)', async () => {
    const f = new Fake()
    install(f)
    await mount(createElement(HelperButton, { def: scan }))
    await until(() => f.gets.includes('GET /api/v1/train/checks/jobs'), 'the jobs')
    await act(async () => { await draftStore.load() })
    await act(async () => { draftStore.set('trigger_word', 'sks') })
    await act(async () => { button('Scan dataset').click() })
    await until(() => f.posts.length === 1, 'the start')
    expect(f.patches).toEqual([{ trigger_word: 'sks' }])
    const order = f.gets.filter((g) => g.startsWith('PATCH') || g.includes('helpers/scan') || g.startsWith('POST'))
    expect(order[0]).toBe('PATCH /api/v1/draft')
  })
})

describe('the cards', () => {
  it('draws the helper right after its setting, and a preset select under a probe prompt', async () => {
    const f = new Fake()
    install(f)
    await mount(createElement(Ctx.Provider, { value: ctxOf(f) }, createElement('div', null,
      createElement(HelpersAfter, { itemId: 'trigger_word', shown: ['datasets', 'trigger_word'] }),
      createElement(HelpersAfter, { itemId: 'datasets', shown: ['datasets', 'trigger_word'] }),
      createElement(HelpersAfter, { itemId: 'probe_face_prompt', shown: ['probe_face_prompt'] }))))
    expect(document.querySelectorAll('[data-helper]')).toHaveLength(1)
    expect(q('[data-helper="scan"]')).toBeTruthy()
    await until(() => document.querySelector('[data-preset="face"] select') != null, 'the preset select')
  })
})

describe('the probe prompt presets', () => {
  const pick = async (label: string, value: string) => {
    const sel = q<HTMLSelectElement>(`select[aria-label="${label}"]`)
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(sel, value)
      sel.dispatchEvent(new Event('change', { bubbles: true }))
    })
  }

  it('lists the built in presets and your own, and fills the prompt and what it should show when one is picked', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => ({ status: 200, body: { prompt: 'sks, close-up portrait of a woman', expect: 'headshot' } })
    await mount(createElement(PresetBar, { kind: 'face' }))
    await until(() => document.querySelectorAll('select option').length > 1, 'the list')
    expect(q('optgroup[label="Built in"]').textContent).toContain('Portrait, plain background (classic)')
    await act(async () => { await draftStore.load() })
    await pick('Face probe preset', 'portrait_plain')
    await until(() => f.posts.length === 1, 'the apply call')
    expect(f.posts[0]).toEqual({ path: '/api/v1/train/checks/probe-presets/apply', body: { kind: 'face', key: 'portrait_plain' } })
    await until(() => f.patches.length >= 1, 'the draft change')
    expect(Object.assign({}, ...f.patches)).toMatchObject({ probe_face_prompt: 'sks, close-up portrait of a woman', probe_face_expect: 'headshot' })
  })

  it('saves the prompt under a name, then the list shows it as yours; delete is offered for yours only', async () => {
    const f = new Fake()
    install(f)
    f.onPost = (path) => path.endsWith('/delete')
      ? { status: 200, body: { presets: { face: f.presets.face, body: [] }, message: "Deleted the face probe preset 'Sunny'" } }
      : { status: 200, body: { presets: { face: [...f.presets.face, { key: 'my:face:Sunny', label: 'Sunny (yours)', mine: true }], body: [] }, key: 'my:face:Sunny', message: "Saved the face probe preset 'Sunny'" } }
    await mount(createElement(PresetBar, { kind: 'face' }))
    await until(() => document.querySelectorAll('select option').length > 1, 'the list')
    expect(document.querySelector('[aria-label="Delete the picked preset of your own"]')).toBeNull()
    await act(async () => { q<HTMLButtonElement>('[aria-label="Save the face probe prompt as a preset of your own"]').click() })
    const name = q<HTMLInputElement>('input[aria-label="Preset name"]')
    expect(button('Save').disabled).toBe(true)
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(name, 'Sunny')
      name.dispatchEvent(new Event('input', { bubbles: true }))
    })
    await act(async () => { button('Save').click() })
    await until(() => f.posts.length === 1, 'the save')
    expect(f.posts[0]).toEqual({ path: '/api/v1/train/checks/probe-presets', body: { kind: 'face', name: 'Sunny' } })
    await until(() => q<HTMLSelectElement>('select[aria-label="Face probe preset"]').value === 'my:face:Sunny', 'the new preset picked')
    expect(document.querySelector('[role="dialog"]')).toBeNull()
    await act(async () => { q<HTMLButtonElement>('[aria-label="Delete the picked preset of your own"]').click() })
    await until(() => f.posts.length === 2, 'the delete')
    expect(f.posts[1]).toEqual({ path: '/api/v1/train/checks/probe-presets/delete', body: { kind: 'face', key: 'my:face:Sunny' } })
    await until(() => q<HTMLSelectElement>('select[aria-label="Face probe preset"]').value === '', 'nothing picked')
  })

  it('cannot save or delete from another device, but can still pick', async () => {
    const f = new Fake()
    f.local = false
    install(f)
    await mount(createElement(PresetBar, { kind: 'face' }))
    await until(() => document.querySelectorAll('select option').length > 1, 'the list')
    await until(() => q<HTMLButtonElement>('[aria-label="Save the face probe prompt as a preset of your own"]').disabled, 'the grey save')
    expect(q<HTMLButtonElement>('[aria-label="Save the face probe prompt as a preset of your own"]').title).toBe(LOCAL_REASON)
    expect(q<HTMLSelectElement>('select[aria-label="Face probe preset"]').disabled).toBe(false)
  })

  it('says why a preset could not be put in', async () => {
    const f = new Fake()
    install(f)
    f.onPost = () => ({ status: 404, body: { error: 'preset', message: 'That preset is no longer saved.' } })
    await mount(createElement(PresetBar, { kind: 'body' }))
    await until(() => document.querySelectorAll('select option').length > 1, 'the list')
    await act(async () => { await draftStore.load() })
    await pick('Body probe preset', 'standing_plain')
    await until(() => document.querySelector('.th__err') != null, 'the message')
    expect(q('.th__err').textContent).toContain('That preset is no longer saved.')
  })
})

describe('review fixes', () => {
  it('a slow first answer of the jobs list does not drop a job started meanwhile', async () => {
    const f = new Fake()
    let release: () => void = () => undefined
    f.holdJobs = new Promise<void>((r) => { release = r })
    f.onPost = () => ({ status: 200, body: { job: job({ id: 'n1', kind: 'scan', text: 'Scanning...' }) } })
    install(f)
    const loading = helperStore.ensureLoaded()
    await act(async () => { await helperStore.start('scan') })
    expect(helperStore.getSnapshot().jobs.scan?.id).toBe('n1')
    await act(async () => { release(); await loading })
    expect(helperStore.getSnapshot().jobs.scan?.id).toBe('n1') // (the server's list was cut before the start)
    expect(helperStore.getSnapshot().local).toBe(true)
  })

  it('takes the server job for a kind it has the same job of, and for the kinds it did not start', async () => {
    const f = new Fake()
    f.jobs = [job({ id: 'a', kind: 'scan', state: 'done', progress: 1, result: { text: 'Done', ok: true, pictures: [] } }), job({ id: 'b', kind: 'crops', text: 'x' })]
    f.onPost = () => ({ status: 200, body: { job: job({ id: 'a', kind: 'scan' }) } }) // (the same job, still running when seen)
    install(f)
    await act(async () => { await helperStore.start('scan') })
    await act(async () => { await helperStore.load() })
    const s = helperStore.getSnapshot().jobs
    expect(s.scan?.state).toBe('done')
    expect(s.crops?.id).toBe('b')
  })

  it('says which check holds the slot when another kind is already running', async () => {
    const f = new Fake()
    f.onPost = () => ({ status: 409, body: { error: 'busy', message: 'The scan check is already running; wait for it to end.', job: job({ id: 's1', kind: 'scan', text: 'Scanning 2 of 9' }) } })
    install(f)
    await mount(createElement('div', null, createElement(HelperButton, { def: helperById('crops')! }), createElement(HelperButton, { def: helperById('scan')! })))
    await act(async () => { button('Analyse faces & preview crops').click() })
    await until(() => document.querySelector('[data-helper="crops"] [role="alert"]') != null, 'the message')
    expect(q('[data-helper="crops"] [role="alert"]').textContent).toContain('The scan check is already running')
    await until(() => document.querySelector('[data-helper="scan"] .th__run') != null, 'the scan shown running')
    expect(q('[data-helper="scan"] .th__run').textContent).toContain('Scanning 2 of 9')
  })

  it('says a newer preview replaced the pictures, and shows none', async () => {
    const f = new Fake()
    f.jobs = [job({ id: 'o1', kind: 'crops', state: 'done', progress: 1, result: { text: '2 of 3 images have a face.', ok: true, pictures: [], note: 'A newer preview replaced these pictures.' } })]
    install(f)
    await mount(createElement(HelperButton, { def: helperById('crops')! }))
    await until(() => document.querySelector('.th__line') != null, 'the result')
    expect(q('.th__res').textContent).toContain('A newer preview replaced these pictures.')
    expect(document.querySelector('.th__pic')).toBeNull()
  })

  it('the Enter key in the preset name does not save a second time while the first save is on its way', async () => {
    const f = new Fake()
    let release: () => void = () => undefined
    f.onPost = (path) => ({ status: 200, body: { presets: { face: f.presets.face, body: [] }, key: 'my:face:Sunny', message: path } })
    install(f)
    await mount(createElement(PresetBar, { kind: 'face' }))
    await until(() => document.querySelectorAll('select option').length > 1, 'the list')
    await act(async () => { q<HTMLButtonElement>('[aria-label="Save the face probe prompt as a preset of your own"]').click() })
    const name = q<HTMLInputElement>('input[aria-label="Preset name"]')
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(name, 'Sunny')
      name.dispatchEvent(new Event('input', { bubbles: true }))
    })
    f.holdPost = new Promise<void>((r) => { release = r })
    const enter = () => name.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }))
    await act(async () => { enter() })
    await flush()
    await act(async () => { enter() })
    await flush()
    await act(async () => { release() })
    await until(() => document.querySelector('[role="dialog"]') == null, 'the dialog closed')
    expect(f.posts.filter((p) => p.path === '/api/v1/train/checks/probe-presets')).toHaveLength(1)
  })
})