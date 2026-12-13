// @vitest-environment happy-dom
// The readouts and shortcuts beside Train settings (parity release 4.105.0, slice K): where each one sits, and the real
// components over a fake fetch standing in for `GET /api/v1/train/extras` and the draft's PATCH.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SettingExtras } from './SettingExtras'
import { HelpersAfter } from './TrainHelpers'
import { Ctx, type TrainCtx } from './trainCtx'
import { draftStore, forgetFetched } from './trainData'
import { draftFixture, schemaFixture } from './trainFixtures'
import { helperStore } from './trainHelpersModel'
import { EXTRAS_WAIT_MS, cleanIsProblem, extrasAfter, likenessWrites, stillClear, stillFeedForward, type Extras } from './settingExtrasModel'
import { buildLayout } from './trainModel'
import type { Draft } from './trainTypes'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const RECIPE = { clean_share: '16.67,75,33.33,75,50,75', optimizer: 'automagic4', learning_rate: 0.00025, automagic_max_lr: 0.00025, resolutions: [0.25], timestep_sampling: 'reference' }

function extras(over: Partial<Extras> = {}): Extras {
  return {
    id: 'x1', rev: 12, family: 'krea2',
    steps: 'About 6.5 epochs: 124 photos per epoch (repeats counted), 8 per step.',
    alpha: null, clean: 'These timestep settings put 38% of steps at the clean end on their own.', sample: '= 1024 x 1024',
    presets: {
      clean: [
        { id: 'slide', label: 'Slide', value: '60:7:30:8:3', tip: 'Fizgig Slide' },
        { id: 'slide_muon', label: 'Slide Muon', value: '11:7:40:8:3', tip: 'Muon' },
        { id: 'slide_ft', label: 'Slide FT', value: '11:4:30:8:2', tip: 'FT' },
        { id: 'h3_image_40', label: 'H3 Image 40', value: '40', tip: 'H3' }
      ],
      h3_likeness: { label: 'H3 Image likeness', tip: 'Likeness tip', note: 'Fizgig likeness note', family: 'minimax_h3_image', set: RECIPE },
      still: { targets: ['ffn_up_gate', 'ffn_down'], tip: 'Feed-forward only: ffn_up_gate, ffn_down.' }
    },
    ...over
  }
}

// ---------------------------------------------------------------- the pure rules

describe('where the extras sit', () => {
  it('puts each after the first of its anchors that the card shows, and only once', () => {
    expect(extrasAfter('steps', ['steps', 'batch_size'])).toEqual(['steps'])
    expect(extrasAfter('batch_size', ['steps', 'batch_size'])).toEqual([])
    // the alpha note: after Scale LR to alpha = rank, else after the learning rate
    expect(extrasAfter('lr_alpha_scale', ['learning_rate', 'lr_alpha_scale'])).toEqual(['alpha'])
    expect(extrasAfter('learning_rate', ['learning_rate', 'lr_alpha_scale'])).toEqual([])
    expect(extrasAfter('learning_rate', ['learning_rate'])).toEqual(['alpha'])
    expect(extrasAfter('clean_share', ['timestep_sampling', 'clean_share'])).toEqual(['clean'])
    // the sample size: after Save samples at 1/n size, else after the aspect ratio and resolution
    expect(extrasAfter('sample_downscale', ['sample_width', 'sample_downscale'])).toEqual(['sample'])
    expect(extrasAfter('sample_width', ['sample_width'])).toEqual(['sample'])
    expect(extrasAfter('sample_width', ['sample_width', 'sample_downscale'])).toEqual([])
    expect(extrasAfter('still_lora_blocks', ['still_lora_targets', 'still_lora_blocks'])).toEqual(['still'])
    expect(extrasAfter('still_lora_targets', ['still_lora_targets'])).toEqual(['still'])
    expect(extrasAfter('lora_rank', ['lora_rank'])).toEqual([])
    // the edit-training note: after the datasets
    expect(extrasAfter('datasets', ['datasets', 'resolutions'])).toEqual(['edit'])
    expect(extrasAfter('resolutions', ['datasets', 'resolutions'])).toEqual([])
  })

  it('writes what the classic buttons write', () => {
    expect(stillFeedForward(extras().presets)).toEqual([['still_lora_targets', ['ffn_up_gate', 'ffn_down']]])
    expect(stillClear()).toEqual([['still_lora_targets', []], ['still_lora_blocks', '']])
    expect(likenessWrites(RECIPE).map(([k]) => k)).toEqual(['clean_share', 'optimizer', 'learning_rate', 'automagic_max_lr', 'resolutions', 'timestep_sampling'])
    expect(likenessWrites(RECIPE)[4]).toEqual(['resolutions', [0.25]])
  })

  it('tells a schedule problem from a plain readout', () => {
    expect(cleanIsProblem('Check the clean-end share: not a number')).toBe(true)
    expect(cleanIsProblem('This model has no reference timestep recipe: pick another timestep sampling.')).toBe(true)
    expect(cleanIsProblem('These timestep settings put 38% of steps at the clean end on their own.')).toBe(false)
  })
})

// ---------------------------------------------------------------- the components over a fake server

class Fake {
  draft: Draft = draftFixture({ id: 'k1' })
  answer: Extras = extras()
  gone = false
  gets: string[] = []
  patches: Record<string, unknown>[] = []
  handle(path: string, query: string, method: string, body: unknown): { status: number; body: unknown } {
    if (path === '/api/v1/draft' && method === 'PATCH') {
      const b = body as { set: Record<string, unknown> }
      this.patches.push(b.set)
      this.draft = { ...this.draft, rev: this.draft.rev + 1, values: { ...this.draft.values, ...b.set } }
      return { status: 200, body: this.draft }
    }
    if (path === '/api/v1/draft') return { status: 200, body: this.draft }
    if (path === '/api/v1/train/extras') {
      this.gets.push(query)
      return this.gone ? { status: 404, body: { error: 'not_found', message: 'No such API route.' } } : { status: 200, body: this.answer }
    }
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
}

function install(f: Fake): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const [path, query = ''] = String(url).split('?')
    const r = f.handle(path, query, init?.method ?? 'GET', init?.body ? JSON.parse(String(init.body)) : undefined)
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

function ctxOf(d: Draft): TrainCtx {
  const schema = schemaFixture()
  return { schema, layout: buildLayout(schema), draft: d, shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
}

async function mount(f: Fake, el: ReturnType<typeof createElement>): Promise<void> {
  install(f)
  await draftStore.load()
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(Ctx.Provider, { value: ctxOf(f.draft) }, el)) })
}

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}
const button = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent?.trim() === label)!
const on = (itemId: string, shown: string[]) => createElement(SettingExtras, { itemId, shown })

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
  await draftStore.settle()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('the edit-training note under the datasets', () => {
  it('shows the server note as a warning, asking for that readout only', async () => {
    const f = new Fake()
    f.answer = extras({ edit: { text: 'Edit training is only supported for FIBO 2.0.', warn: true } })
    await mount(f, on('datasets', ['datasets']))
    await until(() => document.querySelector('[data-extra="edit"]') != null, 'the note')
    expect(q('[data-extra="edit"]').textContent).toBe('Edit training is only supported for FIBO 2.0.')
    expect(q('[data-extra="edit"]').className).toContain('tf__hint--bad')
    expect(f.gets).toEqual(['parts=edit'])
  })

  it('says when the note could not be worked out, instead of showing nothing', async () => {
    const f = new Fake()
    f.answer = extras({ edit: { error: 'The note about control folders could not be worked out.' } })
    await mount(f, on('datasets', ['datasets']))
    await until(() => document.querySelector('[data-extra="edit"]') != null, 'the failure line')
    expect(q('[data-extra="edit"]').textContent).toBe('The note about control folders could not be worked out.')
    expect(q('[data-extra="edit"]').className).toContain('tf__hint--bad')
  })

  it('shows nothing without a control folder, and follows the draft when one is ticked', async () => {
    const f = new Fake()
    f.answer = extras({ edit: null })
    await mount(f, on('datasets', ['datasets']))
    await flush()
    expect(document.querySelector('[data-extra="edit"]')).toBeNull()
    f.answer = extras({ edit: { text: 'Edit training: each picture trains with its control picture.', warn: false } })
    f.draft = { ...f.draft, rev: f.draft.rev + 1 }
    await act(async () => { root!.render(createElement(Ctx.Provider, { value: ctxOf(f.draft) }, on('datasets', ['datasets']))) })
    await advance(EXTRAS_WAIT_MS)
    await until(() => document.querySelector('[data-extra="edit"]') != null, 'the note after the tick')
    expect(q('[data-extra="edit"]').className).not.toContain('tf__hint--bad')
  })
})

describe('the steps readout', () => {
  it('shows the server text under Steps, asking for that readout only', async () => {
    const f = new Fake()
    await mount(f, on('steps', ['steps']))
    await until(() => document.querySelector('[data-extra="steps"]') != null, 'the readout')
    expect(q('[data-extra="steps"]').textContent).toBe('About 6.5 epochs: 124 photos per epoch (repeats counted), 8 per step.')
    expect(f.gets).toEqual(['parts=steps'])
  })

  it('shows nothing while the server has nothing to say, and nothing from a server without the route', async () => {
    const f = new Fake()
    f.answer = extras({ steps: '' })
    await mount(f, on('steps', ['steps']))
    await flush()
    expect(document.querySelector('[data-extra]')).toBeNull()
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    const g = new Fake()
    g.gone = true
    await mount(g, on('steps', ['steps']))
    await flush()
    expect(document.querySelector('[data-extra]')).toBeNull()
  })

  it('asks again a moment after the draft changed, and keeps the old text meanwhile', async () => {
    const f = new Fake()
    await mount(f, on('steps', ['steps']))
    await until(() => document.querySelector('[data-extra="steps"]') != null, 'the readout')
    f.answer = extras({ steps: 'About 13 epochs: 124 photos per epoch (repeats counted), 8 per step.' })
    f.draft = { ...f.draft, rev: f.draft.rev + 1 }
    await act(async () => { root!.render(createElement(Ctx.Provider, { value: ctxOf(f.draft) }, on('steps', ['steps']))) })
    expect(q('[data-extra="steps"]').textContent).toContain('About 6.5 epochs')
    expect(f.gets).toHaveLength(1)
    await advance(EXTRAS_WAIT_MS)
    await until(() => q('[data-extra="steps"]').textContent?.startsWith('About 13 epochs') === true, 'the new text')
    expect(f.gets).toHaveLength(2)
  })
})

describe('the alpha note', () => {
  it('shows the note, plain or as a warning, and nothing when alpha follows rank', async () => {
    const f = new Fake()
    f.answer = extras({ alpha: { text: 'LoRA alpha 8 at rank 32 scales each update by 8/32.', warn: false } })
    await mount(f, on('lr_alpha_scale', ['learning_rate', 'lr_alpha_scale']))
    await until(() => document.querySelector('[data-extra="alpha"]') != null, 'the note')
    expect(q('[data-extra="alpha"]').textContent).toContain('scales each update by 8/32')
    expect(q('[data-extra="alpha"]').className).not.toContain('tf__hint--bad')
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    f.answer = extras({ alpha: { text: 'That is 4.0x above the recommended 1.0e-04.', warn: true } })
    await mount(f, on('lr_alpha_scale', ['lr_alpha_scale']))
    await until(() => document.querySelector('[data-extra="alpha"]') != null, 'the warning')
    expect(q('[data-extra="alpha"]').className).toContain('tf__hint--bad')
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    f.answer = extras({ alpha: null })
    await mount(f, on('lr_alpha_scale', ['lr_alpha_scale']))
    await flush()
    expect(document.querySelector('[data-extra="alpha"]')).toBeNull()
  })
})

describe('the clean-end presets and readout', () => {
  it('has the four classic buttons, and a click writes that schedule through the draft', async () => {
    const f = new Fake()
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-preset="slide"]') != null, 'the buttons')
    expect([...document.querySelectorAll('[data-preset]')].map((b) => b.textContent)).toEqual(['Slide', 'Slide Muon', 'Slide FT', 'H3 Image 40'])
    expect(q('[data-preset="slide"]').getAttribute('title')).toBe('Fizgig Slide')
    await act(async () => { button('Slide Muon').click() })
    await until(() => f.patches.length === 1, 'the write')
    expect(f.patches[0]).toEqual({ clean_share: '11:7:40:8:3' })
    await act(async () => { button('H3 Image 40').click() })
    await until(() => f.patches.length === 2, 'the second write')
    expect(f.patches[1]).toEqual({ clean_share: '40' })
  })

  it('greys the buttons while the setting is greyed out, and marks the one that is in force', async () => {
    const f = new Fake()
    f.draft = draftFixture({ id: 'k1', values: { ...draftFixture().values, clean_share: '40' }, fields: { ...draftFixture().fields, clean_share: { enabled: false, visible: true } } })
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-preset="slide"]') != null, 'the buttons')
    expect(button('Slide').disabled).toBe(true)
    expect(button('H3 Image 40').getAttribute('aria-pressed')).toBe('true')
    expect(button('Slide').getAttribute('aria-pressed')).toBe('false')
  })

  it('says what the schedule means, and marks a schedule that cannot be used', async () => {
    const f = new Fake()
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-extra="clean"]') != null, 'the readout')
    expect(q('p[data-extra="clean"]').textContent).toBe('These timestep settings put 38% of steps at the clean end on their own.')
    expect(q('p[data-extra="clean"]').className).not.toContain('tf__hint--bad')
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    f.answer = extras({ clean: 'Check the clean-end share: could not read "abc".' })
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('p[data-extra="clean"]') != null, 'the problem')
    expect(q('p[data-extra="clean"]').className).toContain('tf__hint--bad')
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    f.answer = extras({ clean: 'This model has no reference timestep recipe: pick another timestep sampling.' })
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('p[data-extra="clean"]') != null, 'the unsupported sampler')
    expect(q('p[data-extra="clean"]').className).toContain('tf__hint--bad')
  })

  it('offers H3 Image likeness for MiniMax-H3-Image only, and its click writes the recipe in order and says what it did', async () => {
    const f = new Fake()
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-preset="slide"]') != null, 'the buttons')
    expect(document.querySelector('[data-preset="h3_likeness"]')).toBeNull()
    await act(async () => { root!.unmount() })
    root = null
    host!.remove()
    f.answer = extras({ family: 'minimax_h3_image' })
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-preset="h3_likeness"]') != null, 'the likeness button')
    await act(async () => { button('H3 Image likeness').click() })
    await until(() => f.patches.length >= 1, 'the writes')
    await until(() => Object.assign({}, ...f.patches).timestep_sampling === 'reference', 'the last write')
    expect(f.patches.flatMap((p) => Object.keys(p))).toEqual(Object.keys(RECIPE))
    expect(Object.assign({}, ...f.patches)).toEqual(RECIPE)
    expect(document.body.textContent).not.toContain('Fizgig likeness note') // (a toast: drawn by the page's own host, not here)
  })

  it('takes the family from the Guide when the draft has one', async () => {
    const f = new Fake()
    f.draft = { ...draftFixture({ id: 'k1' }), guide: { goal: 'character', focus: 'face_focus', set_up: true, extras_yes: null, extras_open: false, family: 'minimax_h3_image', extras: {}, gpus: [], scan: null } }
    await mount(f, on('clean_share', ['clean_share']))
    await until(() => document.querySelector('[data-preset="h3_likeness"]') != null, 'the likeness button')
  })
})

describe('the sample size', () => {
  it('shows the render size, and the saved size when it is smaller', async () => {
    const f = new Fake()
    f.answer = extras({ sample: '= 4096 x 4096, saved at 2048 x 2048' })
    await mount(f, on('sample_downscale', ['sample_width', 'sample_downscale']))
    await until(() => document.querySelector('[data-extra="sample"]') != null, 'the size')
    expect(q('[data-extra="sample"]').textContent).toBe('Sample size = 4096 x 4096, saved at 2048 x 2048')
    expect(f.gets).toEqual(['parts=sample'])
  })
})

describe('the photo-training shortcuts', () => {
  it('Feed-forward only fills the layers; Clear empties the layers and the blocks', async () => {
    const f = new Fake()
    await mount(f, on('still_lora_blocks', ['still_lora_targets', 'still_lora_blocks']))
    await until(() => document.querySelector('[data-preset="still_ffn"]') != null, 'the buttons')
    await act(async () => { button('Feed-forward only').click() })
    await until(() => f.patches.length === 1, 'the first write')
    expect(f.patches[0]).toEqual({ still_lora_targets: ['ffn_up_gate', 'ffn_down'] })
    await act(async () => { button('Clear').click() })
    await until(() => f.patches.length >= 2, 'the clear')
    await until(() => Object.assign({}, ...f.patches.slice(1)).still_lora_blocks === '' && 'still_lora_targets' in Object.assign({}, ...f.patches.slice(1)), 'both cleared')
    expect(Object.assign({}, ...f.patches.slice(1))).toEqual({ still_lora_targets: [], still_lora_blocks: '' })
  })

  it('is asked for once (the presets do not change with the draft) and greys out with the setting', async () => {
    const f = new Fake()
    f.draft = draftFixture({ id: 'k1', fields: { ...draftFixture().fields, still_lora_targets: { enabled: false, visible: true } } })
    await mount(f, on('still_lora_targets', ['still_lora_targets']))
    await until(() => document.querySelector('[data-preset="still_ffn"]') != null, 'the buttons')
    expect(button('Feed-forward only').disabled).toBe(true)
    expect(button('Clear').disabled).toBe(true)
    f.draft = { ...f.draft, rev: f.draft.rev + 1 }
    await act(async () => { root!.render(createElement(Ctx.Provider, { value: ctxOf(f.draft) }, on('still_lora_targets', ['still_lora_targets']))) })
    await advance(EXTRAS_WAIT_MS * 2)
    expect(f.gets).toHaveLength(1)
  })

  it('marks Feed-forward only while the layers are exactly those', async () => {
    const f = new Fake()
    f.draft = draftFixture({ id: 'k1', values: { ...draftFixture().values, still_lora_targets: ['ffn_down', 'ffn_up_gate'] } })
    await mount(f, on('still_lora_targets', ['still_lora_targets']))
    await until(() => document.querySelector('[data-preset="still_ffn"]') != null, 'the buttons')
    expect(button('Feed-forward only').getAttribute('aria-pressed')).toBe('true')
  })
})

describe('through the Train page hook', () => {
  it('HelpersAfter draws the extras after their setting and after no other', async () => {
    const f = new Fake()
    await mount(f, createElement('div', null, createElement(HelpersAfter, { itemId: 'steps', shown: ['steps', 'batch_size'] }), createElement(HelpersAfter, { itemId: 'batch_size', shown: ['steps', 'batch_size'] })))
    await until(() => document.querySelector('[data-extra="steps"]') != null, 'the readout')
    expect(document.querySelectorAll('[data-extra="steps"]')).toHaveLength(1)
    expect(f.gets).toEqual(['parts=steps'])
  })
})
