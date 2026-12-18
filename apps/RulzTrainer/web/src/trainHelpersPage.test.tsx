// @vitest-environment happy-dom
// The helper buttons inside the real Train page: beside the setting they check in All settings, and Scan dataset in
// Guided's photo step.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { forgetBlocks, setBlockOpen } from './blockOpen'
import { VIEW_KEY } from './guideModel'
import { TrainPage } from './TrainPage'
import { draftStore, forgetFetched } from './trainData'
import { draftFixture, guidedDraftFixture, guidedSchemaFixture, optionsFixture, setting, summaryFixture } from './trainFixtures'
import { helperStore } from './trainHelpersModel'
import type { Draft, Schema } from './trainTypes'

const held = vi.hoisted(() => ({ state: null as unknown }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), currentState: () => held.state }))
;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

function schema(): Schema {
  const s = guidedSchemaFixture()
  return {
    ...s,
    settings: [
      ...s.settings,
      setting({ key: 'trigger_word', type: 'str', section: 'Dataset', section_order: 2, subgroup: 'Captions', label: 'Trigger word', level: 'guided' }),
      setting({ key: 'face_refs', type: 'list[str]', section: 'Likeness', section_order: 5, subgroup: 'References', label: 'Face references' }),
      setting({ key: 'face_model', type: 'str', section: 'Likeness', section_order: 5, subgroup: 'References', label: 'Face score model' }),
      setting({ key: 'probe_face_prompt', type: 'str', section: 'Likeness', section_order: 5, subgroup: 'Probes', label: 'Face probe prompt' })
    ],
    controls: { ...s.controls, trigger_word: { kind: 'text', label: 'Trigger word' }, face_refs: { kind: 'textarea', label: 'Face references' },
      face_model: { kind: 'text', label: 'Face score model' }, probe_face_prompt: { kind: 'textarea', label: 'Face probe prompt' } }
  }
}

function draft(guided: boolean): Draft {
  const base = guided ? guidedDraftFixture({ id: 'hp' }, { set_up: true }) : draftFixture({ id: 'hp' })
  return { ...base, values: { ...base.values, trigger_word: 'sks', face_refs: 'a.png', face_model: 'buffalo_l', probe_face_prompt: 'a photo' } }
}

let posts: string[] = []
let root: Root | null = null
let host: HTMLElement | null = null

function install(d: Draft): void {
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const path = String(url).split('?')[0]
    const method = init?.method ?? 'GET'
    let body: unknown = { error: 'not_found', message: 'not found' }
    let status = 404
    if (method === 'POST') posts.push(path)
    if (path === '/api/v1/draft') { body = d; status = 200 }
    else if (path === '/api/v1/schema') { body = schema(); status = 200 }
    else if (path === '/api/v1/train/options') { body = optionsFixture; status = 200 }
    else if (path === '/api/v1/draft/summary') { body = summaryFixture({ id: d.id, rev: d.rev, start: { can: true, why: '' }, queue: { can: true, why: '' }, issues: [], changes: [] }); status = 200 }
    else if (path === '/api/v1/recipes') { body = { recipes: [], unreadable: [] }; status = 200 }
    else if (path === '/api/v1/train/checks/jobs') { body = { jobs: [], local: true }; status = 200 }
    else if (path === '/api/v1/train/checks/probe-presets') { body = { presets: { face: [{ key: 'portrait_plain', label: 'Portrait', mine: false }], body: [] } }; status = 200 }
    return { ok: status < 400, status, text: async () => JSON.stringify(body) } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 1000; i++) {
    if (cond()) return
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

async function mount(path: string, d: Draft, ready: string): Promise<void> {
  install(d)
  history.replaceState(null, '', path)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(TrainPage)) })
  await until(() => document.querySelector(ready) != null, `the page (${ready})`)
}

beforeEach(() => {
  forgetBlocks()
  forgetFetched()
  helperStore.reset()
  posts = []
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

const q = <T extends Element>(sel: string): T => {
  const e = document.querySelector<T>(sel)
  if (!e) throw new Error(`nothing matches ${sel}`)
  return e
}

describe('the helpers on the Train page', () => {
  it('Scan dataset sits right after the Trigger word setting in All settings, and starts a job from there', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    await mount('/app/train/dataset?open=captions', draft(true), '.tf')
    await until(() => document.querySelector('[data-helper="scan"]') != null, 'the scan button')
    const trigger = q('[data-key="trigger_word"]')
    expect(trigger.nextElementSibling).toBe(q('[data-helper="scan"]'))
    expect(document.querySelectorAll('[data-helper]')).toHaveLength(1)
    await act(async () => { [...document.querySelectorAll<HTMLButtonElement>('[data-helper="scan"] button')].find((b) => b.textContent === 'Scan dataset')!.click() })
    await until(() => posts.includes('/api/v1/train/checks/scan'), 'the start')
  })

  it('the face preview sits after the face model, and a preset select under the face probe prompt', async () => {
    localStorage.setItem(VIEW_KEY, 'all')
    setBlockOpen('references/face-scoring', true) // (the face model is in a folded block of its card)
    await mount('/app/train/likeness?open=references,probes', draft(true), '[data-key="face_model"]')
    await until(() => document.querySelector('[data-helper="faces"]') != null, 'the faces button')
    expect(q('[data-key="face_model"]').nextElementSibling).toBe(q('[data-helper="faces"]'))
    expect(q('[data-key="probe_face_prompt"]').nextElementSibling).toBe(q('[data-preset="face"]'))
    expect(document.querySelectorAll('[data-helper="scan"]')).toHaveLength(0) // (not in this section)
  })

  it('Guided has Scan dataset in the photos step', async () => {
    localStorage.setItem(VIEW_KEY, 'guided')
    await mount('/app/train', draft(true), '.gv')
    await until(() => document.querySelector('[data-step="dataset"] [data-helper="scan"]') != null, 'the scan button in Guided')
    expect(document.querySelectorAll('[data-step="dataset"] [data-helper]')).toHaveLength(1)
  })
})
