// @vitest-environment happy-dom
// The findings of the 2 January 2027 audit in the pages: the Overview's picture viewer over a new step, its small
// copies, the Keep newest box, the notices of a failed side job and of settings without effect, a damaged run queue,
// the Best chip of a race and the file names on a phone.
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { probeChips } from './chartsModel'
import { FilesView } from './FilesView'
import { Overview } from './Overview'
import { RunsPage } from './RunsPage'
import { bandModel } from './runBandModel'
import { banners, likenessNow } from './statusModel'
import type { QueueInfo } from './runTypes'
import { forgetRunsList } from './useRuns'
import { Viewer } from './Viewer'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let root: Root | null = null
const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
async function show(el: ReactElement) {
  root ??= createRoot(document.body.appendChild(document.createElement('div')))
  await act(async () => { root!.render(el) })
  await flush()
}
const all = (sel: string) => [...document.querySelectorAll<HTMLElement>(sel)]
const click = async (el: HTMLElement) => { await act(async () => { el.click() }); await flush() }
const button = (text: string) => all('button').find((b) => b.textContent === text) as HTMLButtonElement
const type = (el: HTMLInputElement, v: string) => act(async () => {
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(el, v)
  el.dispatchEvent(new Event('input', { bubbles: true }))
})

afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  document.body.innerHTML = ''
  forgetRunsList()
  vi.unstubAllGlobals()
})

const answer = (over: Record<string, unknown> = {}) => ({ id: 'history:a', canonical: 'history:a', kind: 'history', state: 'running', files: true, status: { step: 500, total: 1000, losses: [], probes: [] }, record: null, notes: {}, where: 'this PC', ...over })
const overview = (pictures: Record<string, unknown>) => createElement(Overview, {
  answer: answer(), live: null, isLive: true, job: 'a', state: 'running', rowError: null, placeholderWhen: '', machine: null, gpus: null, activity: null, meta: '', queuedText: '',
  pictures: { data: { rev: '1', newest: [], samples: [], probes: [], source: 'folder', ...pictures }, loaded: true, error: null, reload: () => undefined },
  band: bandModel({ state: 'running', interrupted: false, step: 500, total: 1000, live: null } as never)
} as never)

describe("the Overview's picture viewer", () => {
  const step = (kind: string, n: number, count: number, run = 'history:a') => ({ step: n, summary: '', images: Array.from({ length: count }, (_, i) => ({ url: `/api/v1/runs/${run}/files/${kind}/${n}_${i}.png`, media: 'image', prompt: `p${i}`, seed: i })) })
  for (const kind of ['samples', 'probes']) {
    it(`keeps the opened picture of the ${kind} when a newer step arrives`, async () => {
      vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 200 })))
      const first = step(kind, 250, 3)
      await show(overview({ [kind]: [first] }))
      await click(all(`.rp-${kind} .rp-pic`)[2])
      const opened = document.querySelector('.rp-view__stage img')!.getAttribute('src')
      expect(opened).toBe(`/api/v1/runs/history:a/files/${kind}/250_2.png`)
      for (const count of [1, 3]) {
        await show(overview({ [kind]: [first, step(kind, 500, count)] }))
        expect(document.querySelector('.rp-view__stage img')?.getAttribute('src')).toBe(opened)
        expect(document.querySelector('.rp-view__cap')!.textContent).toContain('step 250')
        expect(document.querySelector('.rp-view__count')!.textContent).toBe('3 of 3')
      }
      await click(all('[aria-label="Previous picture"]')[0])
      expect(document.querySelector('.rp-view__stage img')!.getAttribute('src')).toBe(`/api/v1/runs/history:a/files/${kind}/250_1.png`)
      await click(all('[aria-label="Close the viewer"]')[0])
      expect(all('.rp-view')).toHaveLength(0)
      expect(all('[inert]')).toHaveLength(0)
      await click(all(`.rp-${kind} .rp-pic`)[0])
      expect(document.querySelector('.rp-view__cap')!.textContent).toContain('step 500')
    })

    it(`draws the small copies of the ${kind}, except for a run on an instance`, async () => {
      vi.stubGlobal('fetch', vi.fn(() => new Promise(() => undefined)))
      await show(overview({ [kind]: [step(kind, 250, 1)] }))
      expect(document.querySelector(`.rp-${kind} img`)!.getAttribute('src')).toBe(`/api/v1/runs/history:a/files/${kind}/250_0.png?w=640`)
      await show(overview({ [kind]: [step(kind, 250, 1, 'fleet:7-a')] }))
      expect(all(`.rp-${kind} img[src*="w=640"]`)).toHaveLength(0)
      expect(all(`.rp-${kind} .rf-wait`)).toHaveLength(1)
    })
  }

  it('closes when its picture is gone, so the page never stays locked behind nothing', async () => {
    const onClose = vi.fn()
    const items = [{ url: '/a.png', caption: 'a' }, { url: '/b.png', caption: 'b' }]
    await show(createElement(Viewer, { items, index: 1, onIndex: () => undefined, onClose }))
    expect(onClose).not.toHaveBeenCalled()
    await show(createElement(Viewer, { items: items.slice(0, 1), index: 1, onIndex: () => undefined, onClose }))
    expect(onClose).toHaveBeenCalledTimes(1)
  })
})

const LORA = 'lora_my-very-long-run-name_step000300.safetensors'
function filesServer(): string[] {
  const sent: string[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).endsWith('/trim')) sent.push(String(init?.body))
    const body = String(url).endsWith('/trim') ? { summary: 'The plan', count: 1, files: ['x'] }
      : { zips: {}, states: [], comfyui: true, send_studio: true, groups: [{ title: 'Steps', files: [{ name: LORA, url: '/f', size: 5e6, modified: 1_796_000_000, kind: 'best', best: true, step: 300, likeness: 78.5 }] }] }
    return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } })
  }))
  return sent
}

describe('Keep newest', () => {
  const box = () => document.querySelector<HTMLInputElement>('.fv-keep')!
  const files = () => createElement(FilesView, { answer: answer({ state: 'finished' }) as never, isLive: false })

  it('can be cleared and typed anew: 3, Backspace, 5 is 5', async () => {
    const sent = filesServer()
    await show(files())
    await type(box(), '')
    expect(box().value).toBe('')
    expect(button('Show the plan').disabled).toBe(true)
    await type(box(), `${box().value}5`)
    expect(box().value).toBe('5')
    await click(button('Show the plan'))
    expect(JSON.parse(sent[0])).toEqual({ keep: 5, apply: false })
    await click(button('Move these files'))
    expect(JSON.parse(sent[1])).toEqual({ keep: 5, apply: true })
  })

  it('a number out of range is put in range when the box is left, and is what the plan uses', async () => {
    const sent = filesServer()
    await show(files())
    await type(box(), '5000')
    await act(async () => { box().focus(); box().blur() })
    expect(box().value).toBe('999')
    await click(button('Show the plan'))
    expect(JSON.parse(sent[0]).keep).toBe(999)
  })
})

describe('the LoRA files on a phone', () => {
  const media = (phone: boolean) => vi.stubGlobal('matchMedia', (q: string) => ({ matches: phone && q.includes('max-width'), media: q, addEventListener: () => undefined, removeEventListener: () => undefined }))
  const files = () => createElement(FilesView, { answer: answer({ state: 'finished' }) as never, isLive: false })

  it('gives the name a line of its own over the numbers and the buttons', async () => {
    media(true)
    filesServer()
    await show(files())
    const rows = all('.cv-table tbody tr')
    expect(rows).toHaveLength(3)
    expect(rows[0].textContent).toContain(LORA)
    expect(rows[0].children).toHaveLength(1)
    expect((rows[0].children[0] as HTMLTableCellElement).colSpan).toBe(4)
    expect(rows[1].textContent).toContain('300')
    expect(rows[2].querySelectorAll('a, button').length).toBe(4)
    expect(all('.cv-table thead th').map((t) => t.textContent)).toEqual(['Step', 'Likeness', 'Size', 'Saved'])
  })

  it('keeps one row per file on a wide screen, and a name may break after - and _', async () => {
    media(false)
    filesServer()
    await show(files())
    expect(all('.cv-table tbody tr')).toHaveLength(1)
    expect(all('.fv-name wbr')).toHaveLength(6)
    expect(all('.fv-name')[0].textContent).toBe(LORA)
  })
})

describe('the notices of a run', () => {
  const base = { rowError: null, notes: null, machine: null, bucket: null, live: true }
  it('says that part of the run failed and training went on, and which settings are off', () => {
    const out = banners({ ...base, status: { error: 'boom', side_job_error: ' The save at step 500: OSError: No space left on device ', training_notice: ' Identity loss is off: no face scorer. ', likeness_notice: 'none' } })
    expect(out.map((b) => [b.id, b.tone])).toEqual([['error', 'error'], ['sidejob', 'warn'], ['training', 'warn'], ['likeness', 'warn']])
    expect(out[1].text).toBe('Part of this run failed and training went on. The save at step 500: OSError: No space left on device. The Log tab has the details.')
    expect(out[2].text).toBe('Identity loss is off: no face scorer.')
  })
  it('says nothing when they are empty or gone', () => {
    expect(banners({ ...base, status: { side_job_error: '', training_notice: null } })).toEqual([])
  })
})

describe('a race without a controller best', () => {
  const probes = [{ step: 200, combined_ema: 70 }, { step: 300, combined_ema: 78.5 }, { step: 400, combined_ema: 75 }]
  const best = (st: Record<string, unknown>) => probeChips(st as never).find((c) => c.label === 'Best')!.value
  it('the Best chip of Charts is the Overview\'s best', () => {
    for (const likeness of [{}, { best: null, best_step: null }]) {
      expect(likenessNow({ probes, likeness } as never, null)).toMatchObject({ best: 78.5, bestStep: 300 })
      expect(best({ probes, likeness, race: { names: ['a', 'b'] } })).toBe('78.5% at step 300')
    }
    expect(best({ probes, likeness: { best: 80, best_step: 1200 } })).toBe('80.0% at step 1,200')
    expect(best({ probes: [{ step: 200 }] })).toBe('n/a')
  })
})

describe('a run queue that is damaged or cannot be read', () => {
  const PROBLEM = 'The run queue was damaged. Your waiting runs are kept in _queue.unreadable-1.json.'
  const runs = (queue: Partial<QueueInfo>) => vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    const ok = String(url).endsWith('/api/v1/runs')
    return new Response(JSON.stringify(ok ? { rev: '1', runs: [], queue: { paused: false, waiting: [], recent: [], after: null, autostop: null, ...queue }, history: { folder: '', missing: false, moving: false } } : { error: 'not_found', message: 'no' }), { status: ok ? 200 : 404, headers: { 'content-type': 'application/json' } })
  }))
  it('is said on the Runs page, with nothing waiting too', async () => {
    runs({ problem: PROBLEM })
    await show(createElement(RunsPage))
    expect(all('.rn-stopped').map((e) => e.textContent)).toEqual([PROBLEM])
  })
  it('an empty or missing text (an older server) shows nothing', async () => {
    runs({ problem: '' })
    await show(createElement(RunsPage))
    expect(document.body.textContent).toContain('No runs yet')
    expect(all('.rn-stopped')).toHaveLength(0)
  })
})
