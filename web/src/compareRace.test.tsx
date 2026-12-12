// @vitest-environment happy-dom
// Release 4e, the web part: race configurations as Compare columns, through the real pages with a fake server. A race (from
// the Runs list's flag, a race id in the address, or Add run) is replaced by its configurations' ids; columns are labelled
// "<race>: <name>" with their state; more than 12 say how many were left out; the after-race note and "continues after the
// race"; Compare all parts lists the parts that are missing; a 409 `race_config` shows the server's words; the pictures of a
// configuration (they carry `racer`) are drawn.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ComparePage } from './ComparePage'
import { RunsPage } from './RunsPage'
import { forgetCompareKeep } from './useCompare'
import { forgetRunsList } from './useRuns'
import { forgetChoices } from './kept'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

// the charts need a real canvas: the page's chart cards are drawn without it here
vi.mock('./Chart', () => ({ Chart: () => null }))

interface Reply { status: number; body: unknown }
interface Cfg { name: string; state: string; dropped_at?: number | null; winner?: boolean }

const row = (id: string, over: Record<string, unknown> = {}) => ({
  id, kind: 'history', job: id.split(':')[1], label: id.split(':')[1].toUpperCase(), name: id.split(':')[1].toUpperCase(), state: 'finished', interrupted: false,
  step: 300, total: 300, where: { place: 'This PC', detail: '' }, adapter: 'lora', lr: null, model: 'm', best: null, last: null, started: 1, updated: 2,
  error: null, experiment: null, files: true, ...over
})
const status = (id: string) => ({
  id, canonical: id, kind: 'history', state: 'finished', interrupted: false, where: '', files: true, status: null,
  record: { step: 300, probes: { combined: [[100, 40], [300, 60]] }, config: {} }, activity: null, notes: {}
})
const pictures = (racer: string) => ({
  rev: '', source: 'folder', samples: [], newest: [],
  probes: [{ step: 100, summary: '', images: [{ url: `/img/${racer}.png`, kind: 'face', seed: 1, racer }] }]
})

class Server {
  calls: string[] = []
  runs: Record<string, unknown>[] = [row('history:race1', { race: true, label: 'My race', name: 'My race' }), row('history:a'), row('history:b')]
  races: Record<string, { configs: Cfg[]; after_race: string | null; note: string | null }> = {
    'history:race1': {
      configs: [{ name: 'fast', state: 'dropped', dropped_at: 300 }, { name: 'slow', state: 'winner', winner: true }, { name: 'a+b.c', state: 'stopped' }],
      after_race: 'unattributed', note: null
    }
  }
  refuse: Record<string, string> = {}
  /** a configuration whose /status answers 409 race_config (its pictures too) */
  refusePics: Record<string, string> = {}
  parts: Reply = { status: 404, body: { error: 'not_split', message: 'no' } }
  /** how many race-configs reads fail (500) before they answer */
  raceFail = 0
  blindOptions: Reply = { status: 404, body: { error: 'not_found', message: 'not found' } }
  votes: (query: string) => Reply = () => ({ status: 200, body: { counted: 0, total: 0, all: false, unblind: 0, rows: [], agreement: [], unreadable: null, kept_aside: null } })
  /** requests whose URL holds one of these keys wait for the promise */
  gates: Record<string, Promise<void>> = {}
  handle(url: string): Reply {
    this.calls.push(url)
    const [path, query = ''] = url.split('?')
    if (path === '/api/v1/compare/blind/options') return this.blindOptions
    if (path === '/api/v1/compare/votes') return this.votes(query)
    if (path === '/api/v1/runs') return { status: 200, body: { rev: '1', runs: this.runs, queue: { paused: false, waiting: [], recent: [], after: null, autostop: null }, history: { folder: '', missing: false, moving: false } } }
    if (path === '/api/v1/compare/race-parts') return this.parts
    let m = /^\/api\/v1\/runs\/([^/]+)\/race-configs$/.exec(path)
    if (m) {
      const id = decodeURIComponent(m[1])
      if (this.raceFail > 0) {
        this.raceFail--
        return { status: 500, body: { error: 'boom', message: 'The server broke' } }
      }
      const r = this.races[id]
      if (!r) return { status: 404, body: { error: 'not_race', message: 'not a race' } }
      return { status: 200, body: { ...r, configs: r.configs.map((c) => ({ id: `${id}~${c.name}`, name: c.name, state: c.state, dropped_at: c.dropped_at ?? null, winner: !!c.winner })) } }
    }
    m = /^\/api\/v1\/runs\/([^/]+)\/(status|pictures)$/.exec(path)
    if (m) {
      const id = decodeURIComponent(m[1])
      if (this.refuse[id]) return { status: 409, body: { error: 'race_config', message: this.refuse[id] } }
      if (this.refusePics[id] && m[2] === 'pictures') return { status: 409, body: { error: 'race_config', message: this.refusePics[id] } }
      if (m[2] === 'status') return { status: 200, body: status(id) }
      return { status: 200, body: pictures(id.includes('~') ? id.split('~')[1] : '') }
    }
    void query
    return { status: 404, body: { error: 'not_found', message: 'not found' } }
  }
  count(re: RegExp): number { return this.calls.filter((c) => re.test(c)).length }
}

function install(s: Server): void {
  vi.stubGlobal('fetch', async (url: string) => {
    const r = s.handle(String(url))
    for (const k of Object.keys(s.gates)) if (String(url).includes(k)) await s.gates[k]
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body), headers: new Headers() } as Response
  })
}

const flush = () => act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve() })
const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
async function until(cond: () => boolean, what: string): Promise<void> {
  for (let i = 0; i < 100; i++) {
    if (cond()) return
    await advance(50)
    await flush()
  }
  throw new Error(`timed out waiting for ${what}`)
}

let root: Root | null = null
let host: HTMLElement | null = null
async function mount(s: Server, address: string, page: typeof ComparePage | typeof RunsPage = ComparePage): Promise<void> {
  install(s)
  history.replaceState(null, '', address)
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(page)) })
  await flush()
}

beforeEach(() => { vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] }); forgetCompareKeep(); forgetRunsList(); forgetChoices() })
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  host = null
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const text = () => document.body.textContent ?? ''
const chips = () => [...document.querySelectorAll('.cp-chip')].map((c) => c.textContent ?? '')
const click = async (el: Element) => { await act(async () => { el.dispatchEvent(new MouseEvent('click', { bubbles: true })) }); await flush() }
const ids = () => decodeURIComponent(location.search).replace(/^\?runs=/, '').split('&')[0].split(',').map((t) => t.replace(/:\d+$/, ''))

describe('a race on the Compare page', () => {
  it('is replaced by its configurations from ?runs=, labelled and with their states, and the refusal is gone', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().length === 3, 'the configuration chips')
    expect(ids()).toEqual(['history:race1~fast', 'history:race1~slow', 'history:race1~a+b.c'])
    const c = chips()
    expect(c[0]).toContain('My race: fast')
    expect(c[0]).toContain('dropped at step 300')
    expect(c[1]).toContain('My race: slow')
    expect(c[1]).toContain('winner')
    expect(c[2]).toContain('stopped')
    expect(text()).not.toContain('later release')
    // a column per configuration in the picture grid
    await until(() => document.querySelectorAll('.cp-head').length === 3, 'the picture columns')
  })

  it('mixes configuration ids with ordinary runs, and expands a race from the list flag next to them', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Aa,history%3Arace1,history%3Ab')
    await until(() => chips().length === 5, 'five chips')
    expect(new Set(ids())).toEqual(new Set(['history:a', 'history:b', 'history:race1~fast', 'history:race1~slow', 'history:race1~a+b.c']))
    // the ordinary runs are still fetched as before
    expect(s.count(/history%3Aa\/status$/)).toBeGreaterThan(0)
    // the race itself is never a column or fetched as a run
    expect(s.count(/runs\/history%3Arace1\/(status|pictures)$/)).toBe(0)
  })

  it('round-trips a name like a+b.c through the address, the path routes and the race-configs query', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Arace1~a%2Bb.c:1')
    await until(() => chips().length === 1, 'the chip')
    expect(location.search).toContain('history%3Arace1~a%2Bb.c')
    expect(chips()[0]).toContain('My race: a+b.c')
    expect(s.calls).toContain('/api/v1/runs/history%3Arace1~a%2Bb.c/status')
    expect(s.calls).toContain('/api/v1/runs/history%3Arace1~a%2Bb.c/pictures')
    // its race is read for the state and the note
    expect(s.calls).toContain('/api/v1/runs/history%3Arace1/race-configs')
    expect(chips()[0]).toContain('stopped')
  })

  it('adds the first ones up to 12 columns and says how many were left out', async () => {
    const s = new Server()
    s.races['history:race1'].configs = Array.from({ length: 5 }, (_, n) => ({ name: `c${n}`, state: 'alive' }))
    const ten = Array.from({ length: 10 }, (_, n) => `history%3Ao${n}`)
    s.runs.push(...ten.map((t) => row(decodeURIComponent(t))))
    await mount(s, `/app/compare?runs=${ten.join(',')},history%3Arace1`)
    await until(() => chips().length === 12, 'twelve chips')
    expect(ids().filter((i) => i.startsWith('history:race1~'))).toEqual(['history:race1~c0', 'history:race1~c1'])
    expect(text()).toContain('3 more not added (12 columns at most)')
  })

  it('names the configuration that goes on after the race, and keeps the note off then', async () => {
    const s = new Server()
    s.races['history:race1'].after_race = 'joined:slow'
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().length === 3, 'chips')
    const slow = chips().find((c) => c.includes('My race: slow')) ?? ''
    expect(slow).toContain('continues after the race')
    expect(chips().filter((c) => c.includes('continues after the race'))).toHaveLength(1)
    expect(document.querySelector('[data-after-race]')).toBeNull()
  })

  it('shows the after-race note once, under the columns, when the data is not split per configuration', async () => {
    const s = new Server()
    s.races['history:race1'].note = 'After the race: not split per configuration'
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().length === 3, 'chips')
    const notes = [...document.querySelectorAll('[data-after-race]')]
    expect(notes).toHaveLength(1)
    expect(notes[0].textContent).toContain('After the race: not split per configuration')
  })

  it('says nothing when there is no after-race data at all (note null)', async () => {
    const s = new Server() // after_race unattributed, note null
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().length === 3, 'chips')
    expect(document.querySelector('[data-after-race]')).toBeNull()
    expect(text()).not.toContain('not split per configuration')
  })

  it('uses the server\'s own note when it gives one', async () => {
    const s = new Server()
    s.races['history:race1'].note = 'Steps after the race were not saved apart'
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => !!document.querySelector('[data-after-race]'), 'the note')
    expect(document.querySelector('[data-after-race]')?.textContent).toContain('Steps after the race were not saved apart')
  })

  it('draws the pictures of a configuration column although they carry a racer', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Arace1~fast')
    await until(() => document.querySelectorAll('.cp-img img').length === 1, 'the picture')
    expect(document.querySelector('.cp-img img')?.getAttribute('src')).toBe('/img/fast.png')
  })

  it('shows the server\'s words where a route answers 409 race_config', async () => {
    const s = new Server()
    s.refuse['history:race1~fast'] = 'Not for a race configuration: open the race itself.'
    await mount(s, '/app/compare?runs=history%3Arace1~fast,history%3Aa')
    await until(() => chips().some((c) => c.includes('Not for a race configuration')), 'the refusal')
    // the ordinary run next to it is unaffected, and the tools stay on the page
    expect(chips().some((c) => c.includes('Could not load'))).toBe(false)
    expect(text()).toContain('Blind compare')
    expect(text()).toContain('Test LoRAs')
    expect(text()).toContain('Average')
    expect(text()).toContain('Score folders')
  })

  it('offers a race in Add run and adds its configurations', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Aa')
    await until(() => chips().length === 1, 'the first chip')
    const sel = document.querySelector('select[aria-label="Add run"]') as HTMLSelectElement
    const opt = [...sel.options].find((o) => o.value === 'history:race1')!
    expect(opt.disabled).toBe(false)
    expect(opt.textContent).toContain('My race')
    await act(async () => {
      sel.value = 'history:race1'
      sel.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await until(() => chips().length === 4, 'the configurations')
    expect(ids()).toContain('history:race1~slow')
  })

  it('lists the missing parts of a split opened by Compare all parts', async () => {
    const s = new Server()
    s.parts = { status: 200, body: { group: 'g', ids: ['history:a', 'history:b'], missing: [{ part: 'C', why: 'not downloaded' }] } }
    await mount(s, '/app/compare?runs=history%3Aa,history%3Ab&partsof=history%3Aa')
    await until(() => text().includes('Part C: not downloaded'), 'the missing part')
    expect(s.calls).toContain('/api/v1/compare/race-parts?run=history%3Aa')
    expect(location.search).toContain('partsof=history%3Aa')
    // changing the page's runs keeps the split in the address
    const x = document.querySelector('button[aria-label^="Remove"]') as HTMLButtonElement
    await click(x)
    expect(location.search).toContain('partsof=history%3Aa')
  })
})

const go = async (href: string) => { await act(async () => { history.pushState(null, '', href); window.dispatchEvent(new Event('rulz:navigate')) }); await flush() }
const removeAll = async () => {
  for (let i = 0; i < 20; i++) {
    const x = document.querySelector('button[aria-label^="Remove"]')
    if (!x) return
    await click(x)
  }
}

describe('reading a race again', () => {
  it('tries a failed read again (not a real 404), so the chip does not stay stuck', async () => {
    const s = new Server()
    s.raceFail = 1
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().some((c) => c.includes('Could not read its configurations')), 'the failure')
    await advance(15000)
    await until(() => chips().length === 3, 'the configurations')
    expect(s.count(/race1\/race-configs$/)).toBe(2)
  })

  it('reads a race afresh when it is added again after its columns went', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Arace1')
    await until(() => chips().length === 3, 'the configurations')
    await removeAll()
    expect(chips()).toHaveLength(0)
    const sel = document.querySelector('select[aria-label="Add run"]') as HTMLSelectElement
    await act(async () => { sel.value = 'history:race1'; sel.dispatchEvent(new Event('change', { bubbles: true })) })
    await until(() => chips().length === 3, 'the configurations again')
    expect(s.count(/race1\/race-configs$/)).toBe(2)
  })

  it('expands races in the order of the comparison, whichever answer comes first', async () => {
    const s = new Server()
    s.races['history:race2'] = { configs: ['c0', 'c1', 'c2'].map((name) => ({ name, state: 'alive' })), after_race: null, note: null }
    s.runs.push(row('history:race2', { race: true, label: 'Race two', name: 'Race two' }))
    const nine = Array.from({ length: 9 }, (_, n) => `history%3Ao${n}`)
    s.runs.push(...nine.map((t) => row(decodeURIComponent(t))))
    s.races['history:race1'].configs = ['d0', 'd1', 'd2'].map((name) => ({ name, state: 'alive' }))
    let release: () => void = () => undefined
    s.gates['race2/race-configs'] = new Promise<void>((r) => { release = r })
    await mount(s, `/app/compare?runs=history%3Arace2,history%3Arace1,${nine.join(',')}`)
    await until(() => s.count(/race1\/race-configs$/) > 0, 'race one asked')
    await advance(200)
    // race one has answered; race two (ahead of it) has not: nothing is expanded yet
    expect(ids().some((i) => i.startsWith('history:race1~'))).toBe(false)
    await act(async () => { release() })
    await until(() => chips().length === 12, 'twelve columns')
    expect(ids().filter((i) => i.startsWith('history:race2~'))).toHaveLength(2)
    expect(ids().filter((i) => i.startsWith('history:race1~'))).toHaveLength(1)
    expect(text()).toContain('3 more not added (12 columns at most)')
  })

  it('keeps the slots (colours) of the runs already there when a race expands next to them', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Arace1:1,history%3Aa:2')
    await until(() => chips().length === 4, 'four chips')
    const slots = Object.fromEntries(decodeURIComponent(location.search).replace(/^\?runs=/, '').split(',').map((t) => [t.replace(/:\d+$/, ''), Number(t.split(':').pop())]))
    expect(slots['history:a']).toBe(2)
    expect(slots['history:race1~fast']).toBe(1)
    expect(slots['history:race1~slow']).toBe(3)
  })

  it('clears the not-added count when the address changes from outside', async () => {
    const s = new Server()
    s.races['history:race1'].configs = Array.from({ length: 5 }, (_, n) => ({ name: `c${n}`, state: 'alive' }))
    const ten = Array.from({ length: 10 }, (_, n) => `history%3Ao${n}`)
    s.runs.push(...ten.map((t) => row(decodeURIComponent(t))))
    await mount(s, `/app/compare?runs=${ten.join(',')},history%3Arace1`)
    await until(() => text().includes('3 more not added'), 'the count')
    await go('/app/compare?runs=history%3Aa')
    expect(text()).not.toContain('more not added')
  })
})

describe('a refused column', () => {
  it('shows the refusal of a pictures-only 409 in the chip and in its picture column', async () => {
    const s = new Server()
    s.refusePics['history:race1~fast'] = 'Pictures are not for a race configuration yet.'
    await mount(s, '/app/compare?runs=history%3Arace1~fast')
    await until(() => chips().some((c) => c.includes('Pictures are not for a race configuration yet.')), 'the chip')
    expect(document.querySelector('.cp-head [data-refused]')?.textContent).toContain('Pictures are not for')
  })

  it('does not read a refused column again and again', async () => {
    const s = new Server()
    s.refuse['history:race1~fast'] = 'Not for a race configuration: open the race itself.'
    await mount(s, '/app/compare?runs=history%3Arace1~fast')
    await until(() => chips().some((c) => c.includes('Not for a race configuration')), 'the refusal')
    await advance(45000)
    expect(s.count(/race1~fast\/status$/)).toBe(1)
  })

  it('shows the server\'s 409 race_config text in a tool\'s own error place after a good comparison', async () => {
    const s = new Server()
    await mount(s, '/app/compare?runs=history%3Aa,history%3Ab')
    await until(() => chips().length === 2, 'two chips')
    s.blindOptions = { status: 409, body: { error: 'race_config', message: 'Not for a race configuration: open the race itself.' } }
    await go('/app/compare?runs=history%3Aa,history%3Arace1~fast')
    await until(() => chips().length === 2, 'the new chips')
    const btn = [...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Blind compare')) as HTMLButtonElement
    await click(btn)
    await until(() => !!document.querySelector('[role="alert"]') && text().includes('The runs could not be checked'), 'the tool error')
    expect(text()).toContain('Not for a race configuration: open the race itself.')
  })

  it('names panels with the label the configuration\'s own answer gives when the Runs list has no race row', async () => {
    const s = new Server()
    const orig = s.handle.bind(s)
    s.handle = (url: string) => {
      const r = orig(url)
      if (/zzz~fast\/status$/.test(url.split('?')[0]) && r.status === 200) (r.body as Record<string, unknown>).race_config = { key: 'history:zzz~fast', parent: 'Zed race', name: 'fast', state: 'alive' }
      return r
    }
    await mount(s, '/app/compare?runs=history%3Azzz~fast')
    await until(() => chips().some((c) => c.includes('Zed race: fast')), 'the label')
    const btn = [...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Score folders')) as HTMLButtonElement
    await click(btn)
    expect(document.querySelector('input[aria-label="Score Zed race: fast"]')).not.toBeNull()
    expect(document.querySelector('input[aria-label="Score history:zzz: fast"]')).toBeNull()
  })
})

describe('your votes of another comparison', () => {
  it('shows the current comparison\'s error, not the previous comparison\'s data', async () => {
    const s = new Server()
    s.votes = (q) => (q.includes('history%3Ab')
      ? { status: 500, body: { error: 'boom', message: 'The votes broke' } }
      : { status: 200, body: { counted: 0, total: 0, all: false, unblind: 0, rows: [], agreement: [], unreadable: null, kept_aside: null } })
    await mount(s, '/app/compare?runs=history%3Aa')
    await until(() => text().includes('No blind votes yet'), 'the first votes')
    await go('/app/compare?runs=history%3Ab')
    await until(() => text().includes('The votes broke'), 'the error')
    expect(text()).toContain('Your votes could not be read: The votes broke')
  })
})

describe('the missing-parts note', () => {
  const split = (missing: { part: string; why: string }[]) => ({ status: 200, body: { group: 'g', ids: ['history:a', 'history:b'], missing } })

  it('goes when none of the split\'s runs is a column any more', async () => {
    const s = new Server()
    s.parts = split([{ part: 'C', why: 'not downloaded' }])
    await mount(s, '/app/compare?runs=history%3Aa,history%3Ab&partsof=history%3Aa')
    await until(() => text().includes('Part C: not downloaded'), 'the note')
    await removeAll()
    await until(() => !location.search.includes('partsof'), 'the split leaving the address')
    expect(text()).not.toContain('Part C')
  })

  it('drops a part that was downloaded meanwhile (read again every 15 seconds)', async () => {
    const s = new Server()
    s.parts = split([{ part: 'C', why: 'not downloaded' }])
    await mount(s, '/app/compare?runs=history%3Aa,history%3Ab&partsof=history%3Aa')
    await until(() => text().includes('Part C: not downloaded'), 'the note')
    s.parts = split([])
    await advance(15000)
    await until(() => !text().includes('Part C'), 'the note going')
  })
})

describe('the Runs page', () => {
  const menuOf = (label: string) => document.querySelector(`button[aria-label="Actions for ${label}"]`) as HTMLButtonElement | null
  const items = () => [...document.querySelectorAll('[role="menuitem"]')].map((m) => m.textContent ?? '')

  it('gives a race row Compare configurations, which opens Compare with the race alone', async () => {
    const s = new Server()
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!menuOf('My race'), 'the race row menu')
    await click(menuOf('My race')!)
    expect(items()).toContain('Compare configurations')
    const item = [...document.querySelectorAll('[role="menuitem"]')].find((m) => m.textContent?.includes('Compare configurations'))!
    await click(item)
    expect(location.pathname).toBe('/app/compare')
    expect(decodeURIComponent(location.search)).toBe('?runs=history:race1')
  })

  it('enables Compare for one ticked race, and calls it Compare configurations', async () => {
    const s = new Server()
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!document.querySelector('button[role="checkbox"][aria-label="Tick My race"]'), 'the rows')
    const tick = document.querySelector('button[role="checkbox"][aria-label="Tick My race"]') as HTMLElement
    await click(tick)
    const btn = [...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Compare configurations') && b.className.includes('rz-btn--primary')) as HTMLButtonElement
    expect(btn).toBeTruthy()
    expect(btn.disabled).toBe(false)
    expect(text()).not.toContain('later release')
  })

  it('asks for the parts of a run only when its menu is opened; a split part gets Compare all parts', async () => {
    const s = new Server()
    s.parts = { status: 200, body: { group: 'g', ids: ['history:a~x', 'history:b'], missing: [{ part: 'C', why: 'not downloaded' }] } }
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!menuOf('A'), 'the row menus')
    expect(s.count(/race-parts/)).toBe(0)
    await click(menuOf('A')!)
    await until(() => items().includes('Compare all parts') || items().some((i) => i.startsWith('Compare all parts')), 'Compare all parts')
    expect(s.calls).toContain('/api/v1/compare/race-parts?run=history%3Aa')
    const item = [...document.querySelectorAll('[role="menuitem"]')].find((m) => m.textContent?.startsWith('Compare all parts'))!
    expect(item.textContent).toContain('not downloaded')
    await click(item)
    expect(decodeURIComponent(location.search)).toBe('?runs=history:a~x,history:b&partsof=history:a')
  })

  it('offers both actions on a split part that is itself a race, the parts one last', async () => {
    const s = new Server()
    s.parts = { status: 200, body: { group: 'g', ids: ['history:race1~fast', 'history:b'], missing: [] } }
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!menuOf('My race'), 'the race row menu')
    await click(menuOf('My race')!)
    await until(() => items().some((i) => i.startsWith('Compare all parts')), 'Compare all parts')
    const list = items()
    expect(list[0]).toBe('Compare configurations')
    expect(list[list.length - 1].startsWith('Compare all parts')).toBe(true)
  })

  it('asks again when the menu is opened after 15 seconds', async () => {
    const s = new Server()
    s.parts = { status: 200, body: { group: 'g', ids: ['history:a'], missing: [{ part: 'C', why: 'not downloaded' }] } }
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!menuOf('A'), 'the row menus')
    await click(menuOf('A')!)
    await until(() => s.count(/race-parts/) === 1, 'the first ask')
    await click(menuOf('A')!) // closes
    await click(menuOf('A')!) // opens again at once: the answer is fresh
    expect(s.count(/race-parts/)).toBe(1)
    await advance(16000)
    await click(menuOf('A')!) // closes
    await click(menuOf('A')!)
    await until(() => s.count(/race-parts/) === 2, 'the second ask')
  })

  it('gives a run that is not a split part no Compare all parts (404)', async () => {
    const s = new Server()
    await mount(s, '/app/runs', RunsPage)
    await until(() => !!menuOf('B'), 'the row menus')
    await click(menuOf('B')!)
    await until(() => s.count(/race-parts/) > 0, 'the parts answer')
    await flush()
    expect(items().some((i) => i.startsWith('Compare all parts'))).toBe(false)
  })
})
