// @vitest-environment happy-dom
// The frame's left rail (Rail.tsx): the places, what is running, this machine's meters, and the rules that fold it into
// 72 px of icons and into a phone's top bar. The words of the running card are the pill model's (pill.test.ts).
import { act, createElement, createRef } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { Rail, RailMeters, RailProps, Ring, RunCard } from './Rail'
import { emitTopic } from './liveBus'
import { ChipModel, chipModel, pillModel } from './pill'
import type { GpusData } from './runTypes'
import { AppState, EMPTY_STATE, Run } from './types'

const RUN: Run = {
  id: 'local:abc', job: 'elena_v3', state: 'running', stage: 'training', step: 1200, total: 3000, frac: 0.4,
  eta_seconds: 2650, setup: false, setup_frac: null,
  activity: { text: 'training 21 min', line: 'step 1200 loss 0.081', stale: false }
}
const st = (run: Partial<Run> | null, waiting = 2): AppState => ({ ...EMPTY_STATE, run: run ? { ...RUN, ...run } : null, queue: { waiting, paused: false } })
const IDLE: Partial<Run> = { state: 'idle', job: '', id: null, step: null, total: null, frac: null, eta_seconds: null, activity: null }

const GPUS = {
  gpus: [
    { index: 0, name: 'NVIDIA GeForce RTX 5060 Ti', vram_used: 6656, vram_total: 16384, load: 30 },
    { index: 1, name: 'NVIDIA GeForce RTX 4060 Ti', vram_used: 11776, vram_total: 16384, load: 35 }
  ],
  ram: { used: 40.5, total: 96 }
} as unknown as GpusData
const DISK: ChipModel = { text: '412 GB free', cloud: false, level: 'ok', credit: '' }

let host: HTMLElement | null = null
let root: ReturnType<typeof createRoot> | null = null
function show(node: ReturnType<typeof createElement>): HTMLElement {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  act(() => root!.render(node))
  return host
}
afterEach(() => {
  if (root) act(() => root!.unmount())
  host?.remove()
  root = null
  host = null
})

const props = (over: Partial<RailProps> = {}): RailProps => ({
  theme: 'dark', place: 'runs', pill: pillModel(st({})), chip: DISK, rows: 'C: 412 GB free', stale: false, loading: false,
  help: false, helpBtn: createRef<HTMLButtonElement>(), onHelp: () => undefined, onTheme: () => undefined, ...over
})
const text = (el: Element | null) => (el?.textContent ?? '').replace(/\s+/g, ' ').trim()

describe('the rail', () => {
  it('is one banner with the brand, the five places, the running card, the meters, search, help, theme and settings, in that order', () => {
    const h = show(createElement(Rail, props()))
    const rail = h.querySelector('header.rz-rail[role="banner"]')!
    expect(rail).not.toBeNull()
    expect([...rail.querySelectorAll('.rz-tab .rz-tab__label')].map((n) => n.textContent)).toEqual(['Train', 'Runs', 'Compare', 'Datasets', 'GPUs'])
    const order = [...rail.children].map((c) => c.className.split(' ')[0])
    expect(order).toEqual(['rz-brand', 'rz-tabs', 'rz-rail__mid', 'rz-search', 'rz-rail__foot'])
    expect([...rail.querySelectorAll('.rz-rail__mid > *')].map((c) => c.className.split(' ')[0])).toEqual(['rz-runcard', 'rz-meters'])
    const foot = [...rail.querySelectorAll('.rz-rail__foot button')].map((b) => b.getAttribute('aria-label'))
    expect(foot).toEqual(['Search', 'Help', 'Help topics', 'Switch to the light theme', 'Settings'])
  })

  it('marks the current place, and none on a page that belongs to no place', () => {
    let h = show(createElement(Rail, props({ place: 'datasets' })))
    expect([...h.querySelectorAll('.rz-tab[aria-current="page"]')].map((a) => text(a))).toEqual(['Datasets'])
    act(() => root!.unmount())
    h = show(createElement(Rail, props({ place: null })))
    expect(h.querySelectorAll('.rz-tab[aria-current="page"]').length).toBe(0)
  })

  it('every place is a link with its name as its text and its tooltip', () => {
    const h = show(createElement(Rail, props()))
    for (const a of h.querySelectorAll<HTMLAnchorElement>('.rz-tab')) {
      expect(a.getAttribute('href')).toMatch(/^\/app\//)
      expect(a.getAttribute('title')).toBe(a.querySelector('.rz-tab__label')!.textContent)
    }
  })

  it('shows the queue on Runs as "2 queued", the number apart from its word, and nothing when the queue is empty', () => {
    let h = show(createElement(Rail, props()))
    const badge = h.querySelector('.rz-tab[href="/app/runs"] .rz-tab__q')!
    expect(text(badge)).toBe('2 queued')
    expect(badge.querySelector('.rz-tab__qword')!.textContent).toBe(' queued')
    expect(h.querySelectorAll('.rz-tab__q').length).toBe(1)
    act(() => root!.unmount())
    h = show(createElement(Rail, props({ pill: pillModel(st({}, 0)) })))
    expect(h.querySelector('.rz-tab__q')).toBeNull()
  })

  it('says the theme it switches to, and offers the downloaded-models shortcut only on a vast.ai instance', () => {
    let h = show(createElement(Rail, props({ theme: 'light' })))
    expect(h.querySelector('button[aria-label="Switch to the dark theme"]')).not.toBeNull()
    expect(h.querySelector('.rz-rail__models')).toBeNull()
    act(() => root!.unmount())
    h = show(createElement(Rail, props({ chip: { ...DISK, cloud: true } })))
    expect(h.querySelector('a.rz-rail__models')!.getAttribute('aria-label')).toBe('Downloaded models: free disk space')
  })

  it('calls back for Help and the theme, and tells Help whether its panel is open', () => {
    const calls: string[] = []
    const h = show(createElement(Rail, props({ help: true, onHelp: () => calls.push('help'), onTheme: () => calls.push('theme') })))
    const help = h.querySelector<HTMLButtonElement>('button[aria-label="Help"]')!
    expect(help.getAttribute('aria-expanded')).toBe('true')
    act(() => help.click())
    act(() => h.querySelector<HTMLButtonElement>('button[aria-label="Help topics"]')!.click())
    act(() => h.querySelector<HTMLButtonElement>('button[aria-label="Switch to the light theme"]')!.click())
    expect(calls).toEqual(['help', 'help', 'theme'])
  })

  it('keeps the phone strip of GPUs and memory beside the rail, outside the banner', () => {
    const h = show(createElement(Rail, props()))
    act(() => emitTopic('gpus', GPUS))
    const head = h.querySelector('.rz-head')!
    expect(head.querySelector(':scope > .rz-gpubar')).not.toBeNull()
    expect(h.querySelector('.rz-rail .rz-gpubar')).toBeNull()
  })
})

describe('the running card', () => {
  const card = (run: Partial<Run> | null, o: { stale?: boolean; loading?: boolean } = {}) =>
    show(createElement(RunCard, { m: pillModel(run === null ? null : st(run)), stale: !!o.stale, loading: !!o.loading })).querySelector<HTMLAnchorElement>('a.rz-runcard')!

  it('running: a link to Runs with the ring, the name, the steps and the time left; the dot pulses', () => {
    const a = card({})
    expect(a.getAttribute('href')).toBe('/app/runs')
    expect(a.getAttribute('aria-label')).toBe('Runs. Running. elena_v3. step 1,200 / 3,000. 40 percent. 44 min left. 2 queued')
    const ring = a.querySelector('.rz-ring')!
    expect(ring.getAttribute('role')).toBe('progressbar')
    expect(ring.getAttribute('aria-valuenow')).toBe('40')
    expect(ring.getAttribute('aria-label')).toBe('Progress')
    expect(ring.className).toContain('rz-ring--running')
    expect(a.querySelector('.rz-ring__pct')!.textContent).toBe('40%')
    expect(a.querySelector('.rz-runcard__word')!.textContent).toBe('Running')
    expect(a.querySelector('.rz-runcard__name')!.textContent).toBe('elena_v3')
    expect(a.querySelector('.rz-runcard__step')!.textContent).toBe('1,200 / 3,000')
    expect(text(a.querySelector('.rz-runcard__eta'))).toBe('44 min left')
    expect(a.querySelector('.rz-dot')!.className).toContain('rz-dot--pulse')
    expect(a.querySelector('.rz-runcard__state')!.className).toContain('rz-runcard__state--plain')
    expect(a.getAttribute('title')).toContain('training 21 min')
  })

  it('the ring draws the fraction of its circle', () => {
    const h = show(createElement(Ring, { bar: 0.5, kind: 'running', label: 'Progress' }))
    const [len, all] = h.querySelector('.rz-ring__fill')!.getAttribute('stroke-dasharray')!.split(' ').map(Number)
    expect(len / all).toBeCloseTo(0.5, 3)
  })

  it('a setup stage with its own progress: the stage name and the ring, called Setup progress', () => {
    const a = card({ setup: true, stage: 'loading model', step: null, frac: null, setup_frac: 0.25 })
    expect(a.querySelector('.rz-runcard__step')!.textContent).toBe('loading model')
    expect(a.querySelector('.rz-ring')!.getAttribute('aria-label')).toBe('Setup progress')
    expect(a.querySelector('.rz-ring')!.getAttribute('aria-valuenow')).toBe('25')
    expect(a.getAttribute('aria-label')).toContain('setup, loading model')
  })

  it('a setup stage without progress: a turning ring with no number', () => {
    const a = card({ setup: true, stage: 'caching latents', step: null, frac: null, setup_frac: null })
    const ring = a.querySelector('.rz-ring')!
    expect(ring.className).toContain('rz-ring--busy')
    expect(ring.hasAttribute('aria-valuenow')).toBe(false)
    expect(a.querySelector('.rz-ring__pct')).toBeNull()
    expect(a.querySelector('.rz-runcard__step')!.textContent).toBe('caching latents')
  })

  it('failed, finished and stopped always show their word, and no pulse', () => {
    for (const [state, word, dot] of [['failed', 'Failed', 'failed'], ['finished', 'Finished', 'neutral'], ['stopped', 'Stopped', 'neutral']] as const) {
      const a = card({ state, eta_seconds: null })
      expect(a.querySelector('.rz-runcard__word')!.textContent).toBe(word)
      const stateEl = a.querySelector('.rz-runcard__state')!
      expect(stateEl.className).toContain(`rz-runcard__state--${dot}`)
      expect(stateEl.className).not.toContain('rz-runcard__state--plain')
      expect(a.querySelector('.rz-dot')!.className).not.toContain('rz-dot--pulse')
      expect(a.querySelector('.rz-runcard__eta')).toBeNull()
      expect(a.querySelector('.rz-runcard__name')!.textContent).toBe('elena_v3')
      act(() => root!.unmount())
      host!.remove()
    }
    root = null
  })

  it('idle: "No run yet", no ring, no steps', () => {
    const a = card(IDLE)
    expect(a.className).toContain('rz-runcard--idle')
    expect(a.className).toContain('rz-runcard--noring')
    expect(a.className).toContain('rz-runcard--nostep')
    expect(a.querySelector('.rz-ring')).toBeNull()
    expect(a.querySelector('.rz-runcard__step')).toBeNull()
    expect(a.querySelector('.rz-runcard__word')!.textContent).toBe('Idle')
    expect(a.querySelector('.rz-runcard__name')!.textContent).toBe('No run yet')
    expect(a.getAttribute('aria-label')).toBe('Runs. Idle. No run yet. 2 queued')
  })

  it('reconnecting: dimmed, says so in words, and the dot stops pulsing', () => {
    const a = card({}, { stale: true })
    expect(a.className).toContain('rz-runcard--stale')
    expect(a.querySelector('.rz-runcard__reconnect')!.textContent).toBe('reconnecting')
    expect(a.querySelector('.rz-dot')!.className).not.toContain('rz-dot--pulse')
    expect(a.getAttribute('aria-label')).toMatch(/reconnecting$/)
    expect(a.getAttribute('title')).toMatch(/^Reconnecting\n/)
  })

  it('before the first answer: Connecting, with no ring and no reconnecting note', () => {
    const a = card(null, { loading: true })
    expect(a.getAttribute('aria-label')).toBe('Runs. Connecting')
    expect(a.querySelector('.rz-runcard__name')!.textContent).toBe('Connecting')
    expect(a.querySelector('.rz-ring')).toBeNull()
    expect(a.querySelector('.rz-runcard__reconnect')).toBeNull()
  })
})

describe('the meters', () => {
  const meters = (gpus: GpusData | null, chip: ChipModel | null, stale = false) => show(createElement(RailMeters, { gpus, chip, rows: 'C: 412 GB free\nD: 80 GB free', stale }))

  it('one meter per GPU with its short name, load, VRAM and a bar as wide as the VRAM in use; then memory; then the disk', () => {
    const h = meters(GPUS, DISK)
    const sec = h.querySelector('section.rz-meters')!
    expect(sec.getAttribute('aria-label')).toBe('This machine')
    const m = [...sec.querySelectorAll('.rz-meter')]
    expect(m.length).toBe(4)
    expect(text(m[0])).toBe('GPU 0 RTX 5060 TiLoad 30%VRAM6.5 / 16 GB')
    expect(text(m[1])).toBe('GPU 1 RTX 4060 TiLoad 35%VRAM11.5 / 16 GB')
    expect(m[0].getAttribute('title')).toBe('GPU 0 NVIDIA GeForce RTX 5060 Ti\nVRAM 6.5 / 16 GB\nLoad 30%')
    expect(m[0].querySelector<HTMLElement>('.rz-meter__bar > i')!.style.width).toBe('41%')
    expect(m[1].querySelector<HTMLElement>('.rz-meter__bar > i')!.style.width).toBe('72%')
    expect(text(m[2])).toBe('Memory40.5 / 96 GB')
    expect(m[2].querySelector<HTMLElement>('.rz-meter__bar > i')!.style.width).toBe('42%')
    expect(text(m[3])).toBe('Disk412 GB free')
    expect(m[3].getAttribute('title')).toBe('C: 412 GB free\nD: 80 GB free')
  })

  it('the bars are decoration: the numbers are in the text', () => {
    const h = meters(GPUS, DISK)
    for (const b of h.querySelectorAll('.rz-meter__bar')) expect(b.getAttribute('aria-hidden')).toBe('true')
  })

  it('the disk says its level in words and with an icon, never by colour alone', () => {
    let h = meters(null, { ...DISK, level: 'warning', text: '18 GB free' })
    let d = h.querySelector('.rz-disk')!
    expect(d.className).toContain('rz-disk--warning')
    expect(d.getAttribute('role')).toBe('status')
    expect(d.getAttribute('aria-label')).toBe('18 GB free, warning, disk space is getting low')
    expect(d.querySelector('.rz-disk__free svg')).not.toBeNull()
    act(() => root!.unmount())
    h = meters(null, { ...DISK, level: 'critical', text: '2 GB free' })
    d = h.querySelector('.rz-disk')!
    expect(d.className).toContain('rz-disk--critical')
    expect(d.getAttribute('aria-label')).toBe('2 GB free, critical, disk space is almost gone')
    act(() => root!.unmount())
    h = meters(null, DISK)
    expect(h.querySelector('.rz-disk__free svg')).toBeNull()
  })

  it('a vast.ai instance: its disk by name, and the credit on its own line', () => {
    const h = meters(null, { text: '55 GB free', cloud: true, level: 'ok', credit: '$12.40' })
    const d = h.querySelector('.rz-disk')!
    expect(d.querySelector('.rz-disk__label')!.textContent).toBe('vast.ai disk')
    expect(text(d.querySelector('.rz-disk__credit'))).toBe('Credit$12.40')
    expect(d.getAttribute('aria-label')).toBe('vast.ai 55 GB free, credit $12.40')
  })

  it('reconnecting dims the disk and says so; nothing is drawn before any reading', () => {
    let h = meters(null, DISK, true)
    expect(h.querySelector('.rz-disk')!.className).toContain('rz-disk--stale')
    expect(h.querySelector('.rz-disk')!.getAttribute('aria-label')).toMatch(/reconnecting$/)
    act(() => root!.unmount())
    h = meters(null, null)
    expect(h.querySelector('.rz-meters')).toBeNull()
  })

  it('a PC without a GPU still shows memory and the disk', () => {
    const h = meters({ gpus: [], ram: { used: 1.2, total: 16 } } as unknown as GpusData, chipModel({ ...EMPTY_STATE, machine: { ...EMPTY_STATE.machine, free_gb: 55 } } as AppState))
    expect([...h.querySelectorAll('.rz-meter')].map((m) => text(m))).toEqual(['Memory1.2 / 16 GB', 'Disk55 GB free'])
  })
})

describe('the rail at each width (styles.css)', () => {
  const css = readFileSync(join(__dirname, 'styles.css'), 'utf8')
  const block = (start: string) => {
    const from = css.indexOf(start)
    expect(from, start).toBeGreaterThan(-1)
    return css.slice(from, css.indexOf('\n}\n', from))
  }

  it('the page sits beside the rail, whose width is the guide\'s token', () => {
    expect(css).toMatch(/#root \{[^}]*grid-template-columns: var\(--rail-width\) minmax\(0, 1fr\)/)
    expect(css).toMatch(/:root \{[^}]*--frame-left: var\(--rail-width\)/)
    const tokens = readFileSync(join(__dirname, 'guide', 'tokens.css'), 'utf8')
    expect(tokens).toMatch(/--rail-width: 256px/)
    expect(tokens).toMatch(/--rail-width-collapsed: 72px/)
  })

  it('from 700 to 1239 px it is 72 px of icons: names stay for screen readers, the card is its ring, a state that is not Running keeps its word', () => {
    const narrow = block('@media (max-width: 1239.98px) and (min-width: 700px)')
    expect(narrow).toMatch(/#root \{ grid-template-columns: var\(--rail-width-collapsed\)/)
    expect(narrow).toMatch(/--frame-left: var\(--rail-width-collapsed\)/)
    // hidden from sight only: clipped, not display none
    const labels = narrow.match(/\.rz-tab__label, \.rz-tab__qword \{([^}]*)\}/)![1]
    expect(labels).toContain('clip-path')
    expect(labels).not.toContain('display: none')
    expect(narrow).toMatch(/\.rz-runcard__name, \.rz-runcard__step, \.rz-runcard__eta \{ display: none; \}/)
    expect(narrow).toMatch(/\.rz-runcard__state--plain \.rz-runcard__word \{ display: none; \}/)
    expect(narrow).not.toMatch(/\.rz-runcard__word \{ display: none; \}\s*\n\s*\.rz-runcard__state \{ display: none/)
    expect(narrow).not.toMatch(/\.rz-runcard__state \{ display: none/)
    expect(narrow).toMatch(/\.rz-disk--warning \.rz-disk__icon \{ color: var\(--warn-text\)/)
  })

  it('below 700 px it is the slim top bar: no places, search box or meters there (the bottom bar and the strip have them)', () => {
    const phone = block('@media (max-width: 699.98px)')
    expect(phone).toMatch(/--frame-top: var\(--topbar\); --frame-left: 0px/)
    expect(phone).toMatch(/\.rz-brand__label, \.rz-tabs, \.rz-rail \.rz-search, \.rz-meters, \.rz-rail \.rz-help, \.rz-rail__models \{ display: none; \}/)
    expect(phone).toMatch(/\.rz-bottom \{ display: flex/)
    expect(phone).toMatch(/\.rz-ring \{ display: none; \}/)
    expect(css).toMatch(/@media \(min-width: 700px\) \{ \.rz-gpubar \{ display: none; \} \}/)
  })

  it('only the rail\'s own menu opens upward: every other pop-up menu keeps opening under its button', () => {
    expect(css).toMatch(/\n\.rz-menuwrap \{ position: relative; \}/)
    expect(css).toMatch(/\n\.rz-popmenu \{ position: absolute; z-index: 70; top: calc\(100% \+ var\(--space-1\\\.5\)\); right: 0; \}/)
    expect(css).toMatch(/\n\.rz-rail \.rz-popmenu \{[^}]*bottom: calc\(100%/)
    // no rule outside the rail moves a menu
    for (const m of css.matchAll(/^\s*([^{}\n]*\.rz-popmenu[^{}\n]*) \{/gm)) {
      const sel = m[1].trim()
      if (sel !== '.rz-popmenu') expect(sel.startsWith('.rz-rail '), sel).toBe(true)
    }
  })

  it('the overlays that cover the page start beside the rail and under a phone\'s top bar', () => {
    expect(css).toMatch(/\.rz-panel \{[^}]*top: var\(--frame-top\)/)
    expect(readFileSync(join(__dirname, 'guided.css'), 'utf8')).toMatch(/\.tp-sheet \{[^}]*top: var\(--frame-top\); left: var\(--frame-left\)/)
    expect(readFileSync(join(__dirname, 'datasets.css'), 'utf8')).toMatch(/\.ds-sheet \{[^}]*top: var\(--frame-top\)/)
  })
})
