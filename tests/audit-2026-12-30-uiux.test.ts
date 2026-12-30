// Audit 2026-12-30 (UI and UX): colours, keyboard use, narrow windows and wording of the launcher's two windows.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { tinyPage } from './tinyPage'

type Any = ComponentType<Record<string, unknown>>
/** The names the type check does not follow: this file is checked without the browser's types. */
const load = (file: string): Promise<Record<string, Any> & Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)
const read = (file: string): string => readFileSync(join(__dirname, '..', 'src', 'renderer', 'src', file), 'utf-8').replace(/\r\n/g, '\n')

let page: Awaited<ReturnType<typeof tinyPage>>
let undraw: (() => Promise<void>) | null
const said: string[] = []
const draw = async (part: Any, props: Record<string, unknown>): Promise<void> => void (undraw = await page.draw(createElement(part, props)))
const view = (more: object = {}): object => ({
  app: { id: 'x', name: 'App X', tagline: 'Does things', category: 'Images', requirements: [], launch: {}, install: { kind: 'release' } },
  icon: 'i.png', screenshots: ['a.png'], installed: { dir: 'D:\\x', version: 'v1.0.0', managed: true }, missing: false, running: false, updateAvailable: true, held: false, isNew: false,
  latest: { version: 'v1.1.0', label: 'v1.1.0', date: null, downloadSize: null, url: 'https://github.com/x' }, job: null, work: null, closedEarly: null, ...more
})

beforeEach(async () => {
  vi.resetModules()
  said.length = 0
  vi.doMock('sonner', () => ({ toast: { success: (t: string) => said.push(`ok: ${t}`), error: (t: string) => said.push(`error: ${t}`) }, Toaster: () => null }))
  vi.doMock('@radix-ui/react-dialog', () => {
    const Pass = ({ children }: { children?: unknown }): unknown => children
    return { Root: Pass, Portal: Pass, Overlay: () => null, Content: Pass, Title: Pass, Description: Pass, Close: Pass }
  })
  undraw = null
  page = await tinyPage({ invoke: () => new Promise(() => undefined), on: () => () => undefined })
})
afterEach(async () => {
  await undraw?.()
  vi.doUnmock('sonner')
  vi.doUnmock('@radix-ui/react-dialog')
  vi.unstubAllGlobals()
})

describe('an app on the home page', () => {
  it.each([['components/AppCard', 'AppCard'], ['components/AppCard', 'AppRow'], ['components/UpdateRow', 'UpdateRow']])('%s %s: its buttons are not inside another button, and each says its app', async (file, part) => {
    const opened = vi.fn()
    await draw((await load(file))[part], { view: view(), onOpen: opened, onInstall: () => undefined })
    const card = page.body.all('div').find((d) => 'data-card' in d.attributes)!
    expect(card.attributes.role).toBeUndefined()
    const names = card.all('button').map((b) => b.attributes['aria-label'])
    expect(names[0]).toBe('Open App X')
    expect(names).toEqual(expect.arrayContaining(['Update App X', 'Launch App X']))
    // The mouse clicks the card itself; the button is there for the keyboard, and its click arrives at the card.
    expect(card.all('button')[0].attributes.class).toContain('pointer-events-none')
    await page.act(() => card.handle('onClick'))
    expect(opened).toHaveBeenCalledTimes(1)
  })
  it('the whole card has the focus ring', () => {
    expect(read('styles.css')).toContain('[data-card]:has(> [data-app-id]:focus-visible)')
  })
})

it('the launcher has one main part, around every page', () => {
  expect(read('App.tsx').match(/<main /g)).toHaveLength(1)
  for (const f of ['AppPage', 'HomePage', 'MaintenancePage', 'RentalsPage']) expect(read(`pages/${f}.tsx`), f).not.toContain('<main')
})

describe('parts', () => {
  it('a progress bar says what it measures and how far it is', async () => {
    const { ProgressBar } = await load('components/ui')
    await draw(ProgressBar, { value: 0.42, label: 'Downloading' })
    const bar = page.body.all('div').find((d) => d.attributes.role === 'progressbar')!
    expect([bar.attributes['aria-label'], bar.attributes['aria-valuenow']]).toEqual(['Downloading', '42'])
  })
  it('Copy in the log says that it worked only when it did', async () => {
    const { LogDialog } = await load('components/LogDialog')
    let fail = true
    vi.stubGlobal('navigator', { clipboard: { writeText: () => (fail ? Promise.reject(new Error('no')) : Promise.resolve()) } })
    await draw(LogDialog, { appId: 'x', title: 'Log', onClose: () => undefined })
    const copy = page.body.all('button').find((b) => b.textContent.includes('Copy'))!
    await page.act(() => copy.handle('onClick'))
    expect(said).toEqual(["error: The log couldn't be copied. Try again."])
    fail = false
    await page.act(() => copy.handle('onClick'))
    expect(said[1]).toBe('ok: Log copied')
  })
  it('the health check counts in good English', async () => {
    const { problemsText } = await load('pages/MaintenancePage')
    const text = problemsText as unknown as (a: number, b: number) => string
    expect([text(1, 1), text(1, 9), text(2, 9)]).toEqual(['1 of 1 app needs a look.', '1 of 9 apps needs a look.', '2 of 9 apps need a look.'])
  })
  it('a page scrolls without sliding when Windows shows no animations', async () => {
    const { scrollBehavior } = await load('lib/readmeLayout')
    const how = scrollBehavior as unknown as () => string
    vi.stubGlobal('matchMedia', () => ({ matches: true }))
    expect(how()).toBe('auto')
    vi.stubGlobal('matchMedia', () => ({ matches: false }))
    expect(how()).toBe('smooth')
  })
})

describe('colours', () => {
  it('white on the red button stays readable under the mouse, in both themes', () => {
    const light = (hex: string): number => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0)
    const reds = [...read('styles.css').matchAll(/--accent-hover: #([0-9a-f]{6})/g)].map((m) => m[1])
    expect(reds).toHaveLength(2)
    for (const red of reds) expect(1.05 / (light(red) + 0.05), red).toBeGreaterThanOrEqual(4.5)
  })
})

describe('the Workflows window', () => {
  it('its rules for narrow widths come after the rules they change', () => {
    const css = read('flow/flow.css')
    const narrow = css.indexOf('/* ---------- narrow widths ---------- */')
    expect(narrow).toBeGreaterThan(0)
    for (const rule of ['.fl-cols { display: flex', '.fl-aside { flex: none', '.fl-foot { margin: auto calc(-1 * var(--space-8))', '.fl-pagehead .rz-pagehead__t { flex: 1', '.fl-band .rz-stats { flex: 2']) {
      expect(css.indexOf(rule), rule).toBeGreaterThan(0)
      expect(css.indexOf(rule), rule).toBeLessThan(narrow)
    }
    // the widest first, so that the narrower ones win
    const at = ['max-width: 1455px', 'max-width: 1239.98px', 'max-width: 699.98px) {\n  #root'].map((w) => css.indexOf(w, narrow))
    expect(at.every((x) => x > 0)).toBe(true)
    expect([...at].sort((a, b) => a - b)).toEqual(at)
  })
  it('the text of a side panel can be scrolled with the keyboard', async () => {
    const { SidePanel } = await load('flow/ui/modal')
    await draw(SidePanel, { title: 'Help', children: 'Long text', onClose: () => undefined })
    const body = page.body.all('div').find((d) => d.attributes.class === 'fl-side-panel__body')!
    expect(body.attributes.tabindex ?? body.attributes.tabIndex).toBe('0')
  })
})
