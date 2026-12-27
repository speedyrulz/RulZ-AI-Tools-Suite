// Audit 2026-12-27 (the windows): what the launcher's and the workflows' screens do after their first draw.
import { createElement, useLayoutEffect, useState, type ComponentType, type ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { tinyPage, TinyElement } from './tinyPage'

type Any = ComponentType<Record<string, unknown>>
/** The names the type check does not follow: this file is checked without the browser's types. */
const load = (file: string): Promise<Record<string, Any> & Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)
const ID = 'image-preparer'

let page: Awaited<ReturnType<typeof tinyPage>>
let undraw: (() => Promise<void>) | null
const draw = async (part: Any, props: Record<string, unknown>): Promise<void> => void (undraw = await page.draw(createElement(part, props)))

beforeEach(async () => {
  vi.resetModules()
  vi.doMock('sonner', () => ({ toast: {}, Toaster: () => null }))
  undraw = null
  page = await tinyPage({ invoke: () => new Promise(() => undefined), on: () => () => undefined })
})
afterEach(async () => {
  await undraw?.()
  vi.doUnmock('../src/renderer/src/components/ui')
  vi.doUnmock('sonner')
  vi.unstubAllGlobals()
})

/** The dialog as Radix draws it: its content comes one render after the dialog itself. */
function mockDialog(): void {
  const Dialog = ({ children }: { children?: ReactNode }): ReactNode => {
    const [there, setThere] = useState(false)
    useLayoutEffect(() => setThere(true), [])
    return there ? createElement('section', { ref: (el: unknown) => void (el && Object.assign(el, { clientHeight: 500 })) }, children) : null
  }
  vi.doMock('../src/renderer/src/components/ui', async (original) => ({ ...(await original<object>()), Dialog }))
}

describe('the install log', () => {
  const LINE = 20
  const lines = (n: number): string[] => Array.from({ length: n }, (_, i) => `line ${i}`)
  let useApps: Record<string, any>
  const box = (): TinyElement => page.body.all('section')[0]
  /** New lines come: the text is that much higher when the effects look. */
  const log = (n: number): Promise<void> =>
    page.act(() => {
      TinyElement.contentHeight = n * LINE
      useApps.setState({ logs: { [ID]: lines(n) } })
    })

  beforeEach(async () => {
    mockDialog()
    TinyElement.contentHeight = 400 * LINE
    useApps = (await load('stores/apps')).useApps
    useApps.setState({ logs: { [ID]: lines(400) } })
    const { LogDialog } = await load('components/LogDialog')
    await draw(LogDialog, { appId: ID, title: 'Log', onClose: () => undefined })
  })
  const atEnd = (): boolean => box().scrollTop >= box().scrollHeight - box().clientHeight

  it('opens at the end when its lines are there already, as after a failed install', () => {
    expect(box().textContent).toContain('line 399')
    expect(atEnd()).toBe(true)
  })
  it('follows new lines at the end, and stays where the user scrolled to', async () => {
    await log(410)
    expect(atEnd()).toBe(true)
    box().scrollTop = 1000
    await log(411)
    await log(430)
    expect(box().scrollTop).toBe(1000)
    // Back at the end, it follows again.
    box().scrollTop = box().scrollHeight - box().clientHeight
    await log(440)
    expect(atEnd()).toBe(true)
  })
  it('follows the log of a new job, which starts empty', async () => {
    await page.act(() => {
      TinyElement.contentHeight = 500
      box().scrollTop = 0
      useApps.setState({ logs: { [ID]: [] } })
    })
    await log(100)
    expect(atEnd()).toBe(true)
  })
})

describe('the question before a stop or an update', () => {
  it.each([
    ['Stop RulZ Image Preparer', 'StopDialog'],
    ['Update', 'UpdateReopenDialog']
  ])('%s: a job that takes its place closes it for good', async (button, file) => {
    const files = ['StopDialog', 'UpdateReopenDialog']
    for (const f of files) vi.doMock(`../src/renderer/src/components/${f}`, () => ({ [f]: () => createElement('section', null, f) }))
    try {
      const { useApps } = await load('stores/apps')
      const { AppActions } = await load('components/AppActions')
      const view = { app: { id: ID, name: 'RulZ Image Preparer', repo: 'x/y' }, installed: { managed: true }, running: true, updateAvailable: true, job: null }
      const job = (phase: string): Promise<void> =>
        page.act(() => useApps.setState({ jobs: { [ID]: { appId: ID, action: 'update', phase, label: '', progress: null } } }))
      const open = (): string[] => page.body.all('section').map((s) => s.textContent)
      await draw(AppActions, { view, onInstall: () => undefined })
      await page.act(() => page.body.button(button).handle('onClick'))
      expect(open()).toEqual([file])
      await job('downloading')
      expect(open()).toEqual([])
      await job('done')
      expect(open()).toEqual([])
      // Asked again, it is there again.
      await page.act(() => page.body.button(button).handle('onClick'))
      expect(open()).toEqual([file])
    } finally {
      for (const f of files) vi.doUnmock(`../src/renderer/src/components/${f}`)
    }
  })
})

describe('typing anywhere', () => {
  const parts: [string, string][] = [
    ...['InstallDialog', 'RequirementGuide', 'SelfUpdateDialog', 'ThemeChooser', 'GpuPanel', 'SettingsDialog', 'UpdateAllDialog'].map((n): [string, string] => [`components/${n}`, n]),
    ...['AppPage', 'HomePage', 'MaintenancePage', 'RentalsPage'].map((n): [string, string] => [`pages/${n}`, n])
  ]
  afterEach(() => {
    for (const [file] of [...parts, ['components/JobNewsPanel'], ['components/TopBar']]) vi.doUnmock(`../src/renderer/src/${file}`)
  })

  it('goes to the search box from the home page only, not from Maintenance or Rentals', async () => {
    for (const [file, name] of parts) vi.doMock(`../src/renderer/src/${file}`, () => ({ [name]: () => null }))
    vi.doMock('../src/renderer/src/components/JobNewsPanel', () => ({ JobNewsPanel: () => null, useJobNews: (pick: (s: unknown) => unknown) => pick({ init: () => undefined }) }))
    type Bar = { searchRef: never; onHome: () => void; onMaintenance: () => void; onRentals: () => void }
    vi.doMock('../src/renderer/src/components/TopBar', () => ({
      TopBar: (p: Bar) =>
        createElement('div', null, createElement('input', { ref: p.searchRef }), ...(['onHome', 'onMaintenance', 'onRentals'] as const).map((k) => createElement('button', { key: k, onClick: p[k] }, k)))
    }))
    const { App } = await load('App')
    await draw(App, {})
    const typed = async (from: string): Promise<number> => {
      await page.act(() => page.body.button(from).handle('onClick'))
      const [search] = page.body.all('input')
      const before = search.focused
      const key = Object.assign(new Event('keydown'), { key: 'c', ctrlKey: false, altKey: false, metaKey: false, isComposing: false })
      await page.act(() => (globalThis as unknown as { window: EventTarget }).window.dispatchEvent(key))
      return search.focused - before
    }
    expect(await typed('onHome')).toBe(1)
    expect(await typed('onMaintenance')).toBe(0)
    expect(await typed('onRentals')).toBe(0)
    expect(await typed('onHome')).toBe(1)
  })
})

describe('reviewing many pictures', () => {
  const N = 50
  let drawn: number

  /** The window with N items; `drawn` counts how often a picture is drawn (only that reads its thumbnail). */
  async function review(part: string, id: string, step: string): Promise<void> {
    const { makeFakeFlow } = await load('flow/fake')
    const flow = (makeFakeFlow as any)({ delay: 0 })
    const items = flow.items.bind(flow)
    flow.items = async (run: string, of: string) => {
      const { ok } = await items(run, of)
      const from = ok.find((i: { state: string }) => i.state === 'done')
      return {
        ok: Array.from({ length: N }, (_, i) =>
          Object.defineProperty({ ...from, id: `x${i}`, caption: `caption ${i}`, captionCut: false }, 'thumb', { get: () => (drawn++, 'x.png') }))
      }
    }
    const { FlowProvider } = await load('flow/data')
    const { [part]: Part } = await load('flow/screens/Review')
    await draw(FlowProvider, { flow, children: createElement(Part, { id, step }) })
    for (let i = 0; i < 100 && !page.body.all('img').length && !page.body.all('button').some((b) => b.textContent.startsWith('All')); i++) {
      await page.act(() => new Promise((r) => setTimeout(r, 5)))
    }
    await page.act(() => page.body.all('button').find((b) => b.textContent.startsWith('All'))!.handle('onClick'))
    expect(page.body.all('img')).toHaveLength(N)
  }

  it('a key in a caption draws that caption again, not all of them', async () => {
    await review('ReviewCaptions', 'a1b2c3d4e5f60003', 'look-captions')
    const areas = page.body.all('textarea')
    for (const [i, value] of [[7, 'a'], [7, 'ab'], [9, 'c']] as const) {
      drawn = 0
      await page.act(() => areas[i].handle('onChange', { target: { value } }))
      expect(drawn).toBeGreaterThan(0)
      // (twice at most: React may draw a part twice while it is developed)
      expect(drawn).toBeLessThanOrEqual(2)
    }
  })
  it('a click on a picture draws that picture again, and its number stays', async () => {
    await review('ReviewPictures', 'a1b2c3d4e5f60002', 'look-pictures')
    const boxes = page.body.all('button').filter((b) => b.attributes.role === 'checkbox')
    drawn = 0
    await page.act(() => boxes[7].handle('onClick'))
    expect(drawn).toBeGreaterThan(0)
    expect(drawn).toBeLessThanOrEqual(2)
    expect([boxes[7], boxes[8]].map((b) => [b.attributes['aria-label'], b.attributes['aria-checked']])).toEqual([['Picture 8', 'false'], ['Picture 9', 'true']])
    await page.act(() => boxes[7].handle('onClick'))
    expect(boxes[7].attributes['aria-checked']).toBe('true')
  })
})
