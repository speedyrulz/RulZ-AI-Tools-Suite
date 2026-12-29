// Audit 2026-12-27 (the screens' wording and keyboard use): the launcher's dialogs and the Workflows window.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { cloneElement, createContext, createElement, useContext, type ComponentType, type ReactElement, type ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { tinyPage, TinyElement } from './tinyPage'

type Any = ComponentType<Record<string, unknown>>
/** The names the type check does not follow: this file is checked without the browser's types. */
const load = (file: string): Promise<Record<string, Any> & Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)
const read = (file: string): string => readFileSync(join(__dirname, '..', 'src', 'renderer', 'src', file), 'utf-8')
const ID = 'image-preparer'

let page: Awaited<ReturnType<typeof tinyPage>>
let undraw: (() => Promise<void>) | null
/** What the window asked main for, and what main answers. */
let calls: unknown[][]
let answers: Record<string, unknown>
const draw = async (part: Any, props: Record<string, unknown>): Promise<void> => void (undraw = await page.draw(createElement(part, props)))
const click = (e: TinyElement): Promise<void> => page.act(() => e.handle('onClick'))
const buttons = (): string[] => page.body.all('button').map((b) => b.textContent)

beforeEach(async () => {
  vi.resetModules()
  vi.doMock('sonner', () => ({ toast: {}, Toaster: () => null }))
  // Radix without its portal and focus handling: what is open is drawn in place.
  vi.doMock('@radix-ui/react-dialog', () => {
    const Way = createContext<{ open: boolean; change: (o: boolean) => void }>({ open: false, change: () => undefined })
    const Pass = ({ children }: { children?: ReactNode }): ReactNode => children
    const Close = ({ asChild, children, ...rest }: { asChild?: boolean; children?: ReactNode }): ReactNode => {
      const { change } = useContext(Way)
      const onClick = (): void => change(false)
      return asChild ? cloneElement(children as ReactElement<Record<string, unknown>>, { onClick }) : createElement('button', { ...rest, onClick }, children)
    }
    return {
      Root: ({ open, onOpenChange, children }: { open: boolean; onOpenChange: (o: boolean) => void; children?: ReactNode }) => createElement(Way.Provider, { value: { open, change: onOpenChange } }, children),
      Portal: ({ children }: { children?: ReactNode }) => (useContext(Way).open ? children : null),
      Overlay: () => null, Content: ({ children }: { children?: ReactNode }) => createElement('section', null, children), Title: Pass, Description: Pass, Close
    }
  })
  undraw = null
  calls = []
  answers = {}
  page = await tinyPage({
    invoke: (...a: unknown[]) => (calls.push(a), String(a[0]) in answers ? Promise.resolve(answers[String(a[0])]) : new Promise(() => undefined)),
    on: () => () => undefined
  })
})
afterEach(async () => {
  await undraw?.()
  vi.doUnmock('@radix-ui/react-dialog')
  vi.doUnmock('sonner')
  vi.unstubAllGlobals()
})

describe('a run in the Workflows window', () => {
  let sent: unknown[]
  async function run(name: string): Promise<void> {
    const { makeFakeFlow } = await load('flow/fake')
    const flow = (makeFakeFlow as any)({ delay: 0 })
    sent = []
    const send = flow.send.bind(flow)
    flow.send = (id: string, r: unknown) => (sent.push(r), send(id, r))
    const { id } = (await flow.overview()).runs.find((r: { name: string }) => r.name === name)
    const { FlowProvider } = await load('flow/data')
    const { RunPage } = await load('flow/screens/RunPage')
    await draw(FlowProvider, { flow, children: createElement(RunPage, { id, onDraft: () => undefined }) })
    for (let i = 0; i < 100 && !buttons().some((b) => b.startsWith('Close')); i++) await page.act(() => new Promise((r) => setTimeout(r, 5)))
  }

  it('Close asks first, says that it is for good, and closes only when that is confirmed', async () => {
    await run('river_set')
    await click(page.body.button('Close'))
    expect(sent).toEqual([])
    expect(page.body.textContent).toContain('Close river_set for good?')
    expect(page.body.textContent).toContain('cannot be started or resumed again')
    expect(page.body.button('Keep it open').focused).toBe(1)
    await click(page.body.button('Keep it open'))
    expect(sent).toEqual([])
    expect(buttons()).not.toContain('Close the run')
    await click(page.body.button('Close'))
    await click(page.body.button('Close the run'))
    expect(sent).toEqual([{ request: 'close' }])
  })
  it('the question names a rented machine only where one is left', async () => {
    await run('river_set')
    await click(page.body.button('Close'))
    expect(page.body.textContent).not.toContain('vast.ai is ended')
    await undraw?.()
    await run('noor_v1')
    await click(page.body.button('Close'))
    expect(page.body.textContent).toContain('vast.ai is ended')
    // (the app never deletes a machine that is stopped)
    expect(page.body.textContent).toContain('A machine that is stopped already, or has files that are not on this PC, is not deleted')
  })
  it('Close anyway opens on the button that keeps it open', async () => {
    await run('kai_v1')
    await click(page.body.button('Close anyway'))
    expect(page.body.button('Keep it open').focused).toBe(1)
    expect(page.body.button('Close').focused).toBe(0)
  })
})

describe('the Workflows dialogs', () => {
  const drawBox = async (foot: ReactNode): Promise<void> => {
    const { Dialog } = await load('flow/ui/modal')
    await draw(Dialog, { title: 'A question', foot, onClose: () => undefined })
  }
  it('without a chosen place the first field or button has the focus', async () => {
    await drawBox(createElement('button', null, 'Yes'))
    expect(page.body.button('Close').focused).toBe(1)
  })
  it('an Enter that is still held from the button that opened it does not press the one with the focus', async () => {
    await drawBox(createElement('button', { 'data-autofocus': true }, 'Approve'))
    const target = page.body.button('Approve')
    expect(target.focused).toBe(1)
    const enter = (repeat: boolean): boolean => {
      const e = Object.assign(new Event('keydown', { cancelable: true }), { key: 'Enter', repeat })
      Object.defineProperty(e, 'target', { value: target })
      ;(globalThis as unknown as { document: EventTarget }).document.dispatchEvent(e)
      return e.defaultPrevented
    }
    expect(enter(true)).toBe(true)
    expect(enter(false)).toBe(false)
  })
})

describe('the Workflows search', () => {
  it('scrolls to the highlighted result, and only a mouse that moves takes the highlight', async () => {
    const { makeFakeFlow } = await load('flow/fake')
    const { FlowProvider } = await load('flow/data')
    const { Search } = await load('flow/screens/Panels')
    const shown: string[] = []
    vi.spyOn(TinyElement.prototype, 'scrollIntoView').mockImplementation(function (this: TinyElement) { shown.push(this.textContent) })
    await draw(FlowProvider, { flow: (makeFakeFlow as any)({ delay: 0 }), children: createElement(Search, { onClose: () => undefined }) })
    await page.act(() => new Promise((r) => setTimeout(r, 20)))
    const rows = page.body.all('li')
    const at = (): number => rows.findIndex((r) => r.attributes['aria-selected'] === 'true')
    for (let i = 0; i < 3; i++) await page.act(() => page.body.all('input')[0].handle('onKeyDown', { key: 'ArrowDown' }))
    expect(at()).toBe(3)
    expect(shown.at(-1)).toBe(rows[3].textContent)
    const move = (row: number, y: number): Promise<void> => page.act(() => rows[row].handle('onMouseMove', { screenX: 5, screenY: y }))
    await move(1, 40)
    await move(0, 40)
    expect(at()).toBe(3)
    await move(0, 41)
    expect(at()).toBe(0)
    vi.restoreAllMocks()
  })
})

describe('the words of the Runs page', () => {
  it('do not promise a queue', () => {
    expect(read('flow/screens/Runs.tsx')).not.toContain('a new one waits')
    expect(read('flow/screens/Runs.tsx')).toContain('One runs at a time: start the next one when it is done.')
  })
})

describe('the first question about the look', () => {
  const card = (name: string): TinyElement => page.body.all('button').find((b) => b.textContent.startsWith(name))!
  beforeEach(async () => {
    const { ThemeChooser } = await load('components/ThemeChooser')
    await draw(ThemeChooser, {})
  })
  it('says which card is chosen', async () => {
    const pressed = (): string[] => [card('Dark'), card('Light')].map((c) => c.attributes['aria-pressed'])
    expect(pressed()).toEqual(['true', 'false'])
    await click(card('Light'))
    expect(pressed()).toEqual(['false', 'true'])
  })
  it.each([['Light', 'light'], [null, 'dark']])('closed after picking %s it saves %s', async (pick, saved) => {
    if (pick) await click(card(pick))
    await click(page.body.button('Close'))
    expect(calls).toContainEqual(['settings:update', { theme: saved }])
  })
})

describe('the install dialog', () => {
  beforeEach(async () => {
    answers = { 'apps:defaultDir': 'D:\\apps\\x', 'apps:space': [] }
    const { useApps } = await load('stores/apps')
    const app = { id: ID, name: 'RulZ Image Preparer', repo: 'x/y', install: { kind: 'source' }, requirements: [{ id: 'python', minVersion: '3.12' }] }
    const view = { app, installed: null, latest: null }
    useApps.setState({ apps: [view], requirements: [{ id: 'python', label: 'Python 3.12', ok: false, canInstall: false, detail: '' }] })
    const { InstallDialog } = await load('components/InstallDialog')
    await draw(InstallDialog, { view, onClose: () => undefined, onOpenApp: () => undefined })
    await page.act(() => new Promise((r) => setTimeout(r, 5)))
  })
  it('names its folder box', () => {
    const [box] = page.body.all('input')
    expect(box.attributes.id).toBeTruthy()
    expect(page.body.all('label').find((l) => l.textContent === 'Install location')!.attributes.for).toBe(box.attributes.id)
  })
  it('going on without a requirement is a box to tick that stays', async () => {
    const without = (): TinyElement => page.body.all('label').find((l) => l.textContent.startsWith('Install without Python'))!.all('button')[0]
    expect('disabled' in page.body.button('Install').attributes).toBe(true)
    await click(without())
    expect(without().attributes['aria-checked']).toBe('true')
    expect('disabled' in page.body.button('Install').attributes).toBe(false)
    await click(without())
    expect('disabled' in page.body.button('Install').attributes).toBe(true)
  })
})

describe('the top bar', () => {
  const shown = async (settings: Record<string, unknown> | null): Promise<boolean> => {
    const { useApps } = await load('stores/apps')
    useApps.setState({ settings })
    const { TopBar } = await load('components/TopBar')
    const nothing = (): void => undefined
    await draw(TopBar, { query: '', onQuery: nothing, onHome: nothing, onSettings: nothing, onGpu: nothing, onMaintenance: nothing, onRentals: nothing, onNews: nothing, searchRef: { current: null }, onSearchKeyDown: nothing, onSearchFocus: nothing, onSearchBlur: nothing })
    return page.body.all('button').some((b) => b.attributes.title === 'Open the Workflows window')
  }
  it('has the Workflows button from the start', async () => expect(await shown({ theme: 'dark' })).toBe(true))
  it('leaves it out when it was turned off in Settings', async () => expect(await shown({ theme: 'dark', workflowsPreview: false })).toBe(false))
  it('leaves it out until the settings are read', async () => expect(await shown(null)).toBe(false))
})

describe('Settings', () => {
  async function settings(token: Record<string, unknown>, more: Record<string, unknown> = {}): Promise<void> {
    answers = { 'github:tokenStatus': token, 'github:setToken': { saved: false, rejected: false, unreadable: false } }
    const { useApps } = await load('stores/apps')
    useApps.setState({ settings: { installRoot: 'D:\\apps', theme: 'dark', trayMode: false, ...more } })
    const { SettingsDialog } = await load('components/SettingsDialog')
    await draw(SettingsDialog, { onClose: () => undefined })
  }
  const removed = (): number => calls.filter((c) => c[0] === 'github:setToken').length

  it.each([[undefined, 'true'], [true, 'true'], [false, 'false']])('shows Workflows as on unless it was turned off (%s)', async (saved, on) => {
    await settings({ saved: false, rejected: false, unreadable: false }, { workflowsPreview: saved })
    const row = page.body.all('button').filter((b) => b.attributes['aria-label'] === 'Workflows')
    expect(row.map((b) => b.attributes['aria-checked'])).toEqual([on])
    await click(row[0])
    expect(calls.filter((c) => c[0] === 'settings:update').map((c) => c[1])).toEqual([{ workflowsPreview: on !== 'true' }])
  })
  it('names the default install folder box', async () => {
    await settings({ saved: false, rejected: false, unreadable: false })
    const label = page.body.all('label').find((l) => l.textContent === 'Default install folder')!
    const box = page.body.all('input').find((i) => !i.attributes['aria-label'])!
    expect(box.attributes.id).toBeTruthy()
    expect(label.attributes.for).toBe(box.attributes.id)
  })
  it('asks before it removes the saved GitHub token', async () => {
    await settings({ saved: true, rejected: false, unreadable: false })
    await click(page.body.button('Remove'))
    expect(removed()).toBe(0)
    expect(page.body.textContent).toContain('Remove the saved GitHub token from this PC?')
    expect(page.body.button('Cancel').focused).toBe(1)
    await click(page.body.button('Cancel'))
    expect(removed()).toBe(0)
    await click(page.body.button('Remove'))
    await click(page.body.all('button').filter((b) => b.textContent === 'Remove').at(-1)!)
    expect(calls).toContainEqual(['github:setToken', null])
    expect(page.body.textContent).not.toContain('Remove the saved GitHub token')
  })
  it('removes a token that cannot be read without a question', async () => {
    await settings({ saved: false, rejected: false, unreadable: true })
    await click(page.body.button('Remove'))
    expect(removed()).toBe(1)
  })
  it('shows why a switch is off at full strength', async () => {
    await settings({ saved: false, rejected: false, unreadable: false })
    const faded = page.body.all('div').filter((d) => (d.attributes.class ?? '').includes('opacity-60')).map((d) => d.textContent)
    expect(page.body.textContent).toContain('Needs the launcher in the tray')
    expect(faded).toContain('Warn about idle rentals')
    expect(faded.filter((t) => t.includes('Needs the launcher'))).toEqual([])
  })
})

describe('the screenshot viewer', () => {
  it('opens on a named Close button, and its arrows are buttons', async () => {
    const { Gallery } = await load('components/Gallery')
    await draw(Gallery, { images: ['a.png', 'b.png'], name: 'X' })
    await click(page.body.all('button')[0])
    const viewer = page.body.all('section')[0].all('button')
    expect(viewer.map((b) => [b.attributes['aria-label'], b.attributes.title])).toEqual([['Close', 'Close (Esc)'], ['Previous', 'Previous (Left arrow)'], ['Next', 'Next (Right arrow)']])
    await click(viewer[2])
    expect(page.body.textContent).toContain('2 / 2')
  })
})

describe('the question before an uninstall', () => {
  it.each([[true, 'Uninstall', true], [false, 'Remove', false]])('managed %s: the %s button has the danger style: %s', async (managed, name, danger) => {
    const { RemoveDialog } = await load('components/RemoveDialog')
    await draw(RemoveDialog, { view: { app: { id: ID, name: 'X', install: { kind: 'source' } }, installed: { managed, dir: 'D:\\x' } }, onClose: () => undefined })
    expect(page.body.button(name as string).attributes.class.includes('bg-danger-bg')).toBe(danger)
  })
})

describe('colours', () => {
  const css = read('styles.css')
  const token = (theme: 'dark' | 'light', name: string): number[] => {
    const block = (start: string): string => css.slice(css.indexOf(start)).split('}')[0]
    const found = [block(':root.light {'), block(':root {')].slice(theme === 'light' ? 0 : 1).map((b) => new RegExp(`--${name}: #([0-9a-f]{6})`).exec(b)?.[1]).find(Boolean)
    if (!found) throw new Error(`There is no --${name}.`)
    return [0, 2, 4].map((i) => parseInt(found.slice(i, i + 2), 16))
  }
  const light = (c: number[]): number => c.map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0)
  const contrast = (a: number[], b: number[]): number => {
    const [hi, lo] = [light(a), light(b)].sort((x, y) => y - x)
    return (hi + 0.05) / (lo + 0.05)
  }

  it.each(['ok', 'warn'] as const)('the words of a %s badge can be read in both themes', async (tone) => {
    const { Badge } = await load('components/ui')
    await draw(Badge, { tone, children: 'Installed' })
    const text = /(?:^| )text-((?:ok|warn)[a-z-]*)/.exec(page.body.all('span')[0].attributes.class)![1]
    expect(css).toContain(`--color-${text}: var(--${text});`)
    for (const theme of ['dark', 'light'] as const) {
      for (const under of ['bg', 'panel', 'panel-2']) {
        const base = token(theme, under)
        const tint = token(theme, tone).map((v, i) => v * 0.1 + base[i] * 0.9)
        expect(contrast(token(theme, text), tint), `${theme} on ${under}`).toBeGreaterThanOrEqual(4.5)
      }
    }
  })
  it.each(['components/SettingsDialog.tsx', 'components/JobNewsPanel.tsx', 'components/DestroyRentalDialog.tsx', 'pages/MaintenancePage.tsx'])('the green words of %s use the colour for text', (file) => {
    // (an icon alone may have the lighter green)
    expect(read(file).split('\n').filter((l) => /text-ok(?!-)/.test(l) && !l.includes('<CheckCircle2'))).toEqual([])
    expect(read(file)).toContain('text-ok-text')
  })
  it('the narrow rail hides the word in its search box: its rule is as specific as the one of the guide', () => {
    expect(read('flow/guide/components.css')).toContain('[data-density="comfortable"] .rz-rail .rz-search input::placeholder')
    expect(read('flow/flow.css')).toContain('[data-density="comfortable"] .rz-rail .rz-search input::placeholder { color: transparent; }')
  })
})
