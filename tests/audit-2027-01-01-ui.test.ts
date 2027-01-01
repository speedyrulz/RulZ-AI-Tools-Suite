// Tests for the window fixes from the launcher audit of 2027-01-01.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { CheckRow } from '@shared/maintenance'
import { installName } from '@shared/requirements'
import { tinyPage } from './tinyPage'

/** The names the type check does not follow: this file is checked without the browser's types. */
const load = (file: string): Promise<Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

let page: Awaited<ReturnType<typeof tinyPage>>
let undraw: (() => Promise<void>) | null
let answers: Record<string, (...args: unknown[]) => unknown>
const asked: string[] = []
const said: string[] = []
const draw = async (part: ComponentType<any>, props: Record<string, unknown> = {}): Promise<void> => void (undraw = await page.draw(createElement(part, props)))

beforeEach(async () => {
  vi.resetModules()
  asked.length = said.length = 0
  answers = {}
  const say = (t: string): number => said.push(t)
  vi.doMock('sonner', () => ({ toast: Object.assign(say, { success: say, error: say, warning: say }), Toaster: () => null }))
  undraw = null
  page = await tinyPage({
    invoke: (channel: string, ...args: unknown[]) => {
      asked.push([channel, ...args].join(' '))
      return answers[channel] ? Promise.resolve(answers[channel](...args)) : new Promise(() => undefined)
    },
    on: () => () => undefined
  })
})
afterEach(async () => {
  await undraw?.()
  vi.doUnmock('sonner')
  vi.unstubAllGlobals()
})

describe('the keyboard focus after a dialog', () => {
  /** An element as far as the focus is concerned: one that is gone or switched off does not take it. */
  class El {
    isConnected = true
    constructor(readonly name: string, readonly around: Record<string, El> = {}, readonly menuOpener = '') {}
    closest(selector: string): El | null {
      return this.around[selector.includes('menu') ? 'menu' : 'dialog'] ?? null
    }
    getAttribute(): string {
      return this.menuOpener
    }
    focus(): void {
      if (this.isConnected) doc.activeElement = this
    }
  }
  const body = new El('body')
  const doc = { body, activeElement: body as El | null, getElementById: (id: string): El | null => byId[id] ?? null }
  let byId: Record<string, El>

  const handlers = async (): Promise<{ open: (content: El) => void; close: () => void }> => {
    const { useFocusBack } = await load('lib/focusBack')
    let focus: any
    await draw(() => ((focus = useFocusBack()), null))
    vi.stubGlobal('document', doc)
    vi.stubGlobal('Element', El)
    return {
      open: (content) => focus.onOpenAutoFocus({ currentTarget: content }),
      close: () => focus.onCloseAutoFocus({ preventDefault: () => undefined })
    }
  }
  beforeEach(() => {
    byId = {}
  })

  it('goes back to the button that opened it', async () => {
    const button = new El('Settings')
    const dialog = await handlers()
    doc.activeElement = button
    dialog.open(new El('dialog'))
    doc.activeElement = body
    dialog.close()
    expect(doc.activeElement).toBe(button)
  })

  it('goes back to the button of the menu whose item opened it', async () => {
    byId.more = new El('More')
    const item = new El('Uninstall', { menu: new El('menu', {}, 'more') })
    const dialog = await handlers()
    doc.activeElement = item
    dialog.open(new El('dialog'))
    item.isConnected = false
    doc.activeElement = body
    dialog.close()
    expect(doc.activeElement).toBe(byId.more)
  })

  it('stays where it is when something else has it by then', async () => {
    const other = new El('in the next dialog')
    const dialog = await handlers()
    doc.activeElement = new El('Settings')
    dialog.open(new El('dialog'))
    doc.activeElement = other
    dialog.close()
    expect(doc.activeElement).toBe(other)
  })
})

it.each(['components/ui.tsx', 'components/Gallery.tsx'])('every dialog gives the focus back: %s', (file) => {
  const text = readFileSync(join(__dirname, '..', 'src', 'renderer', 'src', file), 'utf-8')
  const contents = text.match(/<RDialog\.Content\s+\{\.\.\.focus\}/g) ?? []
  expect(contents).toHaveLength(text.match(/<RDialog\.Content\b/g)!.length)
  expect(text).toMatch(/const focus = useFocusBack\(/)
})

it('a README link with a stray % in it does not stop the page', async () => {
  const link = (href: string): object => ({ type: 'element', tagName: 'a', properties: { href }, children: [{ type: 'text', value: 'Go' }] })
  vi.doMock('../src/renderer/src/lib/readmeTrees', () => ({ readmeTree: async () => ({ type: 'root', children: [link('#100%')] }) }))
  vi.doMock('../src/renderer/src/lib/readmeLayout', () => ({ layOutInParts: () => undefined, scrollToId: (_: unknown, id: string) => asked.push(`scroll ${id}`) > 0 }))
  answers['apps:readme'] = () => ({ markdown: '', source: 'bundled', linkBase: null })
  const { Readme } = await load('components/Readme')
  await draw(Readme, { appId: 'x' })
  await page.act(() => page.body.all('a')[0].handle('onClick'))
  expect(asked).toContain('scroll 100%')
  vi.doUnmock('../src/renderer/src/lib/readmeTrees')
  vi.doUnmock('../src/renderer/src/lib/readmeLayout')
})

it('an app on the Maintenance page is looked at again when its repair has ended', async () => {
  const row = (level: 'ok' | 'danger', text: string): CheckRow => ({ appId: 'x', name: 'App X', level, repair: level !== 'ok', items: [{ level, text }] }) as CheckRow
  answers['maintenance:check'] = () => [row('danger', 'The setup did not finish.')]
  answers['maintenance:checkOne'] = () => row('ok', 'Everything is there.')
  const { useApps } = await load('stores/apps')
  const { MaintenancePage } = await load('pages/MaintenancePage')
  useApps.setState({ apps: [{ app: { id: 'x', name: 'App X' }, installed: {} }] })
  await draw(MaintenancePage, { onBack: () => undefined, onOpenApp: () => undefined })
  await page.act(() => page.body.all('button').find((b) => b.textContent.includes('Check all apps'))!.handle('onClick'))
  expect(page.body.textContent).toContain('The setup did not finish.')
  const job = (phase: string): object => ({ jobs: { x: { appId: 'x', action: 'repair', phase, label: '', progress: null } } })
  await page.act(() => useApps.setState(job('installing')))
  expect(asked).not.toContain('maintenance:checkOne x')
  await page.act(() => useApps.setState(job('done')))
  expect(asked).toContain('maintenance:checkOne x')
  expect(page.body.textContent).toContain('Everything is there.')
  expect(page.body.textContent).toContain('No problems found.')
})

describe('words', () => {
  it('the empty Updates list does not say that a held app with a newer version is up to date', async () => {
    const { emptyText } = await load('pages/HomePage')
    expect(emptyText('updates', false, false)).toBe('Every installed app is up to date.')
    expect(emptyText('updates', false, true)).toBe('No updates to install. Held apps with a newer version are left out.')
  })

  it('what is to be installed for a graphics card is its driver', () => {
    expect(installName('nvidia', 'NVIDIA GPU')).toBe('NVIDIA driver')
    expect(installName('python', 'Python 3.11+')).toBe('Python 3.11+')
  })

  it('each "by hand" button names what it installs', async () => {
    const { useApps } = await load('stores/apps')
    const { RequirementList } = await load('components/Requirements')
    const missing = (id: string, label: string): object => ({ id, label, ok: false, detail: 'Not found', canInstall: false, helpUrl: '' })
    useApps.setState({ requirements: [missing('git', 'Git'), missing('nvidia', 'NVIDIA GPU')] })
    await draw(RequirementList, { refs: [{ id: 'git' }, { id: 'nvidia' }] })
    expect(page.body.all('button').map((b) => b.attributes['aria-label'])).toEqual(['How to install Git by hand', 'How to install NVIDIA driver by hand'])
  })
})

describe('the time of a workflow', () => {
  const HOUR = 3_600_000
  const step = (state: string, startedAt: number | null, endedAt: number | null): object => ({ state, startedAt, endedAt })
  const view = (steps: Record<string, object>): object => ({ alive: false, workflow: { steps: [] }, state: { steps } })

  it('goes on while it waits for the user, when nothing runs for it', async () => {
    const { elapsedMs } = await load('flow/model')
    const waiting = view({ collect: step('done', 0, 300_000), look: step('waiting-for-you', 300_000, null) })
    expect(elapsedMs(waiting, 2 * HOUR)).toBe(2 * HOUR)
  })

  it('is not known for one that was cut off in its first step', async () => {
    const { elapsedMs } = await load('flow/model')
    expect(elapsedMs(view({ collect: step('running', 0, null) }), 72 * HOUR)).toBeNull()
  })

  it('ends with the last step that ended for one at rest', async () => {
    const { elapsedMs } = await load('flow/model')
    expect(elapsedMs(view({ collect: step('done', 0, 300_000), prepare: step('failed', 300_000, 400_000) }), 72 * HOUR)).toBe(400_000)
  })
})
