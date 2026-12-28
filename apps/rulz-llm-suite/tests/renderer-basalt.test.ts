/// <reference lib="dom" />
// The Basalt card in Settings (components/settings/BasaltSection.tsx) in each of its states, and its store.
import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { isBlackwellName, type BasaltCheck, type BasaltStatus } from '@shared/basalt'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { problemOf } from '../src/main/basalt/doctor'

interface ButtonProps { children?: ReactNode; label?: string; disabled?: boolean; onClick?: () => void }
interface ConfirmProps { open: boolean; title: string; onConfirm: () => void }
const h = vi.hoisted(() => ({
  app: {} as Record<string, unknown>,
  models: {} as Record<string, unknown>,
  buttons: [] as unknown[],
  confirms: [] as unknown[],
  inputs: [] as unknown[],
  toasts: [] as string[],
  calls: [] as string[],
  answers: {} as Record<string, unknown>,
  listeners: {} as Record<string, (payload: unknown) => void>
}))
const storeOf = (state: () => object) => Object.assign((pick: (s: unknown) => unknown) => pick(state()), { getState: state })
vi.mock('sonner', () => ({ toast: { error: (m: string) => h.toasts.push(m) } }))
vi.mock('../src/renderer/src/stores/app', () => ({ useApp: storeOf(() => h.app) }))
vi.mock('../src/renderer/src/stores/models', () => ({ useModels: storeOf(() => h.models) }))
// Closed sections draw nothing on the server, so here they are always open.
vi.mock('@radix-ui/react-collapsible', async () => {
  const { createElement: el } = await import('react')
  const pass = (p: { children?: ReactNode }): ReactNode => el('div', null, p.children)
  return { Root: pass, Trigger: pass, Content: pass }
})
// Keeps what the buttons, questions and fields were given, so that a test can use them as a person would.
vi.mock('../src/renderer/src/components/ui', async (original) => {
  const ui = await original<Record<string, unknown> & { Button: ComponentType<ButtonProps> }>()
  return { ...ui, Button: (p: ButtonProps) => (h.buttons.push(p), createElement(ui.Button, p)), IconButton: (p: ButtonProps) => (h.buttons.push(p), createElement('button', { 'aria-label': p.label })) }
})
vi.mock('../src/renderer/src/components/writing/common', () => ({ ConfirmDialog: (p: ConfirmProps) => (h.confirms.push(p), null) }))
vi.mock('../src/renderer/src/components/settings/PathInput', () => ({ PathInput: (p: { value: string }) => (h.inputs.push(p), createElement('input', { value: p.value, readOnly: true })) }))
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string) => {
      h.calls.push(channel)
      const a = h.answers[channel]
      if (a instanceof Error) throw a
      return a ?? null
    },
    on: (channel: string, fn: (payload: unknown) => void) => ((h.listeners[channel] = fn), () => undefined)
  }
})

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ `../src/renderer/src/${path}`)) as T
interface Section {
  BasaltSection: ComponentType
  repoOf: (text: string) => string | null
  cardProblem: (names: string[] | null) => string | null
}
interface Store {
  useBasalt: { getState: () => Record<'load' | 'refresh' | 'check' | 'install' | 'prepare' | 'cancel' | 'remove', () => Promise<void>> & { status: BasaltStatus | null; log: string[]; looking: boolean; checking: boolean }; setState: (s: object) => void; getInitialState: () => object }
}
const section = (): Promise<Section> => load<Section>('components/settings/BasaltSection.tsx')
const store = async (): Promise<Store['useBasalt']> => (await load<Store>('stores/basalt.ts')).useBasalt

const NONE: BasaltStatus = {
  seq: 1, source: null, folder: null, version: null, ready: false, problem: 'Basalt is not installed. Install it in Settings, under Basalt.', checks: [], gpus: [], python: false, cublas: false, latest: null, updateAvailable: false, busy: null, outcome: null
}
const TI5060 = { index: 0, name: 'NVIDIA GeForce RTX 5060 Ti', arch: '12.0', vramMiB: 16311, main: true }
const TI4060 = { index: 1, name: 'NVIDIA GeForce RTX 4060 Ti', arch: '8.9', vramMiB: 8188, main: false }
const READY: BasaltStatus = { ...NONE, source: 'app', folder: 'C:\\data\\basalt\\0.11.0-9858b530', version: '0.11.0', ready: true, problem: null, gpus: [TI4060, TI5060], python: true, cublas: true, checks: [{ id: 'video', status: 'warn', message: 'video input is off' }] }

/** What the server draws of a store is the object it started with, so the test's state is written into that. */
async function draw(state: { status?: BasaltStatus | null; log?: string[]; looking?: boolean; removing?: boolean }): Promise<string> {
  const { BasaltSection } = await section()
  const start = (await store()).getInitialState()
  const before = { ...start }
  Object.assign(start, { looking: false }, state)
  h.buttons.length = h.confirms.length = h.inputs.length = 0
  const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('components/ui.tsx')
  const html = renderToStaticMarkup(createElement(TooltipProvider, null, createElement(BasaltSection)))
  Object.assign(start, before)
  return html.replace(/&#x27;/g, "'").replace(/&quot;/g, '"').replace(/&gt;/g, '>')
}
const textOf = (n: ReactNode): string => renderToStaticMarkup(createElement('i', null, n)).replace(/<[^>]*>/g, '').trim()
const buttons = (): string[] => (h.buttons as ButtonProps[]).map((b) => b.label ?? textOf(b.children))
const press = (name: string): void => (h.buttons as ButtonProps[]).find((b) => (b.label ?? textOf(b.children)) === name)!.onClick!()

beforeEach(() => {
  h.app = { settings: { ...DEFAULT_SETTINGS, basalt: { folder: '', repo: 'jesdga95/basalt' } }, updateSettings: vi.fn(async () => undefined) }
  h.models = { hardware: { gpus: [TI5060, TI4060] } }
  h.calls.length = h.toasts.length = 0
  h.answers = {}
})

describe('the Basalt card', () => {
  it('draws without a status, while it is being asked for and when that failed', async () => {
    expect(await draw({ status: null, looking: true })).toContain('Looking for Basalt')
    expect(await draw({ status: null })).toContain('not known yet')
    expect(buttons()).toContain('Check again')
  })

  it('says what Basalt is and needs before it is installed, and installs it', async () => {
    const html = await draw({ status: NONE })
    expect(html).toContain('RTX 50-series card and NVIDIA driver 580 or newer')
    expect(html).toContain('about 0.6 GB')
    expect(html).not.toContain('is not installed')
    expect(buttons()).toEqual(['Install', 'Browse'])
    press('Install')
    expect(h.calls).toEqual(['basalt:install'])
  })

  it('asks first on a PC without a card for it', async () => {
    h.models = { hardware: { gpus: [TI4060] } }
    expect(await draw({ status: NONE })).toContain('This PC has no such card (NVIDIA GeForce RTX 4060 Ti), so Basalt cannot run here.')
    expect(buttons()).not.toContain('Install')
    press('Install anyway')
    expect(h.calls).toEqual([])
    const ask = (h.confirms as ConfirmProps[]).find((c) => c.title === 'Install Basalt anyway?')!
    ask.onConfirm()
    expect(h.calls).toEqual(['basalt:install'])
    // Not read yet: nothing is claimed.
    h.models = { hardware: null }
    expect(await draw({ status: NONE })).not.toContain('no such card')
  })

  it('says when files of an installed one are gone', async () => {
    const problem = 'Files of the installed Basalt are missing. Install it again.'
    expect(await draw({ status: { ...NONE, problem, checks: [{ id: 'install', status: 'fail', message: problem }] } })).toContain(problem)
    expect(buttons()).toContain('Install')
  })

  it('offers to remove what an earlier download left, and asks first', async () => {
    const html = await draw({ status: { ...NONE, leftovers: true } })
    expect(html).toContain('downloaded for Basalt earlier are still there')
    expect(buttons()).toEqual(['Install', 'Remove', 'Browse'])
    press('Remove')
    expect(h.calls).toEqual([])
    ;(h.confirms as ConfirmProps[]).find((c) => c.title === 'Remove what is left of Basalt?')!.onConfirm()
    expect(h.calls).toEqual(['basalt:remove'])

    await draw({ status: { ...NONE, leftovers: true }, removing: true })
    expect((h.buttons as ButtonProps[]).filter((b) => b.disabled).map((b) => textOf(b.children))).toEqual(['Install', 'Remove'])
    expect(await draw({ status: { ...NONE, leftovers: false } })).not.toContain('still there')
  })

  it('shows the step, the bar and Stop while it installs, and the log', async () => {
    const html = await draw({ status: { ...NONE, busy: { step: 'Downloading cuBLAS', done: 100 * 1024 ** 2, total: 400 * 1024 ** 2 } }, log: ['Downloading cuBLAS', 'https://x'] })
    expect(html).toContain('Downloading cuBLAS')
    expect(html).toContain('100 MB of 400 MB')
    expect(html).toContain('width:25%')
    expect(html).toContain('Downloading cuBLAS\nhttps://x')
    expect(buttons()).toEqual(['Stop', 'Browse'])
    press('Stop')
    expect(h.calls).toEqual(['basalt:cancel'])
    expect(await draw({ status: { ...NONE, busy: { step: 'Setting up Python', done: 0, total: null } } })).not.toContain('width:')
  })

  it('names the version and the card it uses, and offers an update and Remove, which asks', async () => {
    let html = await draw({ status: READY })
    expect(html).toContain('Basalt 0.11.0 is ready')
    expect(html).toContain('Card: GPU0, NVIDIA GeForce RTX 5060 Ti')
    expect(html).not.toContain('video')
    expect(buttons()).toEqual(['Check for updates', 'Remove', 'Browse'])
    press('Remove')
    expect(h.calls).toEqual([])
    ;(h.confirms as ConfirmProps[]).find((c) => c.title === 'Remove Basalt?')!.onConfirm()
    expect(h.calls).toEqual(['basalt:remove'])

    html = await draw({ status: { ...READY, updateAvailable: true, latest: { version: '0.12.0', sizeBytes: 105 * 1024 ** 2, minDriver: '590' } } })
    expect(html).toContain('Basalt 0.12.0 is out (105 MB). It needs NVIDIA driver 590 or newer.')
    expect(buttons()).toContain('Update to 0.12.0')
    expect(await draw({ status: { ...READY, latest: { version: '0.11.0', sizeBytes: 1, minDriver: null } } })).toContain('This is the newest release.')
    // Built anew under the number of the installed one.
    expect(await draw({ status: { ...READY, updateAvailable: true, latest: { version: '0.11.0', sizeBytes: 105 * 1024 ** 2, minDriver: null } } })).toContain('Another build of Basalt 0.11.0 is out (105 MB).')
    expect(buttons()).toContain('Update to 0.11.0')
  })

  it('shows a problem once, in its words, with the button that solves it', async () => {
    const python = { id: 'python', status: 'fail', message: 'Python was not found' } as const
    let html = await draw({ status: { ...READY, ready: false, problem: "Basalt's Python environment is missing.", checks: [python, { id: 'port', status: 'fail', message: 'port 1 is not free' }, { id: 'ram', status: 'warn', message: 'little RAM' }] } })
    expect(html).toContain('Basalt 0.11.0 is not ready')
    expect(html).toContain('Basalt says: Python was not found')
    expect(html).toContain('Basalt says: little RAM')
    expect(html).not.toContain('port 1')
    expect(buttons()).toEqual(['Set up', 'Check again', 'Check for updates', 'Remove', 'Browse'])
    press('Set up')
    expect(h.calls).toEqual(['basalt:prepare'])

    // Nothing the app could set up.
    html = await draw({ status: { ...READY, ready: false, problem: 'The driver is older than Basalt needs.', checks: [{ id: 'driver', status: 'fail', message: 'the driver is older than Basalt needs' }] } })
    expect(html.match(/driver is older/g)).toHaveLength(1)
    expect(buttons()).not.toContain('Set up')
  })

  it("gives no second instruction beside its own sentence about Set up, but Basalt's words beside another problem", async () => {
    const python: BasaltCheck = { id: 'python', status: 'fail', message: 'the Python environment of C:\\b\\.venv lacks numpy: run `uv sync` in C:\\b (uv: https://docs.astral.sh/uv), or name an interpreter with --python' }
    const cublas: BasaltCheck = { id: 'cublas', status: 'fail', message: 'cuBLAS 13 did not load: download a CUDA 13 libcublas zip and copy its DLLs beside basalt.exe' }
    const driver: BasaltCheck = { id: 'driver', status: 'fail', message: 'the NVIDIA driver 566.36 is older than Basalt needs' }
    const ram: BasaltCheck = { id: 'ram', status: 'warn', message: 'little RAM' }
    const say = (html: string): number => html.match(/Basalt says:/g)?.length ?? 0
    const shown = (...checks: BasaltCheck[]): Promise<string> => draw({ status: { ...READY, ready: false, problem: problemOf({ checks, gpus: [], python: null, cublas: false }), checks } })

    for (const missing of [[python], [cublas], [python, cublas]]) {
      const html = await shown(...missing, ram)
      expect(html).toContain('Press Set up in Settings, under Basalt.')
      expect(html).toContain('Basalt says: little RAM')
      expect(say(html), missing.map((c) => c.id).join()).toBe(1)
      expect(buttons()).toContain('Set up')
    }
    // Here they are what says why there is a Set up button.
    const html = await shown(driver, python, cublas)
    expect(html).toContain('The NVIDIA driver 566.36 is older')
    expect(say(html)).toBe(2)
    expect(buttons()).toContain('Set up')
  })

  it('writes what is wrong in the colour made for text', async () => {
    // The icons beside the sentences keep the other one.
    const colourOf = (html: string, text: string): string | undefined => html.replace(/<svg.*?<\/svg>/g, '').split(text)[0].match(/\btext-warn[\w-]*/g)?.at(-1)
    const problem = 'The driver is older than Basalt needs.'
    expect(colourOf(await draw({ status: { ...READY, ready: false, problem } }), problem)).toBe('text-warn-text')
    h.models = { hardware: { gpus: [TI4060] } }
    expect(colourOf(await draw({ status: NONE }), 'This PC has no such card')).toBe('text-warn-text')
  })

  it('neither updates nor removes a folder of your own', async () => {
    expect(await draw({ status: { ...READY, source: 'own', folder: 'D:\\basalt', version: '0.12.0' } })).toContain('D:\\basalt')
    expect(buttons()).toEqual(['Check again', 'Browse'])
    const problem = 'There is no Basalt in D:\\x.'
    const html = await draw({ status: { ...NONE, source: 'own', folder: 'D:\\x', problem, checks: [{ id: 'install', status: 'fail', message: problem }] } })
    expect(html).toContain('Basalt was not found')
    expect(html.split('D:\\x')).toHaveLength(2)
    expect(buttons()).toEqual(['Check again', 'Browse'])
  })

  it('shows how the last run ended, once it is over', async () => {
    const outcome = { ok: false, message: 'Stopped. Basalt was not installed.' }
    expect(await draw({ status: { ...NONE, outcome } })).toContain(outcome.message)
    expect(await draw({ status: { ...NONE, outcome, busy: { step: 'x', done: 0, total: null } } })).not.toContain(outcome.message)
  })

  it('saves the folder and the repository together, and refuses what is no repository', async () => {
    await draw({ status: NONE })
    const [folder, repo] = h.inputs as { onCommit: (v: string) => unknown }[]
    folder.onCommit('D:\\basalt')
    expect(h.app.updateSettings).toHaveBeenLastCalledWith({ basalt: { folder: 'D:\\basalt', repo: 'jesdga95/basalt' } })
    expect(repo.onCommit('https://github.com/someone/basalt')).toBe(true)
    expect(h.app.updateSettings).toHaveBeenLastCalledWith({ basalt: { folder: '', repo: 'someone/basalt' } })
    // False: the field shows the repository in use again.
    expect(repo.onCommit('no repository')).toBe(false)
    expect(h.app.updateSettings).toHaveBeenCalledTimes(2)
    expect(h.toasts).toEqual(['"no repository" is not a GitHub repository. Write it as owner/name.'])
  })

  it('reads a repository from what is typed or pasted', async () => {
    const { repoOf, cardProblem } = await section()
    expect(repoOf('')).toBe('jesdga95/basalt')
    for (const t of ['a/b', ' a/b ', 'https://github.com/a/b', 'http://www.github.com/a/b/releases/tag/v1', 'https://github.com/a/b.git', 'https://github.com/a/b?tab=readme#top']) expect(repoOf(t), t).toBe('a/b')
    for (const t of ['a', 'https://example.com/a/b', '../b', 'a b/c']) expect(repoOf(t), t).toBeNull()
    expect(cardProblem([])).toContain('No NVIDIA card')
    expect(cardProblem(['NVIDIA RTX PRO 6000 Blackwell Workstation Edition'])).toBeNull()
  })

  it('knows a card Basalt runs on by its name, also beside workstation cards with a similar number', () => {
    for (const name of ['NVIDIA GeForce RTX 5060 Ti', 'NVIDIA GeForce RTX 5050', 'NVIDIA GeForce RTX 5090 Laptop GPU', 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition']) expect(isBlackwellName(name), name).toBe(true)
    for (const name of ['NVIDIA RTX 5000 Ada Generation', 'Quadro RTX 5000', 'NVIDIA GeForce RTX 4060 Ti']) expect(isBlackwellName(name), name).toBe(false)
  })

  it('has its place on the Settings page, after the engine of llama.cpp', async () => {
    const page = await load<{ SettingsPage: ComponentType }>('pages/SettingsPage.tsx')
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>('components/ui.tsx')
    h.app = { ...h.app, engine: null, info: null }
    h.models = { hardware: null, instances: [], models: [], adapters: [] }
    const html = renderToStaticMarkup(createElement(TooltipProvider, null, createElement(page.SettingsPage)))
    expect(html.match(/id="settings-[a-z]+"/g)!.slice(0, 3)).toEqual(['id="settings-engine"', 'id="settings-basalt"', 'id="settings-models"'])
    expect(html.match(/<button[^>]*>Basalt<\/button>/g)).toHaveLength(1)
  })
})

describe('the store', () => {
  it('follows the main process and takes no answer that is older than an event', async () => {
    const s = await store()
    h.answers = { 'basalt:status': READY, 'basalt:log': ['earlier'] }
    await s.getState().load()
    expect(s.getState()).toMatchObject({ status: READY, log: ['earlier'], looking: false })

    h.listeners['basalt:changed']({ ...READY, seq: 9, busy: { step: 'Starting', done: 0, total: null } })
    expect(s.getState().log).toEqual([])
    h.listeners['basalt:logLine']('one')
    h.listeners['basalt:changed']({ ...READY, seq: 10, busy: { step: 'Next', done: 0, total: null } })
    h.listeners['basalt:logLine']('two')
    expect(s.getState().log).toEqual(['one', 'two'])

    h.answers['basalt:refresh'] = { ...READY, seq: 4, version: 'old' }
    await s.getState().refresh()
    expect(s.getState().status).toMatchObject({ seq: 10, version: '0.11.0' })
    // Every part of the window that shows it may ask; the main process is asked once.
    await s.getState().load()
    expect(h.calls.filter((c) => c === 'basalt:status')).toHaveLength(1)
  })

  it("shows the main process's refusals and is ready to be asked again", async () => {
    const s = await store()
    h.answers['basalt:check'] = new Error("Error invoking remote method 'basalt:check': Error: No connection to github.com.")
    const asked = s.getState().check()
    expect(s.getState().checking).toBe(true)
    await s.getState().check()
    await asked
    expect(h.calls).toEqual(['basalt:check'])
    expect([h.toasts, s.getState().checking]).toEqual([['No connection to github.com.'], false])
  })
})
