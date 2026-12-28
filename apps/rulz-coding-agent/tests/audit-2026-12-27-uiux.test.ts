// Regression tests for the window fixes of the UI audit of 27 December 2026: where the focus goes, what Enter and Esc do,
// what a control is called, and what a button that can't be pressed says.
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { focused, miniDom, type MiniNode } from './helpers/miniDom'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))

// Radix needs a real browser. These stand-ins keep what the tests are about: a dialog takes the focus unless something in
// it has it already, and asks onCloseAutoFocus a moment after it is gone; a tooltip's text is always there to read.
const react = (): Promise<any> => import(/* @vite-ignore */ String('react'))
vi.mock('@radix-ui/react-dialog', async () => {
  const { createContext, createElement: h, Fragment, useContext, useEffect, useRef } = await react()
  const Ctx = createContext(null)
  const plain = (tag: string) => ({ children, className: _c, ...p }: any) => h(tag, p, children)
  return {
    Root: ({ open, onOpenChange, children }: any) => h(Ctx.Provider, { value: { open, onOpenChange } }, children),
    Portal: ({ children }: any) => (useContext(Ctx).open ? h(Fragment, null, children) : null),
    Overlay: () => null,
    Content: ({ children, onCloseAutoFocus }: any) => {
      const { onOpenChange } = useContext(Ctx)
      const box = useRef(null)
      const closed = useRef(onCloseAutoFocus)
      closed.current = onCloseAutoFocus
      useEffect(() => {
        const el = box.current as unknown as MiniNode
        if (!el.contains(focused())) el.querySelector('button')?.focus()
        return () => void setTimeout(() => closed.current?.({ preventDefault: () => undefined }), 0)
      }, [])
      return h('div', { role: 'dialog', ref: box, onKeyDown: (e: any) => e.key === 'Escape' && onOpenChange(false) }, children)
    },
    Title: plain('h2'),
    Description: plain('p'),
    Close: ({ children, className: _c, ...p }: any) => {
      const { onOpenChange } = useContext(Ctx)
      return h('button', { ...p, onClick: () => onOpenChange(false) }, children)
    }
  }
})
vi.mock('@radix-ui/react-tooltip', async () => {
  const { createElement: h, Fragment } = await react()
  const through = ({ children }: any) => h(Fragment, null, children)
  return { Provider: through, Root: through, Trigger: through, Portal: through, Content: ({ children }: any) => h('i', { role: 'tooltip' }, children) }
})

const src = resolve(__dirname, '../src/renderer/src')
// The path is a variable so that the Node type check does not pull in the window's files or React.
const load = (file: string): Promise<any> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

const PROJECT = { path: 'C:\\P\\A', name: 'A', lastOpened: 1 }
const task = (id: string, extra: object = {}): object => ({ id, title: `Task ${id}`, startedAt: 1, outcome: 'done', steps: [], files: [{ path: 'a.txt', change: 'changed' }], snapshot: { kind: 'copy', id }, ...extra })

let root: MiniNode
let calls: unknown[][]
let handlers: Record<string, (...a: any[]) => unknown>
let act: (f: () => unknown) => Promise<void>
let h: any
let unmount: (() => void) | undefined

beforeEach(async () => {
  vi.resetModules()
  calls = []
  handlers = {
    'settings:update': (p) => ({ ...DEFAULT_SETTINGS, ...p }),
    'tools:status': () => ({ configured: [], servers: [] }),
    'remote:status': () => ({ enabled: false, state: 'off', addresses: [], clients: [] }),
    'github:status': () => ({ repo: null, leftOut: [] })
  }
  root = miniDom({
    rulz: {
      invoke: async (c: string, ...a: unknown[]) => {
        calls.push([c, ...a])
        return handlers[c]?.(...a)
      },
      on: () => () => undefined
    }
  })
  const r = await react()
  h = r.createElement
  act = r.act
})
afterEach(async () => {
  await act(() => unmount?.())
  unmount = undefined
  vi.unstubAllGlobals()
})

async function mount(element: unknown): Promise<void> {
  const { createRoot } = await import(/* @vite-ignore */ String('react-dom/client'))
  const r = createRoot(root)
  unmount = () => r.unmount()
  await act(() => r.render(element))
}
/** Lets answers and timers of 0 ms through. */
const settle = (): Promise<void> => act(() => new Promise((r) => setTimeout(r, 5)))
const press = async (name: string): Promise<void> => {
  const b = root.named(name)
  if (!b) throw new Error(`no "${name}"`)
  await act(() => {
    b.focus()
    b.click()
  })
  await settle()
}
const dialog = (): MiniNode | null => root.querySelector('[role="dialog"]')
const names = (): string[] => root.querySelectorAll('input, select, textarea').map((n) => n.getAttribute('aria-label') ?? '(no name)')
const app = async (state: object): Promise<any> => {
  const { useApp } = await load('stores/app.ts')
  useApp.setState({ settings: { ...DEFAULT_SETTINGS }, connection: { status: 'connected', url: 'http://x', models: [{ id: 'm1', loaded: true }] }, ...state })
  return useApp
}
const workspace = async (state: object): Promise<any> => {
  const { useWorkspace } = await load('stores/workspace.ts')
  useWorkspace.setState({ project: PROJECT, tasks: [], running: false, ...state })
  return useWorkspace
}

describe('the focus after a dialog', () => {
  async function page(inside?: () => unknown): Promise<{ removeOpener: () => Promise<void>; fallback: () => number }> {
    const { useState } = await react()
    const { Dialog } = await load('components/ui.tsx')
    let gone: (v: boolean) => void
    let count = 0
    ;(globalThis as any).window.addEventListener('rulz:focus-message', () => count++)
    const Page = (): unknown => {
      const [open, setOpen] = useState(false)
      const [away, setAway] = useState(false)
      gone = setAway
      return h('div', null, !away && h('button', { onClick: () => setOpen(true) }, 'Open'), h('button', null, 'Other'), h(Dialog, { open, onOpenChange: setOpen, title: 'T' }, inside?.()))
    }
    await mount(h(Page))
    return { removeOpener: () => act(() => gone(true)), fallback: () => count }
  }

  it('goes back to what opened it', async () => {
    const p = await page()
    await press('Open')
    expect(focused()?.getAttribute('aria-label')).toBe('Close')
    await act(() => void focused()!.key('Escape'))
    await settle()
    expect(dialog()).toBeNull()
    expect(focused()?.textContent).toBe('Open')
    expect(p.fallback()).toBe(0)
  })

  it('also when a field in it takes the focus by itself', async () => {
    await page(() => h('input', { autoFocus: true, 'aria-label': 'Field' }))
    await press('Open')
    expect(focused()?.getAttribute('aria-label')).toBe('Field')
    await press('Close')
    expect(focused()?.textContent).toBe('Open')
  })

  it('goes to the message box when the opener is gone, and is not taken from something else', async () => {
    const p = await page()
    await press('Open')
    await p.removeOpener()
    await press('Close')
    expect(p.fallback()).toBe(1)
  })

  it('stays where something else put it meanwhile', async () => {
    await page()
    await press('Open')
    await act(() => {
      root.named('Close')!.click()
      root.named('Other')!.focus()
    })
    await settle()
    expect(focused()?.textContent).toBe('Other')
  })
})

describe('the running app\'s panel', () => {
  const RUN = { running: true, command: 'npm start', source: 'saved', output: 'listening', url: 'http://localhost:3000' }
  const show = async (run: object, state: object = {}): Promise<any> => {
    await app({})
    const store = await workspace({ run, ...state })
    const { RunPanel } = await load('components/RunPanel.tsx')
    await mount(h(RunPanel))
    return store
  }

  it('leaves a line with Show after Hide, and the focus stays on it', async () => {
    await show(RUN)
    await press('Hide')
    expect(root.textContent).toContain('Your app is running.')
    expect(root.querySelector('pre')).toBeNull()
    expect(focused()).toBe(root.named('Show'))
    await press('Show')
    expect(root.querySelector('pre')?.textContent).toBe('listening')
    expect(focused()).toBe(root.named('Hide'))
  })

  it('comes back when the hidden app crashes, and not when it ends well', async () => {
    const store = await show(RUN)
    await press('Hide')
    await act(() => store.setState({ run: { ...RUN, running: false, exitCode: 1 } }))
    expect(root.textContent).toContain('Your app stopped with an error (code 1).')
    expect(root.named('Fix this')).toBeDefined()
    await press('Hide')
    expect(root.textContent).toBe('')
    await act(() => store.setState({ run: RUN }))
    await press('Hide')
    await act(() => store.setState({ run: { ...RUN, running: false, exitCode: 0 } }))
    expect(root.textContent).toBe('')
  })

  it('says why Fix this can\'t be pressed, where the mouse finds it', async () => {
    await show({ ...RUN, running: false, exitCode: 1 }, { running: true })
    expect(root.named('Fix this')?.hasAttribute('disabled')).toBe(true)
    expect(root.querySelectorAll('[role="tooltip"]').map((t) => t.textContent)).toContain('Wait for the current work to finish')
  })

  it('takes Enter in the command field', async () => {
    const setRunCommand = vi.fn(async () => true)
    const startRun = vi.fn(async () => undefined)
    await show({ running: false, command: null, source: 'none', output: '', unknown: true }, { setRunCommand, startRun })
    await press('I know the command')
    const field = root.querySelector('input')!
    await act(() => void field.key('Enter'))
    expect(setRunCommand).not.toHaveBeenCalled()
    await act(() => field.fill('npm start'))
    await act(() => void field.key('Enter', { isComposing: true }))
    expect(setRunCommand).not.toHaveBeenCalled()
    await act(() => void field.key('Enter'))
    await settle()
    expect(setRunCommand).toHaveBeenCalledWith('npm start')
    expect(startRun).toHaveBeenCalledTimes(1)
  })
})

describe('the connection help', () => {
  it('takes Enter in the API key field', async () => {
    const useApp = await app({ connection: { status: 'needs-key', url: '', models: [] } })
    const updateSettings = vi.fn(async () => true)
    useApp.setState({ updateSettings, reconnect: vi.fn(async () => undefined) })
    const { ConnectionHelp } = await load('components/NotConnected.tsx')
    await mount(h(ConnectionHelp))
    const field = root.querySelector('input')!
    await act(() => field.fill(' abc '))
    await act(() => void field.key('Enter'))
    expect(updateSettings).toHaveBeenCalledWith({ apiKey: 'abc' })
  })

  it('"Use a different address" opens Settings at the address field; Settings opened elsewhere stays folded', async () => {
    const useApp = await app({ connection: { status: 'offline', url: '', models: [] } })
    const { ConnectionHelp } = await load('components/NotConnected.tsx')
    const { SettingsDialog } = await load('components/SettingsDialog.tsx')
    await mount(h('div', null, h(ConnectionHelp), h(SettingsDialog)))
    await act(() => useApp.getState().setSettingsOpen(true))
    expect(root.textContent).not.toContain('RulZ LLM Suite address')
    await act(() => useApp.getState().setSettingsOpen(false))
    await press('Use a different address')
    expect(dialog()?.textContent).toContain('RulZ LLM Suite address')
    expect(focused()?.getAttribute('aria-label')).toBe('RulZ LLM Suite address')
    await press('Close')
    await act(() => useApp.getState().setSettingsOpen(true))
    expect(focused()?.getAttribute('aria-label')).toBe('Close')
  })
})

describe('History', () => {
  const show = async (state: object): Promise<void> => {
    await workspace(state)
    const { HistoryDialog } = await load('components/HistoryDialog.tsx')
    await mount(h(HistoryDialog, { open: true, onOpenChange: () => undefined }))
  }
  it('says that a task has no restore point instead of showing a dead button', async () => {
    await show({ tasks: [task('t1', { snapshot: null })] })
    expect(root.textContent).toContain('No restore point was saved')
    expect(root.named('Go back to before this')).toBeUndefined()
  })
  it('says why nothing can be put back while I work', async () => {
    await show({ tasks: [task('t1'), task('t2', { outcome: 'running', snapshot: null })], running: true })
    expect(root.named('Go back to before this')?.hasAttribute('disabled')).toBe(true)
    expect(root.textContent).toContain("You can go back once I'm done")
    expect(root.textContent).not.toContain('No restore point')
  })
})

describe('Save to GitHub', () => {
  const READY = { status: 'ready', planId: 'p1', repo: { fullName: 'me/a', url: 'u', isNew: false }, files: 1, bytes: 1, leftOut: { fixed: [], nested: [], binaries: [] }, message: 'm', omittedTitles: 0, checked: 1 }
  let answers: ((plan: object) => void)[]
  let setOpen: (o: boolean) => void
  beforeEach(async () => {
    answers = []
    handlers['github:prepare'] = () => new Promise((r) => answers.push(r))
    await workspace({})
    const { useState } = await react()
    const { GithubDialog } = await load('components/GithubDialog.tsx')
    const Page = (): unknown => {
      const [open, set] = useState(true)
      setOpen = set
      return h(GithubDialog, { open, onOpenChange: set })
    }
    await mount(h(Page))
  })

  it('can be closed while it only checks', async () => {
    expect(root.textContent).toContain('Checking your project…')
    await act(() => void root.named('Close')!.key('Escape'))
    expect(dialog()).toBeNull()
  })

  it('ignores the answer of a check it was closed on, and asks again only after it', async () => {
    await press('Cancel')
    await act(() => setOpen(true))
    await settle()
    // The main process refuses a second check while the first one runs.
    expect(answers).toHaveLength(1)
    await act(() => answers[0]!({ ...READY, repo: { ...READY.repo, fullName: 'me/old' } }))
    await settle()
    expect(root.textContent).not.toContain('me/old')
    expect(answers).toHaveLength(2)
    await act(() => answers[1]!(READY))
    await settle()
    expect(root.textContent).toContain('me/a')
  })

  it('stays open while the save is sent, and says so', async () => {
    handlers['github:save'] = () => new Promise(() => undefined)
    await act(() => answers[0]!(READY))
    await settle()
    await press('Save to GitHub')
    expect(root.textContent).toContain('This window stays open until it is done.')
    expect(root.named('Cancel')?.hasAttribute('disabled')).toBe(true)
    await act(() => void root.named('Close')!.key('Escape'))
    expect(dialog()).not.toBeNull()
  })
})

describe('names and chosen state', () => {
  it('every field in Settings has a name, and the chosen look and approval are told', async () => {
    await app({ settingsOpen: true, settings: { ...DEFAULT_SETTINGS, theme: 'dark', approval: 'balanced' } })
    const { SettingsDialog } = await load('components/SettingsDialog.tsx')
    await mount(h(SettingsDialog))
    await press('Show details')
    expect(names()).toEqual(['AI model', 'Instructions for every project', 'RulZ LLM Suite address', 'API key', 'New projects go in', 'Most steps per task', 'Time limit for one command (minutes)'])
    expect(['Dark', 'Light', 'Same as Windows'].map((n) => root.named(n)?.getAttribute('aria-pressed'))).toEqual(['true', 'false', 'false'])
    // A tick marks it: the red fill is for actions.
    expect(root.named('Dark')?.querySelector('svg')).not.toBeNull()
    expect(root.named('Dark')?.getAttribute('class')).not.toContain('bg-accent')
    const levels = root.querySelectorAll('button').filter((b) => b.hasAttribute('aria-pressed')).slice(0, 3)
    expect(levels.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.textContent)).toEqual([expect.stringContaining('(recommended)')])
  })

  it('the wizard names its model picker and project field', async () => {
    await app({})
    await workspace({ project: null })
    const { Wizard } = await load('pages/Wizard.tsx')
    await mount(h(Wizard))
    await press('Next')
    expect(names()).toEqual(['AI model'])
    await press('Next')
    await press('Next')
    expect(names()).toEqual(['Project name'])
  })

  it('the side panel names its task picker', async () => {
    await workspace({ tasks: [task('t1'), task('t2')] })
    const { SidePanel } = await load('components/SidePanel.tsx')
    await mount(h(SidePanel))
    expect(names()).toEqual(['Task to show'])
  })

  it('Reverse engineering names its fields and tells the chosen tab, goal and family', async () => {
    const tried = { family: 'fam', tier: 't1', solved: 0, attempts: 0, prompt: 'p', binary: 'b' }
    handlers['re:overview'] = () => ({
      goals: [{ label: 'Goal chip', text: 'x' }], clonePieces: [{ label: 'Piece', text: 'y' }], cloneLanguages: [''], recording: true,
      practice: { kitDir: 'C:/k', tasks: [{ id: 'a', ...tried }] }, sessions: [{ id: 's', kind: 'analyse', outcome: 'solved', title: 't', updatedAt: 1, target: 'x', source: 'y', toolRounds: 1 }]
    })
    handlers['batch:state'] = () => ({ runs: [], activeId: null, stopping: null })
    await app({})
    await workspace({})
    const { ReDialog } = await load('components/ReDialog.tsx')
    await mount(h(ReDialog, { open: true, onOpenChange: () => undefined, initialTab: 'start' }))
    await settle()
    const pressed = (n: string): string | null | undefined => root.named(n)?.getAttribute('aria-pressed')
    expect([pressed('Start a task'), pressed('Practice (1)'), pressed('Goal chip')]).toEqual(['true', 'false', 'true'])
    expect(names()).toEqual(['Target', 'What to find out'])
    expect(pressed('Analyse: explain it, find answers')).toBe('true')
    await press('Clone: rebuild it as new code here')
    expect(names().filter((n) => n !== '(no name)')).toEqual(['Target', 'What to clone', 'Language'])
    await press('Practice (1)')
    expect(names()).not.toContain('(no name)')
    const tile = root.querySelectorAll('button').find((b) => b.textContent.startsWith('fam'))!
    expect(tile.getAttribute('aria-pressed')).toBe('false')
    await press('Done (1)')
    expect(names()).toEqual(['Grade'])
  })

  it('the message box is called "Your answer" while a question waits', () => {
    // The whole page is too much for the small DOM here; the name is set in one place.
    expect(readFileSync(resolve(src, 'pages/Workspace.tsx'), 'utf8')).toContain("aria-label={answering ? 'Your answer' : 'What should I build or change?'}")
  })
})

describe('colours of small text', () => {
  const css = readFileSync(resolve(src, 'styles.css'), 'utf8')
  const parse = (v: string): number[] => {
    const hex = /^#(..)(..)(..)$/.exec(v)
    if (hex) return [...hex.slice(1).map((x) => parseInt(x, 16)), 1]
    return v.match(/[\d.]+/g)!.map(Number)
  }
  const token = (theme: 'light' | 'dark', name: string): number[] => {
    const block = css.split(theme === 'light' ? ':root {' : '.dark {')[1]!.split('}')[0]!
    const value = new RegExp(`--${name}: ([^;]+);`).exec(block)?.[1]
    if (!value) throw new Error(`no --${name} in ${theme}`)
    return parse(value)
  }
  const over = (a: number[], b: number[], alpha = a[3]!): number[] => [0, 1, 2].map((i) => a[i]! * alpha + b[i]! * (1 - alpha))
  const light = (c: number[]): number => {
    const [r, g, b] = c.map((v) => (v / 255 <= 0.03928 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
    return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!
  }
  const contrast = (a: number[], b: number[]): number => (Math.max(light(a), light(b)) + 0.05) / (Math.min(light(a), light(b)) + 0.05)

  it.each(['light', 'dark'] as const)('badges and selected choices reach 4.5:1 in the %s theme', async (theme) => {
    const { Badge } = await load('components/ui.tsx')
    const { renderToStaticMarkup } = await import(/* @vite-ignore */ String('react-dom/server'))
    for (const tone of ['ok', 'warn', 'danger'] as const) {
      const name = /(?:^|\s)text-((?:ok|warn|danger)[\w-]*)/.exec(renderToStaticMarkup(h(Badge, { tone }, 'x')))![1]!
      expect(css).toContain(`--color-${name}: var(--${name});`)
      for (const under of ['panel', 'bg']) expect(contrast(token(theme, name), over(token(theme, tone), token(theme, under), 0.1)), `${tone} on ${under}`).toBeGreaterThanOrEqual(4.5)
    }
    expect(contrast(token(theme, 'accent-text'), over(token(theme, 'accent-soft'), token(theme, 'panel')))).toBeGreaterThanOrEqual(4.5)
  })

  it('text on the soft red is accent-text, not the action red', () => {
    for (const f of ['components/ReDialog.tsx', 'components/PracticeBatch.tsx', 'pages/Wizard.tsx'])
      expect(readFileSync(resolve(src, f), 'utf8'), f).not.toMatch(/bg-accent-soft text-accent[' ]|&& 'text-accent'|border-accent text-accent'/)
  })
})
