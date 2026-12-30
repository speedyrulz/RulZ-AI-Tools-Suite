// Regression tests for the second UI audit (30 December 2026): notes that are not thrown away, a queue that says what
// happened, steps that say their state, where the focus goes, and counts of one.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { reTask, practiceTask } from '../src/main/agent/reTasks'
import { focused, miniDom, type MiniNode } from './helpers/miniDom'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), info: vi.fn(), success: vi.fn() }) }))

// Radix needs a real browser. These stand-ins keep what the tests are about, as in the audit of 27 December.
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
vi.mock('@radix-ui/react-dropdown-menu', async () => {
  const { createElement: h, Fragment } = await react()
  const through = ({ children }: any) => h(Fragment, null, children)
  const none = (): null => null
  return { Root: through, Trigger: through, Portal: none, Content: through, Item: through, Separator: none }
})

// The path is a variable so that the Node type check does not pull in the window's files or React.
const load = (file: string): Promise<any> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

const PROJECT = { path: 'C:\\P\\A', name: 'A', lastOpened: 1 }
const task = (id: string, extra: object = {}): object => ({ id, title: `Task ${id}`, startedAt: 1, outcome: 'done', steps: [], files: [], snapshot: { kind: 'copy', id }, ...extra })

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
    'tools:status': () => ({ configured: [], servers: [] })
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
const escape = async (): Promise<void> => {
  await act(() => void focused()!.key('Escape'))
  await settle()
}
const type = async (box: MiniNode, text: string): Promise<void> => {
  await act(() => {
    box.focus()
    box.fill(text)
  })
}
const dialogs = (): string[] => root.querySelectorAll('[role="dialog"]').map((d) => d.querySelector('h2')!.textContent)
const app = async (state: object = {}): Promise<any> => {
  const { useApp } = await load('stores/app.ts')
  useApp.setState({ settings: { ...DEFAULT_SETTINGS }, connection: { status: 'connected', url: 'http://x', models: [{ id: 'm1', loaded: true }] }, ...state })
  return useApp
}
const workspace = async (state: object): Promise<any> => {
  const { useWorkspace } = await load('stores/workspace.ts')
  useWorkspace.setState({ project: PROJECT, tasks: [], running: false, ...state })
  return useWorkspace
}

describe('the notes box (S1, R1)', () => {
  const NAME = 'Things to always remember'
  async function notes(): Promise<{ box: () => MiniNode }> {
    await workspace({ memory: 'Use blue.' })
    const { useState } = await react()
    const { NotesDialog } = await load('components/NotesDialog.tsx')
    const Page = (): unknown => {
      const [open, setOpen] = useState(false)
      return h('div', null, h('button', { onClick: () => setOpen(true) }, 'Open notes'), h(NotesDialog, { open, onOpenChange: setOpen }))
    }
    await mount(h(Page))
    await press('Open notes')
    return { box: () => root.querySelector('textarea')! }
  }

  it.each(['Escape', 'Close', 'Cancel'])('asks before %s throws typed notes away, and keeps them', async (way) => {
    const n = await notes()
    await type(n.box(), 'Use blue.\nBig text.')
    if (way === 'Escape') await escape()
    else await press(way)
    expect(dialogs()).toEqual([NAME, 'Discard your changes?'])
    expect(focused()).toBe(root.named('Keep editing'))
    await press('Keep editing')
    expect(dialogs()).toEqual([NAME])
    expect((n.box() as any).value).toBe('Use blue.\nBig text.')
    expect(focused()).toBe(n.box())
  })

  it('Esc in the question goes back to the notes', async () => {
    const n = await notes()
    await type(n.box(), 'Other')
    await escape()
    await escape()
    expect(dialogs()).toEqual([NAME])
    expect(focused()).toBe(n.box())
  })

  it('Discard closes without saving, and the focus goes back to what opened the notes', async () => {
    const n = await notes()
    await type(n.box(), 'Other')
    await press('Cancel')
    await press('Discard')
    expect(dialogs()).toEqual([])
    expect(focused()).toBe(root.named('Open notes'))
    expect(calls.filter((c) => c[0] === 'project:setMemory')).toEqual([])
  })

  it('closes at once when nothing changed', async () => {
    await notes()
    await press('Close')
    expect(dialogs()).toEqual([])
  })
})

describe('the queue (S4, S8)', () => {
  const item = (id: string, status: string, extra: object = {}): object => ({ id, text: `Request ${id}`, status, ...extra })
  async function queue(items: object[]): Promise<any> {
    await app()
    await workspace({})
    const { useQueue } = await load('stores/queue.ts')
    useQueue.setState({ queue: { projectPath: PROJECT.path, items, state: 'idle' } })
    const { QueuePanel } = await load('components/QueuePanel.tsx')
    await mount(h(QueuePanel))
    return useQueue
  }
  const row = (id: string): MiniNode => root.querySelectorAll('li').find((li) => li.textContent.includes(`Request ${id}`))!

  it('says in the row what became of a request, and why', async () => {
    await queue([item('a', 'failed', { note: 'The model stopped.' }), item('b', 'done'), item('c', 'stopped'), item('d', 'waiting')])
    // The tooltip stand-in draws its text into the page, so only what is in the row itself counts.
    const shown = (id: string): string => row(id).querySelectorAll('[data-testid="queue-status"]').map((n) => n.textContent).join('')
    expect(shown('a')).toBe('Failed. The model stopped.')
    expect(shown('b')).toBe('Done')
    expect(shown('c')).toBe('Stopped')
    expect(shown('d')).toBe('')
  })

  it('keeps the focus on the moved row when the pressed arrow can no longer be pressed', async () => {
    const two = [item('a', 'waiting'), item('b', 'waiting')]
    handlers['queue:move'] = () => ({ projectPath: PROJECT.path, items: [...two].reverse(), state: 'idle' })
    await queue(two)
    const arrow = (id: string, label: string): MiniNode => row(id).querySelector(`[aria-label="${label}"]`)!
    await act(() => {
      arrow('a', 'Move down').focus()
      arrow('a', 'Move down').click()
    })
    await settle()
    expect(focused()).toBe(arrow('a', 'Move up'))
  })

  it('moves to the request that took the place of a removed one', async () => {
    const three = [item('a', 'waiting'), item('b', 'waiting'), item('c', 'waiting')]
    // New objects, as the real answer brings.
    handlers['queue:remove'] = () => ({ projectPath: PROJECT.path, items: three.slice(1).map((i) => ({ ...i })), state: 'idle' })
    await queue(three)
    const bin = (id: string): MiniNode => row(id).querySelector('[aria-label="Remove from the queue"]')!
    await act(() => {
      bin('a').focus()
      bin('a').click()
    })
    await settle()
    expect(focused()).toBe(bin('b'))
  })

  it('leaves the focus alone when the owner went on while the answer was on its way', async () => {
    const three = [item('a', 'waiting'), item('b', 'waiting'), item('c', 'waiting')]
    let answer = (): void => undefined
    handlers['queue:remove'] = () => new Promise((r) => { answer = () => r({ projectPath: PROJECT.path, items: three.slice(1), state: 'idle' }) })
    await queue(three)
    await act(() => row('a').querySelector('[aria-label="Remove from the queue"]')!.click())
    const elsewhere = row('c').querySelector('[aria-label="Move up"]')!
    await act(() => elsewhere.focus())
    await act(() => answer())
    await settle()
    expect(row('a')).toBeUndefined()
    expect(focused()).toBe(elsewhere)
  })
})

describe('the step list (S6)', () => {
  const step = (id: string, title: string, status: string): object => ({ id, taskId: 't', title, status, tool: 'x' })

  it('each row says its state, and the arrow is only a picture', async () => {
    await workspace({ tasks: [task('t', { steps: [step('1', 'Read', 'done'), step('2', 'Write', 'running'), step('3', 'Delete', 'refused')] })] })
    const { SidePanel } = await load('components/SidePanel.tsx')
    await mount(h(SidePanel))
    const rows = root.querySelectorAll('button[aria-expanded]')
    expect(rows.map((r) => r.querySelector('.sr-only')?.textContent)).toEqual(['Done: ', 'Working on this: ', undefined])
    // A refused step says so in the line under its title, so not twice.
    expect(rows[2]!.textContent).toContain('Not allowed')
    expect(root.querySelector('[aria-label="Show details"]')).toBeNull()
  })

  it('the approval box says whether its details are open', async () => {
    await workspace({ prompt: { id: 'p', kind: 'approval', action: 'Run a command', why: 'x', detail: 'npm i' } })
    const { ApprovalDialog } = await load('components/ApprovalDialog.tsx')
    await mount(h(ApprovalDialog))
    const button = root.querySelectorAll('button').find((b) => b.textContent.includes('Show details'))!
    expect(button.getAttribute('aria-expanded')).toBe('false')
  })
})

describe('the focus in the workspace (S7)', () => {
  async function page(state: object): Promise<void> {
    // What the edit box asks of a text field, which the small DOM does not have.
    Object.assign(Object.getPrototypeOf(root), { value: '', setSelectionRange: () => undefined })
    await app()
    await workspace({ timeline: [], notes: [], run: null, context: null, undos: [], prompt: null, memory: '', ...state })
    const { Workspace } = await load('pages/Workspace.tsx')
    await mount(h(Workspace))
    await settle()
  }

  it('goes back to the pencil after Esc in "Edit your request"', async () => {
    await page({ tasks: [task('t')], timeline: [{ id: 'u', kind: 'user', taskId: 't', text: 'Make it blue', at: 1 }] })
    await press('Edit and run again')
    expect(focused()?.getAttribute('aria-label')).toBe('Edit your request')
    await escape()
    expect(focused()?.getAttribute('aria-label')).toBe('Edit and run again')
  })

  it('moves to the model picker after "Get help from another model"', async () => {
    await page({ running: true, prompt: { id: 'p', kind: 'stuck', reason: 'errors', message: 'Stuck.', others: [{ id: 'm', label: 'devstral', where: 'local' }] } })
    await press('Get help from another model')
    expect(focused()?.nodeName).toBe('SELECT')
  })
})

describe('the projects list (S10)', () => {
  const project = (name: string): object => ({ name, path: `C:\\P\\${name}`, lastOpened: 1 })

  it('keeps the focus in the list after "Remove from this list", then gives it to the name field', async () => {
    let list = [project('One'), project('Two')]
    handlers['projects:recent'] = () => list
    handlers['projects:forget'] = (path: string) => (list = list.filter((p: any) => p.path !== path))
    await app()
    const { Home } = await load('pages/Home.tsx')
    await mount(h(Home))
    await settle()
    const remove = async (): Promise<void> => press('Remove from this list (the folder is kept)')
    await remove()
    expect(focused()?.textContent).toContain('Two')
    await remove()
    expect(focused()?.getAttribute('placeholder')).toContain('Project name')
  })

  it('does not take the focus from a field the owner went to meanwhile', async () => {
    let answer = (): void => undefined
    handlers['projects:recent'] = () => [project('One'), project('Two')]
    handlers['projects:forget'] = () => new Promise((r) => { answer = () => r([project('Two')]) })
    await app()
    const { Home } = await load('pages/Home.tsx')
    await mount(h(Home))
    await settle()
    await press('Remove from this list (the folder is kept)')
    const name = root.querySelectorAll('input').find((i) => i.getAttribute('placeholder')?.includes('Project name'))!
    await act(() => name.focus())
    await act(() => answer())
    await settle()
    expect(focused()).toBe(name)
  })
})

describe('counts of one (S11)', () => {
  it('one tool', async () => {
    handlers['tools:status'] = () => ({ configured: ['rea'], servers: [{ name: 'rea', state: 'connected', tools: 1, log: [] }] })
    handlers['remote:status'] = () => ({ enabled: false, state: 'off', addresses: [], clients: [] })
    handlers['settings:builtInPrompt'] = () => ''
    await app({ settingsOpen: true })
    const { SettingsDialog } = await load('components/SettingsDialog.tsx')
    await mount(h(SettingsDialog))
    await settle()
    expect(root.querySelector('[data-testid="tool-server"]')?.textContent).toContain('running, 1 tool')
    expect(root.textContent).not.toContain('1 tools')
  })

  it('one practice task', async () => {
    handlers['batch:state'] = () => ({ runs: [], activeId: null, stopping: null })
    const { PracticePanel } = await load('components/PracticeBatch.tsx')
    const data = { practice: { kitDir: 'C:/k', tasks: [{ id: 'a', family: 'fam', tier: 't1', solved: 0, attempts: 0, prompt: 'p', binary: 'b' }] }, sessions: [], recording: false }
    await mount(h(PracticePanel, { data, record: false, busy: false, family: '', onFamily: () => undefined, onStartTask: () => undefined, onReload: () => undefined, open: true }))
    await settle()
    expect(root.textContent).toContain('1 task')
    expect(root.textContent).not.toContain('1 tasks')
  })
})

describe('removing a practice run (S9)', () => {
  it('says what is deleted, starts on Keep, and returns to the row', async () => {
    const identity = { model: 'm', settings: '', kitVersion: '1', fingerprint: 'f' }
    const state = { runs: [{ id: 'r', createdAt: 1, status: 'done', identity, items: [] }], activeId: null, stopping: null, kitVersion: '1' }
    handlers['coding:state'] = () => state
    handlers['coding:kit'] = () => ({ version: '1', tasks: [] })
    await app({ codingOpen: true })
    const { CodingPracticeDialog } = await load('components/CodingPractice.tsx')
    await mount(h(CodingPracticeDialog, { open: true, onOpenChange: () => undefined }))
    await settle()
    await press('Remove run and its folders')
    expect(root.textContent).toContain('Remove this run and its folders?')
    expect(focused()).toBe(root.named('Keep'))
    await press('Keep')
    expect(focused()?.getAttribute('aria-label')).toBe('Remove run and its folders')
  })
})

describe('the model button (S3)', () => {
  it('always names the model in its tooltip', async () => {
    await app()
    await workspace({ timeline: [], notes: [], run: null, context: null, undos: [], prompt: null, memory: '' })
    const { Workspace } = await load('pages/Workspace.tsx')
    await mount(h(Workspace))
    expect(root.querySelector('[aria-label="Change the AI model"]')?.getAttribute('title')).toBe('m1 (Ready)')
  })
})

describe('no emoji in the conversation (S12, R2)', () => {
  it('reverse engineering and practice messages start with their words', () => {
    const client = { target: 'C:/x/app.exe', goal: 'Find it', record: false }
    const shown = [
      reTask({ kind: 'analyse', ...client } as any, 'C:/p').shown,
      reTask({ kind: 'clone', scope: 'full', details: '', language: '', ...client } as any, 'C:/p').shown,
      practiceTask({ target: 'a', prompt: 'p', family: 'xor', tier: 'easy' }, 'xor-1', false).shown
    ]
    for (const text of shown) expect(text).toMatch(/^[A-Z]/)
  })
})
