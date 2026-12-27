/// <reference lib="dom" />
// Fixes from the look and keyboard audit of 2026-12-27: rows that only a mouse could open, keys that act behind or inside a
// dialog by accident, deletes without a question, unsaved text that was dropped, and controls without a name.
import { readFileSync } from 'node:fs'
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING, DEFAULT_SETTINGS } from '@shared/defaults'
import type { McpServerStatus } from '@shared/types'
import { focused, miniDom, type MiniNode } from './helpers/miniDom'

type Props = Record<string, any>
const h = vi.hoisted(() => ({ roots: [] as Record<string, any>[], content: [] as Record<string, any>[], calls: [] as [string, ...unknown[]][], answers: {} as Record<string, (...args: any[]) => unknown>, events: {} as Record<string, (payload: any) => void> }))

// The small DOM of these tests has no layout and no portals, so the Radix parts are drawn in place. What a dialog's content
// gets is kept, for its focus.
const plain = (tag: string) => ({ children, ...p }: Props): ReactNode => createElement(tag, p.className ? { className: p.className } : {}, children)
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({
  Root: (p: Props) => {
    if (p.open) h.roots.push(p)
    return p.open ? createElement(Fragment, null, p.children) : null
  },
  Portal: passed,
  Overlay: () => null,
  Content: (p: Props) => {
    h.content.push(p)
    return createElement('section', { role: 'dialog' }, p.children)
  },
  Title: plain('h2'),
  Description: plain('p'),
  Close: () => null
}))
vi.mock('@radix-ui/react-tooltip', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Provider: passed }))
vi.mock('@radix-ui/react-dropdown-menu', () => ({ Root: passed, Trigger: passed, Portal: () => null, Content: () => null, Item: () => null, Separator: () => null }))
vi.mock('@radix-ui/react-collapsible', () => ({ Root: plain('div'), Trigger: plain('div'), Content: plain('div') }))
vi.mock('@radix-ui/react-switch', () => ({ Root: ({ children: _c, checked, onCheckedChange: _o, ...p }: Props) => createElement('button', { ...p, role: 'switch', 'aria-checked': checked }), Thumb: () => null }))
vi.mock('@radix-ui/react-slider', () => ({ Root: () => null, Track: () => null, Range: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), message: vi.fn(), warning: vi.fn() }) }))

const keyHandlers: ((e: unknown) => void)[] = []
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  setTimeout,
  clearTimeout,
  addEventListener: (type: string, fn: (e: unknown) => void) => void (type === 'keydown' && keyHandlers.push(fn)),
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      h.calls.push([channel, ...args])
      return h.answers[channel]?.(...args) ?? null
    },
    on: (channel: string, fn: (payload: any) => void) => ((h.events[channel] = fn), () => undefined)
  }
})

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const R = '../src/renderer/src/'
const load = async <T = Record<string, ComponentType<any>>,>(path: string): Promise<T> => (await import(/* @vite-ignore */ R + path)) as T
const source = (path: string): string => readFileSync(new URL(`../src/${path}`, import.meta.url), 'utf8')

let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
const props = (n: MiniNode): Props => (n as unknown as Props)[Object.keys(n).find((k) => k.startsWith('__reactProps$'))!] ?? {}
/** A click as the page gets it: the element first, then everything it is in. */
const press = (n: MiniNode): Promise<void> =>
  act(async () => {
    let stopped = false
    const e = { preventDefault: () => undefined, stopPropagation: () => (stopped = true) }
    for (let at: MiniNode | null = n; at && at !== box && !stopped; at = at.parentNode) props(at).onClick?.(e)
  })
const type = (n: MiniNode, value: string): Promise<void> => act(async () => props(n).onChange({ target: { value } }))
const byTag = (tag: string): MiniNode[] => box.all((n) => n.nodeName === tag.toUpperCase())
const starting = (text: string): MiniNode | undefined => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trimStart().startsWith(text))[0]
const dialogs = (): MiniNode[] => box.all((n) => n.getAttribute('role') === 'dialog')
const called = (channel: string): unknown[][] => h.calls.filter((c) => c[0] === channel).map((c) => c.slice(1))

beforeEach(async () => {
  vi.resetModules()
  h.content.length = 0
  h.roots.length = 0
  h.calls.length = 0
  h.answers = {}
  keyHandlers.length = 0
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

const chatStore = async () => (await import('../src/renderer/src/stores/chat')).useChat

/** The chat's settings panel, with a preset chosen and a JSON schema on. */
const showPanel = async (): Promise<void> => {
  const useChat = await chatStore()
  useChat.setState({ presets: [{ id: 'p', name: 'Poet', systemPrompt: '', sampling: DEFAULT_SAMPLING }], current: { id: 'c', messages: [], sampling: { ...DEFAULT_SAMPLING, jsonSchema: '{}' }, presetId: 'p', systemPrompt: '', modelId: null } } as never)
  await show(createElement((await load('components/chat/InferencePanel.tsx')).InferencePanel))
}

describe('rows the keyboard can open', () => {
  it('opens a saved chat with a button, once, and marks the open one', async () => {
    const useChat = await chatStore()
    const open = vi.fn(async () => undefined)
    const row = (id: string) => ({ id, title: `Title ${id}`, folder: null, pinned: false, updatedAt: 1, messageCount: 2, modelId: null })
    useChat.setState({ summaries: [row('a'), row('b')], current: { id: 'b', messages: [] }, open } as never)
    await show(createElement((await load('components/chat/ConversationList.tsx')).ConversationList))
    const a = starting('Title a')!
    expect(a).toBeDefined()
    expect(a.getAttribute('aria-current')).toBe(null)
    expect(starting('Title b')!.getAttribute('aria-current')).toBe('true')
    await press(a)
    expect(open.mock.calls).toEqual([['a']])
    // Its menu button is beside it, not in it, and shows when it has the focus or its menu is open.
    const menus = box.all((n) => n.getAttribute('aria-label') === 'Chat options')
    expect(menus).toHaveLength(2)
    expect(a.contains(menus[0])).toBe(false)
    expect(props(menus[0]).className).toContain('focus-visible:opacity-100')
    expect(props(menus[0]).className).toContain('data-[state=open]:opacity-100')
  })

  it('selects another file of a repo in Discover, so that it can be downloaded', async () => {
    const { useDiscover } = await import('../src/renderer/src/stores/discover')
    const choice = (id: string) => ({ id, label: id, folder: '', files: [{ path: `${id}.gguf` }], sizeBytes: 10, complete: true, missing: [], onDisk: false, suggestedExtras: [] })
    useDiscover.setState({ selected: { id: 'x/y' }, files: { repo: 'x/y', revision: 'r', choices: [choice('Q4'), choice('Q8')], extras: [] } } as never)
    await show(createElement((await load('components/discover/RepoDetail.tsx')).RepoDetail))
    expect(starting('Q4')!.getAttribute('aria-expanded')).toBe('true')
    expect(starting('Q8')!.getAttribute('aria-expanded')).toBe('false')
    await press(starting('Q8')!)
    expect(starting('Q4')!.getAttribute('aria-expanded')).toBe('false')
    expect(starting('Q8')!.getAttribute('aria-expanded')).toBe('true')
    // No button in a button.
    expect(starting('Q8')!.all((n) => n.nodeName === 'BUTTON')).toEqual([])
  })
})

describe('keys and dialogs', () => {
  it('asks about a tool with the focus on the dialog, so a key typed for the chat box decides nothing', async () => {
    const useChat = await chatStore()
    const resolve = vi.fn()
    useChat.setState({ toolApproval: { call: { id: 'c', name: 'x__run', arguments: '{}', status: 'pending' }, resolve } } as never)
    await show(createElement((await load('components/chat/ToolCalls.tsx')).ToolApprovalDialog))
    expect(byTag('button').map((b) => b.textContent)).toEqual(['Deny', 'Always allow this tool', 'Allow once'])
    expect(focused()).toBe(null)
    const content = { focus: vi.fn() }
    const event = { preventDefault: vi.fn(), currentTarget: content }
    h.content.at(-1)!.onOpenAutoFocus(event)
    expect(event.preventDefault).toHaveBeenCalled()
    expect(content.focus).toHaveBeenCalled()
    expect(resolve).not.toHaveBeenCalled()
  })

  it('puts the focus back on the dialog when the next tool question takes the place of the last', async () => {
    const useChat = await chatStore()
    const ask = (id: string) => ({ toolApproval: { call: { id, name: 'x__run', arguments: '{}', status: 'pending' }, resolve: vi.fn() } }) as never
    useChat.setState(ask('a'))
    await show(createElement((await load('components/chat/ToolCalls.tsx')).ToolApprovalDialog))
    const focus = vi.fn()
    h.content.at(-1)!.ref.current = { focus }
    await act(async () => useChat.setState(ask('b')))
    expect(focus).toHaveBeenCalledTimes(1)
  })

  it('give the focus back to what had it when a dialog closes, unless something else took it', async () => {
    const { Dialog } = await load('components/ui.tsx')
    const ui = (open: boolean): ReactNode =>
      createElement(Fragment, null, createElement('button', null, 'Opener'), createElement('button', null, 'Other'), createElement(Dialog, { open, onOpenChange: () => undefined, title: 'T' }, createElement('input', { autoFocus: true })))
    await show(ui(false))
    const opener = box.button('Opener')!
    Object.assign(opener, { isConnected: true })
    const close = async (): Promise<void> => {
      const { onCloseAutoFocus } = h.content.at(-1)!
      await show(ui(false))
      onCloseAutoFocus({ preventDefault: () => undefined })
    }
    opener.focus()
    await show(ui(true))
    expect(focused()?.nodeName).toBe('INPUT')
    await close()
    expect(focused()).toBe(opener)
    await show(ui(true))
    const { onCloseAutoFocus } = h.content.at(-1)!
    await show(ui(false))
    box.button('Other')!.focus()
    onCloseAutoFocus({ preventDefault: () => undefined })
    expect(focused()).toBe(box.button('Other'))
  })

  describe('shortcuts', () => {
    const setup = async (openDialog: boolean) => {
      const { useApp } = await import('../src/renderer/src/stores/app')
      const { useModels } = await import('../src/renderer/src/stores/models')
      const useChat = await chatStore()
      const { useShortcuts } = await import('../src/renderer/src/hooks/useShortcuts')
      const unloadAll = vi.fn(async () => undefined)
      const newChat = vi.fn(async () => undefined)
      const updateSettings = vi.fn(async () => undefined)
      useModels.setState({ unloadAll } as never)
      useChat.setState({ newChat } as never)
      useApp.setState({ page: 'adventure', pickerOpen: false, updateSettings } as never)
      await show(createElement(() => (useShortcuts(), null)))
      vi.stubGlobal('HTMLElement', class {})
      ;(document as unknown as Props).querySelector = (q: string) => (openDialog && q.includes('[role="dialog"]') ? {} : null)
      const key = async (k: string): Promise<boolean> => {
        const preventDefault = vi.fn()
        await act(async () => keyHandlers.at(-1)!({ key: k, ctrlKey: true, altKey: false, shiftKey: false, preventDefault }))
        return preventDefault.mock.calls.length > 0
      }
      return { key, unloadAll, newChat, updateSettings, useApp }
    }

    it('do nothing behind an open dialog', async () => {
      const { key, unloadAll, newChat, updateSettings, useApp } = await setup(true)
      for (const k of ['2', 'n', 'e', 'b', 'l']) expect(await key(k)).toBe(true)
      // Copy and paste still reach the dialog's fields.
      expect(await key('c')).toBe(false)
      expect(useApp.getState()).toMatchObject({ page: 'adventure', pickerOpen: false })
      for (const fn of [unloadAll, newChat, updateSettings]) expect(fn).not.toHaveBeenCalled()
    })

    it('still close the model picker with Ctrl+L', async () => {
      const { key, useApp } = await setup(true)
      useApp.setState({ pickerOpen: true })
      await key('l')
      expect(useApp.getState().pickerOpen).toBe(false)
    })

    it('work with no dialog open', async () => {
      const { key, unloadAll, useApp } = await setup(false)
      await key('2')
      await key('e')
      expect(useApp.getState().page).toBe('models')
      expect(unloadAll).toHaveBeenCalledTimes(1)
    })
  })

  it('shows the actions of a message when one of them has the focus', () => {
    const wrappers = source('renderer/src/components/chat/MessageItem.tsx').split('\n').filter((l) => l.includes('opacity-0'))
    expect(wrappers).toHaveLength(2)
    for (const w of wrappers) expect(w).toContain(' focus-within:opacity-100')
  })
})

describe('deletes ask first', () => {
  it('asks before the recorded data of a reverse engineering session goes, and says if the chat stays', async () => {
    const useChat = await chatStore()
    const trace = (id: string, api?: object) => ({ conversationId: id, updatedAt: 1, responses: 1, toolRounds: 1, bytes: 1, trimmed: false, models: [], ...(api ? { api } : {}) })
    h.answers['re:traces'] = () => [trace('mine'), trace('api-1', { title: 'Outside', goal: '', target: 'a.exe', outcome: 'unrated', client: 'Agent' })]
    useChat.setState({ summaries: [{ id: 'mine', title: 'My chat', folder: null, pinned: false, updatedAt: 1, messageCount: 2, modelId: null, reOutcome: 'unrated' }] } as never)
    await show(createElement((await load('pages/ReversePage.tsx')).ReversePage))
    await press(box.button('Delete recorded data (keeps the chat)')!)
    expect(called('re:deleteTrace')).toEqual([])
    expect(dialogs()[0].textContent).toContain('My chat')
    expect(dialogs()[0].textContent).toContain('The chat stays')
    await press(dialogs()[0].button('Cancel')!)
    expect(dialogs()).toEqual([])
    expect(called('re:deleteTrace')).toEqual([])
    await press(box.button('Delete this session and its recorded data')!)
    expect(dialogs()[0].textContent).toContain('Outside')
    expect(dialogs()[0].textContent).not.toContain('The chat stays')
    await press(dialogs()[0].button('Delete')!)
    expect(called('re:deleteTrace')).toEqual([['api-1']])
    expect(dialogs()).toEqual([])
  })

  it('sends that data to the Recycle Bin', () => {
    expect(source('main/index.ts')).toContain("handle('re:deleteTrace', (id) => traces.delete(id, (dir) => shell.trashItem(dir)))")
  })

  it('asks before a preset goes', async () => {
    await showPanel()
    h.answers['presets:delete'] = () => []
    await press(box.button('Delete preset')!)
    expect(called('presets:delete')).toEqual([])
    expect(dialogs()[0].textContent).toContain('Poet')
    await press(dialogs()[0].button('Delete')!)
    expect(called('presets:delete')).toEqual([['p']])
    expect(dialogs()).toEqual([])
  })

  it('asks before one of your prompts for the writing benchmark goes', async () => {
    const { useWbench } = await import('../src/renderer/src/stores/wbench')
    const savePrompts = vi.fn(async () => true)
    useWbench.setState({ prompts: [{ id: 'u', title: 'Storm', text: 'A storm.' }], savePrompts } as never)
    await show(createElement((await load('components/wbench/SetupForm.tsx')).SetupForm, { onCancel: () => undefined }))
    await press(box.button('Delete Storm')!)
    expect(savePrompts).not.toHaveBeenCalled()
    expect(dialogs()[0].textContent).toContain('Storm')
    await press(dialogs()[0].button('Delete')!)
    expect(savePrompts.mock.calls).toEqual([[[]]])
    expect(dialogs()).toEqual([])
  })
})

describe('the prompt library', () => {
  const prompt = (id: string) => ({ id, title: `Prompt ${id}`, text: `Text ${id}`, uses: 0, createdAt: 1, updatedAt: 1 })
  const open = async () => {
    const { usePrompts } = await import('../src/renderer/src/stores/prompts')
    usePrompts.setState({ list: [prompt('a'), prompt('b')], loaded: true, library: { open: true, draft: null } })
    await show(createElement((await load('components/chat/PromptLibrary.tsx')).PromptLibraryDialog))
    return { usePrompts, text: () => String(props(byTag('textarea')[0]).value) }
  }
  const confirm = (): MiniNode | undefined => dialogs().find((d) => d.textContent.startsWith('Discard your changes?'))

  it('asks before changed text is dropped for another prompt, a new one or on closing', async () => {
    const { usePrompts, text } = await open()
    // Nothing changed: no question.
    await press(starting('Prompt b')!)
    expect(text()).toBe('Text b')
    await type(byTag('textarea')[0], 'My long text')
    const leave: (() => Promise<void>)[] = [
      () => press(starting('Prompt a')!),
      () => press(starting('New prompt')!),
      () => press(starting('Close')!),
      // What Esc, the close button and a click outside do.
      () => act(async () => h.roots.at(-1)!.onOpenChange(false))
    ]
    for (const go of leave) {
      await go()
      expect(confirm()).toBeDefined()
      await press(confirm()!.button('Cancel')!)
      expect(confirm()).toBeUndefined()
      expect(text()).toBe('My long text')
      expect(usePrompts.getState().library.open).toBe(true)
    }
    await press(starting('Prompt a')!)
    await press(confirm()!.button('Discard')!)
    expect(text()).toBe('Text a')
    await press(starting('Close')!)
    expect(usePrompts.getState().library.open).toBe(false)
  })

  it('asks before a prompt is deleted', async () => {
    const { text } = await open()
    h.answers['prompts:delete'] = () => [prompt('b')]
    await press(starting('Delete')!)
    expect(called('prompts:delete')).toEqual([])
    const ask = dialogs().at(-1)!
    expect(ask.textContent).toContain('Prompt a')
    await press(ask.button('Delete')!)
    expect(called('prompts:delete')).toEqual([['a']])
    expect(text()).toBe('Text b')
  })

  it('keeps the changed text when the prompt could not be deleted', async () => {
    const { text } = await open()
    await type(byTag('textarea')[0], 'My long text')
    h.answers['prompts:delete'] = () => {
      throw new Error('disk full')
    }
    await press(starting('Delete')!)
    await press(dialogs().at(-1)!.button('Delete')!)
    expect(called('prompts:delete')).toEqual([['a']])
    expect(text()).toBe('My long text')
  })
})

describe('the MCP page', () => {
  const page = async () => {
    const { useMcp } = await import('../src/renderer/src/stores/mcp')
    const config = (text: string) => ({ path: 'C:\\mcp.json', text, error: null, readFailed: false })
    useMcp.setState({ config: config('{}'), servers: [{ name: 'fs', state: 'connected', transport: 'stdio', log: [], error: null, tools: [{ name: 'read', qualifiedName: 'fs__read', server: 'fs', description: 'Reads.' }] }] as unknown as McpServerStatus[] } as never)
    const McpPage = (await load('pages/McpPage.tsx')).McpPage
    await show(createElement(McpPage))
    const editor = (): MiniNode => byTag('textarea')[0]
    return { useMcp, config, McpPage, editor, text: () => String(props(editor()).value) }
  }

  it('keeps unsaved text of mcp.json when you go to another page and back', async () => {
    const { useMcp, config, McpPage, editor, text } = await page()
    await type(editor(), '{ "mine": 1 }')
    await show(null)
    await show(createElement(McpPage))
    expect(text()).toBe('{ "mine": 1 }')
    expect(box.textContent).toContain('Unsaved')
    // The file read again does not replace it; Revert shows the file.
    await act(async () => useMcp.setState({ config: config('{ "file": 1 }') } as never))
    expect(text()).toBe('{ "mine": 1 }')
    await press(box.button('Revert')!)
    expect(text()).toBe('{ "file": 1 }')
    expect(box.textContent).not.toContain('Unsaved')
    // With nothing unsaved the editor follows the file.
    await act(async () => useMcp.setState({ config: config('{ "newer": 1 }') } as never))
    expect(text()).toBe('{ "newer": 1 }')
  })

  it('takes a saved text as the file and keeps what was typed after it', async () => {
    const { useMcp, config } = await page()
    h.answers['mcp:status'] = () => []
    h.answers['mcp:getConfig'] = () => config('{}')
    await act(async () => useMcp.getState().init())
    useMcp.getState().setDraft('{ "mine": 1 }')
    await act(async () => h.events['mcp:config'](config('{ "other": 1 }')))
    expect(useMcp.getState().draft).toBe('{ "mine": 1 }')
    await act(async () => h.events['mcp:config'](config('{ "mine": 1 }')))
    expect(useMcp.getState().draft).toBe(null)
    expect(box.textContent).not.toContain('Unsaved')
  })

  it('names the editor and each tool switch, and shows when the editor has the focus', async () => {
    const { editor } = await page()
    expect(editor().getAttribute('aria-label')).toBe('mcp.json')
    expect(props(editor()).className).toContain('focus-visible:ring-')
    expect(box.button('Use read')).toBeDefined()
  })
})

describe('names and colours', () => {
  it('names a text box by the label of its field', async () => {
    const { Field, Textarea } = await load('components/ui.tsx')
    await show(createElement(Field, { label: 'Premise', hint: 'Short' }, createElement(Textarea)))
    const box1 = byTag('textarea')[0]
    const text = (id: string | null): string | undefined => box.all((n) => !!id && n.getAttribute('id') === id)[0]?.textContent
    expect(text(box1.getAttribute('aria-labelledby'))).toBe('Premise')
    expect(text(box1.getAttribute('aria-describedby'))).toBe('Short')
    await show(createElement(Field, { label: 'Premise' }, createElement(Textarea, { 'aria-label': 'Own name' })))
    expect(byTag('textarea')[0].getAttribute('aria-labelledby')).toBe(null)
  })

  it('names the two boxes of the chat settings that sit under a section title', async () => {
    await showPanel()
    expect(byTag('textarea').map((t) => t.getAttribute('aria-label'))).toEqual(expect.arrayContaining(['System prompt', 'JSON schema']))
  })

  it('names the folder buttons and tells which choice is on without colour', async () => {
    h.answers['re:traces'] = () => []
    await show(createElement((await load('pages/ReversePage.tsx')).ReversePage))
    expect(box.button('Choose the skills folder')).toBeDefined()
    expect(box.button('Choose the training kit folder')).toBeDefined()
    expect(box.button('Analyse')!.getAttribute('aria-pressed')).toBe('true')
    expect(box.button('Clone')!.getAttribute('aria-pressed')).toBe('false')
    expect(starting('All (')!.getAttribute('aria-pressed')).toBe('true')
    // One goal is chosen at the start.
    const goals = byTag('button').filter((b) => b.getAttribute('aria-pressed') === 'true')
    expect(goals).toHaveLength(3)
  })

  it('does not write text in the fill red', () => {
    for (const f of ['pages/ReversePage.tsx', 'components/chat/ConversationList.tsx', 'components/chat/InferencePanel.tsx', 'components/chat/ChatView.tsx'])
      expect(source(`renderer/src/${f}`), f).not.toMatch(/text-accent(?!-)/)
    // The RE tag of an open chat is on the hover colour, where the red tint would leave 4.1:1 in the light theme.
    expect(source('renderer/src/components/chat/ConversationList.tsx')).not.toMatch(/bg-accent-soft text-accent-text/)
    expect(source('renderer/src/components/chat/ToolCalls.tsx')).toContain("text: 'Running', cls: 'text-accent-text'")
  })
})
