/// <reference lib="dom" />
// The second half of the same audit (S24 to S46, R1 to R3): focus after menus, dialogs and inline editors, questions before
// typed text is lost, names for screen readers, small text, and messages a writer can act on.
import { mkdtempSync, readFileSync, renameSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { act, cloneElement, createElement, Fragment, type ComponentType, type ReactElement, type ReactNode, type Ref } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { focused, miniDom, MiniNode } from './helpers/miniDom'

type Props = Record<string, any>
const h = vi.hoisted(() => ({
  dialogs: [] as Record<string, any>[],
  content: [] as Record<string, any>[],
  menus: [] as Record<string, any>[],
  calls: [] as [string, ...unknown[]][],
  answers: {} as Record<string, (...args: any[]) => unknown>
}))

// The small DOM of these tests has no layout and no portals, so the Radix parts are drawn in place.
const plain = (tag: string) => ({ children, ...p }: Props): ReactNode => createElement(tag, p.className ? { className: p.className } : {}, children)
const passed = ({ children }: Props): ReactNode => createElement(Fragment, null, children)
vi.mock('@radix-ui/react-dialog', () => ({
  Root: (p: Props) => {
    if (!p.open) return null
    h.dialogs.push(p)
    return createElement(Fragment, null, p.children)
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
vi.mock('@radix-ui/react-dropdown-menu', () => ({
  Root: passed,
  // As the real one: a ref on the trigger reaches the button.
  Trigger: ({ children, ref }: Props) => cloneElement(children as ReactElement<{ ref?: Ref<unknown> }>, ref ? { ref: ref as Ref<unknown> } : {}),
  Portal: passed,
  Content: (p: Props) => {
    h.menus.push(p)
    return createElement('menu', null, p.children)
  },
  Item: ({ children, onSelect, disabled }: Props) => createElement('button', { role: 'menuitem', disabled, onClick: onSelect }, children),
  Separator: () => null
}))
vi.mock('@radix-ui/react-collapsible', () => ({ Root: plain('div'), Trigger: plain('div'), Content: plain('div') }))
vi.mock('@radix-ui/react-switch', () => ({ Root: ({ children: _c, checked, onCheckedChange: _o, ...p }: Props) => createElement('button', { ...p, role: 'switch', 'aria-checked': checked }), Thumb: () => null }))
vi.mock('@radix-ui/react-slider', () => ({ Root: () => null, Track: () => null, Range: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), message: vi.fn(), warning: vi.fn() }) }))

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  setTimeout,
  clearTimeout,
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      h.calls.push([channel, ...args])
      return h.answers[channel]?.(...args) ?? null
    },
    on: () => () => undefined
  }
})

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const R = '../src/renderer/src/'
const load = async <T = Record<string, ComponentType<any>>,>(path: string): Promise<T> => (await import(/* @vite-ignore */ R + path)) as T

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
const button = (text: string): MiniNode | undefined => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === text)[0]
const named = (label: string): MiniNode | undefined => box.all((n) => n.getAttribute('aria-label') === label)[0]

beforeEach(async () => {
  vi.resetModules()
  h.dialogs.length = 0
  h.content.length = 0
  h.menus.length = 0
  h.calls.length = 0
  h.answers = { 'voice:status': () => ({ download: null }), 'dataset:list': () => [], 'bench:list': () => [], 'bench:builds': () => [], 'engine:builds': () => [], 'adventure:starters': () => [], 'adventure:models': () => [], 'novel:listProjects': () => [] }
  box = miniDom()
  Object.assign(MiniNode.prototype, { scrollIntoView: () => undefined })
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

/** The theme colours of styles.css, for contrast that no test without a layout can measure on screen. */
const tokens = (selector: ':root' | '.dark'): Record<string, string> => {
  const css = readFileSync(new URL('../src/renderer/src/styles.css', import.meta.url), 'utf8')
  const block = new RegExp(`^${selector.replace('.', '\\.')} \\{([\\s\\S]*?)^\\}`, 'm').exec(css)![1]
  return Object.fromEntries([...block.matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/g)].map((m) => [m[1], m[2]]))
}
const rgb = (hex: string): number[] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
const lum = (c: number[]): number => {
  const [r, g, b] = c.map((v) => (v / 255 <= 0.03928 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
const ratio = (a: number[], b: number[]): number => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05)

/** Puts the pressed item's menu away, as Radix does after a choice. */
const closeMenuOf = async (item: MiniNode): Promise<void> => {
  let at: MiniNode | null = item
  while (at && at.nodeName !== 'MENU') at = at.parentNode
  // Found before the choice is run: what it opens draws the menu again.
  const mine = h.menus.filter((m) => m.children === props(at!).children).at(-1) ?? h.menus.at(-1)!
  await act(async () => mine.onCloseAutoFocus?.({ preventDefault: () => undefined }))
}
const menuItem = (text: string, at = 0): MiniNode => box.all((n) => n.getAttribute('role') === 'menuitem' && n.textContent.trim() === text)[at]
const choose = async (text: string, at = 0): Promise<void> => {
  const item = menuItem(text, at)
  await press(item)
  await closeMenuOf(item)
}
const key = (n: MiniNode, k: string): Promise<void> =>
  act(async () => props(n).onKeyDown({ key: k, preventDefault: () => undefined, stopPropagation: () => undefined, currentTarget: { blur: () => (props(n).onBlur?.({ target: { value: props(n).defaultValue ?? props(n).value } }), (document.body as unknown as MiniNode).focus()) }, nativeEvent: {} }))
const dialogTitles = (): string[] => byTag('h2').map((n) => n.textContent)
/** Esc, a click outside and the X all reach the dialog with this title this way. */
const dismiss = (title: string): Promise<void> =>
  act(async () => {
    const d = [...h.dialogs].reverse().find((p) => JSON.stringify(p.children, (k, v) => (k.startsWith('_') ? undefined : v))?.includes(title))
    d!.onOpenChange(false)
  })

const chat = (id: string, over: Props = {}) => ({ id, title: `Chat ${id}`, folder: 'Work', pinned: false, createdAt: 1, updatedAt: Date.now(), messageCount: 1, ...over })
const showChats = async (current?: string): Promise<void> => {
  const { useChat } = await import('../src/renderer/src/stores/chat')
  useChat.setState({ summaries: [chat('a')], folders: ['Work'], folderProjects: new Map(), loadFolderProjects: async () => true, current: current ? { id: current, messages: [] } : null } as never)
  await show(createElement((await load('components/chat/ConversationList.tsx')).ConversationList))
}
const chatButton = (): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.includes('Chat a'))[0]

const outline = { chapters: [{ id: 'c1', title: 'Chapter one', act: '', scenes: [{ id: 's1', title: 'The first crossing', status: 'idea', file: 's1.md', beats: '' }] }] }
const showOutline = async (): Promise<void> => {
  const { useNovel } = await import('../src/renderer/src/stores/novel')
  useNovel.setState({ state: { outline, orphans: [], missing: [], words: {}, blocked: false }, target: { kind: 'scene', id: 's1' }, buffers: {}, words: {}, live: {}, gen: null, checkRun: null, pending: null } as never)
  // The small DOM looks up tag names only.
  Object.assign(MiniNode.prototype, {
    querySelector(this: MiniNode, s: string) {
      const title = /^\[data-title="(.*)"\]$/.exec(s)?.[1]
      return this.all((n) => (title ? n.getAttribute('data-title') === title : n.nodeName === s.toUpperCase()))[0] ?? null
    }
  })
  await show(createElement((await load('components/writing/OutlineTree.tsx')).OutlineTree))
}

describe('focus after a menu choice', () => {
  it('runs a choice that opens something with the focus already back on the menu button (S28, S30)', async () => {
    const { DropdownMenu } = await load('components/ui.tsx')
    let at: MiniNode | null = null
    await show(createElement(DropdownMenu, { trigger: createElement('button', null, 'Menu'), items: [{ label: 'Open', onSelect: () => (at = focused()), takesFocus: true }] }))
    await choose('Open')
    expect(at).toBe(button('Menu'))
  })

  it('opens a chat rename field only once the menu has closed, and returns to the chat on Esc (S26, S31)', async () => {
    await showChats()
    const rename = menuItem('Rename', 1)
    await press(rename)
    expect(byTag('input').some((n) => props(n).defaultValue === 'Chat a')).toBe(false)
    await closeMenuOf(rename)
    const field = byTag('input').find((n) => props(n).defaultValue === 'Chat a')!
    expect(focused()).toBe(field)
    await key(field, 'Escape')
    expect(focused()).toBe(chatButton())
  })

  it.each(['Project settings…', 'Move to folder…', 'Delete'])('opens "%s" once the menu has closed (S28, S30)', async (label) => {
    await showChats()
    const item = menuItem(label)
    await press(item)
    expect(dialogTitles()).toEqual([])
    await closeMenuOf(item)
    expect(dialogTitles().length).toBe(1)
  })

  it('names the folder list and starts on it in Move to folder (S29, S35)', async () => {
    await showChats()
    await choose('Move to folder…')
    expect(focused()).toBe(named('Folder'))
  })

  it.each([
    ['chapter', 0, 'Chapter one', 'c1'],
    ['scene', 1, 'The first crossing', 's1']
  ])('opens a %s title field after the menu, and returns to its row on Esc (S27, S31)', async (_what, at, title, id) => {
    await showOutline()
    await choose('Rename', at)
    const field = named('New title')!
    expect(props(field).value).toBe(title)
    expect(focused()).toBe(field)
    await act(async () => (document.body as unknown as MiniNode).focus())
    await key(field, 'Escape')
    expect(focused()?.getAttribute('data-title')).toBe(id)
  })
})

describe('focus after something closes or goes away', () => {
  it('returns to Edit when the message editor closes (S31)', async () => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    useChat.setState({ current: { id: 'c', messages: [] }, generation: null } as never)
    const { MessageItem } = await load('components/chat/MessageItem.tsx')
    await show(createElement(MessageItem, { message: { id: 'm', role: 'user', content: 'Hello', createdAt: 1 }, isLast: true, streaming: false, promptProgress: null }))
    Object.assign(MiniNode.prototype, { setSelectionRange: () => undefined, value: '' })
    await press(named('Edit')!)
    await key(named('Edit message') ?? byTag('textarea')[0], 'Escape')
    expect(focused()).toBe(named('Edit'))
  })

  it('returns to the adventure that was open, on its Open button (S31)', async () => {
    const { useAdventure } = await import('../src/renderer/src/stores/adventure')
    const meta = (id: string) => ({ id, title: id, genre: '', nodeCount: 1, updatedAt: Date.now() })
    useAdventure.setState({ list: [meta('one'), meta('two')], listLoaded: true, opening: false } as never)
    const { AdventureList } = await load('components/adventure/AdventureList.tsx')
    await show(createElement(AdventureList, { returnTo: 'two' }))
    expect(focused()).toBe(box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === 'Open')[1])
  })

  it('tells in the list of adventures that some could not be read, instead of that there are none', async () => {
    const { useAdventure } = await import('../src/renderer/src/stores/adventure')
    useAdventure.setState({ list: [], listLoaded: true, unread: 2, opening: false } as never)
    const { AdventureList } = await load('components/adventure/AdventureList.tsx')
    await show(createElement(AdventureList))
    expect(box.textContent).toContain('2 adventures could not be read')
    expect(box.textContent).not.toContain('No adventures yet')
    useAdventure.setState({ unread: 0 } as never)
  })

  it('shows under a reply why the documents were not searched', async () => {
    const { MessageItem } = await load('components/chat/MessageItem.tsx')
    await show(createElement(MessageItem, { message: { id: 'm', role: 'assistant', content: 'Hello', ragNote: 'The document search failed.', createdAt: 1 }, isLast: true, streaming: false, promptProgress: null }))
    expect(box.textContent).toContain('The document search failed.')
  })
})

describe('typed text is not thrown away without a question', () => {
  const newAdventure = async (): Promise<ReturnType<typeof vi.fn>> => {
    const onOpenChange = vi.fn()
    const { NewAdventureDialog } = await load('components/adventure/NewAdventureDialog.tsx')
    await show(createElement(NewAdventureDialog, { open: true, onOpenChange }))
    return onOpenChange
  }

  it('asks before a typed premise is lost, on Esc and on Cancel (S24)', async () => {
    const onOpenChange = await newAdventure()
    await type(byTag('textarea')[0], 'A bell rings under the lake.')
    await dismiss('Premise')
    expect(onOpenChange).not.toHaveBeenCalled()
    expect(dialogTitles()).toContain('Discard your changes?')
    await press(button('Keep editing')!)
    expect(dialogTitles()).not.toContain('Discard your changes?')
    expect(props(byTag('textarea')[0]).value).toBe('A bell rings under the lake.')
    await press(button('Cancel')!)
    await press(button('Discard')!)
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })

  it('closes at once when a starter idea has replaced what was typed (S24)', async () => {
    h.answers['adventure:starters'] = () => [{ id: 'st', title: 'The Bell', genre: 'Mystery', premise: 'A bell.', character: 'Ana', tone: 'Quiet' }]
    const onOpenChange = await newAdventure()
    await type(byTag('textarea')[0], 'My own words')
    await press(button('The Bell')!)
    expect(props(byTag('textarea')[0]).value).toBe('A bell.')
    await dismiss('Premise')
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })

  it('closes an empty form, or one whose text was taken out again, at once (S24)', async () => {
    const onOpenChange = await newAdventure()
    await type(byTag('textarea')[0], 'x')
    await type(byTag('textarea')[0], '')
    await dismiss('Premise')
    expect(onOpenChange).toHaveBeenCalledWith(false)
    expect(dialogTitles()).not.toContain('Discard your changes?')
  })

  const projectDialog = async (stored: Props = {}): Promise<ReturnType<typeof vi.fn>> => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    useChat.setState({ folderProjects: new Map([['Work', stored]]), presets: [] } as never)
    const onClose = vi.fn()
    const { ProjectDialog } = await load('components/chat/ProjectDialog.tsx')
    await show(createElement(ProjectDialog, { folder: 'Work', onClose }))
    return onClose
  }

  it('asks before changed project instructions are lost (S25, R1)', async () => {
    const onClose = await projectDialog({ instructions: 'Short.' })
    await type(byTag('textarea')[0], 'Short. And kind.')
    await dismiss('Instructions')
    expect(onClose).not.toHaveBeenCalled()
    expect(dialogTitles()).toContain('Discard your changes?')
    await press(button('Discard')!)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('closes unchanged project settings at once, also after spaces only (S25, R1)', async () => {
    const onClose = await projectDialog({ instructions: 'Short.' })
    await type(byTag('textarea')[0], 'Short. ')
    await press(button('Cancel')!)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(dialogTitles()).not.toContain('Discard your changes?')
  })
})

describe('names, words and sizes', () => {
  it('counts one message as "1 msg" (S44)', async () => {
    await showChats()
    expect(chatButton().textContent).toMatch(/ · 1 msg$/)
  })

  it('uses the muted text colour on the selected chat and scene, which the hover grey can carry (S32)', async () => {
    await showChats('a')
    const meta = chatButton().childNodes[1]
    expect(props(meta).className).toMatch(/(^| )text-muted( |$)/)
    await showOutline()
    const words = box.all((n) => n.nodeName === 'SPAN' && /tabular-nums/.test(props(n).className ?? '') && n.parentNode?.getAttribute('role') === 'treeitem')[0]
    expect(props(words).className).toMatch(/(^| )text-muted( |$)/)
    for (const theme of [':root', '.dark'] as const) expect(ratio(rgb(tokens(theme).muted), rgb(tokens(theme).hover)), theme).toBeGreaterThanOrEqual(4.5)
  })

  it('puts the scenes of a chapter in a group of the tree (S37)', async () => {
    await showOutline()
    const scene = box.all((n) => n.getAttribute('role') === 'treeitem' && n.getAttribute('aria-selected') !== null)[0]
    expect(scene.parentNode?.getAttribute('role')).toBe('group')
  })

  it('names the statistics under a reply that do not say what they are (S41)', async () => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    useChat.setState({ current: { id: 'c', messages: [] }, generation: null } as never)
    const { MessageItem } = await load('components/chat/MessageItem.tsx')
    const stats = { tokensPerSecond: 41.2, predictedTokens: 7, ttftMs: 320, promptTokens: 120 }
    await show(createElement(MessageItem, { message: { id: 'm', role: 'assistant', content: 'Hi', createdAt: 1, stats }, isLast: true, streaming: false, promptProgress: null }))
    for (const text of ['first token 320 ms', 'prompt 120 tokens', 'reply 7 tokens']) expect(box.textContent).toContain(text)
  })

  it('shows the shortcut on the empty chat at full strength (S34)', async () => {
    // With no model to load, the page offers to find one instead.
    const { useModels } = await import('../src/renderer/src/stores/models')
    useModels.setState({ models: [{ id: 'm' }] } as never)
    const { ChatView } = await load('components/chat/ChatView.tsx')
    await show(createElement(ChatView))
    const hint = box.all((n) => n.nodeName === 'SPAN' && n.textContent === '(Ctrl+L)')[0]
    expect(props(hint).className ?? '').not.toContain('opacity')
  })

  it('names the scene in the history dialog, not its file (S43)', async () => {
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    useNovel.setState({ folder: 'C:/p' } as never)
    h.answers['novel:history'] = () => []
    const { HistoryDialog } = await load('components/writing/HistoryDialog.tsx')
    await show(createElement(HistoryDialog, { path: 'manuscript/01-scene-1-c96t.md', name: '“The first crossing”', open: true, onOpenChange: () => undefined }))
    expect(box.textContent).toContain('Earlier versions of “The first crossing”.')
    expect(box.textContent).not.toContain('manuscript/')
  })

  it('lists a deleted story bible entry in the trash by its name (S45)', async () => {
    const { NovelStore } = await import('../src/main/novel/store')
    const base = mkdtempSync(join(tmpdir(), 'rulz-uiux-'))
    try {
      const store = new NovelStore({ rootSetting: () => '', documents: () => join(base, 'Documents'), trashItem: async (p: string) => renameSync(p, join(base, 'recycled')), emit: () => undefined, watch: false })
      const { folder } = await store.createProject('Lake')
      const made = await store.createEntry(folder, 'The brass key', 'lore')
      await store.deleteEntry(folder, made.id)
      expect((await store.trash(folder)).map((t) => t.label)).toEqual(['Entry "The brass key"'])
      store.dispose()
    } finally {
      rmSync(base, { recursive: true, force: true })
    }
  })

  it('says what to do when a check cannot read the answer (S46)', async () => {
    const { parseCheckReplyResult } = await import('../src/shared/novelPrompts')
    expect(parseCheckReplyResult('Looks fine to me!')).toEqual({ ok: false, error: "The model's answer could not be read. Run the check again, or pick another model." })
  })

  it('never shows 100% for work that is still running (R3)', async () => {
    const { runningPercent } = await import('../src/renderer/src/lib/format')
    expect([0, 0.504, 0.996, 1].map(runningPercent)).toEqual([0, 50, 99, 99])
    const { useModels } = await import('../src/renderer/src/stores/models')
    useModels.setState({ models: [] } as never)
    h.answers['quantize:status'] = () => new Promise(() => undefined)
    h.answers['quantize:last'] = () => ({ state: 'running', step: 'quantize', type: 'Q4_K_M', index: 0, total: 1, fraction: 1, outputs: [] })
    const { QuantizeDialog } = await load('components/models/QuantizeDialog.tsx')
    await show(createElement(QuantizeDialog, { open: true, modelId: null, onClose: () => undefined }))
    expect(box.textContent).toContain('99%')
    expect(box.textContent).not.toContain('100%')
  })

  it('keeps the light theme code keywords readable on the code background (S42)', () => {
    const css = readFileSync(new URL('../src/renderer/src/styles.css', import.meta.url), 'utf8')
    const colour = /^\.hljs-keyword,[^}]*?color: (#[0-9a-f]{6});/m.exec(css)![1]
    expect(ratio(rgb(colour), rgb(tokens(':root')['code-bg']))).toBeGreaterThanOrEqual(4.5)
  })
})

describe('a scroll that answers with a promise, as newer Chromium versions do', () => {
  it('does not break Compare when a turn is added', async () => {
    Object.assign(MiniNode.prototype, { scrollIntoView: () => Promise.resolve() })
    const reply = { status: 'done', text: 'Hi', reasoning: '', error: null, ms: 1, tokens: 1, tokensPerSecond: 1, finish: 'stop' }
    const turn = { id: 't', prompt: 'Hello there', flip: false, a: reply, b: reply, vote: 'a', judge: null }
    const session = { format: 1, id: 's', title: 'T', createdAt: '', updatedAt: '', blind: false, a: { label: 'One' }, b: { label: 'Two' }, turns: [] as Props[] }
    const { SessionView } = await load('components/compare/SessionView.tsx')
    await show(createElement(SessionView, { session }))
    await show(createElement(SessionView, { session: { ...session, turns: [turn] } }))
    await show(createElement(SessionView, { session: { ...session, turns: [turn, { ...turn, id: 'u', prompt: 'And again' }] } }))
    expect(box.textContent).toContain('And again')
  })
})
