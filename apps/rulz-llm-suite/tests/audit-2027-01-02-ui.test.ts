/// <reference lib="dom" />
// The look-and-keyboard audit of 2027-01-02: typed text that was lost or landed elsewhere, keys that did nothing, questions
// before something cannot be taken back, empty pages without a next step, and text that was hard to read.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING, DEFAULT_SETTINGS } from '@shared/defaults'
import { RE_DEFAULT_MODEL_ID } from '@shared/re'
import { focused, miniDom, MiniNode } from './helpers/miniDom'

type Props = Record<string, any>
const h = vi.hoisted(() => ({
  dialogs: [] as Record<string, any>[],
  content: [] as Record<string, any>[],
  menus: [] as Record<string, any>[],
  switches: [] as Record<string, any>[],
  calls: [] as [string, ...unknown[]][],
  answers: {} as Record<string, (...args: any[]) => unknown>,
  listeners: {} as Record<string, (e: any) => void>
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
  Trigger: passed,
  Portal: passed,
  Content: (p: Props) => {
    h.menus.push(p)
    return createElement('menu', null, p.children)
  },
  Item: ({ children, onSelect, disabled }: Props) => createElement('button', { role: 'menuitem', disabled, onClick: onSelect }, children),
  Separator: () => null
}))
vi.mock('@radix-ui/react-collapsible', () => ({ Root: plain('div'), Trigger: plain('div'), Content: plain('div') }))
vi.mock('@radix-ui/react-switch', () => ({
  Root: ({ children: _c, checked, onCheckedChange, ...p }: Props) => {
    h.switches.push({ ...p, onCheckedChange })
    return createElement('button', { ...p, role: 'switch', 'aria-checked': checked })
  },
  Thumb: () => null
}))
vi.mock('@radix-ui/react-slider', () => ({ Root: () => null, Track: () => null, Range: () => null, Thumb: () => null }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn(), message: vi.fn(), warning: vi.fn() }) }))

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  setTimeout,
  clearTimeout,
  addEventListener: (name: string, fn: (e: unknown) => void) => (h.listeners[name] = fn),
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
const named = (label: string): MiniNode | undefined => box.all((n) => n.getAttribute('aria-label') === label)[0]
const called = (channel: string): unknown[][] => h.calls.filter((c) => c[0] === channel).map((c) => c.slice(1))
const key = (n: MiniNode, e: Props): Promise<void> => act(async () => props(n).onKeyDown({ preventDefault: () => undefined, nativeEvent: { isComposing: false }, currentTarget: { blur: () => props(n).onBlur?.({ target: { value: props(n).value } }) }, ...e }))

// Not part of what is looked at here, and it needs a laid-out page.
vi.mock('../src/renderer/src/components/chat/Composer', () => ({ Composer: () => null }))

beforeEach(async () => {
  vi.resetModules()
  h.dialogs.length = 0
  h.content.length = 0
  h.menus.length = 0
  h.switches.length = 0
  h.calls.length = 0
  h.listeners = {}
  h.answers = { 'voice:status': () => ({ download: null }), 'dataset:list': () => [], 're:traces': () => [] }
  box = miniDom()
  Object.assign(MiniNode.prototype, { scrollIntoView: () => undefined })
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

const model = (id: string) => ({ id, name: id, folder: '', path: `C:/m/${id}.gguf`, files: [`C:/m/${id}.gguf`], sizeBytes: 2 ** 30, modifiedAt: 1, info: { architecture: 'llama', name: 'M', quantization: 'Q4_K_M', contextLength: 4096, blockCount: 2, sizeLabel: '1B' } })
const setModels = async (ids: string[]): Promise<void> => {
  const { useModels } = await import('../src/renderer/src/stores/models')
  const { useModelUpdates } = await import('../src/renderer/src/stores/modelUpdates')
  useModelUpdates.setState({ init: async () => undefined } as never)
  useModels.setState({ models: ids.map(model), scanned: true, instances: [], adapters: [], labels: {} } as never)
}

describe('the chat page', () => {
  const chat = (id: string, title: string) => ({ id, title, messages: [], sampling: { ...DEFAULT_SAMPLING }, presetId: null, systemPrompt: '', modelId: null })
  const open = async () => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    const rename = vi.fn(async () => undefined)
    useChat.setState({ current: chat('old', 'Trip'), rename } as never)
    await show(createElement((await load('components/chat/ChatView.tsx')).ChatView))
    return { useChat, rename }
  }

  it('gives a changed title to the chat it was typed for when another chat opens meanwhile', async () => {
    const { useChat, rename } = await open()
    await press(box.button('Trip')!)
    const field = byTag('input')[0]
    await type(field, 'Trip to Rome')
    await act(async () => useChat.setState({ current: chat('new', 'New chat') } as never))
    expect(box.button('New chat')).toBeDefined()
    expect(byTag('input')).toHaveLength(0)
    expect(rename.mock.calls).toEqual([['old', 'Trip to Rome']])
    // Going back does not open the field again.
    await act(async () => useChat.setState({ current: chat('old', 'Trip to Rome') } as never))
    expect(byTag('input')).toHaveLength(0)
  })

  it('saves a changed title once on Enter and not at all on Esc', async () => {
    const { rename } = await open()
    await press(box.button('Trip')!)
    await type(byTag('input')[0], 'Rome')
    await key(byTag('input')[0], { key: 'Enter' })
    expect(rename.mock.calls).toEqual([['old', 'Rome']])
    await press(box.button('Trip')!)
    await type(byTag('input')[0], 'Paris')
    await key(byTag('input')[0], { key: 'Escape' })
    expect(byTag('input')).toHaveLength(0)
    expect(rename).toHaveBeenCalledTimes(1)
  })

  it('offers a model to download when there is none, and counts one model as one', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    await setModels([])
    await open()
    expect(box.textContent).not.toContain('Load a model')
    await press(box.all((n) => n.nodeName === 'BUTTON' && n.textContent.includes('Find a model to download'))[0])
    expect(useApp.getState().page).toBe('discover')
    await act(() => setModels(['alpha']))
    expect(box.textContent).toContain('1 model ready.')
    expect(box.textContent).toContain('Load a model')
  })

  it('makes a folder and a preset with Enter', async () => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    const addFolder = vi.fn(async () => undefined)
    const savePreset = vi.fn(async () => undefined)
    useChat.setState({ summaries: [], folders: [], current: chat('c', 'Chat'), addFolder, savePreset } as never)
    await show(createElement((await load('components/chat/ConversationList.tsx')).ConversationList))
    await press(named('New folder')!)
    const name = (placeholder: string): MiniNode => box.all((n) => n.getAttribute('placeholder') === placeholder)[0]
    await key(name('Folder name'), { key: 'Enter' })
    expect(addFolder).not.toHaveBeenCalled()
    await type(name('Folder name'), 'Work')
    // Enter that only ends a word in an input method is not an answer.
    await key(name('Folder name'), { key: 'Enter', nativeEvent: { isComposing: true } })
    expect(addFolder).not.toHaveBeenCalled()
    await key(name('Folder name'), { key: 'Enter' })
    expect(addFolder.mock.calls).toEqual([['Work']])
    expect(name('Folder name')).toBeUndefined()

    await show(createElement((await load('components/chat/InferencePanel.tsx')).InferencePanel))
    await press(named('Save as preset') ?? box.all((n) => /save.*preset/i.test(n.getAttribute('aria-label') ?? n.getAttribute('title') ?? ''))[0])
    await type(name('Preset name'), 'Poet')
    await key(name('Preset name'), { key: 'Enter' })
    expect(savePreset.mock.calls).toEqual([['Poet']])
    expect(name('Preset name')).toBeUndefined()
  })

  it('keeps the JSON schema box open while it is emptied, and its text for the next time', async () => {
    const { useChat } = await import('../src/renderer/src/stores/chat')
    useChat.setState({ current: { ...chat('c', 'Chat'), sampling: { ...DEFAULT_SAMPLING, jsonSchema: '{"a":1}' } }, mutateCurrent: (fn: (c: never) => never) => useChat.setState((s) => ({ current: fn(s.current as never) })) } as never)
    await show(createElement((await load('components/chat/InferencePanel.tsx')).InferencePanel))
    const schema = (): string => useChat.getState().current!.sampling.jsonSchema
    await type(named('JSON schema')!, '')
    expect(named('JSON schema')).toBeDefined()
    expect(schema()).toBe('')
    await type(named('JSON schema')!, '{"b":2}')
    const toggle = (on: boolean): Promise<void> => act(async () => h.switches.filter((s) => s['aria-labelledby'] === labelled).at(-1)!.onCheckedChange(on))
    const labelled = box.all((n) => n.textContent === 'Constrain to a JSON schema' && !!n.getAttribute('id'))[0].getAttribute('id')
    await toggle(false)
    expect(named('JSON schema')).toBeUndefined()
    expect(schema()).toBe('')
    await toggle(true)
    expect(schema()).toBe('{"b":2}')
    // A preset without a schema switches it off.
    await act(async () => useChat.setState((s) => ({ current: { ...s.current!, sampling: { ...DEFAULT_SAMPLING } } })))
    expect(named('JSON schema')).toBeUndefined()
  })
})

describe('the model list', () => {
  const row = (id: string): MiniNode => box.all((n) => n.nodeName === 'TR' && (n.getAttribute('aria-label') ?? '').startsWith(`${id}:`))[0]
  const context = (): MiniNode => box.all((n) => n.nodeName === 'INPUT' && ['1024', '3000'].includes(String(props(n).value)))[0]

  it('keeps changed load settings of a model while another one is shown, and says that they are not saved', async () => {
    await setModels(['alpha', 'beta'])
    const config = { ...structuredClone(DEFAULT_SETTINGS.defaultLoadConfig), contextLength: 1024 }
    h.answers['models:getDefaults'] = () => ({ config, custom: false })
    await show(createElement((await load('pages/ModelsPage.tsx')).ModelsPage))
    await press(row('alpha'))
    expect(box.textContent).not.toContain('Changes not saved')
    await type(context(), '3000')
    await act(async () => props(context()).onBlur?.({ target: { value: '3000' } }))
    expect(box.textContent).toContain('Changes not saved')
    await press(row('beta'))
    expect(box.textContent).not.toContain('Changes not saved')
    expect(props(context()).value).toBe(1024)
    await press(row('alpha'))
    expect(props(context()).value).toBe(3000)
    await press(box.button('Save as default')!)
    expect(called('models:setDefaults')).toMatchObject([['alpha', { contextLength: 3000 }]])
    expect(box.textContent).not.toContain('Changes not saved')
    await type(context(), '1024')
    await act(async () => props(context()).onBlur?.({ target: { value: '1024' } }))
    const discard = box.button('Discard changes')!
    discard.focus()
    await press(discard)
    expect(focused()?.textContent).toBe('Save as default')
  })

  it('leads on from an empty folder, here and in the model picker', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    await setModels([])
    const find = (): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.includes('Find a model to download'))[0]
    await show(createElement((await load('pages/ModelsPage.tsx')).ModelsPage))
    await press(find())
    expect(useApp.getState().page).toBe('discover')
    useApp.setState({ page: 'chat', pickerOpen: true })
    await show(createElement((await load('components/models/ModelPicker.tsx')).ModelPicker))
    await press(find())
    expect(useApp.getState()).toMatchObject({ page: 'discover', pickerOpen: false })
  })
})

it('keeps the form of a new dataset run while another page is shown, until the run is made', async () => {
  const { DatasetPage } = await load('pages/DatasetPage.tsx')
  await setModels(['alpha'])
  const { useDataset } = await import('../src/renderer/src/stores/dataset')
  const inputs = (): MiniNode => byTag('textarea')[0]
  await show(createElement(DatasetPage))
  await type(inputs(), 'one\ntwo')
  await show(null)
  await show(createElement(DatasetPage))
  expect(props(inputs()).value).toBe('one\ntwo')
  h.answers['dataset:create'] = () => {
    throw new Error('disk full')
  }
  await act(async () => void (await useDataset.getState().create({} as never)))
  expect(props(inputs()).value).toBe('one\ntwo')
  h.answers['dataset:create'] = () => ({ id: 'r', title: 'Run', items: [], inputs: [], config: { models: [], samples: 1 }, status: 'idle', updatedAt: 1 })
  await show(null)
  await act(async () => void (await useDataset.getState().create({} as never)))
  await act(async () => useDataset.setState({ run: null }))
  await show(createElement(DatasetPage))
  expect(props(inputs()).value).toBe('')
})

describe('the Developer page', () => {
  const open = async (apiKey: string) => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const { useServer } = await import('../src/renderer/src/stores/server')
    const updateSettings = vi.fn(async () => undefined)
    const settings = structuredClone(DEFAULT_SETTINGS)
    settings.apiServer.apiKey = apiKey
    useApp.setState({ settings, updateSettings } as never)
    const entry = (id: string) => ({ id, method: 'GET', path: '/v1/models', phase: 'done', status: 200, startedAt: 1 })
    useServer.setState({ status: { running: false, jitInstances: [] }, log: [entry('a')] } as never)
    await show(createElement((await load('pages/DeveloperPage.tsx')).DeveloperPage))
    const keys = (): string[] => (updateSettings.mock.calls as unknown as [{ apiServer: { apiKey: string } }][]).map((c) => c[0].apiServer.apiKey)
    const generate = (): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === 'Generate')[0]
    return { useServer, entry, keys, generate }
  }

  it('asks before a key that programs use is replaced, and not for the first one', async () => {
    const first = await open('')
    await press(first.generate())
    expect(first.keys()).toHaveLength(1)
    await show(null)
    const { keys, generate } = await open('my-old-key')
    await press(generate())
    expect(keys()).toEqual([])
    await press(box.button('Cancel')!)
    expect(keys()).toEqual([])
    await press(generate())
    await press(box.button('Replace key')!)
    expect(keys()).toHaveLength(1)
    expect(keys()[0]).not.toBe('my-old-key')
  })

  it('follows new requests only while the end of the list is in view', async () => {
    const { useServer, entry } = await open('')
    let jumps = 0
    Object.assign(MiniNode.prototype, { scrollIntoView: () => jumps++ })
    const add = (id: string): Promise<void> => act(async () => useServer.setState((s) => ({ log: [...s.log, entry(id)] }) as never))
    const scroll = (scrollTop: number): Promise<void> => act(async () => box.all((n) => !!props(n).onScroll).forEach((n) => props(n).onScroll({ currentTarget: { scrollHeight: 2000, clientHeight: 500, scrollTop } })))
    await add('b')
    expect(jumps).toBe(1)
    await scroll(100)
    await add('c')
    expect(jumps).toBe(1)
    await scroll(1490)
    await add('d')
    expect(jumps).toBe(2)
    // Emptied while the end was out of view.
    await scroll(100)
    await act(async () => useServer.setState({ log: [] }))
    jumps = 0
    await add('e')
    expect(jumps).toBe(1)
  })
})

it('takes Shift with 1 to 4 in an adventure as "write it again", and a number pad key only for its digit', async () => {
  const { useAdventure } = await import('../src/renderer/src/stores/adventure')
  const choose = vi.fn(async () => undefined)
  const node = { id: 'r', parentId: null, input: { kind: 'start' }, text: 'Once.', choices: [{ id: 'c1', text: 'Left' }, { id: 'c2', text: 'Right' }], ended: false, state: { inventory: [], flags: [], stats: {} }, edited: false, rev: 1, createdAt: 1 }
  useAdventure.setState({ adv: { id: 'v', setup: { title: 'Quest', modelId: null }, nodes: { r: node }, rootId: 'r', rev: 1 }, position: 'r', job: null, panelOpen: false, choose } as never)
  await show(createElement((await load('components/adventure/PlayView.tsx')).PlayView))
  const down = (e: Props): void => h.listeners.keydown({ ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, target: null, preventDefault: () => undefined, ...e })
  down({ key: '2', code: 'Digit2' })
  down({ key: '@', code: 'Digit2', shiftKey: true })
  down({ key: '1', code: 'Numpad1' })
  // NumLock off: this is the End key.
  down({ key: 'End', code: 'Numpad1' })
  down({ key: '%', code: 'Digit5', shiftKey: true })
  expect(choose.mock.calls).toEqual([['c2', 'Right', false], ['c2', 'Right', true], ['c1', 'Left', false]])
})

it('asks in the app, with a button that names the action, before an unreadable mcp.json is replaced', async () => {
  const { useMcp } = await import('../src/renderer/src/stores/mcp')
  const tool = { name: 'read', qualifiedName: 'fs__read', server: 'fs', description: 'Reads.' }
  useMcp.setState({ config: { path: 'mcp.json', text: '{}', error: 'locked', readFailed: true }, draft: '{ "mine": 1 }', servers: [{ name: 'fs', state: 'connected', transport: 'stdio', log: [], error: null, tools: [tool] }] } as never)
  await show(createElement((await load('pages/McpPage.tsx')).McpPage))
  expect(box.all((n) => n.textContent === '1 tool')).not.toHaveLength(0)
  const save = (): MiniNode => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === 'Save & reconnect')[0]
  await press(save())
  expect(called('mcp:saveConfig')).toEqual([])
  await press(box.button('Cancel')!)
  await press(save())
  await press(box.button('Replace file')!)
  expect(called('mcp:saveConfig')).toEqual([['{ "mine": 1 }']])
  expect(box.button('Replace file')).toBeUndefined()
})

it('saves a typed path of the voice tools once, when the field is left', async () => {
  const { useApp } = await import('../src/renderer/src/stores/app')
  const updateSettings = vi.fn(async () => undefined)
  useApp.setState({ updateSettings } as never)
  await show(createElement((await load('components/settings/VoiceSection.tsx')).VoiceSection))
  const field = (): MiniNode => box.all((n) => n.getAttribute('placeholder') === 'Downloaded one')[0]
  await type(field(), 'C:/whisper')
  await type(field(), 'C:/whisper/server.exe')
  expect(updateSettings).not.toHaveBeenCalled()
  await act(async () => props(field()).onBlur())
  expect(updateSettings.mock.calls).toMatchObject([[{ voice: { whisperServer: 'C:/whisper/server.exe' } }]])
})

it('tells only someone who chose a model for Reverse Engineering that it is gone, and which one', async () => {
  const { useApp } = await import('../src/renderer/src/stores/app')
  await setModels(['alpha'])
  const at = async (modelId: string): Promise<string> => {
    const settings = structuredClone(DEFAULT_SETTINGS)
    settings.re.modelId = modelId
    useApp.setState({ settings })
    await show(null)
    await show(createElement((await load('pages/ReversePage.tsx')).ReversePage))
    return box.textContent
  }
  expect(await at(RE_DEFAULT_MODEL_ID)).not.toContain('not in your models folder')
  expect(await at('mine/My-Model.gguf')).toContain('My-Model.gguf is not in your models folder')
})

describe('readable text on a tinted box', () => {
  const css = readFileSync('src/renderer/src/styles.css', 'utf8')
  const themes = [...css.matchAll(/([^{}]+)\{([^{}]*--danger:[^{}]*)\}/g)].map((m) => m[2])
  const rgb = (hex: string): number[] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
  const lum = (c: number[]): number => {
    const [r, g, b] = c.map((v) => (v / 255 <= 0.03928 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }

  it('has a contrast of at least 4.5 to 1 in both themes', () => {
    expect(themes).toHaveLength(2)
    for (const theme of themes) {
      const color = (name: string): number[] => rgb(new RegExp(`--${name}:\\s*(#[0-9a-f]{6})`, 'i').exec(theme)![1])
      for (const kind of ['danger', 'warn'])
        for (const ground of ['bg', 'panel']) {
          const tint = color(kind)
          const [a, b] = [lum(color(`${kind}-text`)), lum(color(ground).map((c, i) => c * 0.9 + tint[i] * 0.1))]
          expect((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)).toBeGreaterThanOrEqual(4.5)
        }
    }
  })

  it('uses that text colour wherever the tint is used', () => {
    const files = readdirSync('src/renderer/src', { recursive: true, encoding: 'utf8' }).filter((f) => f.endsWith('.tsx'))
    const wrong = files.flatMap((f) =>
      readFileSync(join('src/renderer/src', f), 'utf8')
        .split('\n')
        .filter((l) => (/bg-danger\/10/.test(l) && /(?<![\w:-])text-danger(?![\w-])/.test(l)) || (/bg-warn\/10/.test(l) && /(?<![\w:-])text-warn(?![\w-])/.test(l)))
        .map((l) => `${f}: ${l.trim().slice(0, 80)}`)
    )
    expect(wrong).toEqual([])
  })
})

// Nothing lays out a page here, so these look at the classes that decide it.
describe('sizes and places', () => {
  const source = (f: string): string => readFileSync(join('src/renderer/src', f), 'utf8')

  it('keeps "Jump to latest" above the message box, however tall the draft is', () => {
    const button = source('components/chat/ChatView.tsx').split('<button').find((b) => b.includes('Jump to latest'))!
    expect(button).toContain('bottom-[calc(var(--composer-height)+12px)]')
  })

  it('shows the writing actions as icons in a narrow column, each still with its name', () => {
    const editor = source('components/writing/SceneEditor.tsx')
    expect(editor).toContain('<div className="@container')
    const tool = editor.slice(editor.indexOf('const ToolButton'), editor.indexOf('function Toolbar'))
    expect(tool).toContain('aria-label={label}')
    expect(tool).toContain('<span className="@max-[560px]:hidden">{label}</span>')
  })

  it('draws one frame around a code block', () => {
    const rule = /\.md \.group\\\/code pre \{([^}]*)\}/.exec(source('styles.css'))?.[1] ?? ''
    expect(rule).toMatch(/margin: 0;[^]*border: 0;/)
  })

  it('gives the longest reasoning effort room, and the export dialog its padding', () => {
    expect(source('components/chat/InferencePanel.tsx')).toMatch(/<Select className="w-40" value=\{s\.reasoningEffort\}/)
    const dialog = source('pages/DatasetPage.tsx').split('function ExportDialog')[1]
    expect(dialog).toMatch(/<div className="[^"]*\bp-5\b/)
  })
})
