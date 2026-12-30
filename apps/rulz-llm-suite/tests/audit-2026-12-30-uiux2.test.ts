/// <reference lib="dom" />
// Fixes from the second look-and-keyboard audit of 2026-12-30: focus that was lost or taken back, controls without a name
// or a pressed state, a key or a typed text thrown away without a question, and words that were hard to read.
import { readFileSync } from 'node:fs'
import { act, createElement, Fragment, type ComponentType, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { renderToStaticMarkup } from 'react-dom/server'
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
const called = (channel: string): unknown[][] => h.calls.filter((c) => c[0] === channel).map((c) => c.slice(1))

beforeEach(async () => {
  vi.resetModules()
  h.dialogs.length = 0
  h.content.length = 0
  h.menus.length = 0
  h.calls.length = 0
  h.answers = { 'voice:status': () => ({ download: null }), 'dataset:list': () => [], 'bench:list': () => [], 'bench:builds': () => [], 'engine:builds': () => [] }
  box = miniDom()
  Object.assign(MiniNode.prototype, { scrollIntoView: () => undefined })
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  const { useApp } = await import('../src/renderer/src/stores/app')
  useApp.setState({ settings: structuredClone(DEFAULT_SETTINGS) })
})
afterEach(() => act(async () => root.unmount()))

const info = { architecture: 'llama', name: 'M', quantization: 'Q4_K_M', contextLength: 4096, blockCount: 2, sizeLabel: '1B' }
const model = (id: string) => ({ id, name: id, folder: '', path: `C:/m/${id}.gguf`, files: [`C:/m/${id}.gguf`], sizeBytes: 2 ** 30, modifiedAt: 1, info })

const showModels = async (): Promise<void> => {
  const { useModels } = await import('../src/renderer/src/stores/models')
  const { useModelUpdates } = await import('../src/renderer/src/stores/modelUpdates')
  useModelUpdates.setState({ init: async () => undefined } as never)
  useModels.setState({ models: [model('alpha'), model('beta')], scanned: true, instances: [], adapters: [], labels: {} } as never)
  h.answers['models:getDefaults'] = () => new Promise(() => undefined)
  await show(createElement((await load('pages/ModelsPage.tsx')).ModelsPage))
}
const rows = (): MiniNode[] => box.all((n) => n.nodeName === 'TR' && (n.getAttribute('aria-label') ?? '').includes('show details'))
const menuItem = (text: string, at = 0): MiniNode => box.all((n) => n.getAttribute('role') === 'menuitem' && n.textContent.trim() === text)[at]
const closeMenu = async (): Promise<{ preventDefault: ReturnType<typeof vi.fn> }> => {
  const e = { preventDefault: vi.fn() }
  await act(async () => h.menus.at(-1)!.onCloseAutoFocus?.(e))
  return e
}
/** The menu that holds this item: each row has its own. */
const closeMenuOf = async (item: MiniNode): Promise<{ preventDefault: ReturnType<typeof vi.fn> }> => {
  const e = { preventDefault: vi.fn() }
  let at: MiniNode | null = item
  while (at && at.nodeName !== 'MENU') at = at.parentNode
  const mine = h.menus.filter((m) => m.children === props(at!).children).at(-1) ?? h.menus.at(-1)!
  await act(async () => mine.onCloseAutoFocus?.(e))
  return e
}

describe('focus', () => {
  it('goes back to what opened the model picker when it closes (S3)', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const { useModels } = await import('../src/renderer/src/stores/models')
    useModels.setState({ models: [], instances: [], labels: {} } as never)
    const { ModelPicker } = await load('components/models/ModelPicker.tsx')
    const ui = (): ReactNode => createElement(Fragment, null, createElement('button', null, 'Opener'), createElement(ModelPicker))
    await show(ui())
    const opener = button('Opener')!
    Object.assign(opener, { isConnected: true })
    opener.focus()
    await act(async () => useApp.setState({ pickerOpen: true }))
    const content = h.content.at(-1)!
    await act(async () => useApp.setState({ pickerOpen: false }))
    ;(document.body as unknown as MiniNode).focus()
    const e = { preventDefault: vi.fn() }
    content.onCloseAutoFocus?.(e)
    expect(e.preventDefault).toHaveBeenCalled()
    expect(focused()).toBe(opener)
  })

  it('runs a menu item that opens a field only once the menu has let go of the focus (S5, S6)', async () => {
    const { DropdownMenu } = await load('components/ui.tsx')
    const now = vi.fn()
    const later = vi.fn()
    await show(createElement(DropdownMenu, { trigger: createElement('button', null, 'Menu'), items: [{ label: 'Now', onSelect: now }, { label: 'Later', onSelect: later, takesFocus: true }] }))
    await press(menuItem('Now'))
    expect(now).toHaveBeenCalledTimes(1)
    expect((await closeMenu()).preventDefault).not.toHaveBeenCalled()
    await press(menuItem('Later'))
    expect(later).not.toHaveBeenCalled()
    expect((await closeMenu()).preventDefault).toHaveBeenCalled()
    expect(later).toHaveBeenCalledTimes(1)
    await closeMenu()
    expect(later).toHaveBeenCalledTimes(1)
  })

  it('goes to the label name box for "Add a label…", and not again when another model is chosen (S5)', async () => {
    await showModels()
    const add = menuItem('Add a label…', 1)
    await press(add)
    await closeMenuOf(add)
    expect(focused()?.getAttribute('aria-label')).toBe('Label name')
    rows()[0].focus()
    await press(rows()[0])
    expect(focused()?.getAttribute('aria-label')).not.toBe('Label name')
  })

  it('goes to Back in the benchmark view, and back to the row on return (S6)', async () => {
    await showModels()
    const bench = menuItem('Benchmark load settings…', 1)
    await press(bench)
    await closeMenuOf(bench)
    expect(focused()?.textContent.trim()).toBe('Back')
    await press(focused()!)
    expect(focused()).toBe(rows()[1])
  })

  it('goes into the new practice set form, and back to "New set…" when it closes (S7)', async () => {
    const { PracticeSets } = await load('components/re/PracticeSets.tsx')
    await show(createElement(PracticeSets, { info: { sets: [], families: [] } as never, setId: '', onSet: () => undefined, onInfo: () => undefined }))
    button('New set…')!.focus()
    await press(button('New set…')!)
    expect(focused()?.nodeName).toBe('INPUT')
    await press(button('Close')!)
    expect(focused()?.textContent.trim()).toBe('New set…')
  })

  it('goes to the Settings section whose button was pressed (S22)', async () => {
    const { jumpToSection } = await load<{ jumpToSection: (id: string) => void }>('pages/SettingsPage.tsx')
    const section = { scrollIntoView: vi.fn(), focus: vi.fn() }
    Object.assign(document, { getElementById: (id: string) => (id === 'settings-shortcuts' ? section : null) })
    jumpToSection('shortcuts')
    expect(section.scrollIntoView).toHaveBeenCalledWith({ block: 'start' })
    expect(section.focus).toHaveBeenCalledWith({ preventScroll: true })
  })
})

describe('names and states for screen readers', () => {
  it('says how the model list is sorted (S13)', async () => {
    await showModels()
    const pressed = (): (string | null)[] => ['name', 'size', 'modified'].map((k) => button(k)!.getAttribute('aria-pressed'))
    expect(pressed()).toEqual(['true', 'false', 'false'])
    await press(button('size')!)
    expect(pressed()).toEqual(['false', 'true', 'false'])
  })

  it('says which grade a session has, with a mark as well as a colour (S12)', async () => {
    const { OutcomeButtons } = await load('components/chat/ReBanner.tsx')
    const html = renderToStaticMarkup(createElement(OutcomeButtons, { id: 'c', outcome: 'partial', onChange: () => undefined }))
    const buttons = html.match(/<button[\s\S]*?<\/button>/g)!
    expect(buttons.map((b) => /aria-pressed="(\w+)"/.exec(b)?.[1])).toEqual(['false', 'true', 'false'])
    expect(buttons.map((b) => b.includes('<svg'))).toEqual([false, true, false])
  })

  it('passes a name on to a number box, and names the speech model list (S9, S10, S11)', async () => {
    const { NumberInput } = await load('components/ui.tsx')
    expect(renderToStaticMarkup(createElement(NumberInput, { value: 2, onChange: () => undefined, 'aria-label': 'Repeats' }))).toContain('aria-label="Repeats"')
    const { VoiceSection } = await load('components/settings/VoiceSection.tsx')
    await show(createElement(VoiceSection))
    expect(named('Speech model to download')?.nodeName).toBe('SELECT')
  })

  it('lets the keyboard reach a long code line, under its title (S8)', async () => {
    const { Snippet } = await load('pages/DeveloperPage.tsx')
    const html = renderToStaticMarkup(createElement(Snippet, { title: 'curl · test', code: 'curl x' }))
    expect(html).toMatch(/<pre[^>]*tabindex="0"[^>]*>/)
    expect(html).toMatch(/<pre[^>]*role="region"[^>]*aria-label="curl · test"/)
  })
})

describe('questions before something is lost', () => {
  const secret = async (source: string): Promise<ReturnType<typeof vi.fn>> => {
    const { SecretField } = await load('components/remote/AccountCard.tsx')
    const forget = vi.fn()
    await show(createElement(SecretField, { label: 'vast.ai API key', source, placeholder: '', saving: false, onSave: () => undefined, onForget: forget }))
    await press(button('Forget saved')!)
    return forget
  }

  it('asks before a saved key is forgotten, naming it (S15)', async () => {
    const forget = await secret('saved in this app')
    expect(forget).not.toHaveBeenCalled()
    expect(box.textContent).toContain('Forget the saved vast.ai API key?')
    await press(button('Forget it')!)
    expect(forget).toHaveBeenCalledTimes(1)
  })

  it('does not ask when there is no saved key to lose (S15)', async () => {
    const forget = await secret('VAST_API_KEY environment variable')
    expect(forget).toHaveBeenCalledTimes(1)
  })

  const editDialog = async (): Promise<ReturnType<typeof vi.fn>> => {
    const { useAdventure } = await import('../src/renderer/src/stores/adventure')
    useAdventure.setState({ adv: { id: 'a', nodes: { n: { id: 'n', rev: 1, text: 'Once.', choices: [], state: { inventory: [], stats: {}, flags: [] } } } } } as never)
    const onClose = vi.fn()
    await show(createElement((await load('components/adventure/EditDialog.tsx')).EditDialog, { nodeId: 'n', onClose }))
    return onClose
  }
  /** Esc, a click outside and the X all reach the dialog this way. */
  const dismiss = (title: string): Promise<void> =>
    act(async () => {
      const d = h.content.filter((c) => JSON.stringify(c.children, (k, v) => (k.startsWith('_') ? undefined : v))?.includes(title)).at(-1)
      const root = h.dialogs[h.content.indexOf(d!)]
      root.onOpenChange(false)
    })

  it('asks before an edited passage is thrown away (S23)', async () => {
    const onClose = await editDialog()
    await type(byTag('textarea')[0], 'Once more.')
    await dismiss('Edit passage')
    expect(onClose).not.toHaveBeenCalled()
    expect(box.textContent).toContain('Discard your changes?')
    await press(button('Keep editing')!)
    expect(box.textContent).not.toContain('Discard your changes?')
    expect(byTag('textarea')[0]).toBeDefined()
    // The footer's Cancel loses the same text.
    await press(button('Cancel')!)
    expect(box.textContent).toContain('Discard your changes?')
    await press(button('Discard')!)
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('closes an untouched passage without a question (S23)', async () => {
    const onClose = await editDialog()
    await press(button('Cancel')!)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(box.textContent).not.toContain('Discard your changes?')
  })
})

describe('words', () => {
  it('counts the downloads by what each is doing (S16)', async () => {
    const { useDiscover } = await import('../src/renderer/src/stores/discover')
    const d = (id: string, state: string) => ({ id, repo: 'a/b', group: 'g', name: id, role: 'model', state, sizeBytes: 10, receivedBytes: 1, localPath: id, bytesPerSecond: 0 })
    useDiscover.setState({ downloads: ['downloading', 'verifying', 'paused', 'failed', 'queued', 'done'].map((s, i) => d(`f${i}`, s)) } as never)
    await show(createElement((await load('components/discover/DownloadsPanel.tsx')).DownloadsPanel))
    expect(box.textContent).toContain('· 6 files (2 running, 1 paused, 1 failed, 1 queued)')
    expect(box.textContent).not.toContain('active')
  })

  it('reads the vast.ai state again from "Try again" (S17)', async () => {
    const { useRemote } = await import('../src/renderer/src/stores/remote')
    useRemote.setState({ state: null, loaded: true })
    await show(createElement((await load('pages/VastPage.tsx')).VastPage))
    expect(box.textContent).toContain('The vast.ai state could not be read. Try again, or restart the app.')
    expect(box.textContent).not.toContain('Ctrl+9')
    await press(button('Try again')!)
    expect(called('remote:state')).toHaveLength(1)
  })

  it('says what the number of typed inputs counts (S18)', async () => {
    const { DatasetPage } = await load('pages/DatasetPage.tsx')
    await show(createElement(DatasetPage))
    expect(box.textContent).toContain('One input per line (0 so far), or import')
  })

  it('counts the files it moves to the Recycle Bin without "(s)" (S19)', async () => {
    await showModels()
    const bin = menuItem('Move to Recycle Bin…')
    await press(bin)
    await closeMenuOf(bin)
    expect(box.textContent).toContain('1 file, 1.0 GB. You can restore it from the Recycle Bin.')
    expect(box.textContent).not.toContain('file(s)')
  })
})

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

describe('colours', () => {
  it('can be read on the green badge in both themes (S4)', async () => {
    const { Badge } = await load('components/ui.tsx')
    const html = renderToStaticMarkup(createElement(Badge, { tone: 'ok' }, 'Loaded'))
    const word = /(?:^|[ "])text-(ok(?:-text)?)(?=[ "])/.exec(html)![1]
    for (const theme of [':root', '.dark'] as const) {
      const t = tokens(theme)
      for (const under of ['bg', 'panel', 'panel-2', 'hover']) {
        const fill = rgb(t[under]).map((v, i) => v * 0.9 + rgb(t.ok)[i] * 0.1)
        expect(ratio(rgb(t[word]), fill), `${theme} on ${under}`).toBeGreaterThanOrEqual(4.5)
      }
    }
  })

  it('keeps white readable on a hovered red button, which gets darker (S21)', async () => {
    const { Button } = await load('components/ui.tsx')
    const html = renderToStaticMarkup(createElement(Button, { variant: 'primary' }, 'Download'))
    const name = /hover:bg-(accent[\w-]*)/.exec(html)![1]
    for (const theme of [':root', '.dark'] as const) {
      const t = tokens(theme)
      expect(ratio(rgb('#ffffff'), rgb(t[name])), theme).toBeGreaterThanOrEqual(4.5)
      expect(lum(rgb(t[name])), theme).toBeLessThan(lum(rgb(t.accent)))
    }
    expect(tokens('.dark')[name]).toBe('#cd010c')
  })
})
