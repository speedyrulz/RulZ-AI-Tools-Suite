/// <reference lib="dom" />
// Rendering guards: replies whose Markdown nests thousands deep, the error boundary, and number fields in Settings.
import { createElement, isValidElement, type ComponentType, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { AppSettings } from '@shared/types'

interface NumberProps { value: number | null; min?: number; max?: number; onChange: (v: number | null) => void }
const h = vi.hoisted(() => ({ update: vi.fn(async () => undefined), state: {} as Record<string, unknown>, inputs: [] as unknown[] }))
vi.mock('../src/renderer/src/stores/app', () => ({ useApp: Object.assign((pick: (s: unknown) => unknown) => pick(h.state), { getState: () => h.state }) }))
// Keeps the props of every number field, so a test can hand it what NumberInput gives its caller.
vi.mock('../src/renderer/src/components/ui', async (original) => {
  const ui = await original<Record<string, unknown> & { NumberInput: (p: NumberProps) => ReactNode }>()
  return { ...ui, NumberInput: (p: NumberProps) => (h.inputs.push(p), createElement(ui.NumberInput, p)) }
})
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), rulz: { invoke: async () => null, on: () => () => undefined } })

// Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
const R = '../src/renderer/src/'

beforeEach(() => {
  h.update.mockClear()
  h.inputs.length = 0
  h.state = { settings: { ...DEFAULT_SETTINGS, python: { ...DEFAULT_SETTINGS.python, enabled: true, timeoutSeconds: 60 } }, updateSettings: h.update, engine: null, info: null }
})

describe('Markdown nested far too deep', () => {
  type Md = ComponentType<{ text: string; live?: boolean }>
  const render = async (text: string, live: boolean): Promise<string> => {
    const { Markdown } = await load<{ Markdown: Md }>(`${R}components/chat/Markdown.tsx`)
    return renderToStaticMarkup(createElement(Markdown, { text, live }))
  }

  for (const live of [false, true]) {
    it.each([['> ', 5000], ['>', 5000], ['1. ', 3000], ['2) ', 3000], ['- ', 5000]])(`shows %j repeated %i times as text and draws the rest (live=${live})`, async (mark, times) => {
      const html = await render(`Some **bold** text.\n\n${mark.repeat(times)}end`, live)
      expect(html).toContain('<strong>bold</strong>')
      expect(html).not.toMatch(/<(blockquote|ol|ul)/)
      expect(html).toContain('end')
      expect(html).not.toContain('\\')
    })
  }

  it('leaves normal nesting and code alone', async () => {
    const html = await render(`${'> '.repeat(20)}quote\n\n1. one\n   - two\n\n\`\`\`text\n${'>'.repeat(300)}\n\`\`\``, false)
    expect(html.match(/<blockquote>/g)).toHaveLength(20)
    expect(html).toMatch(/<ol>[\s\S]*<ul>/)
    expect(html.replace(/<[^>]+>/g, '')).toContain('&gt;'.repeat(300))
    expect(html).not.toContain('\\')
  })
})

// The server renderer does not run error boundaries, so the class is driven the way React does.
describe('the error boundary', () => {
  type Props = { name: string; children?: ReactNode; fallback?: ReactNode; resetKey?: string }
  type State = { error: string | null }
  type Boundary = { props: Props; state: State; setState: (s: State) => void; render: () => ReactNode; componentDidUpdate?: (p: Props, s: State) => void }
  type BoundaryClass = { new (p: Props): Boundary; getDerivedStateFromError: (e: unknown) => State }

  it('shows the fallback, tries again when the text changes, and does not loop when the new text fails too', async () => {
    const { PageBoundary } = await load<{ PageBoundary: BoundaryClass }>(`${R}components/PageBoundary.tsx`)
    const props = (text: string): Props => ({ name: 'Markdown', resetKey: text, fallback: `raw ${text}`, children: `drawn ${text}` })
    const b = new PageBoundary(props('a'))
    b.setState = vi.fn((s: State) => void (b.state = s))
    expect(b.render()).toBe('drawn a')
    const failed = PageBoundary.getDerivedStateFromError(new RangeError('Maximum call stack size exceeded'))
    b.state = failed
    expect(b.render()).toBe('raw a')
    b.componentDidUpdate?.(props('a'), { error: null })
    expect(b.setState).not.toHaveBeenCalled()
    // More text streams in.
    b.props = props('ab')
    expect(b.render()).toBe('raw ab')
    b.componentDidUpdate?.(props('a'), failed)
    expect(b.render()).toBe('drawn ab')
    // Text that fails at the update that brought it keeps its fallback.
    b.props = props('abc')
    b.state = failed
    b.componentDidUpdate?.(props('ab'), { error: null })
    expect(b.render()).toBe('raw abc')
    expect(b.setState).toHaveBeenCalledTimes(1)
  })

  it('is around every Markdown text, streaming or not, with that text as the fallback', async () => {
    const { PageBoundary } = await load<{ PageBoundary: BoundaryClass }>(`${R}components/PageBoundary.tsx`)
    const { Markdown } = await load<{ Markdown: ComponentType<{ text: string; live?: boolean }> }>(`${R}components/chat/Markdown.tsx`)
    const seen: Props[] = []
    const original = PageBoundary.prototype.render as () => ReactNode
    const spy = vi.spyOn(PageBoundary.prototype as Boundary, 'render').mockImplementation(function (this: Boundary) {
      seen.push(this.props)
      return original.call(this)
    })
    renderToStaticMarkup(createElement(Markdown, { text: 'one\n\ntwo', live: true }))
    renderToStaticMarkup(createElement(Markdown, { text: 'three' }))
    spy.mockRestore()
    expect(seen.map((p) => p.resetKey)).toEqual(['one', 'two', 'three'])
    expect(seen.map((p) => isValidElement(p.fallback) && (p.fallback as ReactElement<{ children: ReactNode }>).props.children)).toEqual(['one', 'two', 'three'])
  })
})

describe('number fields in Settings', () => {
  const page = async (path: string, name: string): Promise<string> => {
    const { TooltipProvider } = await load<{ TooltipProvider: ComponentType<{ children: ReactNode }> }>(`${R}components/ui.tsx`)
    const mod = await load<Record<string, ComponentType>>(path)
    return renderToStaticMarkup(createElement(TooltipProvider, null, createElement(mod[name])))
  }

  it('limits the new-chat values to the same ranges as the chat panel', async () => {
    const html = await page(`${R}pages/SettingsPage.tsx`, 'SettingsPage')
    const chats = html.slice(html.indexOf('id="settings-chats"'), html.indexOf('id="settings-web"'))
    const range = (label: string): (string | undefined)[] => {
      const input = /<input[^>]*>/.exec(chats.slice(chats.indexOf(`>${label}<`)))?.[0] ?? ''
      return [/ min="([^"]*)"/.exec(input)?.[1], / max="([^"]*)"/.exec(input)?.[1]]
    }
    expect(range('Temperature')).toEqual(['0', '2'])
    expect(range('Top P')).toEqual(['0', '1'])
    expect(range('Top K')).toEqual(['0', '200'])
    expect(range('Min P')).toEqual(['0', '1'])
    expect(range('Repeat penalty')).toEqual(['0.8', '2'])
  })

  it('keeps the Python time limit when its field is emptied', async () => {
    await page(`${R}components/settings/PythonToolSection.tsx`, 'PythonToolSection')
    const limit = h.inputs[0] as NumberProps
    expect(limit).toMatchObject({ value: 60, min: 5, max: 300 })
    limit.onChange(null)
    expect(h.update).not.toHaveBeenCalled()
    limit.onChange(90)
    expect(h.update).toHaveBeenCalledWith({ python: { ...(h.state.settings as AppSettings).python, timeoutSeconds: 90 } })
  })
})
