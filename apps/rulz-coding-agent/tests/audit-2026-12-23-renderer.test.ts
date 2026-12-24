// Regression tests for the renderer fixes of the audit of 23 December 2026 that need no window
// (the ones that need real React and keys are in e2e/audit-2026-12-23.e2e.ts).
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import type { AppSettings } from '../src/shared/types'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError, info: vi.fn(), success: vi.fn() } }))

// The path is a variable so that the Node type check does not pull in the window's files or React (their types clash with it).
const load = (file: string): Promise<any> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

const pkg = (name: string): Promise<any> => import(/* @vite-ignore */ name)
const html = async (text: string): Promise<string> => {
  const { createElement } = await pkg('react')
  const { renderToStaticMarkup } = await pkg('react-dom/server')
  const { Markdown } = await load('components/Markdown.tsx')
  return renderToStaticMarkup(createElement(Markdown, { text }))
}

describe('a reply with very deep nesting', () => {
  it.each([
    ['quotes', '>'.repeat(3000)],
    ['spaced quotes', '> '.repeat(3000) + 'x'],
    ['bullets', '- '.repeat(1000) + 'x'],
    ['stars', '* '.repeat(10_000) + 'x'],
    ['numbers', '1. '.repeat(1000)],
    ['mixed', '> - 1. '.repeat(1000)],
    ['on a later line', `Hello\r\n\r\n${'+ '.repeat(1000)}`],
    ['an indented list', Array.from({ length: 400 }, (_, i) => `${'  '.repeat(i)}- item`).join('\n')]
  ])('is shown as plain text, and fast: %s', async (_name, text) => {
    const started = Date.now()
    const out = await html(text)
    expect(out).toContain('whitespace-pre-wrap')
    expect(out).not.toMatch(/<(ul|ol|blockquote)/)
    expect(Date.now() - started).toBeLessThan(3000)
  })

  it('leaves normal text alone', async () => {
    const list = Array.from({ length: 20 }, (_, i) => `${'  '.repeat(i)}- item`).join('\n')
    expect((await html(list)).match(/<ul/g)).toHaveLength(20)
    expect(await html('- - - - '.repeat(100))).toContain('<hr')
    expect(await html(`- one\n- two\n${'- three\n'.repeat(500)}`)).toContain('<ul')
    const code = await html(`\`\`\`\n${' '.repeat(300)}x\n\`\`\``)
    expect(code).toContain('hljs')
    expect(await html('**bold** and -----------')).toContain('<strong>bold</strong>')
  })
})

describe('whole-number model settings', () => {
  it('are rounded, so the settings file keeps them', async () => {
    const { withSampling } = await load('lib/sampling.ts')
    expect(withSampling({ m: { topK: 20 } }, 'm', 'topK', 40.5)).toEqual({ m: { topK: 41 } })
    expect(withSampling({}, 'm', 'maxOutputTokens', 300.2)).toEqual({ m: { maxOutputTokens: 300 } })
    expect(withSampling({}, 'm', 'temperature', 0.35)).toEqual({ m: { temperature: 0.35 } })
  })
})

describe('the window and the main process', () => {
  const listeners: Record<string, (p: unknown) => void> = {}
  const toggle = vi.fn()
  let handlers: Record<string, (...a: unknown[]) => unknown> = {}
  beforeEach(() => {
    vi.resetModules()
    toastError.mockClear()
    toggle.mockClear()
    handlers = {}
    const rulz = {
      invoke: async (c: string, ...a: unknown[]) => handlers[c]?.(...a),
      on: (c: string, f: (p: unknown) => void) => ((listeners[c] = f), () => undefined)
    }
    vi.stubGlobal('window', { rulz, matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })
    vi.stubGlobal('document', { documentElement: { classList: { toggle } } })
  })

  it('takes over settings changed on the phone', async () => {
    const saved: AppSettings = { ...DEFAULT_SETTINGS, approval: 'careful', theme: 'dark' }
    handlers = { 'settings:get': () => saved, 'server:status': () => ({ status: 'connected', url: '', models: [] }) }
    const { useApp } = await load('stores/app.ts')
    await useApp.getState().init()
    expect(useApp.getState().settings?.approval).toBe('careful')
    listeners['settings:changed']?.({ ...saved, approval: 'handsoff', theme: 'light' })
    expect(useApp.getState().settings?.approval).toBe('handsoff')
    expect(toggle).toHaveBeenLastCalledWith('dark', false)
  })

  it.each([
    ['task:stop', 'stop'],
    ['task:interrupt', 'interrupt'],
    ['task:cancelNote', 'cancelNote']
  ] as const)('says why %s was refused', async (channel, action) => {
    const { useWorkspace } = await load('stores/workspace.ts')
    useWorkspace.setState({ project: { path: 'C:\\P\\A', name: 'A', lastOpened: 1 } })
    const unhandled = vi.fn()
    process.on('unhandledRejection', unhandled)
    handlers[channel] = () => { throw new Error('A practice run is going on.') }
    useWorkspace.getState()[action]('n1')
    await new Promise((r) => setTimeout(r, 20))
    process.off('unhandledRejection', unhandled)
    expect(toastError.mock.calls).toEqual([['A practice run is going on.']])
    expect(unhandled).not.toHaveBeenCalled()
  })
})

describe('install.bat', () => {
  const bat = readFileSync(resolve(__dirname, '../install.bat'), 'utf8')
  it('stops on a Node.js older than 22.12', () => {
    const code = /^node -e "(.+)"\r?$/m.exec(bat)?.[1]
    expect(code).toBeTruthy()
    const run = (node: string): number => {
      let exit = -1
      new Function('process', code!)({ versions: { node }, exit: (n: number) => (exit = n) })
      return exit
    }
    expect(['18.20.0', '22.11.0', '22.12.0', '24.1.0'].map(run)).toEqual([1, 1, 0, 0])
    expect(bat.indexOf('node -e')).toBeLessThan(bat.indexOf('npm install'))
  })
  it('keeps Windows line ends', () => {
    expect(bat.replaceAll('\r\n', '')).not.toMatch(/[\r\n]/)
  })
})
