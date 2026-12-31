import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// The task screen's top bar: the model on its own line, one status line under it, and no heading in capitals. The real
// components are run by a small stand-in for React's hooks (no DOM needed), as in audit-2026-12-27-uiux.test.ts.

const h = vi.hoisted(() => {
  const none = (): undefined => undefined
  ;(globalThis as any).window = { matchMedia: () => ({ matches: false, addEventListener: none }), addEventListener: none, removeEventListener: none }
  ;(globalThis as any).document = { visibilityState: 'visible', addEventListener: none, removeEventListener: none, createElement: () => ({}), documentElement: { classList: { toggle: none, add: none, remove: none } } }
  return { at: 0, slots: [] as any[] }
})

vi.mock('react', async (orig) => {
  const r: any = await orig()
  const useState = (init: any): any => {
    const i = h.at++
    if (i === h.slots.length) h.slots.push(typeof init === 'function' ? init() : init)
    return [h.slots[i], () => undefined]
  }
  const o = { ...r, useState, useRef: (init: any) => ({ current: init }), useMemo: (fn: any) => fn(), useCallback: (fn: any) => fn, useEffect: () => undefined, useLayoutEffect: () => undefined }
  return { ...o, default: o }
})
vi.mock('zustand', async () => {
  const { createStore } = await import('zustand/vanilla')
  return { create: (init: any) => { const s = createStore(init); return Object.assign((sel?: any) => (sel ? sel(s.getState()) : s.getState()), s) } }
})
vi.mock('sonner', () => ({ toast: Object.assign(() => undefined, { error: () => undefined, success: () => undefined }) }))
vi.mock('../src/lib/api', () => ({ invoke: async () => null, on: () => () => undefined, errorMessage: (e: any) => String(e?.message ?? e) }))

import { TopBar } from '../src/components/ui'
import { formatTokens } from '../src/lib/format'
import { Workspace } from '../src/pages/Workspace'
import { useApp } from '../src/stores/app'
import { useWorkspace } from '../src/stores/workspace'

function elements(n: any, out: any[] = []): any[] {
  if (Array.isArray(n)) n.forEach((x) => elements(x, out))
  else if (n && typeof n === 'object' && 'props' in n) {
    out.push(n)
    elements(n.props.children, out)
  }
  return out
}
const text = (n: any): string => (Array.isArray(n) ? n.map(text).join('') : n && typeof n === 'object' ? text(n.props?.children) : typeof n === 'string' || typeof n === 'number' ? String(n) : '')
const draw = (component: any, props: any = {}): any => {
  h.at = 0
  h.slots = []
  return component(props)
}
const inside = (tree: any, name: string): any => elements(tree).find((e) => typeof e.type === 'function' && e.type.name === name)

const header = (): any => draw(inside(draw(Workspace), 'Header').type)
/** The model button and its two lines: the model, and the status under it (undefined when there is nothing to say). */
function line() {
  const tree = draw(inside(header(), 'ModelLine').type)
  const buttons = elements(tree).filter((e) => e.type === 'button')
  expect(buttons).toHaveLength(1)
  const lines = elements(buttons[0]).filter((e) => String(e.props.className ?? '').includes('leading-[calc(17/15)]'))
  return { button: buttons[0], model: lines[0], status: lines[1], lines: lines.length }
}

const USED = (pct: number): any => ({ used: (32768 * pct) / 100, size: 32768 })
const OF = ` of ${formatTokens(32768)}`
const show = (settings: any, models: any[], pct: number | null = 64): void => {
  useApp.setState({ settings, connection: { status: 'connected', url: '', models } as any, activity: 'idle' as any })
  useWorkspace.setState({ context: pct === null ? null : USED(pct) })
}
const LOCAL = { id: 'qwen3-coder-30b-instruct', loaded: true }
const CLOUD = { id: 'openrouter/anthropic/claude-sonnet-5', loaded: false, cloud: { provider: 'OpenRouter', free: false } }
const RENTAL = { id: 'devstral-small-2', loaded: true, rental: { label: 'RTX 5090', reconnecting: false } }

beforeEach(() => {
  useWorkspace.setState({ project: { path: 'C:\\a', name: 'To Do List', lastOpened: 0 } as any, context: null })
})

describe('the status line under the model', () => {
  it('says only the memory share for a model on the computer', () => {
    show({ model: LOCAL.id }, [LOCAL])
    const l = line()
    expect(text(l.model)).toBe('qwen3-coder-30b-instruct, ready ')
    expect(text(l.status)).toBe(`Memory 64%${OF}`)
    expect(text(l.button)).toBe(`Change the AI model: qwen3-coder-30b-instruct, ready Memory 64%${OF}`)
    expect(l.button.props['aria-label']).toBeUndefined()
  })

  it('says where the model is when it is not on the computer', () => {
    show({ model: CLOUD.id, modelCloud: true }, [CLOUD])
    expect(text(line().status)).toBe(`Sent to OpenRouter · memory 64%${OF}`)
    // The two lines are boxes of their own, so a screen reader puts a space between them.
    expect(text(line().button)).toBe(`Change the AI model: claude-sonnet-5Sent to OpenRouter · memory 64%${OF}`)
    show({ model: RENTAL.id, modelRental: true }, [RENTAL])
    expect(text(line().status)).toBe(`On a rental · memory 64%${OF}`)
    show({ model: RENTAL.id, modelRental: true }, [{ ...RENTAL, rental: { label: '', reconnecting: true } }])
    expect(text(line().status)).toBe(`Rental reconnecting · memory 64%${OF}`)
  })

  it('says what is wrong with a chosen model that cannot be used', () => {
    show({ model: CLOUD.id }, [CLOUD])
    expect(text(line().status)).toBe(`Choose it again · memory 64%${OF}`)
    show({ model: CLOUD.id, modelCloud: true }, [])
    expect(text(line().status)).toBe(`Not on OpenRouter now · memory 64%${OF}`)
    show({ model: RENTAL.id, modelRental: true }, [LOCAL])
    expect(text(line().status)).toBe(`Not on a rental now · memory 64%${OF}`)
  })

  it('is left out when there is nothing to say, and the touch area then reaches further', () => {
    show({ model: LOCAL.id }, [LOCAL], null)
    const l = line()
    expect(l.lines).toBe(1)
    expect(text(l.button)).toBe('Change the AI model: qwen3-coder-30b-instruct, ready ')
    expect(l.button.props.className).toContain('after:-bottom-4')
    show({ model: LOCAL.id }, [LOCAL])
    expect(line().button.props.className).toContain('after:-bottom-1.5')
    show({ model: CLOUD.id, modelCloud: true }, [CLOUD], null)
    expect(text(line().status)).toBe('Sent to OpenRouter')
  })

  it('shows "No model" and the memory share when none is chosen', () => {
    show({ model: '' }, [])
    const l = line()
    expect(text(l.model)).toContain('No model')
    expect(text(l.status)).toBe(`Memory 64%${OF}`)
  })

  it('colours the memory share, keeps it whole, and leaves its size off a narrow screen', () => {
    const share = (pct: number): any => {
      show({ model: CLOUD.id, modelCloud: true }, [CLOUD], pct)
      return elements(line().status).find((e) => /memory/.test(text(e)) && String(e.props.className).includes('shrink-0'))
    }
    expect(share(90).props.className).toContain('text-danger-text')
    expect(share(64).props.className).toContain('text-warn-text')
    expect(share(30).props.className).not.toMatch(/danger|warn/)
    expect(elements(share(64)).find((e) => text(e) === OF).props.className).toBe('max-[439px]:sr-only')
  })
})

describe('the top bar', () => {
  it('is taller on the task screen only', () => {
    expect(inside(header(), 'TopBar').props.tall).toBe(true)
    const row = (tall?: boolean): string => elements(TopBar({ children: null, tall })).find((e) => e.type === 'div').props.className
    expect(row().split(' ')).toContain('h-14')
    // At least 68px, not exactly: with the phone's text size set large, three lines need more.
    expect(row(true).split(' ')).toEqual(expect.arrayContaining(['h-auto', 'min-h-17']))
    expect(row(true).split(' ')).not.toContain('h-14')
    for (const page of ['Projects', 'Settings']) expect(readFileSync(join(__dirname, '../src/pages', `${page}.tsx`), 'utf8')).not.toContain('<TopBar tall')
  })
})

describe('headings', () => {
  it('are never set in capitals', () => {
    const src = join(__dirname, '../src')
    const files = (readdirSync(src, { recursive: true }) as string[]).filter((f) => /\.(tsx|css)$/.test(f) && !f.startsWith('shared'))
    expect(files.length).toBeGreaterThan(20)
    expect(files.filter((f) => /\buppercase\b|text-transform/.test(readFileSync(join(src, f), 'utf8')))).toEqual([])
  })
})
