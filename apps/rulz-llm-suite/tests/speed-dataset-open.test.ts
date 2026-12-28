// Opening a big dataset run shows its first rows at once and adds the others right after, instead of building up to 200
// inputs with all their outputs before anything is painted. What the page shows in the end is the same.
import { act, createElement, useLayoutEffect, type ComponentType } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { DatasetItem, DatasetRun } from '@shared/dataset'
import { miniDom, type MiniNode } from './helpers/miniDom'

const cls = (n: MiniNode): string[] => (n.getAttribute('class') ?? '').split(' ')
/** The box of one input: its header with the filled-in prompt, then its outputs. */
const inputs = (): MiniNode[] => box.all((n) => !!n.childNodes[1] && cls(n.childNodes[1]).includes('divide-y'))

/** How many inputs the page had after each change of it. */
const seen: number[] = []
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('../src/renderer/src/components/dataset/DatasetJudge', () => ({
  DatasetJudgeBar: () => {
    useLayoutEffect(() => void seen.push(inputs().length))
    return null
  },
  JudgedLine: () => null,
  judgeFilters: () => []
}))
vi.mock('../src/renderer/src/components/ui', () => {
  const Plain = ({ children }: { children?: unknown }): unknown => children ?? null
  return { Badge: Plain, Button: Plain, Dialog: () => null, Field: Plain, IconButton: () => null, Input: () => null, NumberInput: () => null, ProgressBar: () => null, Select: () => null, Switch: () => null, Textarea: () => null }
})
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { setTimeout, clearTimeout, rulz: { invoke: async () => [], on: () => () => undefined }, addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) })

const load = async <T,>(path: string): Promise<T> => (await import(/* @vite-ignore */ path)) as T
let box: MiniNode
let root: Root

/** A run over `count` inputs with two outputs each; every third input is kept, and the last input comes first in the file. */
const bigRun = (count: number): DatasetRun => {
  const items: DatasetItem[] = []
  for (let i = count - 1; i >= 0; i--)
    for (const sample of [0, 1]) items.push({ id: `${i}-${sample}`, input: i, modelId: 'm', sample, seed: 1, state: 'done', output: `output ${sample} of <${i}é>`, edited: null, verdict: i % 3 ? null : 'keep', error: null, stopReason: 'stop', tokens: 1, tokensPerSecond: null } as unknown as DatasetItem)
  return { id: `run-${count}`, title: 'Big', createdAt: 1, updatedAt: 1, config: { template: 'About {{text}}', systemPrompt: '', models: [{ modelId: 'm' }], samples: 2 }, inputs: Array.from({ length: count }, (_, i) => ({ text: `topic ${i}` })), items, status: 'done', note: null } as unknown as DatasetRun
}
const expected = (ids: number[]): string[] => ids.map((i) => `#${i + 1} About topic ${i}m · output 1output 0 of <${i}é>m · output 2output 1 of <${i}é>`)
const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i)

const show = async (run: DatasetRun): Promise<void> => {
  const { useDataset } = await load<{ useDataset: { setState: (s: unknown) => void } }>('../src/renderer/src/stores/dataset.ts')
  const { DatasetPage } = await load<{ DatasetPage: ComponentType }>('../src/renderer/src/pages/DatasetPage.tsx')
  seen.length = 0
  await act(async () => {
    useDataset.setState({ run, list: [], live: {}, init: async () => undefined })
    root.render(createElement(DatasetPage))
  })
}

beforeEach(async () => {
  box = miniDom()
  const { createRoot } = await import('react-dom/client')
  root = createRoot(box as unknown as Element)
})
afterEach(async () => act(async () => root.unmount()))

describe('opening a dataset run', () => {
  it('shows the first inputs before the others are built', async () => {
    await show(bigRun(300))
    expect(seen[0]).toBe(10)
    expect(seen.length).toBeGreaterThan(2)
    expect(seen).toEqual([...seen].sort((a, b) => a - b))
    expect(seen.at(-1)).toBe(200)
  })

  it('ends with the same rows in the same order, at most 200 inputs', async () => {
    for (const count of [0, 1, 10, 11, 200, 201]) {
      await show(bigRun(count))
      expect(inputs().map((n) => n.textContent)).toEqual(expected(range(Math.min(count, 200))))
      expect(box.textContent.includes('Nothing here.')).toBe(count === 0)
      expect(box.textContent.includes('Showing the first 200 inputs.')).toBe(count > 200)
    }
  })

  it('shows all matching rows after a change of the filter and in a run opened next', async () => {
    await show(bigRun(90))
    const press = async (label: string): Promise<void> => {
      await act(async () => box.button(label)!.click())
    }
    await press('Kept')
    expect(inputs().map((n) => n.textContent)).toEqual(expected(range(90).filter((i) => i % 3 === 0)))
    await press('All')
    expect(inputs()).toHaveLength(90)
    await show(bigRun(60))
    expect(seen[0]).toBe(10)
    expect(inputs().map((n) => n.textContent)).toEqual(expected(range(60)))
  })
})
