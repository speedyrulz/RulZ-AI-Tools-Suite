import type { LikenessRecord, LikenessResult, PictureScore } from '@shared/likeness'
import type { JobSettings, LibraryItem, TestAxis, TestStatus } from '@shared/types'
import { createElement, type ReactElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ColumnForm, saveColumnLook, sweepColumn, UseColumn, useColumnDialog } from '@renderer/components/test/UseColumn'
import { TooltipProvider } from '@renderer/components/ui'
import { bestColumn, columnPictures, readColumnSettings, rowChoices, sweepLora } from '@renderer/lib/testColumn'
import { useApp } from '@renderer/stores/app'
import { useCreate } from '@renderer/stores/create'
import { usePresets } from '@renderer/stores/presets'
import { useTests } from '@renderer/stores/tests'
import { boot, teardown } from './helpers'

// Same trick as test-page.test.tsx: renderToString reads each store's current state.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: ReactElement): string => renderToString(createElement(TooltipProvider, null, el)).replaceAll('<!-- -->', '')

const column = (): JobSettings => ({
  recipeId: 'krea2-turbo-t2i',
  recipeVersion: 1,
  variantId: useCreate.getState().variantId,
  values: { prompt: 'from the test', seed: 99, steps: 11, width: 512, height: 768 },
  models: { ...useCreate.getState().models },
  loras: [{ file: 'krea2/example_style.safetensors', strength: 0.75, triggers: ['examplestyle'] }]
})

/** 2 columns, one row per y value (or one row). */
function makeTest(y?: TestAxis, states: ('done' | 'failed')[] = []): TestStatus {
  const ys = y && y.kind === 'steps' ? y.values.length : 1
  const cells = Array.from({ length: ys }, (_, row) => [0, 1].map((col) => ({ col, row, jobId: `j${row}${col}` }))).flat()
  return {
    run: {
      id: 't1',
      createdAt: 1,
      spec: { name: 'T', base: column(), x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] }, ...(y ? { y } : {}), seeds: [1], gpu: 'both' },
      cols: ['0.5', '1.0'],
      rows: ys > 1 ? ['10 steps', '20 steps'] : [''],
      cells
    },
    cells: cells.map((_c, i) => ({ state: states[i] ?? 'done', itemId: (states[i] ?? 'done') === 'done' ? `i${i}` : undefined })),
    needsGrid: false
  }
}

const score = (n: number): PictureScore => ({ face: n, secondFace: null, body: null, overall: n, overallSecond: null })
function record(a: number, b: number): LikenessRecord {
  const col = (n: number) => ({ ...score(n), pictures: 1, withFace: 1, min: n, max: n, baseline: false })
  const result = { at: 1, zeroPoint: 'usual', secondFace: false, notes: [], cells: [score(a), score(b)], columns: [col(a), col(b)] } as unknown as LikenessResult
  return { testId: 't1', person: { id: 'p', name: 'Anna', photos: [], bodyPhotos: [] }, phase: 'done', result }
}

beforeEach(async () => {
  await boot()
  useColumnDialog.getState().close()
})
afterEach(teardown)

describe('which column and which picture', () => {
  it('names a best column only when the score view does', () => {
    const t = makeTest()
    expect(bestColumn(t.run, undefined)).toBeNull()
    // one pair of pictures: the score view calls that weak, so nothing is chosen for the user
    expect(bestColumn(t.run, record(40, 80))).toBeNull()
    const many = structuredClone(t.run)
    many.rows = ['a', 'b', 'c', 'd']
    many.spec.seeds = [1, 2, 3, 4]
    many.cells = many.rows.flatMap((_r, row) => [0, 1].map((col) => ({ col, row, jobId: `j${row}${col}` })))
    const r = record(40, 80)
    r.result!.cells = many.rows.flatMap(() => [score(40), score(80)])
    for (const c of r.result!.columns) Object.assign(c, { pictures: 4, withFace: 4 })
    expect(bestColumn(many, r)).toBe(1)
    expect(bestColumn(t.run, record(60, 60))).toBeNull()
  })

  it('asks for a y value only when it is not the prompt or the seed', () => {
    expect(rowChoices(makeTest({ kind: 'steps', values: [10, 20] }).run)).toEqual(['10 steps', '20 steps'])
    expect(rowChoices(makeTest({ kind: 'seed', values: [1, 2] }).run)).toEqual([])
    expect(rowChoices(makeTest().run)).toEqual([])
    expect(columnPictures(makeTest({ kind: 'steps', values: [10, 20] }), 1, 1)).toEqual(['i3'])
  })

  it('takes the first picture the library still has', async () => {
    const item = { settings: column() } as LibraryItem
    const found = await readColumnSettings(['a', 'b'], async (id) => (id === 'b' ? item : null))
    expect(found).toEqual({ settings: item.settings })
    expect(await readColumnSettings(['a'], async () => null)).toMatchObject({ error: expect.stringContaining('left in the library') })
  })

  it('sweeps the compared LoRA, else the only one, else asks', () => {
    const t = makeTest()
    const two = { ...column(), loras: [{ file: 'other.safetensors', strength: 1, triggers: [] }, ...column().loras] }
    expect(sweepLora(t.run, two, 0, null)).toBe(1)
    const stepsOnly = { ...t.run, spec: { ...t.run.spec, x: { kind: 'steps' as const, values: [1, 2] } } }
    expect(sweepLora(stepsOnly, two, 0, null)).toBeNull()
    expect(sweepLora(stepsOnly, column(), 0, null)).toBe(0)
    // the column without the compared LoRA: the one that is left was not what the test was about
    const files = { ...t.run, spec: { ...t.run.spec, x: { kind: 'loraFile' as const, loraIndex: 0, files: ['', 'a.safetensors'] } } }
    expect(sweepLora(files, column(), 0, null)).toBeNull()
  })
})

describe('the actions', () => {
  it('puts the settings on Create and keeps the prompt, seed and text around it', () => {
    useCreate.setState({ values: { ...useCreate.getState().values, prompt: 'mine' }, seed: 5, seedMode: 'random', before: 'B', after: 'A', wildcards: true })
    expect(useCreate.getState().applySettings(column())).toBe(true)
    const c = useCreate.getState()
    expect(c.values).toMatchObject({ prompt: 'mine', steps: 11, width: 512 })
    expect(c).toMatchObject({ seed: 5, seedMode: 'random', before: 'B', after: 'A', wildcards: true })
    expect(c.buildSettings()?.loras).toEqual(column().loras)
    expect(useApp.getState().page).toBe('create')
  })

  it('changes nothing on Create when the variant is not in the recipe any more', () => {
    const was = useCreate.getState().variantId
    expect(useCreate.getState().applySettings({ ...column(), variantId: 'renamed' })).toBe(false)
    expect(useCreate.getState().variantId).toBe(was)
  })

  it('saves a look without prompt and seed, and the page does not follow it', async () => {
    const before = useCreate.getState().lookId
    expect(await saveColumnLook(' From a test ', column())).toBe(true)
    const look = usePresets.getState().looks.find((l) => l.name === 'From a test')!
    expect(look.settings.values.prompt).toBeUndefined()
    expect(look.settings.values.seed).toBeUndefined()
    expect(useCreate.getState().lookId).toBe(before)
  })

  it('takes the column to the Test page as a strength sweep', () => {
    useTests.setState({ mode: 'xy' })
    sweepColumn(column(), 0)
    expect(useTests.getState()).toMatchObject({ mode: 'strength', strengthSlot: 0, base: column() })
    expect(useApp.getState().page).toBe('test')
  })
})

describe('the window', () => {
  it('has a button only on a finished test', () => {
    expect(html(createElement(UseColumn, { status: makeTest() }))).toContain('Use a column')
    expect(html(createElement(UseColumn, { status: makeTest(undefined, ['failed', 'failed']) }))).toBe('')
    const running = makeTest()
    running.cells[0] = { state: 'running' }
    expect(html(createElement(UseColumn, { status: running }))).toBe('')
  })

  it('starts on the column asked for, and says why one cannot be used', () => {
    const status = makeTest(undefined, ['failed', 'done'])
    const out = html(createElement(ColumnForm, { status, initial: 1, onDone: () => undefined }))
    expect(out).toContain('<option value="1" selected="">1.0</option>')
    expect(out).toContain('Cannot be used: 0.5: its pictures failed.')
  })

  it('offers no Create or look for a test on an edit', () => {
    const status = makeTest()
    status.run.spec.base.recipeId = 'upscale-model'
    const out = html(createElement(ColumnForm, { status, initial: null, onDone: () => undefined }))
    expect(out).not.toContain('Use on Create')
    expect(out).not.toContain('Save as look')
    expect(out).toContain('This test starts from a picture edit')
  })
})
