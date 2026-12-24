import type { JobSettings, TestSpec, TestStatus } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TestList } from '@renderer/components/test/TestList'
import { sweepColumn } from '@renderer/components/test/UseColumn'
import { TooltipProvider } from '@renderer/components/ui'
import { TEST_PROMPTS_ID, promptsFor } from '@renderer/lib/test-spec'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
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

const list = (): string =>
  renderToString(createElement(TooltipProvider, null, createElement(TestList))).replaceAll('<!-- -->', '')

beforeEach(async () => {
  await boot()
  useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file === 'krea2/example_style.safetensors')!)
  useTests.getState().takeFromCreate()
})
afterEach(teardown)

const tests = () => useTests.getState()

function status(state: 'done' | 'running', over: Partial<TestSpec> = {}): TestStatus {
  const spec: TestSpec = {
    name: 'Old test',
    base: structuredClone(tests().base!),
    x: { kind: 'loraStrength', loraIndex: 0, values: [0.5] },
    seeds: [5],
    gpu: 'both',
    ...over
  }
  return {
    run: { id: 't1', createdAt: 1, spec, cols: ['0.5'], rows: [''], cells: [{ col: 0, row: 0, jobId: 'j' }] },
    cells: [{ state, itemId: state === 'done' ? 'i' : undefined }],
    needsGrid: false
  }
}

const column = (): JobSettings => structuredClone(tests().base!)

describe('the buttons of a test row', () => {
  it('offers both on a finished test, and only Set up again on a running one', () => {
    useTests.setState({ tests: [status('done')] })
    expect(list()).toContain('Use a column')
    expect(list()).toContain('Set up again')
    useTests.setState({ tests: [status('running')] })
    expect(list()).not.toContain('Use a column')
    expect(list()).toContain('Set up again')
  })
})

describe('Sweep its strength after Set up again', () => {
  it('drops the prompts and notes of the test, and asks the page to scroll to the form', async () => {
    const old = status('done', { prompts: ['only in this test'], gpu: 'launcher:nobody' })
    await tests().setUpAgain(old)
    expect(tests().promptSetId).toBe(TEST_PROMPTS_ID)
    expect(tests().setupNotes.length).toBeGreaterThan(0)
    useTests.setState({ missingFiles: ['krea2/gone.safetensors'] })
    tests().formShown()

    sweepColumn(column(), 0)

    const s = tests()
    expect(s).toMatchObject({ mode: 'strength', testPrompts: null, promptSetId: '', setupNotes: [], missingFiles: [], name: null, formRequest: true })
    expect(promptsFor(s.promptSets, s.promptSetId, s.testPrompts)).toEqual([])
  })

  it('works on copies: editing the form changes neither the test nor the column', async () => {
    const old = status('done', { prompts: ['one'] })
    const frozen = structuredClone(old)
    await tests().setUpAgain(old)
    tests().base!.loras[0].strength = 0.1
    tests().strengthValues.push(2)
    tests().testPrompts!.push('two')
    tests().seeds.push(9)
    expect(old).toEqual(frozen)

    const settings = column()
    const before = structuredClone(settings)
    sweepColumn(settings, 0)
    tests().base!.loras[0].strength = 0.2
    expect(settings).toEqual(before)
  })
})
