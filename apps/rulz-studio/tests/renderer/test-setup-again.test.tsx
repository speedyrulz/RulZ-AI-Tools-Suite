import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { TestAxis, TestSpec, TestStatus } from '@shared/types'
import { ModePanel } from '@renderer/components/test/ModePanel'
import { PromptsSeeds } from '@renderer/components/test/PromptsSeeds'
import { buildSpecCached } from '@renderer/components/test/RunPanel'
import { TooltipProvider } from '@renderer/components/ui'
import { FAKE_RENTAL_SERVER_ID } from '@renderer/dev/fakeRental'
import { TEST_PROMPTS_ID, againName, dateStamp, effectiveCard, modeForSpec } from '@renderer/lib/test-spec'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useRental } from '@renderer/stores/rental'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

// Same trick as smoke.test.tsx: renderToString reads each store's current state.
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

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
beforeEach(async () => {
  h = await boot()
  useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file === 'krea2/example_style.safetensors')!)
  useTests.getState().takeFromCreate()
})
afterEach(teardown)

const tests = () => useTests.getState()
const run = (n: number): string => `krea2/example-run-a_${String(n).padStart(6, '0')}.safetensors`
const CARD = 'launcher:test-4060'

function spec(x: TestAxis, over: Partial<TestSpec> = {}): TestSpec {
  return { name: 'Old test', base: structuredClone(tests().base!), x, seeds: [5, 6], gpu: CARD, ...over }
}

const status = (s: TestSpec): TestStatus => ({ run: { id: 't1', createdAt: 1, spec: s, cols: [], rows: [], cells: [] }, cells: [], needsGrid: false })

/** The spec Run would send for what is on the page now. */
function pageSpec(): TestSpec {
  const s = tests()
  const { servers, statuses } = useServers.getState()
  const { result } = buildSpecCached({
    mode: s.mode,
    base: s.base,
    strengthSlot: s.strengthSlot,
    strengthValues: s.strengthValues,
    ckptSlot: s.ckptSlot,
    ckptFiles: s.ckptFiles,
    ckptNone: s.ckptNone,
    x: s.x,
    y: s.y,
    promptSets: s.promptSets,
    promptSetId: s.promptSetId,
    testPrompts: s.testPrompts,
    seeds: s.seeds,
    gpu: effectiveCard(s.card, servers, statuses, useRental.getState().state?.rental ?? null),
    name: s.name,
    loras: useCatalog.getState().loras,
    recipes: useCatalog.getState().recipes,
    day: dateStamp(new Date())
  })
  if (!('spec' in result)) throw new Error(result.error)
  return result.spec
}

async function roundTrip(old: TestSpec, mode: string): Promise<void> {
  const frozen = structuredClone(old)
  // a new base in between, so nothing is left over from the form the spec came from
  tests().takeFromCreate()
  await tests().setUpAgain(status(old))
  expect(tests().mode).toBe(mode)
  expect(pageSpec()).toEqual({ ...frozen, name: 'Old test (again)' })
  expect(old).toEqual(frozen)
}

describe('set up again: the same spec comes back', () => {
  it('strength sweep, with a prompt set of its own', async () => {
    await roundTrip(spec({ kind: 'loraStrength', loraIndex: 0, values: [0, 0.6] }, { prompts: ['one', 'two'] }), 'strength')
    expect(tests().promptSetId).toBe(TEST_PROMPTS_ID)
    expect(tests().formRequest).toBe(true)
    expect(useApp.getState().page).toBe('test')
    expect(tests().setupNotes).toEqual([])
    expect(html(PromptsSeeds)).toContain('Prompts from this test (2)')
  })

  it('checkpoint compare, with the column without the LoRA, the order kept and the run picked', async () => {
    await roundTrip(spec({ kind: 'loraFile', loraIndex: 0, files: ['', run(1500), run(500)] }), 'checkpoints')
    expect(tests().ckptGroupStem).toBe('krea2/example-run-a')
    expect(tests().missingFiles).toEqual([])
  })

  it('checkpoint compare with a file that is in no run', async () => {
    const files = ['krea2/example_detail.safetensors', run(500)]
    await roundTrip(spec({ kind: 'loraFile', loraIndex: 0, files }), 'checkpoints')
    await tests().loadGroups(CARD)
    expect(tests().ckptFiles).toEqual(files)
    expect(tests().missingFiles).toEqual([])
  })

  const axes: TestAxis[] = [
    { kind: 'loraFile', loraIndex: 0, files: [run(500), ''] },
    { kind: 'loraStrength', loraIndex: 0, values: [0.2, 1] },
    { kind: 'variant', variantIds: ['int8'] },
    { kind: 'steps', values: [4, 8] },
    { kind: 'guidance', values: [1, 2.5] },
    { kind: 'sampler', values: ['euler'] },
    { kind: 'seed', values: [3, 4] },
    { kind: 'promptReplace', find: 'a', replacements: ['b', ''] }
  ]
  for (const axis of axes) {
    it(`X/Y with ${axis.kind} on the columns and on the rows`, async () => {
      const other: TestAxis = axis.kind === 'steps' ? { kind: 'guidance', values: [1] } : { kind: 'steps', values: [4] }
      // a seed on an axis: the seed list is the base seed alone
      const seedsFor = axis.kind === 'seed' ? { seeds: [Number(tests().base!.values.seed)] } : {}
      await roundTrip(spec(axis, { y: other, ...seedsFor }), 'xy')
      await roundTrip(spec(other, { y: axis, ...seedsFor }), 'xy')
    })
  }

  it('falls back to X/Y when the special kinds cannot hold the spec', () => {
    expect(modeForSpec(spec({ kind: 'loraFile', loraIndex: 0, files: [run(500), ''] }))).toBe('xy')
    expect(modeForSpec(spec({ kind: 'loraStrength', loraIndex: 0, values: [1] }, { y: { kind: 'steps', values: [4] } }))).toBe('xy')
  })

  it('selects a saved set with exactly these prompts, and keeps them when that set is removed', async () => {
    const set = tests().promptSets[0]
    await roundTrip(spec({ kind: 'steps', values: [4] }, { prompts: [...set.prompts] }), 'xy')
    expect(tests().promptSetId).toBe(set.id)
    await tests().removePromptSet(set.id)
    expect(tests().promptSetId).toBe(TEST_PROMPTS_ID)
    expect(pageSpec().prompts).toEqual(set.prompts)
  })

  it('a new base drops the prompts of the test', async () => {
    await tests().setUpAgain(status(spec({ kind: 'steps', values: [4] }, { prompts: ['one'] })))
    tests().takeFromCreate()
    expect(tests().testPrompts).toBeNull()
    expect(tests().promptSetId).toBe('')
  })
})

describe('what no longer exists is named', () => {
  it('leaves a missing checkpoint file out and says which', async () => {
    await tests().setUpAgain(status(spec({ kind: 'loraFile', loraIndex: 0, files: [run(500), 'krea2/gone_000100.safetensors'] })))
    expect(tests().ckptFiles).toEqual([run(500)])
    expect(tests().missingFiles).toEqual(['krea2/gone_000100.safetensors'])
    expect(html(ModePanel)).toContain('taken out of the test: krea2/gone_000100.safetensors')
  })

  it('keeps the files when the list is not known', async () => {
    h.fake.models.loras = async () => []
    await tests().setUpAgain(status(spec({ kind: 'loraFile', loraIndex: 0, files: ['krea2/gone_000100.safetensors'] })))
    expect(tests().ckptFiles).toHaveLength(1)
    expect(tests().missingFiles).toEqual([])
  })

  it("keeps the files while the test's own card is offline: another card's list says nothing about them", async () => {
    useServers.setState((s) => ({ statuses: s.statuses.map((x) => (x.id === CARD ? { ...x, online: false } : x)) }))
    await tests().setUpAgain(status(spec({ kind: 'loraFile', loraIndex: 0, files: [run(500), 'krea2/only-there_000100.safetensors'] })))
    await tests().loadGroups()
    expect(tests().ckptFiles).toEqual([run(500), 'krea2/only-there_000100.safetensors'])
    expect(tests().missingFiles).toEqual([])
    expect(tests().setupNotes.join(' ')).toContain('offline')
  })

  it('names a missing model file, and forgets what one card did not have when another is chosen', async () => {
    const s = spec({ kind: 'loraFile', loraIndex: 0, files: [run(500), 'krea2/gone_000100.safetensors'] })
    const slot = useCatalog.getState().recipes.find((r) => r.id === s.base.recipeId)!.modelSlots[0].slot
    s.base.models[slot] = 'deleted-model.safetensors'
    await tests().setUpAgain(status(s))
    expect(tests().setupNotes.join(' ')).toContain('deleted-model.safetensors')
    expect(tests().missingFiles).toHaveLength(1)
    tests().setCard('both')
    expect(tests().missingFiles).toEqual([])
  })

  it('says so when a normal look at the list drops a file', async () => {
    useTests.setState({ ckptFiles: ['krea2/gone_000100.safetensors', run(500)] })
    await tests().loadGroups()
    expect(tests().ckptFiles).toEqual([run(500)])
    expect(tests().missingFiles).toEqual(['krea2/gone_000100.safetensors'])
  })

  it('names a missing LoRA of the base, variant, recipe and card', async () => {
    const s = spec({ kind: 'steps', values: [4] }, { gpu: 'launcher:nobody' })
    s.base.loras = [{ file: 'krea2/lost.safetensors', strength: 1, triggers: [] }]
    s.base.variantId = 'nope'
    await tests().setUpAgain(status(s))
    const notes = tests().setupNotes.join(' ')
    for (const text of ['krea2/lost.safetensors', 'variant nope', 'not in the server list']) expect(notes).toContain(text)
    expect(tests().card).toBeNull()
    s.base.recipeId = 'old-recipe'
    await tests().setUpAgain(status(s))
    expect(tests().setupNotes.join(' ')).toContain('old-recipe is not installed')
  })

  it('never picks a rental in place of a gone card, and drops a gone rental', async () => {
    useRental.setState({ loaded: true })
    await tests().setUpAgain(status(spec({ kind: 'steps', values: [4] }, { gpu: FAKE_RENTAL_SERVER_ID })))
    expect(tests().card).toBeNull()
    expect(tests().setupNotes.join(' ')).toContain('costs money')
  })

  it('gives a typed name (again) and leaves a default name to the page', () => {
    expect(againName('Mine', ['Mine (again)'])).toBe('Mine (again 2)')
    expect(againName('Mine (again)', ['Mine (again)'])).toBe('Mine (again 2)')
    expect(againName('Strength sweep · x · 2026-01-02', [])).toBeNull()
    expect(againName('n'.repeat(80), [])).toHaveLength(80)
  })
})
