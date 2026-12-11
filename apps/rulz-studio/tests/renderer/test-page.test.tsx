import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Grid } from '@renderer/components/gallery/Grid'
import { GridInfo } from '@renderer/components/gallery/Detail'
import { NavRail } from '@renderer/components/shell/NavRail'
import { BasePanel } from '@renderer/components/test/BasePanel'
import { ModePanel } from '@renderer/components/test/ModePanel'
import { PromptsSeeds } from '@renderer/components/test/PromptsSeeds'
import { TestList } from '@renderer/components/test/TestList'
import { TooltipProvider } from '@renderer/components/ui'
import { TestPage } from '@renderer/pages/TestPage'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useGallery } from '@renderer/stores/gallery'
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
})
afterEach(teardown)

describe('the Test page renders with the fake API', () => {
  it('shows the empty state before settings are taken', () => {
    const out = html(BasePanel)
    expect(out).toContain('Take settings from Create')
    expect(out).toContain('No settings yet')
    expect(html(TestList)).toContain('No tests yet')
  })

  it('shows the base summary with LoRAs and strengths', () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    useTests.getState().takeFromCreate()
    const out = html(BasePanel)
    expect(out).toContain('Krea 2 Turbo')
    expect(out).toContain('example_person.safetensors')
    expect(out).toContain('at 1')
    expect(out).toContain('Taken from the Create page')
  })

  it('shows the three kinds of test and the strength chips', () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    useTests.getState().takeFromCreate()
    const out = html(ModePanel)
    for (const text of ['Strength sweep', 'Checkpoint compare', 'X/Y grid', '0.25', '1.25', 'Add strength']) expect(out).toContain(text)
  })

  it('tells a base without LoRA that a strength sweep needs one', () => {
    useTests.getState().takeFromCreate()
    expect(html(ModePanel)).toContain('have no LoRA')
  })

  it('shows the X/Y editors with the kinds the base allows', () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    useTests.getState().takeFromCreate()
    useTests.getState().setMode('xy')
    const out = html(ModePanel)
    expect(out).toContain('Columns (X)')
    expect(out).toContain('Rows (Y)')
    expect(out).toContain('LoRA strength')
    expect(out).toContain('Prompt find and replace')
    expect(out).toContain('Nothing (one row per prompt and seed)')
  })

  it('shows prompt sets and seeds', () => {
    useTests.getState().takeFromCreate()
    return useTests
      .getState()
      .load()
      .then(() => {
        const out = html(PromptsSeeds)
        expect(out).toContain('Portraits (3)')
        expect(out).toContain('Seeds (1 of 16)')
        expect(out).toContain('Add random seed')
      })
  })

  it('lists a running test with its progress and actions', async () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    useTests.getState().takeFromCreate()
    const s = useTests.getState()
    await s.run({ name: 'My sweep', base: s.base!, x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [1], gpu: 'both' })
    const out = html(TestList)
    for (const text of ['My sweep', '0 / 2 done', 'Show pictures', 'Cancel', 'Remove']) expect(out).toContain(text)
    expect(out).not.toContain('Open grid')
  })

  it('offers Draw grid again, with the reason, when the grid picture could not be saved', async () => {
    useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    useTests.getState().takeFromCreate()
    const s = useTests.getState()
    await s.run({ name: 'Needs grid', base: s.base!, x: { kind: 'steps', values: [4, 8] }, seeds: [1], gpu: 'both' })
    while (h.fake.fake.advanceTests()) await Promise.resolve()
    useTests.getState().setTests(structuredClone(h.fake.fake.state.tests))
    // the canvas cannot be made in this test run, so drawing fails: the reason is kept and shown
    await vi.waitFor(() => expect(Object.keys(useTests.getState().gridErrors)).toHaveLength(1))
    const out = html(TestList)
    expect(out).toContain('Draw grid again')
    expect(out).toContain('Grid not saved')
    expect(out).toContain('The grid picture could not be saved')
    expect(out).not.toContain('Drawing the grid')
  })

  it('has the page and the Test entry in the rail', () => {
    const rail = html(NavRail)
    expect(rail).toContain('aria-label="Test"')
    expect(rail.indexOf('aria-label="Create"')).toBeLessThan(rail.indexOf('aria-label="Test"'))
    expect(rail.indexOf('aria-label="Test"')).toBeLessThan(rail.indexOf('aria-label="Queue'))
    const page = html(TestPage)
    for (const text of ['Base settings', 'What to test', 'Prompts and seeds', 'Run', 'Tests']) expect(page).toContain(text)
  })
})

describe('the Gallery shows grids', () => {
  it('badges a grid, and its detail names the test with Show pictures and Open in Test page', async () => {
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0])
    useTests.getState().takeFromCreate()
    const s = useTests.getState()
    await s.run({ name: 'Grid test', base: s.base!, x: { kind: 'steps', values: [4, 8] }, seeds: [1], gpu: 'both' })
    while (h.fake.fake.advanceTests()) await Promise.resolve()
    await new Promise((r) => setTimeout(r, 0))
    const testId = useTests.getState().tests[0].run.id
    await h.fake.tests.saveGrid(testId, png)
    await new Promise((r) => setTimeout(r, 0))
    useGallery.setState({ filters: { ...useGallery.getState().filters, gridsOnly: true } })
    await useGallery.getState().load()
    const item = useGallery.getState().items[0]
    expect(item).toMatchObject({ kind: 'grid', testId })
    const info = html(() => createElement(GridInfo, { item }))
    expect(info).toContain('Grid test')
    expect(info).toContain('2 columns x 1 rows')
    expect(info).toContain('Show pictures')
    expect(info).toContain('Open in Test page')
    expect(html(Grid)).toContain('>Grid<')
  })
})
