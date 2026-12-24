import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RENDER_REASONS } from '@shared/testExtend'
import type { TestSpec, TestStatus } from '@shared/types'
import { ExtendNote } from '@renderer/components/test/BasePanel'
import { CountLine, askPreview } from '@renderer/components/test/RunPanel'
import { TestList } from '@renderer/components/test/TestList'
import { TooltipProvider } from '@renderer/components/ui'
import { extendedName, needsConfirm, picturesToRender, runBlocker, type PreviewState } from '@renderer/lib/test-spec'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { setGridRenderer, useTests } from '@renderer/stores/tests'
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

const html = (el: ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, el)).replaceAll('<!-- -->', '')
const list = (): string => html(createElement(TestList))

let h: Harness
let stop: () => void
beforeEach(async () => {
  h = await boot()
  stop = startEvents()
  setGridRenderer(async () => new Uint8Array([1]))
  useCreate.getState().addLora(useCatalog.getState().loras.find((l) => l.file === 'krea2/example_style.safetensors')!)
  useTests.getState().takeFromCreate()
})
afterEach(() => {
  stop()
  teardown()
})

const tests = () => useTests.getState()
const fake = () => h.fake.fake

const spec = (over: Partial<TestSpec> = {}): TestSpec => ({
  name: 'Old test',
  base: structuredClone(tests().base!),
  x: { kind: 'loraStrength', loraIndex: 0, values: [0.5, 1] },
  seeds: [5],
  gpu: 'both',
  ...over
})

/** Runs a test in the fake to its end; `failed` cells end without a picture. */
async function done(s: TestSpec, failed: number[] = []): Promise<TestStatus> {
  const st = await h.fake.tests.run(s)
  const mine = fake().state.tests.find((t) => t.run.id === st.run.id)!
  for (const i of failed) mine.cells[i] = { state: 'failed', error: 'x' }
  for (let i = 0; i < 40 && mine.cells.some((c) => c.state === 'queued' || c.state === 'running'); i++) fake().advanceTests()
  fake().emitTests()
  return tests().tests.find((t) => t.run.id === st.run.id)!
}

describe('Extend and Fill the gaps', () => {
  it('are offered on a finished test only, and the gaps only when there are some', async () => {
    const whole = await done(spec())
    expect(list()).toContain('Extend')
    expect(list()).not.toContain('Fill the gaps')
    useTests.setState({ tests: [{ ...whole, cells: [whole.cells[0], { state: 'gone' }] }] })
    expect(list()).toContain('Fill the gaps')
    useTests.setState({ tests: [{ ...whole, cells: [{ state: 'failed' }, { state: 'cancelled' }] }] })
    expect(list()).toContain('Fill the gaps')
    expect(list()).not.toContain('Extend')
    useTests.setState({ tests: [{ ...whole, cells: [whole.cells[0], { state: 'running' }] }] })
    expect(list()).not.toContain('Extend')
    expect(list()).not.toContain('Fill the gaps')
  })

  it('put the test on the page under another name, remember it, and start nothing', async () => {
    const old = await done(spec())
    const count = fake().state.tests.length
    await tests().extend(old.run.id)
    expect(tests().extending).toEqual({ testId: old.run.id, name: 'Old test' })
    expect(tests().name).toBe('Old test (extended)')
    expect(tests().strengthValues).toEqual([0.5, 1])
    expect(useApp.getState().page).toBe('test')
    expect(fake().state.tests.length).toBe(count)
    const note = html(createElement(ExtendNote))
    expect(note).toContain('Extending &quot;Old test&quot;')
    expect(note).toContain('Stop extending')
    tests().setName('Mine')
    tests().setName(null)
    expect(tests().name).toBe('Old test (extended)')
  })

  it('a test that is still being made is shown instead', async () => {
    const st = await h.fake.tests.run(spec())
    await tests().extend(st.run.id)
    expect(tests().extending).toBeNull()
    expect(h.infos.at(-1)).toContain('still being made')
    await tests().extend('nobody')
    expect(tests().extending).toBeNull()
  })

  it('ends with Stop extending, other settings from Create, Set up again, and a removed test', async () => {
    const old = await done(spec())
    const start = async (): Promise<void> => {
      await tests().extend(old.run.id)
      expect(tests().extending).not.toBeNull()
    }
    await start()
    const form = tests().strengthValues
    tests().stopExtending()
    expect(tests().extending).toBeNull()
    expect(tests().strengthValues).toBe(form)
    expect(html(createElement(ExtendNote))).not.toContain('Stop extending')
    await start()
    tests().takeFromCreate()
    expect(tests().extending).toBeNull()
    await start()
    await tests().setUpAgain(old)
    expect(tests().extending).toBeNull()
    expect(tests().name).toBe('Old test (again)')
    await start()
    fake().state.tests = fake().state.tests.filter((t) => t.run.id !== old.run.id)
    fake().emitTests()
    expect(tests().extending).toBeNull()
  })

  it('names: never the old one, and numbered when taken', () => {
    expect(extendedName('Old', [])).toBe('Old (extended)')
    expect(extendedName('Old (extended)', ['Old (extended)'])).toBe('Old (extended 2)')
    expect(extendedName('Old (again)', [])).toBe('Old (extended)')
    const long = 'x'.repeat(80)
    expect(extendedName(long, []).length).toBeLessThanOrEqual(80)
    expect(extendedName(long, [])).not.toBe(long)
  })
})

describe('the count', () => {
  it('says what is reused and rendered, and why', async () => {
    const old = await done(spec(), [1])
    const p = await askPreview(spec({ seeds: [5, 6] }), old.run.id)
    expect(p).toMatchObject({ status: 'ok', cells: 4, extend: { reused: 1, render: 3, why: [{ reason: RENDER_REASONS.added, count: 2 }, { reason: RENDER_REASONS.lost, count: 1 }] } })
    const out = html(createElement(CountLine, { preview: p }))
    expect(out).toContain('Reuses 1 picture, renders 3')
    expect(out).toContain(`2 ${RENDER_REASONS.added}`)
    expect(out).toContain(`1 ${RENDER_REASONS.lost}`)
    expect(out).toContain('4 pictures (2 columns x 2 rows)')
    expect(html(createElement(CountLine, { preview: await askPreview(spec(), null) }))).not.toContain('Reuses')
  })

  it('says so when a file date is not known, and when nothing is rendered', () => {
    const preview: PreviewState = { status: 'ok', cells: 2, cols: ['a', 'b'], rows: [''], extend: { reused: 2, render: 0, why: [], unknownDates: 2 } }
    const out = html(createElement(CountLine, { preview }))
    expect(out).toContain('Nothing is rendered')
    expect(out).toContain('For 2 pictures the date of a LoRA file is not known')
  })

  it('only new pictures count for the question above 64, and none need a card', () => {
    const extend = { reused: 90, render: 10, why: [], unknownDates: 0 }
    const preview: PreviewState = { status: 'ok', cells: 100, cols: [], rows: [], extend }
    expect(needsConfirm(picturesToRender(preview))).toBe(false)
    expect(needsConfirm(picturesToRender({ ...preview, extend: undefined }))).toBe(true)
    const result = { spec: spec() }
    const ask = (p: PreviewState): string | null => runBlocker({ result, preview: p, onlineServers: 0, running: false })
    expect(ask(preview)).toContain('No server is running')
    expect(ask({ ...preview, extend: { ...extend, render: 0 } })).toBeNull()
    expect(ask({ status: 'loading' })).not.toBeNull()
  })
})

describe('running it', () => {
  it('a test that ran on a rental starts from the default card, and says so', async () => {
    const old = structuredClone(await done(spec()))
    old.run.spec.gpu = 'rental:rulz-studio-0a1b2c3d'
    useTests.setState({ tests: [old] })
    await tests().extend(old.run.id)
    expect(tests().card).toBeNull()
    expect(tests().setupNotes.join(' ')).toContain('costs money')
  })

  it('makes the new test, scores it for the person, and ends the extending', async () => {
    const old = await done(spec())
    const before = structuredClone(fake().state.tests.find((t) => t.run.id === old.run.id)!)
    await tests().extend(old.run.id)
    expect(await tests().runExtended(old.run.id, spec({ name: 'New', seeds: [5, 6] }), 2, 'p1')).toBe(true)
    const made = tests().tests[0]
    expect(made.run.cells.slice(0, 2).map((c) => c.jobId)).toEqual(old.run.cells.map((c) => c.jobId))
    expect(made.cells.map((c) => c.state)).toEqual(['done', 'done', 'queued', 'queued'])
    expect(fake().state.likeness.runWith.at(-1)).toBe('p1')
    expect(h.infos.at(-1)).toBe('Started "New": 2 new pictures, 2 reused. The new ones are in the Queue.')
    expect(tests()).toMatchObject({ extending: null, focusTestId: made.run.id, running: false })
    expect(fake().state.tests.find((t) => t.run.id === old.run.id)).toEqual(before)
    // Show pictures finds the reused ones too
    useGallery.getState().showTest(made.run.id)
    const page = await h.fake.library.query({ testId: made.run.id, kind: 'image' })
    expect(page.items.map((i) => i.jobId).sort()).toEqual(old.run.cells.map((c) => c.jobId).sort())
  })

  it('a test of reused pictures alone says so', async () => {
    const old = await done(spec())
    await tests().extend(old.run.id)
    expect(await tests().runExtended(old.run.id, spec({ name: 'Same' }), 0)).toBe(true)
    expect(tests().tests[0].cells.every((c) => c.state === 'done')).toBe(true)
    expect(h.infos.at(-1)).toContain('from 2 finished pictures')
  })

  it('refused for a changed count: the extending stays and the page counts again', async () => {
    const old = await done(spec())
    await tests().extend(old.run.id)
    const again = tests().previewAgain
    expect(await tests().runExtended(old.run.id, spec({ seeds: [5, 6] }), 1)).toBe(false)
    expect(h.errors.at(-1)).toContain('would now render 2 pictures, not 1')
    expect(tests().previewAgain).toBe(again + 1)
    expect(tests().extending?.testId).toBe(old.run.id)
    // the numbers of one test are never used for another
    tests().stopExtending()
    const count = fake().state.tests.length
    expect(await tests().runExtended(old.run.id, spec(), 0)).toBe(false)
    expect(fake().state.tests.length).toBe(count)
  })
})
