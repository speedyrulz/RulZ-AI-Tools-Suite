import type { Job } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MaskBuffer } from '@renderer/components/edit/maskBuffer'
import { PromptHelperBar } from '@renderer/components/PromptHelperBar'
import { TooltipProvider } from '@renderer/components/ui'
import { PreviewPane, sameJob } from '@renderer/components/create/PreviewPane'
import { Grid, Tile, inViewAfter } from '@renderer/components/gallery/Grid'
import { fakeRef } from '@renderer/dev/fakeStudio'
import { JobRow } from '@renderer/pages/QueuePage'
import { useCreate } from '@renderer/stores/create'
import { CHANGED_WHILE_SENDING_MESSAGE, resetEditModule, setMaskExporter, useEdit } from '@renderer/stores/edit'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { usePromptHelperBusy } from '@renderer/stores/promptHelper'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads a store's initial state: serve the current one (same trick as smoke.test.tsx).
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
const helper = () => usePromptHelperBusy.getState()
const resetHelper = (): void => usePromptHelperBusy.setState({ busy: false, action: null, owner: null, requestId: null, error: { image: null, video: null }, variations: { image: null, video: null }, undo: { image: null, video: null }, latestPrompt: { image: '', video: '' } })

beforeEach(async () => {
  h = await boot()
  resetHelper()
  useEdit.setState(useEdit.getInitialState(), true)
  resetEditModule()
})
afterEach(() => {
  setMaskExporter(null)
  resetEditModule()
  resetHelper()
  teardown()
})

describe('C1: the prompt helper keeps its state across a remount', () => {
  const bar = () => createElement(PromptHelperBar, { prompt: 'a cat', setPrompt: () => undefined, kind: 'image', defaultCount: 3, onGenerate: async () => true })

  it('a bar mounted while a request runs shows Cancel and a disabled Expand', async () => {
    h.fake.fake.state.helper.hold = true
    helper().setLatestPrompt('image', 'a cat')
    const sets: string[] = []
    const run = helper().run({ action: 'expand', prompt: 'a cat', kind: 'image', count: 3, onPrompt: (_b, a) => sets.push(a) })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    // A new instance (after Queue and back) reads only the store.
    const out = html(bar)
    expect(out).toContain('Cancel')
    expect(out).toMatch(/<button[^>]*disabled=""[^>]*>[^<]*(<svg.*?<\/svg>)?\s*Expand/)
    h.fake.fake.state.helper.waiting[0].release()
    await run
    expect(sets).toEqual([expect.any(String)])
    expect(html(bar)).not.toContain('Cancel')
  })

  it('Cancel from a remounted bar ends the request and unlocks the prompt box', async () => {
    h.fake.fake.state.helper.hold = true
    const run = helper().run({ action: 'rewrite', prompt: 'a cat', kind: 'image', count: 3, onPrompt: () => undefined })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    expect(helper().busy).toBe(true)
    helper().cancel()
    await run
    expect(helper().busy).toBe(false)
    expect(helper().error.image).toBeNull()
    expect(helper().requestId).toBeNull()
  })

  it('a Variations answer lands in the store and a new bar lists it', async () => {
    h.fake.fake.state.helper.hold = true
    h.fake.fake.state.helper.answer = () => ['one', 'two']
    const run = helper().run({ action: 'variations', prompt: 'a cat', kind: 'image', count: 2, onPrompt: () => undefined })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    h.fake.fake.state.helper.waiting[0].release()
    await run
    expect(helper().variations.image).toEqual([
      { text: 'one', on: true },
      { text: 'two', on: true }
    ])
    const out = html(bar)
    expect(out).toContain('Prompt variations')
    expect(out).toContain('one')
  })

  it('drops an Expand answer when the prompt changed meanwhile', async () => {
    h.fake.fake.state.helper.hold = true
    helper().setLatestPrompt('image', 'a cat')
    const sets: string[] = []
    const run = helper().run({ action: 'expand', prompt: 'a cat', kind: 'image', count: 3, onPrompt: (_b, a) => sets.push(a) })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    helper().setLatestPrompt('image', 'a dog')
    h.fake.fake.state.helper.waiting[0].release()
    await run
    expect(sets).toEqual([])
    expect(helper().error.image).toMatch(/prompt changed/)
  })

  // review: the image and the video box each have their own answer, error, Undo and latest prompt
  const videoBar = () =>
    createElement(PromptHelperBar, { prompt: 'a cat', setPrompt: () => undefined, kind: 'video', defaultCount: 3, onGenerate: async () => true })

  it('image Variations do not show on the video bar', async () => {
    h.fake.fake.state.helper.answer = () => ['one', 'two']
    await helper().run({ action: 'variations', prompt: 'a cat', kind: 'image', count: 2, onPrompt: () => undefined })
    expect(html(bar)).toContain('Prompt variations')
    expect(html(videoBar)).not.toContain('Prompt variations')
    expect(helper().variations.video).toBeNull()
  })

  it('an image Expand lands although the video bar set its own prompt meanwhile', async () => {
    h.fake.fake.state.helper.hold = true
    helper().setLatestPrompt('image', 'a cat')
    const sets: string[] = []
    const run = helper().run({ action: 'expand', prompt: 'a cat', kind: 'image', count: 3, onPrompt: (_b, a) => sets.push(a) })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    helper().setLatestPrompt('video', 'a slow pan over a harbour')
    h.fake.fake.state.helper.waiting[0].release()
    await run
    expect(sets).toHaveLength(1)
    expect(helper().error.image).toBeNull()
  })

  it('keeps the Undo of an answer that landed while the bar was away, and only for its own box', async () => {
    const sets: string[] = []
    helper().setLatestPrompt('image', 'a cat')
    await helper().run({ action: 'expand', prompt: 'a cat', kind: 'image', count: 3, onPrompt: (_b, a) => sets.push(a) })
    expect(sets).toHaveLength(1)
    expect(helper().undo.image).toEqual({ before: 'a cat', after: sets[0] })
    expect(helper().undo.video).toBeNull()
    const back = () =>
      createElement(PromptHelperBar, { prompt: sets[0], setPrompt: () => undefined, kind: 'image', defaultCount: 3, onGenerate: async () => true })
    expect(html(back)).toContain('Undo')
  })

  it('the other box shows no Cancel while a request runs, but its buttons are disabled', async () => {
    h.fake.fake.state.helper.hold = true
    const run = helper().run({ action: 'expand', prompt: 'a cat', kind: 'image', count: 3, onPrompt: () => undefined })
    await vi.waitFor(() => expect(h.fake.fake.state.helper.waiting).toHaveLength(1))
    const out = html(videoBar)
    expect(out).not.toContain('Cancel')
    expect(out).toContain('working on the image prompt')
    expect(out).toMatch(/<button[^>]*disabled=""[^>]*>[^<]*(<svg.*?<\/svg>)?\s*Expand/)
    h.fake.fake.state.helper.waiting[0].release()
    await run
  })
})

describe('C2/C3: gallery tiles', () => {
  it('a video tile is in view only while the newest observer entry says so', () => {
    expect(inViewAfter([{ isIntersecting: true }], false)).toBe(true)
    expect(inViewAfter([{ isIntersecting: true }, { isIntersecting: false }], true)).toBe(false)
    expect(inViewAfter([], true)).toBe(true)
  })

  it('the tile is memoised and the grid marks exactly the selected ones', async () => {
    expect((Tile as unknown as { $$typeof: symbol }).$$typeof).toBe(Symbol.for('react.memo'))
    await useGallery.getState().load?.()
    const items = useGallery.getState().items
    expect(items.length).toBeGreaterThan(2)
    useGallery.setState({ selected: [items[1].id] })
    const out = html(Grid)
    expect((out.match(/aria-pressed="true"/g) ?? []).length).toBe(1)
    expect((out.match(/aria-pressed="false"/g) ?? []).length).toBe(items.length - 1)
  })
})

describe('C4: queue rows and preview panes', () => {
  const job = (): Job => structuredClone(useJobs.getState().jobs[0])

  it('JobRow is memoised and skips a re-render for an equal copy of the job', () => {
    const cmp = (JobRow as unknown as { compare: ((a: unknown, b: unknown) => boolean) | null }).compare
    expect(cmp).toBeTypeOf('function')
    const a = job()
    expect(cmp!({ job: a, serverName: 'x' }, { job: structuredClone(a), serverName: 'x' })).toBe(true)
    const moved = structuredClone(a)
    moved.progress = { value: 13, max: 20 }
    expect(cmp!({ job: a, serverName: 'x' }, { job: moved, serverName: 'x' })).toBe(false)
    expect(cmp!({ job: a, serverName: 'x' }, { job: structuredClone(a), serverName: 'y' })).toBe(false)
  })

  it('a job that waits only for RAM has the button that frees it, and other jobs do not', async () => {
    const row = (j: Job): string => html(() => createElement('ul', null, createElement(JobRow, { job: j, serverName: undefined })))
    const waiting = useJobs.getState().jobs.find((j) => j.canFreeMemory)!
    expect(row(waiting)).toContain('memory</button>')
    expect(row(waiting)).toContain('Unloads the models 4060 Ti (:8189) still keeps')
    expect(row({ ...waiting, canFreeMemory: undefined })).not.toContain('memory</button>')
    expect(row({ ...waiting, state: 'cancelled' })).not.toContain('memory</button>')
    expect(await useJobs.getState().freeMemory(waiting.id)).toBe(true)
    expect(await useJobs.getState().freeMemory('no-such-job')).toBe(false)
  })

  it('sameJob compares content, not references', () => {
    const a = job()
    expect(sameJob(a, structuredClone(a))).toBe(true)
    expect(sameJob(a, { ...structuredClone(a), state: 'done' })).toBe(false)
  })

  it('the Create preview shows the job of its batch with its frame and batch count', () => {
    const jobs = useJobs.getState().jobs
    const batchId = jobs[0].batchId
    useCreate.setState({ batchId })
    useJobs.setState({ previews: { [jobs[0].id]: 'data:image/png;base64,AAAA' } })
    const out = html(PreviewPane)
    expect(out).toContain('data:image/png;base64,AAAA')
    const n = jobs.filter((j) => j.batchId === batchId).length
    if (n > 1) expect(out).toContain(`of ${n}`)
  })
})

describe('C5: Start says why it did nothing when the picture changes while it sends', () => {
  it('shows a notice when the source changes while the mask is being saved', async () => {
    const info = (t: string) => ({ ref: fakeRef(t), kind: 'image' as const, width: 1000, height: 800, bytes: 10 })
    useEdit.getState().setSource(info('first'))
    useEdit.getState().setTab('inpaint')
    const m = useEdit.getState().mask as MaskBuffer
    m.beginStroke()
    m.stamp(100, 100, 20, false)
    m.endStroke()
    useEdit.getState().markMask()
    let release: () => void = () => undefined
    setMaskExporter(async (mask) => {
      await new Promise<void>((res) => (release = res))
      const png = new Uint8Array(33)
      const dv = new DataView(png.buffer)
      dv.setUint32(16, mask.width)
      dv.setUint32(20, mask.height)
      return png
    })
    const run = useEdit.getState().start()
    await vi.waitFor(() => expect(typeof release).toBe('function'))
    useEdit.getState().setSource(info('second'))
    release()
    expect(await run).toBe(false)
    expect(h.errors).toEqual([CHANGED_WHILE_SENDING_MESSAGE])
    expect(h.fake.fake.state.submitted).toHaveLength(0)
  })
})
