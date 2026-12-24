// Retry on the Queue page: which button a job and a batch get, when the window asks for the card, the whole error text,
// and what the other pages show of a batch whose job was replaced.
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job, TestStatus } from '@shared/types'
import { useBatchPreview } from '@renderer/components/create/PreviewPane'
import { CardChoice, JobError } from '@renderer/components/queue/Retry'
import { TooltipProvider } from '@renderer/components/ui'
import { FAKE_RENTAL_SERVER_ID } from '@renderer/dev/fakeRental'
import { batchRetry, groupBatches, previewJob, retryCard } from '@renderer/lib/jobs'
import { batchTakes } from '@renderer/lib/takes'
import { JobRow, QueuePage } from '@renderer/pages/QueuePage'
import { useApp } from '@renderer/stores/app'
import { currentCardView, fallbackCard } from '@renderer/stores/cards'
import { startEvents } from '@renderer/stores/events'
import { useJobs } from '@renderer/stores/jobs'
import { useRetry } from '@renderer/stores/retry'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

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

const html = (el: () => ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')
const row = (job: Job): string => html(() => createElement('ul', null, createElement(JobRow, { job, serverName: undefined })))

let h: Harness
let stopEvents = (): void => undefined
const jobs = (): Job[] => useJobs.getState().jobs
const [FIRST, SECOND, THIRD] = ['live0', 'live1', 'live2'].map((x) => `20261210-120900-${x}`)

/** Changes a job of the main process, as if it had ended there. */
function end(id: string, patch: Partial<Job>): Job {
  const j = h.fake.fake.state.jobs.find((x) => x.id === id) as Job
  Object.assign(j, { state: 'failed', error: 'boom', finishedAt: 5, progress: undefined }, patch)
  h.fake.fake.emitJobs()
  return structuredClone(j)
}

function finish(): void {
  stopEvents()
  stopEvents = () => undefined
  teardown()
}

async function start(o: Parameters<typeof boot>[0] = {}): Promise<void> {
  finish()
  h = await boot(o)
  stopEvents = startEvents()
  useRetry.setState({ ask: null })
}

beforeEach(() => start())
afterEach(finish)

describe('the buttons', () => {
  it('a failed or cancelled job has Retry and the way to another card; other jobs have neither', () => {
    for (const state of ['failed', 'cancelled'] as const) {
      const out = row(end(FIRST, { state }))
      expect(out).toContain('aria-label="Retry: picture 1"')
      expect(out).toContain('aria-label="Retry picture 1 on another card"')
    }
    for (const state of ['waiting', 'queued', 'running', 'done'] as const) expect(row(end(FIRST, { state, error: undefined }))).not.toContain('Retry')
  })

  it('a batch retries its failed jobs only, else its cancelled ones', () => {
    end(FIRST, {})
    end(SECOND, { state: 'cancelled', error: undefined })
    const failed = batchRetry(jobs())
    expect(failed).toMatchObject({ label: 'Retry failed' })
    expect(failed?.jobs.map((j) => j.id)).toEqual([FIRST])
    expect(html(QueuePage)).toContain('Retry failed')
    end(FIRST, { state: 'cancelled', error: undefined })
    expect(batchRetry(jobs())).toMatchObject({ label: 'Retry cancelled', jobs: [{ id: FIRST }, { id: SECOND }] })
    expect(html(QueuePage)).toContain('Retry cancelled')
    expect(batchRetry(jobs().slice(0, 1))).toBeNull() // the job's own button is enough
    expect(batchRetry(jobs().slice(2))).toBeNull()
  })

  it('a picture of a listed LoRA test leads to its test; when the test was removed it is retried', async () => {
    const testId = 't1'
    h.fake.fake.state.tests = [{ run: { id: testId, createdAt: 1, spec: { name: 'a' }, cols: [], rows: [], cells: [] }, cells: [], needsGrid: false } as unknown as TestStatus]
    h.fake.fake.emitTests()
    const job = end(FIRST, { testId })
    end(SECOND, { testId })
    const out = row(job)
    expect(out).toContain('Fill the gaps')
    expect(out).not.toContain('Retry')
    expect(html(QueuePage)).not.toContain('Retry failed')
    expect(await useJobs.getState().retry([FIRST], 'both')).toBe(false)
    expect(h.errors.at(-1)).toContain('This picture belongs to a LoRA test')
    h.fake.fake.state.tests = []
    h.fake.fake.emitTests()
    expect(useTests.getState().tests).toEqual([])
    expect(row(job)).toContain('Retry')
    await useRetry.getState().start([job])
    expect(jobs()[0]).toMatchObject({ state: 'waiting', index: 0 })
    expect(jobs()[0].testId).toBeUndefined()
  })
})

describe('where a retry goes', () => {
  const own = (): string[] => useServers.getState().servers.map((s) => s.id)

  it('at once to the same choice, for a job of the own cards', async () => {
    const [a] = own()
    await useRetry.getState().start([end(FIRST, { pinnedServerId: undefined })])
    expect(jobs()[0].pinnedServerId).toBeUndefined()
    await useRetry.getState().start([end(jobs()[0].id, { pinnedServerId: a })])
    expect(jobs()[0]).toMatchObject({ state: 'waiting', pinnedServerId: a })
    expect(useRetry.getState().ask).toBeNull()
    expect(h.errors).toEqual([])
  })

  it('asks when the pinned card is offline, switched off or gone, and when the cards differ', async () => {
    const [a, b] = own()
    h.fake.fake.setOnline(a, false)
    await useRetry.getState().start([end(FIRST, { pinnedServerId: a })])
    expect(useRetry.getState().ask?.why).toBe('The card this job was for is offline, switched off or gone.')
    expect(jobs()[0].id).toBe(FIRST)
    expect(retryCard([end(FIRST, { pinnedServerId: 'manual:gone' })], [a, b]).ask).toBe(true)
    const two = [end(FIRST, { pinnedServerId: a }), end(SECOND, { pinnedServerId: b })]
    expect(retryCard(two, [a, b])).toEqual({ ask: true, why: 'These jobs were for different cards.' })
  })

  it('a job of a rental always asks, with no rental chosen, and says what one costs', async () => {
    await start({ rental: 'ready' })
    useApp.setState({ settings: { ...useApp.getState().settings!, defaultGpu: FAKE_RENTAL_SERVER_ID } })
    for (const patch of [{ pinnedServerId: FAKE_RENTAL_SERVER_ID }, { pinnedServerId: undefined, serverId: FAKE_RENTAL_SERVER_ID }]) {
      const job = end(FIRST, patch)
      expect(row(job)).not.toContain('on another card')
      await useRetry.getState().start([job])
      const ask = useRetry.getState().ask!
      expect(ask.why).toBe('This job was for a rental.')
      expect(jobs()[0].id).toBe(FIRST)
      const gpu = fallbackCard()
      expect(gpu).toBe('both')
      const out = html(() => createElement(CardChoice, { ask, gpu, view: currentCardView(gpu), onChange: () => undefined }))
      expect(out).toContain('A rental costs money while it runs.')
      expect(out).toContain('Rental')
      useRetry.getState().close()
    }
    expect(await useJobs.getState().retry([FIRST], FAKE_RENTAL_SERVER_ID)).toBe(true)
    expect(jobs()[0].pinnedServerId).toBe(FAKE_RENTAL_SERVER_ID)
  })

  it('offers no rental to a workflow, and main refuses a rental that is not there', async () => {
    await start({ rental: 'ready' })
    const job = end(FIRST, { settings: { recipeId: 'workflow', recipeVersion: 1, variantId: 'workflow', values: {}, models: {}, loras: [], workflow: { snapshot: 'a'.repeat(64), name: 'Flow', values: {} } } })
    const out = html(() => createElement(CardChoice, { ask: { jobs: [job] }, gpu: 'both', view: currentCardView('both'), onChange: () => undefined }))
    expect(out).toContain('Workflows run on your own cards only.')
    expect(out).not.toContain('Rental ')
    expect(await useJobs.getState().retry([FIRST], FAKE_RENTAL_SERVER_ID)).toBe(false)
    expect(await useJobs.getState().retry([FIRST], 'rental:other')).toBe(false)
    expect(jobs()[0].id).toBe(FIRST)
  })
})

describe('a job that was replaced', () => {
  it('is retried once by a double click, and the button is held meanwhile', async () => {
    const job = end(FIRST, {})
    const both = [useRetry.getState().start([job]), useRetry.getState().start([job])]
    expect(useJobs.getState().retrying).toEqual({ [FIRST]: true })
    expect(row(job)).toMatch(/disabled=""[^>]*aria-label="Retry: picture 1"|aria-label="Retry: picture 1"[^>]*disabled=""/)
    await Promise.all(both)
    expect(h.fake.fake.state.calls.filter((c) => c === 'queue.retry')).toHaveLength(1)
    expect(h.errors).toEqual([])
    expect(jobs()).toHaveLength(3)
    expect(useJobs.getState().retrying).toEqual({})
    // refused: the button comes back
    end(SECOND, { state: 'done' })
    expect(await useJobs.getState().retry([SECOND], 'both')).toBe(false)
    expect(useJobs.getState().retrying).toEqual({})
  })

  it('keeps its place: the batch does not move, and its previews and takes go on by the batch', async () => {
    await h.fake.queue.submit({ settings: structuredClone(jobs()[0].settings), count: 2, seedMode: 'increment', gpu: 'both' })
    const order = (): string[] => groupBatches(jobs()).map((g) => g.batchId)
    const before = order()
    expect(before).toHaveLength(2)
    const old = end(FIRST, {})
    end(SECOND, {})
    end(THIRD, { state: 'cancelled', error: undefined })
    h.fake.fake.emitPreview({ jobId: SECOND, serverId: '', mime: 'image/jpeg', dataUrl: 'data:,x' })
    const take = (): string[] => batchTakes(jobs(), [], old.batchId, false).map((t) => t.key)
    expect(take()).toEqual([FIRST, SECOND, THIRD])

    await useRetry.getState().start(batchRetry(jobs().filter((j) => j.batchId === old.batchId))!.jobs)
    expect(order()).toEqual(before)
    const now = jobs().filter((j) => j.batchId === old.batchId)
    expect(now.map((j) => [j.index, j.state])).toEqual([[0, 'waiting'], [1, 'waiting'], [2, 'cancelled']])
    expect(now[0].settings).toEqual(old.settings)
    expect(useJobs.getState().previews).toEqual({})
    expect(take()).toEqual([THIRD])
    expect(previewJob(jobs(), old.batchId)?.id).toBe(now[0].id)
    const Preview = (): ReturnType<typeof createElement> => createElement('i', null, useBatchPreview(old.batchId).job?.id)
    expect(html(Preview)).toContain(now[0].id)
    h.fake.fake.advance() // it runs, and its picture is filed in the same batch
    h.fake.fake.advance()
    expect(h.fake.fake.state.items[0]).toMatchObject({ jobId: now[0].id, batchId: old.batchId })
  })
})

describe('the error text', () => {
  const text = 'KSampler (node 3): Allocation on device\nTried to allocate 2.00 GiB'
  it('is one line with a way to open it, and whole with a way to copy it', () => {
    const closed = row(end(FIRST, { error: text }))
    expect(closed).toContain('Whole error')
    expect(closed).toContain('aria-expanded="false"')
    expect(closed).not.toContain('Copy')
    const opened = html(() => createElement(JobError, { text, open: true }))
    expect(opened).toContain(`>${text}</pre>`)
    expect(opened).toContain('whitespace-pre-wrap')
    expect(opened).toContain('Copy')
    expect(row(end(FIRST, { error: undefined }))).not.toContain('Whole error')
  })
})
