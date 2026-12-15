import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { JobState } from '@shared/types'
import { queueNote } from '../src/main/queueNote'
import { postJobNote } from '../src/main/rulzEvents'
import type { QueueDone } from '../src/main/scheduler'
import { waitFor } from './helpers/fakeClient'
import { createHarness, type Harness } from './helpers/fakeRecipes'

let h: Harness | undefined
const open: Harness[] = []
const dirs: string[] = []

afterEach(() => {
  for (const x of open.splice(0)) x.close()
  h = undefined
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

const state = (hh: Harness, id: string): JobState => hh.job(id).state
const TERMINAL: JobState[] = ['done', 'failed', 'cancelled']

/** Runs one job on the only server to its end: 'done' or 'failed'. */
async function end(hh: Harness, id: string, how: 'done' | 'failed'): Promise<void> {
  await waitFor(() => state(hh, id) === 'queued', 4000, `${id} queued`)
  hh.fakes[0].startNext()
  await waitFor(() => state(hh, id) === 'running', 4000, `${id} running`)
  if (how === 'done') hh.fakes[0].finishRunning(1000)
  else hh.fakes[0].failRunning('boom')
  await waitFor(() => TERMINAL.includes(state(hh, id)), 4000, `${id} ended`)
}

function make(calls: QueueDone[], now?: () => number): Harness {
  const hh = createHarness({ servers: [{ name: 'only' }], onQueueDone: (r) => calls.push(r), now })
  open.push(hh)
  return hh
}

describe('onQueueDone', () => {
  it('is called once, when the last job of the queue ends, with the counts and the ends of the run', async () => {
    const calls: QueueDone[] = []
    h = make(calls)
    await h.scheduler.start()
    const ids = h.submit({ count: 3 }).jobIds
    await end(h, ids[0], 'done')
    await end(h, ids[1], 'failed')
    expect(calls).toEqual([])
    await end(h, ids[2], 'done')
    expect(calls.length).toBe(1)
    expect(calls[0]).toMatchObject({ done: 2, failed: 1, firstId: ids[0], lastId: ids[2] })
    expect(calls[0].endedAt).toBe(h.job(ids[2]).finishedAt)
    expect(calls[0].startedAt).toBe(Math.min(...ids.map((i) => h!.job(i).startedAt ?? h!.job(i).createdAt)))
  })

  it('reports each time the queue runs empty, from a fresh tally', async () => {
    const calls: QueueDone[] = []
    h = make(calls)
    await h.scheduler.start()
    const a = h.submit({ count: 1 }).jobIds[0]
    await end(h, a, 'done')
    const b = h.submit({ count: 1 }).jobIds[0]
    await end(h, b, 'failed')
    expect(calls.map((c) => [c.done, c.failed, c.firstId, c.lastId])).toEqual([[1, 0, a, a], [0, 1, b, b]])
  })

  it('says nothing when only cancelled jobs ended', async () => {
    const calls: QueueDone[] = []
    h = make(calls)
    await h.scheduler.start()
    h.submit({ count: 3 })
    await waitFor(() => h!.scheduler.list().some((j) => j.state === 'queued'), 4000, 'queued')
    await h.scheduler.cancelAll()
    expect(h.scheduler.list().every((j) => j.state === 'cancelled')).toBe(true)
    expect(calls).toEqual([])
  })

  it('says nothing when you cancel the rest of the queue, and the next queue starts a fresh tally', async () => {
    const calls: QueueDone[] = []
    h = make(calls)
    await h.scheduler.start()
    const ids = h.submit({ count: 3 }).jobIds
    await end(h, ids[0], 'done')
    await h.scheduler.cancelAll()
    expect(calls).toEqual([])
    const next = h.submit({ count: 1 }).jobIds[0]
    await end(h, next, 'done')
    expect(calls.length).toBe(1)
    expect(calls[0]).toMatchObject({ done: 1, failed: 0, firstId: next, lastId: next })
  })

  it('does not report on quit, and a restart counts only what ends after it', async () => {
    const calls: QueueDone[] = []
    h = make(calls)
    await h.scheduler.start()
    const ids = h.submit({ count: 2 }).jobIds
    await end(h, ids[0], 'done') // ended before the quit, queue not empty: never reported
    await waitFor(() => state(h!, ids[1]) === 'queued', 4000, 'second queued')
    h.fakes[0].startNext()
    await waitFor(() => state(h!, ids[1]) === 'running', 4000, 'second running')
    const first = h
    first.close(true)
    open.splice(open.indexOf(first), 1)
    expect(calls).toEqual([]) // quitting reports nothing
    const calls2: QueueDone[] = []
    first.fakes[0].finishRunning(2500)
    const second = createHarness({
      servers: [{ name: 'only' }],
      fakes: first.fakes,
      dirs: { root: first.root, appData: first.appData },
      onQueueDone: (r) => calls2.push(r)
    })
    open.push(second)
    await second.scheduler.start()
    await waitFor(() => state(second, ids[1]) === 'done', 4000, 'recovered job done')
    // the first job (done before the quit) is still listed but is not counted again; the second is counted once
    expect(calls2.length).toBe(1)
    expect(calls2[0]).toMatchObject({ done: 1, failed: 0, firstId: ids[1], lastId: ids[1] })
    expect(calls).toEqual([])
  })

  it('is optional, and a handler that throws does not touch the queue', async () => {
    h = createHarness({ servers: [{ name: 'only' }] })
    open.push(h)
    await h.scheduler.start()
    const a = h.submit({ count: 1 }).jobIds[0]
    await end(h, a, 'done')
    expect(state(h, a)).toBe('done')
    const hh = createHarness({
      servers: [{ name: 'only' }],
      onQueueDone: () => {
        throw new Error('nope')
      }
    })
    open.push(hh)
    await hh.scheduler.start()
    const b = hh.submit({ count: 2 }).jobIds
    await end(hh, b[0], 'done')
    await end(hh, b[1], 'done')
    expect(b.map((i) => state(hh, i))).toEqual(['done', 'done'])
  })
})

const base: QueueDone = { done: 3, failed: 1, startedAt: 1_765_780_000_000, endedAt: 1_765_780_300_000, firstId: 'a', lastId: 'z' }

describe('queueNote', () => {
  it('makes a done note with a fixed title, counts and seconds', () => {
    const n = queueNote(base)
    expect(n).toMatchObject({ app: 'rulz-studio', result: 'done', title: 'Render queue', where: 'pc', at: base.endedAt, seconds: 300, done: 3, failed: 1 })
  })

  it('is failed only when nothing was done, and null when nothing ended but cancelled jobs', () => {
    expect(queueNote({ ...base, done: 0, failed: 2 })?.result).toBe('failed')
    expect(queueNote({ ...base, done: 1, failed: 2 })?.result).toBe('done')
    expect(queueNote({ ...base, done: 0, failed: 0 })).toBeNull()
  })

  it('has the same key for the same end and another for another', () => {
    const k = queueNote(base)?.key
    expect(k).toMatch(/^[0-9a-f]{32}$/)
    expect(queueNote({ ...base })?.key).toBe(k)
    expect(queueNote({ ...base, endedAt: base.endedAt + 1 })?.key).not.toBe(k)
    expect(queueNote({ ...base, lastId: 'y' })?.key).not.toBe(k)
  })

  it('writes one file in a temp folder through the writer, and nothing without a folder', () => {
    const dir = mkdtempSync(join(tmpdir(), 'studio-notes-'))
    dirs.push(dir)
    const end = Date.now() - 1000
    const note = queueNote({ ...base, startedAt: end - 300_000, endedAt: end })!
    expect(postJobNote(note, null)).toBe(false)
    expect(postJobNote(note, dir)).toBe(true)
    const files = readdirSync(dir)
    expect(files.length).toBe(1)
    const body = JSON.parse(readFileSync(join(dir, files[0]), 'utf8'))
    expect(body).toMatchObject({ app: 'rulz-studio', result: 'done', title: 'Render queue', done: 3, failed: 1, seconds: 300 })
    expect(existsSync(join(dir, `${files[0]}.tmp`))).toBe(false)
  })

  it('a queue under a minute writes nothing', () => {
    const dir = mkdtempSync(join(tmpdir(), 'studio-notes-'))
    dirs.push(dir)
    const started = Date.now() - 40_000
    expect(postJobNote(queueNote({ ...base, startedAt: started, endedAt: started + 30_000 })!, dir)).toBe(false)
    expect(readdirSync(dir)).toEqual([])
  })
})
