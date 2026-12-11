// The WSL memory rule depends on Studio's record of what each server holds being true, and on RAM reservations
// lasting as long as a load can still happen. These tests pin the review findings of fix round 1.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { JobState } from '@shared/types'
import { ComfyHttpError } from '../src/main/contracts'
import { waitFor } from './helpers/fakeClient'
import { GIB, createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

const open: Harness[] = []

afterEach(() => {
  for (const x of open.splice(0)) x.close()
})

function harness(o: Parameters<typeof createHarness>[0]): Harness {
  const h = createHarness(o)
  open.push(h)
  return h
}

const waitState = (h: Harness, id: string, s: JobState): Promise<void> =>
  waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)
const held = (h: Harness, i = 0): string | undefined => h.scheduler.status()[i].heldModelKey

/** Runs one job to success on server i, so that server holds the default models. */
async function warm(h: Harness, i = 0): Promise<string> {
  const id = h.submit({ count: 1, gpu: h.configs[i].id }).jobIds[0]
  await waitState(h, id, 'queued')
  h.fakes[i].startNext()
  h.fakes[i].finishRunning()
  await waitState(h, id, 'done')
  return id
}

/** Submits one job and waits until it is running on server i. */
async function running(h: Harness, i = 0): Promise<string> {
  const id = h.submit({ count: 1, gpu: h.configs[i].id }).jobIds[0]
  await waitState(h, id, 'queued')
  h.fakes[i].startNext()
  await waitState(h, id, 'running')
  return id
}

const OTHER = makeSettings({ models: { diffusion: 'other_diffusion.safetensors', textEncoder: 'example_te.safetensors' } })

describe('finding 1: affinity is set only by a successful job', () => {
  it('is not set while the first job is still loading or running, only when it succeeded', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = await running(h)
    await h.scheduler.refresh()
    expect(held(h)).toBeUndefined()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'done')
    expect(held(h)).toBe('turbo|example_diffusion.safetensors|example_te.safetensors')
  })

  it('is cleared by a failed run and by a run stopped on the server', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    await warm(h)
    const failing = await running(h)
    expect(held(h)).toBeTruthy()
    h.fakes[0].failRunning('out of memory')
    await waitState(h, failing, 'failed')
    expect(held(h)).toBeUndefined()
    await warm(h)
    const stopped = await running(h)
    await h.fakes[0].interruptIfRunning(h.job(stopped).promptId as string) // someone pressed stop in ComfyUI
    await waitState(h, stopped, 'failed')
    expect(held(h)).toBeUndefined()
  })

  it('is cleared when Studio cancels a running job there', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    await warm(h)
    const id = await running(h)
    expect(held(h)).toBeTruthy()
    await h.scheduler.cancel(id)
    expect(h.job(id).state).toBe('cancelled')
    expect(held(h)).toBeUndefined()
  })
})

describe('finding 2: a server that may have restarted holds nothing', () => {
  it('forgets on a socket disconnect even with no Studio job tracked', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    await warm(h)
    expect(held(h)).toBeTruthy()
    h.fakes[0].emit({ type: 'socket', state: 'closed' })
    expect(held(h)).toBeUndefined()
  })

  it('forgets when /system_stats shows another server process', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    await warm(h)
    await h.scheduler.refresh()
    expect(held(h)).toBeTruthy()
    h.fakes[0].stats.argv = ['main.py', '--listen', '--port', '8188']
    await h.scheduler.refresh()
    expect(held(h)).toBeUndefined()
  })

  it('forgets when the server could not be reached for a while', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    await warm(h)
    h.fakes[0].online = false
    await h.scheduler.refresh()
    h.fakes[0].online = true
    await h.scheduler.refresh()
    expect(held(h)).toBeUndefined()
  })
})

describe('finding 3: a cancelled load keeps its RAM until the server dropped it', () => {
  it('blocks a cold load until a fresh /queue shows the cancelled prompt gone, retrying failed stops', async () => {
    // both servers are on 127.0.0.1: they share the machine's RAM
    const h = harness({ servers: [{ name: 'fast', ramFreeGiB: 40 }, { name: 'slow', ramFreeGiB: 40 }] })
    await h.scheduler.start()
    const a = await running(h, 0) // a cold load of 16 GiB, not sampling yet
    const prompt = h.job(a).promptId as string
    h.fakes[0].failStops = true
    await h.scheduler.cancel(a)
    expect(h.job(a).state).toBe('cancelled')
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/needs 28\.0 GiB free WSL RAM, has 24\.0/)
    expect(h.fakes[0].running.map((x) => x.promptId)).toEqual([prompt]) // still loading on the server
    h.fakes[0].failStops = false
    await h.scheduler.refresh() // the retry stops it; this poll's /queue still listed it
    expect(h.fakes[0].running).toEqual([])
    expect(h.job(b).state).toBe('waiting')
    await h.scheduler.refresh() // a /queue fetched after the stop: gone
    await waitState(h, b, 'queued')
  })
})

describe('finding 4: affinity must be proven by the server before it is relied on', () => {
  it('applies the RAM rule after another program ran and finished between two polls', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 70 }] })
    await h.scheduler.start()
    await warm(h)
    h.fakes[0].runForeignQuietly() // never seen in a /queue answer
    h.fakes[0].stats.ramFreeGiB = 5
    const same = h.submit({ count: 1 }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(same).state).toBe('waiting')
    expect(h.job(same).waitReason).toMatch(/needs 28\.0 GiB free WSL RAM, has 5\.0/)
    expect(held(h)).toBeUndefined()
  })

  it('does not believe it when the history cannot be read', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 70 }] })
    await h.scheduler.start()
    await warm(h)
    h.fakes[0].historyListFails = true
    h.fakes[0].stats.ramFreeGiB = 5
    const same = h.submit({ count: 1 }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(same).state).toBe('waiting')
    expect(held(h)).toBeUndefined()
  })

  it('counts a job sent warm as a cold load once the affinity is lost', async () => {
    const h = harness({ servers: [{ name: 'fast', ramFreeGiB: 70 }, { name: 'slow', ramFreeGiB: 70 }] })
    await h.scheduler.start()
    await warm(h, 0)
    const same = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, same, 'queued')
    expect(h.job(same).serverId).toBe('test:fast') // sent warm, not started yet
    for (const f of h.fakes) f.stats.ramFreeGiB = 40
    h.fakes[0].addForeign('running')
    await h.scheduler.refresh()
    expect(held(h)).toBeUndefined()
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    // 'same' will now load its 16 GiB unchecked: 40 - 16 = 24 < 16 + 12 for b on the other card
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 24\.0/)
  })
})

describe('finding 12: LoRA files keep the RAM rule on a server that holds the base models', () => {
  it('needs the LoRA sizes (2 GiB for an unknown one) plus the margin free', async () => {
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 70 }] })
    await h.scheduler.start()
    await warm(h)
    h.sizes.set('example_lora.safetensors', 4 * GIB)
    h.sizes.set('unknown_lora.safetensors', undefined)
    h.fakes[0].stats.ramFreeGiB = 13
    const lora = (file: string): ReturnType<typeof makeSettings> =>
      makeSettings({ loras: [{ file, strength: 1, triggers: [] }] })
    const b = h.submit({ count: 1, settings: lora('example_lora.safetensors') }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/needs 16\.0 GiB free WSL RAM, has 13\.0/)
    h.fakes[0].stats.ramFreeGiB = 16
    await h.scheduler.refresh()
    await waitState(h, b, 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, b, 'done')
    expect(held(h)).toBeTruthy() // same base models: still held
    h.fakes[0].stats.ramFreeGiB = 13
    const c = h.submit({ count: 1, settings: lora('unknown_lora.safetensors') }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(c).waitReason).toMatch(/needs 14\.0 GiB free WSL RAM, has 13\.0/)
    // without LoRAs a held server needs nothing free
    h.fakes[0].stats.ramFreeGiB = 1
    await h.scheduler.cancel(c)
    const d = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, d, 'queued')
  })
})

describe('findings 5 and 6: the prompt id is Studio\'s and on disk before the POST', () => {
  it('writes the job with its prompt id before the POST and again right after the answer', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const fake = h.fakes[0]
    const file = join(h.appData, 'jobs.json')
    const original = fake.queuePrompt.bind(fake)
    let before: { jobs: { id: string; state: string; promptId?: string }[]; unconfirmed?: string[] } | undefined
    fake.queuePrompt = async (graph, extra) => {
      before = JSON.parse(readFileSync(file, 'utf8'))
      return original(graph, extra)
    }
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => fake.log.queued.length === 1, 4000, 'sent')
    const sentId = fake.log.queued[0]
    expect(before?.jobs.find((j) => j.id === id)).toMatchObject({ state: 'queued', promptId: sentId })
    expect(before?.unconfirmed).toEqual([id])
    await new Promise((r) => setTimeout(r, 30)) // well inside the 250 ms debounce
    const after = JSON.parse(readFileSync(file, 'utf8'))
    expect(after.unconfirmed).toEqual([])
    expect(after.jobs.find((j: { id: string }) => j.id === id).promptId).toBe(sentId)
  })

  it('keeps following a job whose POST answer was lost although the server queued it', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    h.fakes[0].loseAnswerNext = true
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /did not answer/.test(h.job(id).waitReason ?? ''), 4000, 'no-answer reason')
    expect(h.job(id).state).toBe('queued')
    expect(h.job(id).promptId).toBe(h.fakes[0].log.queued[0])
    for (let n = 0; n < 4; n++) await h.scheduler.refresh() // seen in the queue: confirmed, never sent twice
    expect(h.job(id).waitReason).toBeUndefined()
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'done')
    expect(h.fakes[0].log.queued.length).toBe(1)
    expect(h.library.has(id)).toBe(true)
  })

  it('fails the job only on a definite 4xx answer', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    h.fakes[0].rejectNext = new ComfyHttpError('No answer from http://only.test/prompt after 10 s.', 0, null)
    const lost = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /did not answer/.test(h.job(lost).waitReason ?? ''), 4000, 'no-answer reason')
    expect(h.job(lost).state).toBe('queued')
    await h.scheduler.cancel(lost)
    h.fakes[0].rejectNext = new ComfyHttpError('bad', 400, { error: { message: 'Prompt outputs failed validation' } })
    const bad = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, bad, 'failed')
    expect(h.job(bad).error).toBe('Prompt outputs failed validation')
  })

  it('fails a job the server keeps answering without taking, so the jobs behind it go out', async () => {
    // every abandoned id keeps its 16 GiB set aside for a while (the old POST may still land): room for four
    const h = harness({ servers: [{ name: 'only', ramFreeGiB: 200 }] })
    await h.scheduler.start()
    const fake = h.fakes[0]
    const original = fake.queuePrompt.bind(fake)
    fake.queuePrompt = async (graph, extra) => {
      if (graph['3'].inputs.seed === 100) throw new ComfyHttpError('http://only.test/prompt answered HTTP 500: x', 500, 'x')
      return original(graph, extra)
    }
    const [stuck, next] = h.submit({ count: 2 }).jobIds
    for (let n = 0; n < 40 && h.job(stuck).state !== 'failed'; n++) await h.scheduler.refresh()
    expect(h.job(stuck).state).toBe('failed')
    expect(h.job(stuck).error).toMatch(/did not take this job \(sent 4 times\): .*HTTP 500/)
    await waitState(h, next, 'queued')
  })

  it('follows the id the server answers with when it ignores Studio\'s', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    h.fakes[0].ownIds = true
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    expect(h.job(id).promptId).toBe('only-p1')
    expect(h.fakes[0].log.extras[0].promptId).not.toBe('only-p1')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'done')
    expect(held(h)).toBeTruthy()
  })

  it('keeps the RAM reservation of a job whose POST got no answer', async () => {
    const h = harness({ servers: [{ name: 'fast', ramFreeGiB: 40 }, { name: 'slow', ramFreeGiB: 40 }] })
    await h.scheduler.start()
    h.fakes[0].loseAnswerNext = true
    const a = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitFor(() => /did not answer/.test(h.job(a).waitReason ?? ''), 4000, 'no-answer reason')
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 24\.0/)
  })
})
