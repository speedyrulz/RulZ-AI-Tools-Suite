import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { ApiGraph } from '@shared/types'
import { createComfyClient } from '../src/main/comfy/client'
import { ComfyHttpError, type ComfyEvent } from '../src/main/contracts'
import { startFakeComfy, type FakeComfy } from './fake-comfy'

const graph = (prefix = 'RulZ Studio/abc', steps = 3): ApiGraph => ({
  '1': { class_type: 'KSampler', inputs: { seed: 1, steps } },
  '2': { class_type: 'SaveImage', inputs: { filename_prefix: prefix } }
})

let fake: FakeComfy
const stops: (() => void)[] = []

beforeEach(async () => {
  fake = await startFakeComfy({
    models: { loras: ['a/example_lora.safetensors', 'b.safetensors'], diffusion_models: ['example_model.safetensors'] },
    metadata: { 'loras/b.safetensors': { 'modelspec.architecture': 'krea-2' } }
  })
})
afterEach(async () => {
  for (const s of stops.splice(0)) s()
  await fake.stop()
})

/** Connects and resolves once the socket is open; events are collected in `events`. */
async function connected(client: ReturnType<typeof createComfyClient>): Promise<ComfyEvent[]> {
  const events: ComfyEvent[] = []
  stops.push(client.connect((e) => events.push(e)))
  await until(() => events.some((e) => e.type === 'socket' && e.state === 'open'))
  return events
}

async function until(cond: () => boolean, ms = 3000): Promise<void> {
  const end = Date.now() + ms
  while (!cond()) {
    if (Date.now() > end) throw new Error('timed out waiting')
    await new Promise((r) => setTimeout(r, 5))
  }
}

describe('plain requests', () => {
  it('reads system stats, models, metadata and the object info (cached until refresh)', async () => {
    const c = createComfyClient(fake.url)
    expect(await c.systemStats()).toMatchObject({ comfyVersion: '0.48.0', gpuName: 'RTX 5060 Ti', ramFreeGiB: 70 })
    fake.setRam(20)
    expect((await c.systemStats()).ramFreeGiB).toBe(20)
    expect(await c.listModels('loras')).toEqual(['a/example_lora.safetensors', 'b.safetensors'])
    expect(await c.listModels('nonexistent')).toEqual([])
    expect(await c.viewMetadata('loras', 'b.safetensors')).toEqual({ 'modelspec.architecture': 'krea-2' })
    expect(await c.viewMetadata('loras', 'a/example_lora.safetensors')).toBeNull()
    await c.objectInfo()
    await c.objectInfo()
    expect(fake.state.received.requests.filter((r) => r === 'GET /object_info')).toHaveLength(1)
    c.refresh()
    await c.objectInfo()
    expect(fake.state.received.requests.filter((r) => r === 'GET /object_info')).toHaveLength(2)
  })

  it('answers null for an unknown history id and a missing file', async () => {
    const c = createComfyClient(fake.url)
    expect(await c.history('nope')).toBeNull()
    expect(await c.fetchFile({ filename: 'x.png', subfolder: '', type: 'output' })).toBeNull()
  })

  it('uploads an image', async () => {
    const c = createComfyClient(fake.url)
    const r = await c.uploadImage('in.png', new Uint8Array([1, 2, 3]), { subfolder: 'sub', overwrite: true })
    expect(r).toEqual({ name: 'in.png', subfolder: 'sub' })
    expect(fake.state.received.uploads).toEqual([{ name: 'in.png', subfolder: 'sub', bytes: 3 }])
    expect(await c.fetchFile({ filename: 'in.png', subfolder: 'sub', type: 'input' })).toEqual(new Uint8Array([1, 2, 3]))
  })

  it('times out a request that gets no answer', async () => {
    const hang: typeof fetch = (_u, init) =>
      new Promise((_res, rej) => init?.signal?.addEventListener('abort', () => rej(new Error('aborted'))))
    const c = createComfyClient(fake.url, { fetch: hang, timeoutMs: 30 })
    await expect(c.systemStats()).rejects.toMatchObject({ status: 0, message: expect.stringContaining('No answer') })
  })

  it('names the address when the server is down', async () => {
    const c = createComfyClient('http://127.0.0.1:9')
    await expect(c.systemStats()).rejects.toBeInstanceOf(ComfyHttpError)
  })
})

describe('running a prompt', () => {
  it('sends events and type 1 previews to its own socket, and the result can be fetched', async () => {
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    const { promptId } = await c.queuePrompt(graph(), { previewMethod: 'auto' })
    await until(() => events.some((e) => e.type === 'execution_success'))

    expect(fake.state.received.prompts[0].extraData).toEqual({ preview_method: 'auto' })
    expect(fake.state.received.prompts[0].clientId).toBe(c.clientId)
    const types = events.map((e) => e.type)
    expect(types.indexOf('execution_start')).toBeLessThan(types.indexOf('progress'))
    expect(types.indexOf('executed')).toBeLessThan(types.indexOf('execution_success'))
    const progress = events.filter((e) => e.type === 'progress')
    expect(progress.map((e) => e.type === 'progress' && e.value)).toEqual([1, 2, 3])
    const previews = events.filter((e) => e.type === 'preview')
    expect(previews).toHaveLength(3)
    expect(previews[0]).toMatchObject({ mime: 'image/png' })
    expect('promptId' in previews[0]).toBe(false)
    const finished = events.find((e) => e.type === 'executing' && e.node === null)
    expect(finished).toMatchObject({ promptId })
    // Only the types Studio maps come through (the fake also sends crystools.monitor).
    const known = new Set(['socket', 'status', 'execution_start', 'execution_cached', 'executing', 'progress', 'preview', 'executed', 'execution_success'])
    expect(events.every((e) => known.has(e.type))).toBe(true)

    const h = await c.history(promptId)
    expect(h?.status).toBe('success')
    const files = Object.values(h?.outputs ?? {}).flat()
    expect(files).toEqual([{ filename: 'abc_00001_.png', subfolder: 'RulZ Studio', type: 'output', kind: 'image' }])
    expect(h?.execStartMs).toBeTypeOf('number')
    const bytes = await c.fetchFile(files[0])
    expect(bytes?.[0]).toBe(0x89)
  })

  it('sends no preview_method unless asked, and then gets no previews', async () => {
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    await c.queuePrompt(graph(), {})
    await until(() => events.some((e) => e.type === 'execution_success'))
    expect(fake.state.received.prompts[0].extraData).toEqual({})
    expect(events.some((e) => e.type === 'preview')).toBe(false)
  })

  it('reads type 4 previews with their prompt id', async () => {
    await fake.stop()
    fake = await startFakeComfy({ previewFrames: 'type4' })
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    const { promptId } = await c.queuePrompt(graph(), { previewMethod: 'latent2rgb' })
    await until(() => events.some((e) => e.type === 'execution_success'))
    const previews = events.filter((e) => e.type === 'preview')
    expect(previews).toHaveLength(3)
    expect(previews[0]).toMatchObject({ promptId, mime: 'image/png' })
  })

  it('throws ComfyHttpError with node_errors for a class the server lacks', async () => {
    const c = createComfyClient(fake.url)
    const err = await c.queuePrompt({ '1': { class_type: 'NoSuchNode', inputs: {} } }, {}).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(ComfyHttpError)
    const e = err as ComfyHttpError
    expect(e.status).toBe(400)
    expect(Object.keys(e.body as object)).toEqual(['1'])
    expect(e.message).toContain('NoSuchNode')
    expect(fake.state.received.prompts).toHaveLength(0)
  })

  it('sends a client-chosen prompt id, and tells which prompt finished last', async () => {
    const c = createComfyClient(fake.url)
    expect(await c.latestHistoryId()).toBeNull()
    const id = '0b8f1c2e-4a5d-4e6f-8a9b-0c1d2e3f4a5b'
    const res = await c.queuePrompt(graph('RulZ Studio/a'), { previewMethod: 'auto', promptId: id })
    expect(res.promptId).toBe(id)
    expect(fake.state.received.prompts[0].promptId).toBe(id)
    await fake.idle()
    expect(await c.latestHistoryId()).toBe(id)
    const other = fake.addOtherJob()
    await fake.idle()
    expect(await c.latestHistoryId()).toBe(other)
    expect(fake.state.received.requests).toContain('GET /history')
    // a server-side check: not a canonical lowercase UUID
    const bad = await c.queuePrompt(graph(), { promptId: id.toUpperCase() }).catch((e: unknown) => e)
    expect(bad).toBeInstanceOf(ComfyHttpError)
    expect((bad as ComfyHttpError).status).toBe(400)
  })

  it('reads a video output from the history', async () => {
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    const { promptId } = await c.queuePrompt({ '1': { class_type: 'SaveVideo', inputs: { filename_prefix: 'RulZ Studio/vid' } } }, {})
    await until(() => events.some((e) => e.type === 'execution_success'))
    const h = await c.history(promptId)
    expect(Object.values(h?.outputs ?? {}).flat()).toEqual([{ filename: 'vid_00001_.mp4', subfolder: 'RulZ Studio', type: 'output', kind: 'video' }])
  })

  it('does not see the events of another client\'s job, and never touches it', async () => {
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    const mine = (await c.queuePrompt(graph('RulZ Studio/one', 6), {})).promptId
    const other = fake.addOtherJob()
    await until(() => fake.state.running?.promptId === mine)

    const q = await c.queue()
    expect(q.running.map((r) => r.promptId)).toEqual([mine])
    expect(q.pending.map((r) => r.promptId)).toEqual([other])
    expect(q.pending[0].clientId).toBe('other-client')

    // The other program's job: neither interrupted nor deleted by us.
    expect(await c.interruptIfRunning(other)).toBe(false)
    expect(fake.state.received.interrupts).toHaveLength(0)
    await c.deletePending([])
    expect(fake.state.received.deletes).toHaveLength(0)

    await until(() => events.some((e) => e.type === 'execution_success'))
    await fake.idle()
    const ids = new Set(events.flatMap((e) => ('promptId' in e && e.promptId ? [e.promptId] : [])))
    expect([...ids]).toEqual([mine])
    expect(fake.state.history[other]).toBeDefined() // it still ran
  })

  it('interrupts only the running prompt it is given, with the id in the request', async () => {
    const c = createComfyClient(fake.url)
    const events = await connected(c)
    const a = (await c.queuePrompt(graph('RulZ Studio/a', 40), {})).promptId
    await until(() => fake.state.running?.promptId === a)
    expect(await c.interruptIfRunning(a)).toBe(true)
    expect(fake.state.received.interrupts).toEqual([{ prompt_id: a }])
    await until(() => events.some((e) => e.type === 'execution_interrupted'))
    expect(fake.state.interrupted).toEqual([a])
    expect(await c.interruptIfRunning(a)).toBe(false)
    const h = await c.history(a)
    expect(h).toMatchObject({ status: 'error', error: 'Interrupted' })
  })

  it('deletes a pending prompt by id and leaves the others in the queue', async () => {
    const c = createComfyClient(fake.url)
    await c.queuePrompt(graph('RulZ Studio/a', 40), {})
    await until(() => fake.state.running !== null)
    const mine = (await c.queuePrompt(graph('RulZ Studio/b'), {})).promptId
    const other = fake.addOtherJob()
    await c.deletePending([mine])
    expect(fake.state.received.deletes).toEqual([[mine]])
    expect(fake.state.pending.map((j) => j.promptId)).toEqual([other])
  })
})

describe('the socket', () => {
  it('reconnects after the server restarts, and the restart forgets the history', async () => {
    const c = createComfyClient(fake.url, { reconnectMs: { initial: 10, max: 40 } })
    const events = await connected(c)
    const { promptId } = await c.queuePrompt(graph(), {})
    await until(() => events.some((e) => e.type === 'execution_success'))
    expect(await c.history(promptId)).not.toBeNull()

    const opens = events.filter((e) => e.type === 'socket' && e.state === 'open').length
    fake.restart()
    await until(() => events.some((e) => e.type === 'socket' && e.state === 'closed'))
    await until(() => events.filter((e) => e.type === 'socket' && e.state === 'open').length > opens)
    expect(await c.history(promptId)).toBeNull()
    // Files survive a restart.
    expect(await c.fetchFile({ filename: 'abc_00001_.png', subfolder: 'RulZ Studio', type: 'output' })).not.toBeNull()
  })

  it('stops reconnecting after the stop function is called', async () => {
    const c = createComfyClient(fake.url, { reconnectMs: { initial: 10, max: 20 } })
    const events: ComfyEvent[] = []
    const stop = c.connect((e) => events.push(e))
    await until(() => events.length > 0)
    stop()
    const n = events.length
    fake.restart()
    await new Promise((r) => setTimeout(r, 100))
    expect(events.length).toBe(n)
    expect([...fake.state.sockets.values()].every((s) => s.size === 0)).toBe(true)
  })
})
