// The phone and the rented card: it can neither see nor use it, and main decides that. The window's real handlers and
// a real queue stand behind the host; the servers are fakes.
import { afterEach, describe, expect, it, vi } from 'vitest'
import { PHONE_INVOKE } from '../src/shared/phone'
import type { Job, LibraryItem, ServerConfig, ServerStatus } from '../src/shared/types'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { PHONE_RENTAL, createStudioPhoneHost, opaqueServerId, phoneItem, phoneJob, serverView } from '../src/main/phone/host'
import { FakeComfy, makeGridPng, waitFor } from './helpers/fakeClient'
import { createFakeInputs, createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

const LABEL = 'rulz-studio-0a1b2c3d'
const ID = `rental:${LABEL}`
const CARD = 'Rental RTX 5090'
const URL = 'http://127.0.0.1:40001'
const rentalConfig: ServerConfig = { id: ID, name: CARD, url: URL, source: 'rental', enabled: true, machineId: ID }
/** Nothing the phone gets may have any of this in it. */
const SECRETS = [LABEL, ID, CARD, '40001', '5090', '$0.61']

const open: Harness[] = []
afterEach(() => {
  for (const h of open.splice(0)) h.close()
})

function setup(defaultGpu = ID) {
  const rented = new FakeComfy({ name: 'rented', clientId: 'client-test', gpuName: 'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' })
  rented.fetchFile = async () => makeGridPng(64, 48) // a whole PNG: half a one is never filed
  const h = createHarness({
    servers: [{ name: 'own' }],
    rental: { unavailable: () => null, files: () => ({ state: 'ready' }), fileSize: () => undefined, jobsChanged: () => undefined }
  })
  open.push(h)
  h.handles.push({ config: rentalConfig, client: rented })
  const servers = { list: () => h.handles.map((x) => x.config), addManual: vi.fn(), removeManual: vi.fn(), setEnabled: vi.fn() }
  const inputs = createFakeInputs()
  const models = {
    list: vi.fn(async () => ['a.safetensors']),
    loras: vi.fn(async () => []),
    check: vi.fn(async (): Promise<unknown[]> => h.handles.map((x) => ({ serverId: x.config.id, ok: true, missingNodes: [], missingModels: [], badValues: [] })))
  }
  const settings = { get: () => ({ defaultGpu }), set: vi.fn() }
  const handlers = createHandlers({
    servers, scheduler: h.scheduler, recipes: h.recipes, models, library: h.library, inputs, settings, version: '1',
    loras: {}, tests: {}, handoff: {}, promptHelper: {}, serversChanged: vi.fn()
  } as unknown as IpcDeps)
  const host = createStudioPhoneHost({
    handlers, library: h.library, scheduler: h.scheduler, servers, settings: settings as never, inputs,
    makeThumbnail: async () => undefined, dataDir: h.appData, version: '1', name: 'pc', jobsEventMs: 0
  })
  const events: { channel: string; payload: unknown }[] = []
  host.subscribe((channel, payload) => void events.push({ channel, payload }))
  return { h, host, rented, models, events, ask: (channel: string, ...args: unknown[]) => host.invoke('phone-1', channel, args) }
}

const clean = (v: unknown): void => {
  const s = JSON.stringify(v) ?? ''
  for (const secret of SECRETS) expect(s, secret).not.toContain(secret)
}
const request = (gpu: unknown) => ({ settings: makeSettings(), count: 1, seedMode: 'fixed', gpu })

/** Every way to write the rental: its real id, what the phone is given in its place, and near misses. */
const WRITTEN = [ID, PHONE_RENTAL, 'rental', 'Rental:x', ` ${ID}`, `${ID} `, ID.toUpperCase(), 'rental:', 'rental:another']

describe('the phone cannot use a rental', () => {
  it.each([
    ['queue.submit', (id: string) => [request(id)]],
    ['models.list', (id: string) => ['loras', id]],
    ['models.loras', (id: string) => [id]]
  ])('%s refuses it, however it is written', async (channel, args) => {
    const t = setup()
    for (const id of WRITTEN) await expect(t.ask(channel, ...args(id)), id).rejects.toThrow('A rented card can only be used on the computer.')
    expect(t.h.scheduler.list()).toEqual([])
    expect(t.models.list).not.toHaveBeenCalled()
    expect(t.models.loras).not.toHaveBeenCalled()
    // an odd value is no way round it
    for (const id of [[ID], { id: ID }, String.fromCharCode(0x200b) + ID, ID + String.fromCharCode(0)]) await expect(t.ask(channel, ...args(id as string)), JSON.stringify(id)).rejects.toThrow()
    expect(t.h.scheduler.list()).toEqual([])
  })

  it('no other channel takes a server, and those that would change one are closed', async () => {
    // a channel added later must be looked at here: does it take a server id, name one, or make a job?
    expect([...PHONE_INVOKE].sort()).toEqual(
      [
        'app.version', 'servers.status', 'recipes.list', 'recipes.check', 'models.list', 'models.loras', 'queue.submit', 'queue.cancel',
        'queue.cancelBatch', 'library.setRating', 'inputs.fromItem', 'phone.settings', 'phone.servers', 'phone.jobs', 'phone.query', 'phone.item',
        'phone.thumb', 'phone.preview', 'phone.chunk', 'phone.uploadStart', 'phone.uploadChunk', 'phone.uploadFinish', 'phone.uploadCancel'
      ].sort()
    )
    const t = setup()
    for (const channel of ['queue.submitList', 'tests.run', 'workflows.run', 'workflows.list', 'servers.refresh', 'servers.openPage', 'settings.set', 'rental.rent', 'rental.state']) {
      await expect(t.ask(channel, ID), channel).rejects.toThrow('The phone may not do that.')
    }
  })

  it("'both' goes to the own card only, also while that is busy or off", async () => {
    const t = setup()
    await t.h.scheduler.start()
    await t.ask('queue.submit', { ...request('both'), count: 3, seedMode: 'random' })
    await waitFor(() => t.h.fakes[0].log.queued.length === 1)
    t.h.fakes[0].online = false
    for (let i = 0; i < 3; i++) await t.h.scheduler.refresh()
    expect(t.rented.log.queued).toEqual([])
  })
})

describe('the phone does not see a rental', () => {
  it('in lists, statuses, checks, the default card and the servers event', async () => {
    const t = setup()
    await t.h.scheduler.start()
    const own = t.h.handles[0].config.id
    expect(t.h.scheduler.status().map((s) => s.id)).toEqual([own, ID]) // it is there for the window
    expect(((await t.ask('phone.servers')) as { id: string }[]).map((s) => s.id)).toEqual([own])
    expect(((await t.ask('servers.status')) as ServerStatus[]).map((s) => s.id)).toEqual([own])
    expect(((await t.ask('recipes.check', 'fake-image', 'int8', {})) as { serverId: string }[]).map((s) => s.serverId)).toEqual([own])
    expect(await t.ask('phone.settings')).toEqual({ defaultGpu: 'both' })
    expect(await setup(own).ask('phone.settings')).toEqual({ defaultGpu: own })
    t.host.serversChanged(t.h.scheduler.status())
    const sent = t.events.filter((e) => e.channel === 'servers').at(-1)?.payload as ServerStatus[]
    expect(sent.map((s) => s.id)).toEqual([own])
    for (const c of ['phone.servers', 'servers.status', 'phone.settings', 'recipes.list']) clean(await t.ask(c))
  })

  it('its jobs and pictures are ordinary ones, on "Rental", and can be cancelled', async () => {
    const t = setup()
    await t.h.scheduler.start()
    const [done, next] = t.h.submit({ gpu: ID, count: 2 }).jobIds
    await waitFor(() => t.rented.pending.length === 1)
    t.rented.startNext()
    t.rented.finishRunning()
    await waitFor(() => t.h.job(done).state === 'done')
    const jobs = (await t.ask('phone.jobs')) as { id: string; serverId: string }[]
    expect(jobs.map((j) => [j.id, j.serverId]).sort()).toEqual([[done, 'Rental'], [next, 'Rental']].sort())
    clean(jobs)
    const item = (await t.ask('phone.item', `${done}-1`)) as Record<string, unknown>
    expect(item).toMatchObject({ serverId: 'Rental', serverName: 'Rental' })
    expect(item).not.toHaveProperty('gpuName')
    clean(item)
    clean(await t.ask('phone.query', {}))
    clean(await t.ask('library.setRating', `${done}-1`, 3))
    t.host.jobsChanged(t.h.scheduler.list())
    t.host.libraryAdded([t.h.library.get(`${done}-1`) as LibraryItem])
    await waitFor(() => t.events.some((e) => e.channel === 'libraryAdded') && t.events.some((e) => e.channel === 'jobs'))
    clean(t.events)
    await t.ask('queue.cancel', next)
    await waitFor(() => t.h.job(next).state === 'cancelled')
  })

  it('reasons and errors say nothing about it, also when it has left the list', () => {
    const job = (over: Partial<Job>): Job => ({ id: 'j', batchId: 'b', index: 0, settings: makeSettings(), sentPrompt: '', state: 'waiting', createdAt: 1, resultIds: [], ...over })
    const text = `${ID}: ${CARD} at ${URL} costs $0.61 an hour`
    for (const view of [serverView([rentalConfig]), serverView([]), undefined]) {
      for (const on of [{ pinnedServerId: ID }, { serverId: ID }]) {
        const j = phoneJob(job({ ...on, waitReason: text, error: text }), view)
        clean(j)
        expect(j.serverId).toBe('Rental')
        expect(j.waitReason).toBe('Waiting. The reason is in the queue on the computer.')
        expect(j.error).toBe('This failed on the rented card. The reason is in the queue on the computer.')
      }
    }
    // any other sentence that has its id in it
    for (const view of [serverView([rentalConfig]), serverView([])]) expect(view.text(`${ID} is not online`)).toBe('Rental is not online')
    expect(opaqueServerId(ID)).toBe('Rental')
    // what ran on an own card keeps its reason
    expect(phoneJob(job({ waitReason: 'Waiting: own busy' })).waitReason).toBe('Waiting: own busy')
    const item = { id: 'i', settings: makeSettings(), server: { id: ID, name: CARD, url: URL, gpuName: 'RTX 5090' }, tags: [], timings: {}, file: 'x.png' } as unknown as LibraryItem
    clean(phoneItem(item, 1))
  })
})
