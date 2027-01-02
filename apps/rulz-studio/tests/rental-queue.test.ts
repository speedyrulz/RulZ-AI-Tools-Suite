// The rented card in the queue, the server list and the model lists. Everything is faked: no test here contacts
// vast.ai, a rental or a ComfyUI server.
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LoraInfo, Recipe, RecipeCheck, ServerConfig, StudioSettings } from '../src/shared/types'
import type { ComfyClient, LoraCatalog, RecipeService, ServerHandle } from '../src/main/contracts'
import { createLocalLoras } from '../src/main/localLoras'
import { createModelService } from '../src/main/models'
import type { RentalFileRef, RentalFiles } from '../src/main/rental/contract'
import { hostKey, sameMachine, wholeFile } from '../src/main/scheduler/util'
import { createServerRegistry, forgetGoneRental } from '../src/main/servers'
import { parseGpu, serverId } from '../src/main/validate'
import { createFormStore } from '../src/main/workflows/forms'
import { createWorkflowService } from '../src/main/workflows/service'
import type { SnapshotStore } from '../src/main/workflows/store'
import { FakeComfy, makeGridPng, makeMp4, makePng, removeDir, waitFor } from './helpers/fakeClient'
import { GIB, createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

// the registry's own client needs the ws package; these tests give it a fake one anyway
vi.mock('../src/main/comfy/client', () => ({ createComfyClient: () => ({}) }))

const ID = 'rental:rulz-studio-0a1b2c3d'
const NAME = 'Rented 5090'
const GONE = 'The rental was destroyed.'

// ---- fakes -----------------------------------------------------------------------------------------------------------

/** ComfyUI on the rental: its pictures are complete PNG files, and a download can be cut or held. */
class RentedComfy extends FakeComfy {
  /** How many of the next downloads arrive only in part. */
  cut = 0
  override async fetchFile(file: { filename: string; subfolder: string; type: string }): Promise<Uint8Array | null> {
    const b = await super.fetchFile(file)
    if (!b) return null
    const whole = makeGridPng(64, 48)
    if (this.cut <= 0) return whole
    this.cut--
    return whole.subarray(0, whole.length - 9)
  }
}

/** One ssh tunnel to the rental: a client of its own, as the registry makes one per address. */
function tunnel(fake: FakeComfy): { client: ComfyClient; cut(): void; held: (() => void)[]; hold: boolean } {
  let open = true
  const t = { client: undefined as unknown as ComfyClient, cut: () => void (open = false), held: [] as (() => void)[], hold: false }
  t.client = new Proxy(fake, {
    get(target, key) {
      const v = Reflect.get(target, key) as unknown
      if (typeof v !== 'function') return v
      if (key === 'connect') return (fn: Parameters<ComfyClient['connect']>[0]) => target.connect((e) => void (open && fn(e)))
      return async (...args: unknown[]) => {
        if (!open) throw new Error('connect ECONNREFUSED')
        if (key === 'fetchFile' && t.hold) await new Promise<void>((r) => t.held.push(r))
        const r: unknown = await (v as (...a: unknown[]) => unknown).apply(target, args)
        if (!open) throw new Error('terminated')
        return r
      }
    }
  })
  return t
}

class FakeRental {
  state: 'up' | 'wait' | 'down' | 'gone' = 'up'
  reason = GONE
  answer: RentalFiles = { state: 'ready' }
  asked: { id: string; refs: RentalFileRef[] }[] = []
  bytes: number | undefined = 8 * GIB
  changes = 0
  unavailable = (id: string): { state: 'wait' | 'down' | 'gone'; reason: string } | null =>
    id !== ID ? { state: 'gone', reason: 'That rental is gone.' } : this.state === 'up' ? null : { state: this.state, reason: this.reason }
  files = (id: string, refs: readonly RentalFileRef[]): RentalFiles => {
    this.asked.push({ id, refs: [...refs] })
    return this.answer
  }
  fileSize = (): number | undefined => this.bytes
  jobsChanged = (): void => void this.changes++
}

const config = (port = 40001): ServerConfig => ({ id: ID, name: NAME, url: `http://127.0.0.1:${port}`, source: 'rental', enabled: true, machineId: '157507' })

interface Rig extends Harness {
  rental: FakeRental
  rented: RentedComfy
  /** Puts the rental in the server list behind a new tunnel (another local port). */
  plug(): ReturnType<typeof tunnel>
  unplug(): void
}

const open: Harness[] = []
const roots = new Set<string>()
afterEach(() => {
  for (const h of open.splice(0)) h.close(true)
  for (const r of roots) removeDir(r)
  roots.clear()
})

function rig(o: HarnessOptions & { rented?: RentedComfy; rentalState?: FakeRental['state'] } = {}): Rig {
  const rental = new FakeRental()
  rental.state = o.rentalState ?? 'up'
  const rented = o.rented ?? new RentedComfy({ name: 'rented', clientId: 'client-test', gpuName: 'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' })
  const h = createHarness({ servers: [{ name: 'own' }], ...o, rental })
  open.push(h)
  roots.add(h.root)
  let port = 40000
  const r = h as Rig
  r.rental = rental
  r.rented = rented
  r.unplug = () => {
    const i = h.handles.findIndex((x) => x.config.id === ID)
    if (i >= 0) h.handles.splice(i, 1)
  }
  r.plug = () => {
    r.unplug()
    const t = tunnel(rented)
    h.handles.push({ config: config(++port), client: t.client })
    return t
  }
  return r
}

/** The same folders again, as after a restart of Studio. */
function restart(r: Rig, state: FakeRental['state']): Rig {
  r.close(true)
  open.splice(open.indexOf(r), 1)
  return rig({ dirs: { root: r.root, appData: r.appData }, fakes: r.fakes, rented: r.rented, rentalState: state })
}

const settled = async (r: Rig, n = 3): Promise<void> => {
  for (let i = 0; i < n; i++) await r.scheduler.refresh()
}

async function running(r: Rig): Promise<string> {
  const id = r.submit({ gpu: ID }).jobIds[0]
  await waitFor(() => r.job(id).state === 'queued' && r.rented.pending.length === 1, 4000, 'sent to the rental')
  r.rented.startNext()
  await waitFor(() => r.job(id).state === 'running', 4000, 'running')
  return id
}

async function rendered(r: Rig): Promise<string> {
  const id = await running(r)
  r.rented.finishRunning()
  await waitFor(() => r.job(id).state === 'done', 4000, 'done')
  return id
}

// ---- the queue -------------------------------------------------------------------------------------------------------

describe('a job without a card never goes to the rental', () => {
  const list = (r: Rig, gpu: string): string[] => r.scheduler.submitJobs({ jobs: [{ settings: makeSettings() }, { settings: makeSettings() }], gpu, testId: 't1', tags: ['test'] }).jobIds

  it('while the own card is busy', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    const ids = [...r.submit({ count: 3 }).jobIds, ...list(r, 'both')]
    await waitFor(() => r.fakes[0].log.queued.length === 1)
    await settled(r)
    expect(r.rented.log.queued).toEqual([])
    expect(r.job(ids[4]).waitReason).toBe('Waiting: own busy')
    // and through a whole queue
    for (let i = 0; i < 5; i++) {
      await waitFor(() => r.fakes[0].pending.length === 1)
      r.fakes[0].startNext()
      r.fakes[0].finishRunning()
    }
    await waitFor(() => ids.every((id) => r.job(id).state === 'done'))
    expect(r.rented.log.queued).toEqual([])
  })

  it('while the own card is offline, after a lost answer, and when there is no own card', async () => {
    const r = rig({ pollMs: 5, postTimeoutMs: 5 })
    r.plug()
    await r.scheduler.start()
    r.fakes[0].online = false
    const id = r.submit({}).jobIds[0]
    await settled(r)
    expect(r.job(id).waitReason).toBe('own is offline')
    r.fakes[0].online = true
    r.fakes[0].rejectNext = new Error('socket hang up')
    await waitFor(() => r.fakes[0].log.queued.length === 1, 4000, 'sent again to the own card')
    r.handles.splice(0, 1)
    const other = r.submit({}).jobIds[0]
    await settled(r)
    expect(r.job(other)).toMatchObject({ state: 'waiting', waitReason: 'No servers are enabled' })
    expect(r.rented.log.queued).toEqual([])
  })

  it('but all pictures of a test for the rental do', async () => {
    const r = rig()
    r.plug()
    r.rented.autoMs = 1
    await r.scheduler.start()
    const ids = list(r, ID)
    await waitFor(() => ids.every((id) => r.job(id).state === 'done'))
    expect(r.rented.log.queued).toHaveLength(2)
    expect(r.fakes[0].log.queued).toEqual([])
    expect(r.library.get(`${ids[0]}-1`)?.testId).toBe('t1')
  })

  it('and a workflow is refused', async () => {
    const settings = { ...makeSettings(), recipeId: 'workflow', workflow: { snapshot: 'a'.repeat(64), name: 'Flow', values: {} } }
    const r = rig()
    expect(() => r.scheduler.submitWorkflow({ jobs: [settings], gpu: ID })).toThrow('A workflow cannot run on a rented card')
    const list = vi.fn()
    const service = createWorkflowService({
      servers: () => [{ config: config(), client: { listWorkflows: list } as unknown as ComfyClient }],
      isOnline: () => true,
      store: { read: () => ({ fields: [], graph: {}, outputs: [], notes: [], origin: 'x', path: 'x.json', name: 'x', dynamic: [] }) } as unknown as SnapshotStore,
      forms: createFormStore(r.appData),
      submit: () => {
        throw new Error('must not be reached')
      }
    })
    await expect(service.list(ID)).rejects.toThrow('A workflow cannot run on a rented card')
    await expect(service.run({ snapshot: 'a'.repeat(64), values: {}, seedModes: {}, count: 1, gpu: ID })).rejects.toThrow('A workflow cannot run on a rented card')
    // opened again without a server named: the rental is not the first one online
    const opened = await service.openSnapshot('a'.repeat(64))
    expect(opened.ok && opened.form.servers).toEqual([])
    expect(list).not.toHaveBeenCalled()
  })
})

describe('a workflow for the rental in jobs.json', () => {
  it('is ended with the reason and never sent', async () => {
    const a = rig()
    await a.scheduler.start()
    const id = a.submit({}).jobIds[0]
    const file = join(a.appData, 'jobs.json')
    await waitFor(() => a.fakes[0].log.queued.length === 1)
    a.close(true)
    open.splice(open.indexOf(a), 1)
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { jobs: Record<string, unknown>[] }
    const settings = { ...makeSettings(), recipeId: 'workflow', workflow: { snapshot: 'a'.repeat(64), name: 'Flow', values: {} } }
    Object.assign(saved.jobs[0], { state: 'waiting', serverId: undefined, promptId: undefined, pinnedServerId: ID, settings })
    writeFileSync(file, JSON.stringify(saved))
    const build = vi.fn()
    const b = rig({ dirs: { root: a.root, appData: a.appData }, workflows: { build, missing: async () => [], need: vi.fn() } })
    b.plug()
    await b.scheduler.start()
    await waitFor(() => b.job(id).state === 'failed')
    expect(b.job(id).error).toBe('A workflow cannot run on a rented card. Run it on your own card.')
    expect(build).not.toHaveBeenCalled()
    expect(b.rented.log.queued).toEqual([])
  })
})

describe('memory', () => {
  it('a tunnel on 127.0.0.1 is not this PC', () => {
    expect(hostKey('http://127.0.0.1:40001', undefined, '157507')).toBe('machine:157507')
    expect(sameMachine(config(), { url: 'http://127.0.0.1:8188' })).toBe(false)
    expect(sameMachine(config(1), config(2))).toBe(true)
  })

  it('loads on the rental and on the own card do not count against each other', async () => {
    const r = rig()
    r.fakes[0].stats.ramFreeGiB = 30 // enough for one load (16 + 12)
    r.rented.stats.ramFreeGiB = 30
    r.plug()
    await r.scheduler.start()
    const far = r.submit({ gpu: ID }).jobIds[0]
    const near = r.submit({}).jobIds[0]
    await waitFor(() => r.job(far).state === 'queued' && r.job(near).state === 'queued', 4000, 'both sent')
    r.rented.startNext()
    r.rented.stats.ramFreeGiB = 20
    const next = r.submit({ gpu: ID, settings: makeSettings({ variantId: 'other' }) }).jobIds[0]
    await settled(r)
    expect(r.job(next).waitReason).toBe(`Waiting: this needs 28.0 GiB of free RAM on ${NAME}, which has 4.0`)
  })

  it('sizes come from the rental, and a job larger than its memory says so', async () => {
    const r = rig()
    r.rental.bytes = 50 * GIB
    r.plug()
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(id).state === 'failed')
    expect(r.job(id).error).toBe(`Needs 112.0 GiB of RAM on ${NAME} (models + 12 GiB margin), more than it has in all (96.0 GiB)`)
  })

  it('the models of the job before are let go when the next one needs the room', async () => {
    let t = 1_000_000
    const rented = new RentedComfy({ name: 'rented', clientId: 'client-test', gpuName: 'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' })
    const r = rig({ rented, now: () => t })
    let frees = 0
    Object.assign(rented, { freeMemory: async () => { frees++; rented.stats.ramFreeGiB = 90 } })
    r.rental.bytes = 20 * GIB
    rented.stats.ramFreeGiB = 25
    r.plug()
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.rented.log.queued.length === 1 || r.job(id).waitReason !== undefined)
    t += 5_000
    await settled(r)
    await waitFor(() => r.rented.log.queued.length === 1)
    expect(frees).toBe(1)
  })

  it('an emptied rental is not asked for the safety margin, and one that stays too small ends the job', async () => {
    let t = 1_000_000
    const rented = new RentedComfy({ name: 'rented', clientId: 'client-test', gpuName: 'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' })
    const r = rig({ rented, now: () => t })
    let frees = 0
    Object.assign(rented, { freeMemory: async () => void frees++ })
    r.rental.bytes = 20 * GIB
    rented.stats.ramFreeGiB = 20
    r.plug()
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => frees === 1)
    expect(r.job(id)).toMatchObject({ state: 'waiting', waitReason: `Making room in the memory of ${NAME}` })
    await settled(r)
    expect(frees).toBe(1) // once a minute at most
    for (let i = 0; i < 3; i++) {
      t += 61_000
      await settled(r)
    }
    expect(frees).toBe(3)
    expect(r.job(id)).toMatchObject({ state: 'failed', error: expect.stringContaining('even with no other model loaded') })
    const next = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => frees === 4)
    const need = Number(/needs ([\d.]+) GiB/.exec(r.job(id).error as string)?.[1])
    rented.stats.ramFreeGiB = need + 3 // less than the margin of 12 asks for
    t += 16_000
    await settled(r)
    await waitFor(() => rented.log.queued.length === 1)
    expect(r.job(next).state).not.toBe('failed')
  })

  it('a request to let go that failed lowers no margin, and the next job gets tries of its own', async () => {
    let t = 1_000_000
    const rented = new RentedComfy({ name: 'rented', clientId: 'client-test', gpuName: 'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' })
    const r = rig({ rented, now: () => t })
    let tries = 0
    let fails = true
    Object.assign(rented, {
      freeMemory: async () => {
        tries++
        if (fails) throw new Error('HTTP 500')
      }
    })
    r.rental.bytes = 20 * GIB
    rented.stats.ramFreeGiB = 45 // enough with the small margin, not with the usual one
    r.plug()
    await r.scheduler.start()
    const a = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => tries === 1)
    t += 16_000
    await settled(r)
    expect(rented.log.queued).toHaveLength(0)
    t += 45_000
    await settled(r)
    t += 61_000
    await settled(r)
    expect(tries).toBe(3)
    await r.scheduler.cancel(a)
    t += 61_000
    fails = false
    const b = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => tries === 4)
    expect(r.job(b).state).toBe('waiting')
    t += 16_000
    await settled(r)
    await waitFor(() => rented.log.queued.length === 1)
  })

  it('a cancelled job on a rental that is away holds nothing back here', async () => {
    const r = rig()
    r.fakes[0].stats.ramFreeGiB = 30
    const t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    t.cut()
    r.unplug()
    r.rental.state = 'wait'
    await r.scheduler.refresh()
    await r.scheduler.cancel(id)
    const near = r.submit({}).jobIds[0]
    await waitFor(() => r.job(near).state === 'queued', 4000, 'the own card is free')
    // and the prompt is still taken off the rental once it is back
    r.rental.state = 'up'
    r.plug()
    await settled(r)
    expect(r.rented.running).toEqual([])
    expect(r.rented.log.interrupted.length).toBeGreaterThan(0)
  })
})

describe('a job for the rental', () => {
  it('waits for its files with the reason, then goes', async () => {
    const r = rig()
    r.plug()
    r.rental.answer = { state: 'wait', reason: 'Sending person.safetensors to the rental: 40%' }
    await r.scheduler.start()
    const settings = makeSettings({ loras: [{ file: 'krea2/person.safetensors', strength: 1, triggers: [] }] })
    const id = r.submit({ gpu: ID, settings }).jobIds[0]
    await settled(r)
    expect(r.job(id)).toMatchObject({ state: 'waiting', waitReason: 'Sending person.safetensors to the rental: 40%' })
    expect(r.rental.asked[0]).toEqual({
      id: ID,
      refs: [
        { folder: 'diffusion_models', file: 'example_diffusion.safetensors' },
        { folder: 'text_encoders', file: 'example_te.safetensors' },
        { folder: 'loras', file: 'krea2/person.safetensors' }
      ]
    })
    r.rental.answer = { state: 'ready' }
    await r.scheduler.refresh()
    await waitFor(() => r.rented.log.queued.length === 1)
    expect(r.fakes[0].log.queued).toEqual([])
  })

  it('fails when a file can never get there', async () => {
    const r = rig()
    r.plug()
    r.rental.answer = { state: 'refuse', reason: 'mine.safetensors is not in the list of files a rental can get.' }
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(id).state === 'failed')
    expect(r.job(id).error).toBe('mine.safetensors is not in the list of files a rental can get.')
    expect(r.rented.log.queued).toEqual([])
  })

  it('is not sent when the rental is stopped while the queue was still looking', async () => {
    const r = rig()
    r.plug()
    const real = r.rented.systemStats.bind(r.rented)
    r.rented.systemStats = async () => {
      if (r.rental.asked.length > 0) r.rental.state = 'gone'
      return real()
    }
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(id).state === 'failed')
    expect(r.rented.log.queued).toEqual([])
  })

  it('reads the LoRAs of this PC before it is built, when nobody listed them in this run', async () => {
    const known = new Map<string, LoraInfo>()
    const order: string[] = []
    const r = rig({
      loraInfo: (f) => known.get(f),
      readLoras: async (id) => {
        order.push(`read ${id}`)
        known.set('c.safetensors', { file: 'c.safetensors', adapter: 'rulz-combined', familySource: 'unknown', triggers: [], triggerSource: 'none' })
      }
    })
    const build = r.recipes.build.bind(r.recipes)
    r.recipes.build = (...a) => {
      order.push('build')
      return build(...a)
    }
    r.plug()
    await r.scheduler.start()
    r.submit({ gpu: ID, settings: makeSettings({ loras: [{ file: 'c.safetensors', strength: 1, triggers: [] }] }) })
    await waitFor(() => r.rented.log.queued.length === 1)
    expect(order).toEqual([`read ${ID}`, 'build'])
  })

  it('waits while the rental is away, and for a rental whose server is not there yet', async () => {
    const r = rig({ rentalState: 'wait' })
    r.rental.reason = 'Connecting to the rental again'
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await settled(r)
    expect(r.job(id)).toMatchObject({ state: 'waiting', waitReason: 'Connecting to the rental again' })
    r.rental.state = 'up' // no reason any more, but no server either
    await settled(r)
    expect(r.job(id)).toMatchObject({ state: 'waiting', waitReason: 'Waiting for the rental to be connected' })
    expect(r.fakes[0].log.queued).toEqual([])
    r.plug()
    await r.scheduler.refresh()
    await waitFor(() => r.rented.log.queued.length === 1)
  })
})

describe('the connection', () => {
  it('a new port in the middle of a job: followed on the new connection, sent once', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    t.cut()
    await r.scheduler.refresh()
    expect(r.job(id).state).toBe('running')
    expect(r.scheduler.status().find((s) => s.id === ID)?.online).toBe(false)
    r.plug()
    await r.scheduler.refresh()
    const promptId = r.job(id).promptId as string
    r.rented.progress(promptId, 3, 8)
    expect(r.job(id).progress).toMatchObject({ value: 3, max: 8 }) // events come through the new tunnel
    r.rented.finishRunning()
    await waitFor(() => r.job(id).state === 'done')
    expect(r.rented.log.queued).toEqual([promptId])
  })

  it('finished while the connection was down: fetched when it is back', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    t.cut()
    r.unplug()
    r.rental.state = 'wait'
    r.rented.finishQuietly()
    await settled(r)
    expect(r.job(id).state).toBe('running')
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 0, missing: 0 })
    r.rental.state = 'up'
    r.plug()
    await settled(r)
    await waitFor(() => r.job(id).state === 'done')
    expect(r.rented.log.queued).toHaveLength(1)
  })

  it('shortly before the limit nothing new is sent, but what is rendered still comes back', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    const id = await running(r)
    const later = r.submit({ gpu: ID }).jobIds[0]
    // reachable, but the manager lets nothing new through
    r.rental.state = 'wait'
    r.rental.reason = 'The rental is about to reach its limit.'
    r.rented.finishRunning()
    await waitFor(() => r.job(id).state === 'done')
    expect(r.job(id).resultIds).toHaveLength(1)
    await settled(r)
    expect(r.job(later)).toMatchObject({ state: 'waiting', waitReason: 'The rental is about to reach its limit.' })
    expect(r.rented.log.queued).toHaveLength(1)
  })

  it('a PC that slept for hours goes on where it was', async () => {
    let clock = Date.now()
    const r = rig({ now: () => clock })
    const t = r.plug()
    await r.scheduler.start()
    const run = await running(r)
    const sent = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(sent).state === 'queued')
    t.cut()
    await r.scheduler.refresh()
    clock += 9 * 3_600_000
    await settled(r, 4)
    expect([run, sent].map((id) => r.job(id).state)).toEqual(['running', 'queued'])
    r.rented.finishQuietly()
    r.plug()
    await settled(r)
    await waitFor(() => r.job(run).state === 'done')
    r.rented.startNext()
    r.rented.finishRunning()
    await waitFor(() => r.job(sent).state === 'done')
    expect(r.rented.log.queued).toHaveLength(2)
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 2, missing: 0 })
  })

  it('the answer to a job was lost with the old port: found on the new one, not sent twice', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const real = r.rented.queuePrompt.bind(r.rented)
    r.rented.queuePrompt = async (...a) => {
      const answer = await real(...a)
      t.cut() // the rental has it, the answer never arrives
      return answer
    }
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => /did not answer/.test(r.job(id).waitReason ?? ''))
    r.plug()
    await settled(r, 5)
    r.rented.startNext()
    r.rented.finishRunning()
    await waitFor(() => r.job(id).state === 'done')
    expect(r.rented.log.queued).toHaveLength(1)
  })

  it('a download that hangs over a change of the port is done again on the new connection', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    t.hold = true
    r.rented.finishRunning()
    await waitFor(() => t.held.length === 1, 4000, 'download begun')
    r.plug()
    await settled(r) // the new connection looks for the job while the old download still hangs
    expect(r.job(id).state).toBe('collecting')
    t.cut()
    t.held.forEach((go) => go()) // only now does the old one fail
    await waitFor(() => /terminated/.test(r.job(id).waitReason ?? ''))
    await settled(r)
    await waitFor(() => r.job(id).state === 'done')
    expect(r.library.has(id)).toBe(true)
  })

  it('a download that arrives only in part is never filed, and fetched again', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    const id = await running(r)
    r.rented.cut = 2
    r.rented.finishRunning()
    await waitFor(() => /only a part of it arrived/.test(r.job(id).waitReason ?? ''))
    expect(r.library.has(id)).toBe(false)
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 0, missing: 0 })
    await r.scheduler.refresh()
    expect(r.library.has(id)).toBe(false)
    await r.scheduler.refresh()
    await waitFor(() => r.job(id).state === 'done')
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 1, missing: 0 })
    expect(wholeFile(readFileSync(r.library.get(`${id}-1`)?.file as string))).toBe(true)
  })

  it('tries that were lost to the connection do not add up', async () => {
    const r = rig()
    let t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    r.rented.cut = 8
    r.rented.finishRunning()
    for (let round = 0; round < 3; round++) {
      await settled(r, 2)
      expect(r.job(id).state).toBe('collecting')
      t.cut()
      await r.scheduler.refresh()
      t = r.plug()
    }
    r.rented.cut = 0
    await settled(r)
    await waitFor(() => r.job(id).state === 'done')
  })
})

describe('whole files', () => {
  it('knows a cut picture and a cut clip', () => {
    const png = makeGridPng()
    expect(wholeFile(png)).toBe(true)
    expect(wholeFile(png.subarray(0, png.length - 1))).toBe(false)
    expect(wholeFile(makePng())).toBe(false)
    expect(wholeFile(new Uint8Array(0))).toBe(false)
    const box = (type: string, size: number): Uint8Array => {
      const b = new Uint8Array(size)
      new DataView(b.buffer).setUint32(0, size)
      b.set([...type].map((c) => c.charCodeAt(0)), 4)
      return b
    }
    const mp4 = Buffer.concat([box('ftyp', 24), box('mdat', 100), box('moov', 40)])
    expect(wholeFile(mp4)).toBe(true)
    for (const n of [139, 124, 60, 24, 10]) expect(wholeFile(mp4.subarray(0, n)), String(n)).toBe(false)
    const long = box('mdat', 100)
    new DataView(long.buffer).setUint32(0, 1)
    new DataView(long.buffer).setBigUint64(8, 100n)
    expect(wholeFile(Buffer.concat([box('ftyp', 24), box('moov', 40), long]))).toBe(true)
    expect(wholeFile(makeMp4())).toBe(false)
  })
})

describe('a rental that has been away for too long', () => {
  it('ends its jobs; what was sent there counts as a result that may still be on it', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const sent = await running(r)
    const near = r.submit({}).jobIds[0]
    t.cut()
    r.rental.state = 'wait'
    const waiting = r.submit({ gpu: ID }).jobIds[0]
    await settled(r)
    expect([sent, waiting].map((id) => r.job(id).state)).toEqual(['running', 'waiting'])
    r.rental.state = 'down'
    r.rental.reason = 'It could not be reached for 30 minutes.'
    await settled(r)
    for (const id of [sent, waiting]) expect(r.job(id)).toMatchObject({ state: 'failed', error: 'It could not be reached for 30 minutes. You can run it again on your own card.' })
    expect(r.job(near).state).not.toBe('failed')
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 1, missing: 1 })
    // Nothing new goes into that hole, and everything does again once it is back.
    expect(() => r.scheduler.retry({ jobIds: [waiting], gpu: ID })).toThrow('30 minutes')
    const late = r.submit({ gpu: ID }).jobIds[0]
    await settled(r)
    expect(r.job(late).state).toBe('failed')
    r.rental.state = 'up'
    r.rented.pending.length = 0
    r.plug()
    const again = r.scheduler.retry({ jobIds: [waiting], gpu: ID }).jobIds[0]
    await waitFor(() => r.job(again).state !== 'waiting', 4000, 'sent again')
  })
})

describe('a rental that is gone', () => {
  it('ends its waiting, sent and running jobs; results that are here stay; nothing moves to the own card', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    const done = await rendered(r)
    const run = await running(r)
    const sent = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(sent).state === 'queued')
    const waits = r.submit({ gpu: ID, count: 2 }).jobIds
    r.unplug()
    r.rental.state = 'gone'
    await settled(r)
    for (const id of [run, sent, ...waits]) {
      expect(r.job(id)).toMatchObject({ state: 'failed', error: 'The rental was destroyed. You can run it again on your own card.' })
    }
    expect(r.job(done)).toMatchObject({ state: 'done', resultIds: [`${done}-1`] })
    expect(r.library.has(done)).toBe(true)
    expect(r.fakes[0].log.queued).toEqual([])
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 1, missing: 0 })
  })

  it('a result that was still on it counts as missing', async () => {
    const r = rig()
    const t = r.plug()
    await r.scheduler.start()
    const id = await running(r)
    r.rented.cut = 1
    r.rented.finishRunning()
    await waitFor(() => /only a part/.test(r.job(id).waitReason ?? ''))
    t.cut()
    r.unplug()
    r.rental.state = 'gone'
    await settled(r)
    expect(r.job(id).state).toBe('failed')
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 1, missing: 1 })
  })

  it('an answer that says so itself is not said twice', async () => {
    const r = rig({ rentalState: 'gone' })
    r.rental.reason = 'The rental is gone. Run this on your own card.'
    await r.scheduler.start()
    const id = r.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => r.job(id).state === 'failed')
    expect(r.job(id).error).toBe('The rental is gone. Run this on your own card.')
  })
})

describe('a restart of Studio', () => {
  it('ends nothing before the rental is known, then goes on with it', async () => {
    const a = rig()
    a.plug()
    await a.scheduler.start()
    const run = await running(a)
    const waits = a.submit({ gpu: ID }).jobIds[0]
    await waitFor(() => a.job(waits).state === 'queued') // sent, behind the running one
    const last = a.submit({ gpu: ID }).jobIds[0]
    const b = restart(a, 'wait') // begin() has not finished, and there is no server yet
    b.rental.reason = 'Looking for the rental'
    await b.scheduler.start()
    await settled(b)
    expect([run, waits, last].map((id) => b.job(id).state)).toEqual(['running', 'queued', 'waiting'])
    // what those loads keep set aside is the rental's: the own card works on
    b.fakes[0].stats.ramFreeGiB = 30
    const near = b.submit({}).jobIds[0]
    await waitFor(() => b.job(near).state === 'queued')
    b.rental.state = 'up'
    b.plug()
    b.rented.autoMs = 1
    await b.scheduler.refresh()
    b.rented.finishRunning()
    await waitFor(() => [run, waits, last].every((id) => b.job(id).state === 'done'), 4000, 'all done')
    expect(b.rented.log.queued).toHaveLength(3)
  })

  it('with a rental that turns out to be gone, or is an older one', async () => {
    const a = rig()
    a.plug()
    await a.scheduler.start()
    const run = await running(a)
    const file = join(a.appData, 'jobs.json')
    a.close(true)
    open.splice(open.indexOf(a), 1)
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { jobs: Record<string, unknown>[] }
    saved.jobs.push({ ...saved.jobs[0], id: 'old-1', state: 'waiting', serverId: undefined, promptId: undefined, pinnedServerId: 'rental:rulz-studio-ffffffff' })
    writeFileSync(file, JSON.stringify(saved))
    const b = rig({ dirs: { root: a.root, appData: a.appData }, fakes: a.fakes, rentalState: 'wait' })
    await b.scheduler.start()
    expect(b.job(run).state).toBe('running')
    expect(b.job('old-1')).toMatchObject({ state: 'failed', error: 'That rental is gone. You can run it again on your own card.' })
    b.rental.state = 'gone'
    await b.scheduler.refresh()
    expect(b.job(run).state).toBe('failed')
    expect(b.fakes[0].log.queued).toEqual([])
  })

  it('a picture that was filed just before the restart is not lost with the rental', async () => {
    const a = rig()
    a.plug()
    await a.scheduler.start()
    const id = await rendered(a)
    const file = join(a.appData, 'jobs.json')
    a.close(true)
    open.splice(open.indexOf(a), 1)
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { jobs: { state: string; resultIds: string[] }[] }
    Object.assign(saved.jobs[0], { state: 'collecting', resultIds: [] })
    writeFileSync(file, JSON.stringify(saved))
    const b = rig({ dirs: { root: a.root, appData: a.appData }, fakes: a.fakes, rentalState: 'gone' })
    await b.scheduler.start()
    expect(b.job(id)).toMatchObject({ state: 'done', resultIds: [`${id}-1`] })
  })
})

describe('what the manager is told', () => {
  it('open, done and missing, over a cleared list and a restart', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    await rendered(r)
    const lost = await running(r)
    r.rented.cut = 5
    r.rented.finishRunning()
    await settled(r, 6)
    await waitFor(() => r.job(lost).state === 'failed')
    expect(r.job(lost).error).toMatch(/^Could not fetch .* from the rental: only a part of it arrived$/)
    const near = r.submit({}).jobIds[0] // a job of the own card is none of its business
    await waitFor(() => r.job(near).state === 'queued')
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 2, missing: 1 })

    const b = restart(r, 'up')
    b.plug()
    await b.scheduler.start()
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 2, missing: 1 })
    b.scheduler.clearFinished()
    expect(b.scheduler.list().map((j) => j.id)).toEqual([near])
    await rendered(b)
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 3, missing: 1 })
    b.scheduler.clearFinished()
    b.submit({ gpu: ID })
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 3, missing: 1 })
    expect(b.scheduler.rentalJobs('rental:rulz-studio-ffffffff')).toEqual({ open: 0, done: 0, missing: 0 })
  })

  it('a job that is retried stays counted for its rental: once, over a cleared list and a restart', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    await rendered(r)
    const lost = async (h: Rig): Promise<string> => {
      const id = await running(h)
      h.rented.cut = 5
      h.rented.finishRunning()
      await settled(h, 6)
      await waitFor(() => h.job(id).state === 'failed')
      return id
    }
    const ids = [await lost(r), await lost(r)]
    const counts = (h: Rig): unknown => {
      const { done, missing } = h.scheduler.rentalJobs(ID)
      return { done, missing }
    }
    expect(counts(r)).toEqual({ done: 3, missing: 2 })
    // refused: nothing is counted twice
    expect(() => r.scheduler.retry({ jobIds: [ids[0], 'gone'], gpu: 'both' })).toThrow()
    expect(counts(r)).toEqual({ done: 3, missing: 2 })
    // to the own card, in the same write as the new job
    const [near] = r.scheduler.retry({ jobIds: [ids[0]], gpu: 'test:own' }).jobIds
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 3, missing: 2 })
    const file = JSON.parse(readFileSync(join(r.appData, 'jobs.json'), 'utf8')) as { jobs: { id: string }[]; rental: unknown }
    expect(file.jobs.map((j) => j.id)).toContain(near)
    expect(file.rental).toEqual({ missing: [ids[1]], cleared: { [ID]: { done: 1, missing: 1 } } })

    const b = restart(r, 'up')
    b.plug()
    await b.scheduler.start()
    expect(counts(b)).toEqual({ done: 3, missing: 2 })
    // on the rental again: the new job is open there, the old one still counts
    const [far] = b.scheduler.retry({ jobIds: [ids[1]], gpu: ID }).jobIds
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 3, missing: 2 })
    b.scheduler.clearFinished()
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 3, missing: 2 })
    b.rented.cut = 0
    await waitFor(() => b.job(far).state === 'queued' && b.rented.pending.length === 1)
    b.rented.startNext()
    b.rented.finishRunning()
    await waitFor(() => b.job(far).state === 'done')
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 4, missing: 2 })
    b.scheduler.clearFinished()
    b.scheduler.clearFinished()
    expect(b.scheduler.rentalJobs(ID)).toEqual({ open: 0, done: 4, missing: 2 })
  })

  it('a retry goes to a rental that is there or on its way, not to one that is gone', async () => {
    const r = rig()
    await r.scheduler.start()
    const id = r.submit({}).jobIds[0]
    await waitFor(() => r.job(id).state === 'queued')
    await r.scheduler.cancel(id)
    r.rental.state = 'gone'
    expect(() => r.scheduler.retry({ jobIds: [id], gpu: ID })).toThrow(`${GONE} You can run it again on your own card.`)
    expect(() => r.scheduler.retry({ jobIds: [id], gpu: 'rental:rulz-studio-ffffffff' })).toThrow('That rental is gone.')
    expect(r.scheduler.list().map((j) => j.id)).toEqual([id])
    r.rental.state = 'wait'
    r.rental.reason = 'The connection to the rental is being made again.'
    const [again] = r.scheduler.retry({ jobIds: [id], gpu: ID }).jobIds
    await waitFor(() => r.job(again).waitReason === 'The connection to the rental is being made again.')
    expect(r.rented.log.queued).toEqual([])
    // it counts for the rental, and the old job (of the own card) does not
    expect(r.scheduler.rentalJobs(ID)).toEqual({ open: 1, done: 0, missing: 0 })
  })

  it('every change, and an error there does not stop the queue', async () => {
    const r = rig()
    r.plug()
    await r.scheduler.start()
    const before = r.rental.changes
    r.rental.jobsChanged = () => {
      r.rental.changes++
      throw new Error('boom')
    }
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    await rendered(r)
    await waitFor(() => r.rental.changes > before)
    warn.mockRestore()
  })

  it('jobs.json stays as it was without a rental', async () => {
    const r = rig()
    await r.scheduler.start()
    r.submit({})
    await waitFor(() => r.fakes[0].log.queued.length === 1)
    r.scheduler.clearFinished()
    expect(JSON.parse(readFileSync(join(r.appData, 'jobs.json'), 'utf8'))).not.toHaveProperty('rental')
  })
})

// ---- the server list and the settings ----------------------------------------------------------------------------------

describe('the server list', () => {
  const store = (init: Partial<StudioSettings> = {}) => {
    let s = { clientId: 'cid-12345', manualServers: [], disabledServerIds: [], defaultGpu: 'both', ...init } as unknown as StudioSettings
    return { get: () => structuredClone(s), set: (p: Partial<StudioSettings>) => ((s = { ...s, ...p }), structuredClone(s)) }
  }
  const registry = (o: { settings?: ReturnType<typeof store>; rental?: () => ServerConfig | undefined; noServers?: boolean }) =>
    createServerRegistry({
      appData: 'A',
      settings: o.settings ?? store(),
      readLauncher: () => [{ id: 'launcher:x', name: 'x', url: 'http://127.0.0.1:8188', source: 'launcher', enabled: true }],
      makeClient: (url, clientId) => ({ baseUrl: url, clientId }) as ComfyClient,
      rental: o.rental,
      noServers: o.noServers
    })

  it('has the rental last, always on, and only its manager changes it', () => {
    let port = 40001
    let there = true
    const reg = registry({ settings: store({ disabledServerIds: [ID] }), rental: () => (there ? config(port) : undefined) })
    expect(reg.list().map((c) => [c.id, c.enabled])).toEqual([['launcher:x', true], [ID, true]])
    expect(() => reg.setEnabled(ID, false)).toThrow(/Rental page/)
    expect(() => reg.removeManual(ID)).toThrow(/Only servers added by hand/)
    const first = reg.handles()[1].client
    expect(reg.handles()[1].client).toBe(first)
    // a server by hand at the tunnel's address would be the rental under another name, for "Both" and the phone too
    for (const url of ['http://127.0.0.1:40001', 'http://localhost:40001']) expect(() => reg.addManual('Mine', url)).toThrow(/leads to your rental/)
    port = 40002
    expect(reg.handles()[1].client).not.toBe(first)
    expect(reg.addManual('Mine', 'http://127.0.0.1:40001').map((c) => c.id)).toEqual(['launcher:x', 'manual:http://127.0.0.1:40001', ID])
    // the tunnel comes to its address later: out of the list until it leaves again
    port = 40001
    expect(reg.list().map((c) => c.id)).toEqual(['launcher:x', ID])
    there = false
    expect(reg.list().map((c) => c.id)).toEqual(['launcher:x', 'manual:http://127.0.0.1:40001'])
    expect(registry({ rental: () => config(), noServers: true }).list()).toEqual([])
  })

  it('takes a rental as a server id, but no odd one', () => {
    expect(serverId(ID)).toBe(ID)
    expect(parseGpu(ID)).toBe(ID)
    for (const bad of ['rental:', 'rental:a b', 'rental:../x', 'rental:a\nb', 'Rental:x', 'other:x']) expect(() => serverId(bad), bad).toThrow()
  })

  it('a remembered card that is gone falls back to the default', () => {
    const last = { recipeId: 'r', settings: makeSettings(), count: 1, seedMode: 'random' as const, gpu: ID }
    const gone = (): { state: 'gone'; reason: string } => ({ state: 'gone', reason: GONE })
    const s = store({ defaultGpu: 'launcher:x', last })
    expect(forgetGoneRental(s, () => ({ state: 'wait', reason: '' }))).toBe(false)
    expect(forgetGoneRental(s, () => null)).toBe(false)
    expect(s.get().last?.gpu).toBe(ID)
    expect(forgetGoneRental(s, gone)).toBe(true)
    expect(s.get().last).toMatchObject({ gpu: 'launcher:x', count: 1 })
    const both = store({ defaultGpu: ID, last })
    expect(forgetGoneRental(both, gone)).toBe(true)
    expect([both.get().defaultGpu, both.get().last?.gpu]).toEqual(['both', 'both'])
    expect(forgetGoneRental(both, gone)).toBe(false)
  })
})

// ---- models and LoRAs ----------------------------------------------------------------------------------------------------

describe('model lists', () => {
  const lora = (file: string, sizeBytes?: number): LoraInfo => ({ file, familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none', ...(sizeBytes ? { sizeBytes } : {}) })
  const own: ServerConfig = { id: 'launcher:x', name: 'x', url: 'http://x', source: 'launcher', enabled: true, wslDistro: 'D', wslComfyRoot: '/c' }
  const client = (files: string[]): ComfyClient => ({ listModels: async () => files, objectInfo: async () => ({}) }) as unknown as ComfyClient
  const catalog = (): LoraCatalog => ({ list: async (h: ServerHandle) => (await h.client.listModels('loras')).map((f) => lora(f, f.startsWith('elsewhere') ? undefined : 5)) }) as unknown as LoraCatalog

  it('never take the rental when no server is named', async () => {
    const svc = createModelService({ handles: () => [{ config: config(), client: client(['r']) }, { config: own, client: client(['o']) }], recipes: {} as RecipeService, loras: catalog(), isOnline: () => true })
    expect(await svc.list('vae')).toEqual(['o'])
    expect((await svc.loras()).map((l) => l.file)).toEqual(['o'])
    expect(await svc.list('vae', ID)).toEqual(['r'])
    const alone = createModelService({ handles: () => [{ config: config(), client: client(['r']) }], recipes: {} as RecipeService, loras: catalog(), isOnline: () => true })
    expect(await alone.list('vae')).toEqual([])
    expect(await alone.loras()).toEqual([])
  })

  it('give the LoRAs of this PC for the rental, also while the own servers are off', async () => {
    const localLoras = {
      path: async () => null,
      folders: async () => [{ config: own, client: client(['a', 'b']) }]
    }
    const make = (on: boolean) =>
      createModelService({ handles: () => [{ config: config(), client: client(['r']) }, { config: own, client: client(['a', 'elsewhere']) }], recipes: {} as RecipeService, loras: catalog(), isOnline: (id) => id === ID || on, localLoras })
    expect((await make(true).loras(ID)).map((l) => l.file)).toEqual(['a']) // 'elsewhere' is no file of this PC
    expect((await make(false).loras(ID)).map((l) => l.file)).toEqual(['a', 'b'])
    expect(await make(false).list('loras', ID)).toEqual(['a', 'b'])
  })

  it('a check does not call a file missing that the rental can still get', async () => {
    const recipe = { id: 'r', version: 1, modelSlots: [{ slot: 'd', folder: 'vae' }] } as unknown as Recipe
    const check = (_g: unknown, _i: unknown, _l: unknown, id: string): RecipeCheck => ({
      serverId: id, ok: false, missingNodes: [], badValues: [], missingModels: [{ folder: 'vae', file: 'a' }, { folder: 'vae', file: 'b' }]
    })
    const recipes = { get: () => recipe, build: () => ({ graph: {} }), check } as unknown as RecipeService
    const run = (have: string[]) =>
      createModelService({ handles: () => [{ config: own, client: client([]) }, { config: config(), client: client([]) }], recipes, loras: catalog(), isOnline: () => true, rental: { canHave: (f) => have.includes(f.file) } }).check('r', 'v', {})
    const [mine, rented] = await run(['a', 'b'])
    expect(mine).toMatchObject({ ok: false, missingModels: [{ file: 'a' }, { file: 'b' }] })
    expect(rented).toMatchObject({ serverId: ID, ok: true, missingModels: [] })
    expect((await run(['a']))[1]).toMatchObject({ ok: false, missingModels: [{ folder: 'vae', file: 'b' }] })
  })
})

describe('LoRA files of this PC', () => {
  function make(): { root: string; loras: ReturnType<typeof createLocalLoras>; folder: string } {
    const root = mkdtempSync(join(tmpdir(), 'studio-loras-'))
    roots.add(root)
    const folder = join(root, 'D', 'c', 'models', 'loras')
    mkdirSync(join(folder, 'krea2'), { recursive: true })
    writeFileSync(join(folder, 'krea2', 'a_b.safetensors'), 'x')
    writeFileSync(join(folder, 'notes.txt'), 'x')
    writeFileSync(join(root, 'D', 'c', 'models', 'secret.safetensors'), 'x')
    const indexPath = join(root, 'index.sqlite')
    const db = new DatabaseSync(indexPath)
    db.exec('CREATE TABLE files (side TEXT, path TEXT, size INTEGER, sha256 TEXT)')
    const add = db.prepare('INSERT INTO files VALUES (?, ?, ?, ?)')
    const other = join(root, 'other', 'loras')
    mkdirSync(join(other, 'two'), { recursive: true })
    for (const f of ['only.safetensors', 'twice.safetensors']) writeFileSync(join(other, f), 'x')
    writeFileSync(join(other, 'two', 'twice.safetensors'), 'x')
    add.run('win', join(other, 'only.safetensors'), 1, 'aa')
    add.run('win', join(other, 'twice.safetensors'), 1, 'aa')
    add.run('wsl', '/x/loras/twice.safetensors', 1, 'bb')
    add.run('win', join(other, 'missing.safetensors'), 1, null)
    add.run('wsl', '/c2/loras/far.safetensors', 1, 'cc')
    db.close()
    mkdirSync(join(root, 'D', 'c2', 'loras'), { recursive: true })
    writeFileSync(join(root, 'D', 'c2', 'loras', 'far.safetensors'), 'x')
    const server = (id: string): ServerConfig => ({ id, name: id, url: `http://${id}`, source: 'launcher', enabled: false, wslDistro: 'D', wslComfyRoot: '/c' })
    const loras = createLocalLoras({
      servers: () => [server('a'), server('b'), config()],
      modelLibraryIndexPath: indexPath,
      uncPath: (distro, p) => join(root, distro, ...p.split('/'))
    })
    return { root, loras, folder }
  }

  it('takes none of two different files of one name, but two equal ones', async () => {
    const { root } = make()
    for (const [d, text] of [['e', 'same'], ['f', 'same'], ['g', 'diff']]) {
      mkdirSync(join(root, 'D', d, 'models', 'loras'), { recursive: true })
      writeFileSync(join(root, 'D', d, 'models', 'loras', 'face.safetensors'), text)
    }
    const of = (...dirs: string[]) =>
      createLocalLoras({
        servers: () => dirs.map((d) => ({ id: d, name: d, url: `http://${d}`, source: 'launcher', enabled: true, wslDistro: 'D', wslComfyRoot: `/${d}` })),
        uncPath: (distro, p) => join(root, distro, ...p.split('/'))
      })
    expect(await of('e', 'f').path('face.safetensors')).toBe(join(root, 'D', 'e', 'models', 'loras', 'face.safetensors'))
    expect(await of('e', 'g').path('face.safetensors')).toBeNull() // equally large, not equal
    expect(await of('c', 'g').path('face.safetensors')).toBe(join(root, 'D', 'g', 'models', 'loras', 'face.safetensors'))
  })

  it('a folder that cannot be looked at is an error, not a missing LoRA', async () => {
    const { root } = make()
    const loras = createLocalLoras({
      servers: () => [{ id: 'a', name: 'a', url: 'http://a', source: 'launcher', enabled: true, wslDistro: 'D', wslComfyRoot: '/c' }],
      uncPath: (distro, p) => `${join(root, distro, ...p.split('/'))}${String.fromCharCode(0)}` // stat refuses it, not with "not found"
    })
    await expect(loras.path('krea2/a_b.safetensors')).rejects.toThrow()
    // and it does not hide the copy another server has
    const both = createLocalLoras({
      servers: () => ['gone', 'D'].map((d) => ({ id: d, name: d, url: `http://${d}`, source: 'launcher', enabled: true, wslDistro: d, wslComfyRoot: '/c' })),
      uncPath: (distro, p) => `${join(root, distro, ...p.split('/'))}${distro === 'gone' ? String.fromCharCode(0) : ''}`
    })
    expect(await both.path('krea2/a_b.safetensors')).toBe(join(root, 'D', 'c', 'models', 'loras', 'krea2', 'a_b.safetensors'))
  })

  it('finds them in the ComfyUI folder and in the index of Model Library', async () => {
    const { root, loras, folder } = make()
    expect(await loras.path('krea2/a_b.safetensors')).toBe(join(folder, 'krea2', 'a_b.safetensors'))
    expect(await loras.path('krea2\\a_b.safetensors')).toBe(join(folder, 'krea2', 'a_b.safetensors'))
    expect(await loras.path('only.safetensors')).toBe(join(root, 'other', 'loras', 'only.safetensors'))
    expect(await loras.path('far.safetensors')).toBe(join(root, 'D', 'c2', 'loras', 'far.safetensors'))
    expect(await loras.path('missing.safetensors')).toBeNull()
    expect(await loras.path('twice.safetensors')).toBeNull() // two different files of one name
    expect(await loras.path('krea2')).toBeNull() // a folder
  })

  it('refuses a name that leaves the folder', async () => {
    const { root, loras } = make()
    for (const bad of ['../secret.safetensors', 'krea2/../../secret.safetensors', '..\\secret.safetensors', '/etc/passwd', 'C:\\x.safetensors', '\\\\host\\share\\x', 'a.safetensors:stream', './x', 'a//b', '', join(root, 'index.sqlite')]) {
      expect(await loras.path(bad), bad).toBeNull()
    }
    expect(await loras.path(undefined as unknown as string)).toBeNull()
  })

  it('lists each folder once, as ComfyUI would', async () => {
    const { loras } = make()
    const folders = await loras.folders()
    expect(folders).toHaveLength(1)
    expect(await folders[0].client.listModels('loras')).toEqual(['krea2/a_b.safetensors'])
    expect(await createLocalLoras({ servers: () => [{ ...config(), source: 'launcher', wslDistro: 'D', wslComfyRoot: '/none' }], uncPath: (_d, p) => join('Z:/nowhere', p) }).folders()).toEqual([])
  })
})
