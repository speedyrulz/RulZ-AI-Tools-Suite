// Regressions of the vast.ai part: a state file that cannot be read at start, watchdog limits that did not arrive, a stop
// vast.ai ignored, closing the app with an open rent, and Cancel during a lookup.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_AUTO_STOP, DEFAULT_OFFER_FILTER, type RemoteModelDef, type RemoteOffer } from '@shared/remote'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ProbeResult, RentalOps, Secrets } from '../src/main/remote/contract'
import { RemoteModelStore } from '../src/main/remote/models'
import { SshRentalOps } from '../src/main/remote/ops'
import { quitQuestion } from '../src/main/remote/quitQuestion'
import { RentalManager } from '../src/main/remote/rentals'
import { createRemoteService } from '../src/main/remote/service'
import { VastApiError, type VastApiClient, type VastInstanceDetail } from '../src/main/remote/vastApi'

const ID = 777
const LABEL = 'rulz-llm-00000001'
const PUB = 'ssh-ed25519 AAAAkey me@pc'

let dir = ''
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-audit-recovery-'))
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true })
})

const secrets: Secrets = { vastKey: async () => ({ value: 'k', source: 't' }), hfToken: async () => null, setVastKey: async () => undefined, setHfToken: async () => undefined, scrub: (s) => s }

function harness(over: { ops?: Partial<RentalOps>; models?: RemoteModelDef[] } = {}) {
  const h = {
    t: 1_700_000_000_000,
    calls: [] as string[],
    inst: { id: ID, label: LABEL, status: 'running', statusMessage: '', gpuName: 'RTX 4090', numGpus: 1, gpuRamMiB: 24564, dollarsPerHour: 0.5, storageDollarsPerHour: null, diskGb: 60, startedAt: null, image: 'img', intended: 'running', routes: [] } as VastInstanceDetail,
    listed: true,
    rentFails: false,
    armFails: 0,
    armAnswer: { armed: true } as { armed: boolean; error?: string },
    caps: [] as (number | null)[]
  }
  const probe: ProbeResult = { gpus: [], diskFreeBytes: 200e9, foreignProcesses: false, engines: [], watchdog: { armed: true }, models: [] }
  const api: VastApiClient = {
    searchOffers: async () => ({ offers: [], hidden: [], ignoreError: null }),
    findOffer: async () => ({ id: 42, dollarsPerHour: 0.5 }) as RemoteOffer,
    rent: async () => {
      h.calls.push('rent')
      if (h.rentFails) throw new VastApiError('Could not reach vast.ai.', 'network', false)
      return { contractId: ID }
    },
    startInstance: async () => void h.calls.push('start'),
    // Accepted, but the instance goes on.
    stopInstance: async () => void h.calls.push('stop'),
    destroyInstance: async () => void h.calls.push('destroy'),
    showInstance: async () => (h.listed ? { ...h.inst } : null),
    listInstances: async () => (h.listed ? [{ ...h.inst }] : []),
    sshKeys: async () => [PUB],
    addSshKey: async () => undefined,
    currentUser: async () => ({ credit: 1 })
  }
  const ops: RentalOps = {
    probe: async () => probe,
    armWatchdog: async (_id, l) => {
      h.caps.push(l.capAt)
      if (h.armFails > 0) {
        h.armFails--
        throw new Error('vast did not finish in time.')
      }
      return h.armAnswer
    },
    onstartScript: () => '',
    installEngine: async () => undefined,
    transferModel: async () => undefined,
    removeModelFiles: async () => undefined,
    missingBytes: async () => 0,
    touch: async () => undefined,
    setInUse: () => undefined,
    disconnect: () => undefined,
    ...over.ops
  }
  const make = (): RentalManager =>
    new RentalManager({ api, ops, secrets, models: { list: () => over.models ?? [] }, statePath: join(dir, 'remote.json'), localEngineBuild: async () => null, sshKey: async () => ({ available: true, publicKeyPath: 'k', publicKey: PUB }), now: () => h.t, newLabel: () => LABEL })
  const m = make()
  const step = async (ms: number, on = m): Promise<void> => {
    h.t += ms
    await on.tick()
    await on.idle()
  }
  const rent = (on = m) => on.rent({ offerId: 42, shownDollarsPerHour: 0.5, filter: { ...DEFAULT_OFFER_FILTER }, autoStop: { ...DEFAULT_AUTO_STOP, capHours: 2 }, modelId: '' })
  const running = async (): Promise<void> => {
    await rent()
    await step(10_000)
    expect(m.state().rentals[0]).toMatchObject({ rentalStatus: 'running', ssh: { state: 'ok' } })
  }
  return Object.assign(h, { m, make, step, rent, running })
}

describe('a state file that cannot be read at start', () => {
  it('is shown, never written over, and read again until it works', async () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const h = harness()
    await h.running()
    const saved = readFileSync(join(dir, 'remote.json'), 'utf8')
    // A folder in its place: reading fails on every system, as it does for a file that stays locked.
    rmSync(join(dir, 'remote.json'))
    mkdirSync(join(dir, 'remote.json'))
    const m2 = h.make()
    await m2.load()
    expect(error).toHaveBeenCalled()
    expect(m2.state().error).toMatch(/could not be read/)
    expect(quitQuestion(m2.quitSummary())?.detail).toMatch(/could not be read/)
    h.calls.length = 0
    await expect(m2.saveSettings({ engineTag: 'b12345', image: 'a/b' })).rejects.toThrow(/could not be read/)
    await expect(m2.attach(ID)).rejects.toThrow(/could not be read/)
    await expect(h.rent(m2)).rejects.toThrow(/could not be read/)
    await h.step(10_000, m2)
    expect(m2.state().rentals).toEqual([])
    rmSync(join(dir, 'remote.json'), { recursive: true })
    writeFileSync(join(dir, 'remote.json'), saved)
    await h.step(10_000, m2)
    expect(m2.state()).toMatchObject({ error: null, rentals: [{ id: ID, rentalStatus: 'running' }] })
    await m2.saveSettings({ engineTag: 'b12345', image: 'a/b' })
    expect(JSON.parse(readFileSync(join(dir, 'remote.json'), 'utf8'))).toMatchObject({ settings: { engineTag: 'b12345' }, rentals: [{ inst: { id: ID } }] })
    expect(h.calls).toEqual([])
  })

  it('refuses to save while the file is still being read', async () => {
    const h = harness()
    await h.running()
    const m2 = h.make()
    const reading = m2.load()
    await expect(m2.saveSettings({ engineTag: '', image: 'a/b' })).rejects.toThrow(/still being read/)
    await reading
    expect(m2.state().rentals).toHaveLength(1)
  })

  it('of the remote models does not turn the rentals off', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const h = harness()
    await h.running()
    mkdirSync(join(dir, 'remote-models.json'))
    const svc = createRemoteService({
      userData: dir,
      homedir: dir,
      env: {},
      safeStorage: { isEncryptionAvailable: () => false, encryptString: (t) => Buffer.from(t), decryptString: (d) => d.toString() },
      getLocalModel: () => undefined,
      getAdapter: () => undefined,
      getDefaults: () => DEFAULT_LOAD_CONFIG,
      draftFor: () => undefined,
      adapterBytes: () => 0,
      localEngineBuild: async () => null,
      loadOn: async () => Promise.reject(new Error('not in this test')),
      isLoaded: () => false,
      forgetDefaults: () => undefined,
      onStopping: async () => undefined,
      onChange: () => undefined,
      onModels: () => undefined
    })
    const ticking = vi.spyOn(svc.rentals, 'startTicking').mockImplementation(() => undefined)
    await svc.load()
    expect(ticking).toHaveBeenCalled()
    expect(svc.rentals.state().rentals).toHaveLength(1)
    expect(svc.rentals.state().error).toMatch(/remote models .* could not be read/)
    svc.rentals.dispose()
  })

  it('of the remote models can be read again', async () => {
    const path = join(dir, 'remote-models.json')
    mkdirSync(path)
    const store = new RemoteModelStore(path)
    await expect(store.load()).rejects.toThrow()
    rmSync(path, { recursive: true })
    writeFileSync(path, JSON.stringify({ version: 1, models: [{ id: 'vast/x', name: 'X', createdAt: 1, source: { kind: 'local', modelId: 'x' } }] }))
    await store.load()
    expect(store.list().map((d) => d.id)).toEqual(['vast/x'])
    expect(store.error()).toBeNull()
  })
})

describe('limits for the watchdog', () => {
  it('that did not arrive are sent again after the next probe', async () => {
    const h = harness()
    await h.running()
    h.armFails = 2
    await h.m.extendCap(ID, 5)
    await h.m.idle()
    expect(h.m.state().rentals[0].watchdog).toMatchObject({ state: 'not-armed' })
    for (let i = 0; i < 20; i++) await h.step(10_000)
    const r = h.m.state().rentals[0]
    expect(r.watchdog).toEqual({ state: 'armed' })
    expect(h.caps.at(-1)).toBe(r.capAt)
    // Bring-up, the two that failed, the one that worked; then no more.
    expect(h.caps).toHaveLength(4)
  })

  it('are sent again while a long setup runs, when nothing is probed', async () => {
    const def: RemoteModelDef = { id: 'vast/m1', name: 'M1', createdAt: 0, source: { kind: 'hf', repo: 'a/b', bucket: false, revision: 'main', file: 'm.gguf', mmproj: '' } }
    let finish = (): void => undefined
    const h = harness({ models: [def], ops: { transferModel: () => new Promise<void>((r) => (finish = r)) } })
    await h.running()
    await h.m.setup(ID, def.id)
    await vi.waitFor(() => expect(h.m.state().rentals[0].models[0]?.state).toBe('working'))
    h.armFails = 1
    await h.m.extendCap(ID, 5)
    await vi.waitFor(() => expect(h.m.state().rentals[0].watchdog.state).toBe('not-armed'))
    // Not idle(): the setup is still running.
    for (let i = 0; i < 12; i++) {
      h.t += 10_000
      await h.m.tick()
      await new Promise((r) => setTimeout(r, 0))
    }
    const r = h.m.state().rentals[0]
    expect(r.inUse).toEqual(['setup'])
    expect(r.watchdog).toEqual({ state: 'armed' })
    // Bring-up, the one that failed, the one that worked.
    expect(h.caps).toHaveLength(3)
    expect(h.caps.at(-1)).toBe(r.capAt)
    finish()
    await h.m.idle()
  })

  it('that the instance answered it cannot use are not sent again', async () => {
    const h = harness()
    h.armAnswer = { armed: false, error: 'No CONTAINER_API_KEY.' }
    await h.running()
    for (let i = 0; i < 20; i++) await h.step(10_000)
    expect(h.caps).toHaveLength(1)
  })
})

describe('a stop that vast.ai ignored', () => {
  it('stays on the card and in the log until the instance stops', async () => {
    const h = harness()
    await h.running()
    await h.m.stop(ID, false)
    for (let i = 0; i < 15; i++) await h.step(10_000)
    expect(h.m.state().rentals[0]).toMatchObject({ rentalStatus: 'running', error: expect.stringMatching(/still running although a stop was sent/) })
    expect(h.m.log(ID).filter((l) => l.includes('still running although'))).toHaveLength(1)
    // Said, not tried again by itself.
    expect(h.calls.filter((c) => c === 'stop')).toHaveLength(1)
    h.inst.status = 'exited'
    await h.step(60_000)
    expect(h.m.state().rentals[0].rentalStatus).toBe('stopped')
    expect(h.m.state().rentals[0].error).toBeUndefined()
  })
})

describe('closing the app', () => {
  it('names a rent without a clear answer, and stops nothing for it', async () => {
    const h = harness()
    h.rentFails = true
    await h.rent()
    const q = quitQuestion(h.m.quitSummary())!
    expect(q.message).toBe('A vast.ai rental may be running.')
    expect(q.detail).toContain(LABEL)
    expect(q.actions).toEqual(['quit', 'cancel'])
    expect(await h.m.stopAllForQuit()).toEqual([])
    expect(h.calls).toEqual(['rent'])
  })

  it('names a rental whose status vast.ai does not report, but not one whose host is offline', async () => {
    const h = harness()
    await h.running()
    h.inst.status = 'unknown'
    await h.step(61_000)
    expect(h.m.quitSummary()).toMatchObject({ running: [], unsure: [expect.stringContaining(LABEL)] })
    h.inst.status = 'offline'
    await h.step(61_000)
    expect(quitQuestion(h.m.quitSummary())).toBeNull()
  })

  it('offers to stop what runs, and asks nothing without rentals', () => {
    const running = [{ label: 'a', dollarsPerHour: 0.5, stopsItself: null }]
    expect(quitQuestion({ running: [], unsure: [] })).toBeNull()
    expect(quitQuestion({ running, unsure: [] })).toMatchObject({ message: 'A vast.ai rental is still running.', detail: expect.stringMatching(/^a: \$0\.50 per hour\. It will not stop by itself\.\n\nStopping/), actions: ['stop', 'quit', 'cancel'] })
    expect(quitQuestion({ running, unsure: ['Maybe b.'] })?.detail).toContain('Maybe b.')
  })
})

describe('Cancel while GitHub or Hugging Face does not answer', () => {
  /** As a real fetch: no answer, and it ends only by its signal. */
  const silent = ((_u: unknown, init?: RequestInit) =>
    new Promise((_r, reject) => init?.signal?.addEventListener('abort', () => reject(init.signal?.reason as Error)))) as typeof fetch
  const def: RemoteModelDef = { id: 'vast/m1', name: 'M1', createdAt: 0, source: { kind: 'hf', repo: 'a/b', bucket: false, revision: 'main', file: 'm.gguf', mmproj: '' } }

  it.each([
    ['the engine', null, 'engine'],
    ['a model', def, 'models']
  ] as const)('ends the setup of %s', async (_n, model, part) => {
    const real = new SshRentalOps({
      directory: { info: () => null, use: () => () => undefined, note: () => undefined },
      secrets,
      ssh: { run: async () => ({ code: 0, stdout: '', stderr: '' }), open: () => { throw new Error('not in this test') } },
      models: { get: () => def },
      getModel: () => undefined,
      fetch: silent
    })
    const h = harness({
      models: [def],
      ops: { installEngine: (...a) => real.installEngine(...a), missingBytes: (...a) => real.missingBytes(...a) }
    })
    await h.running()
    await h.m.setup(ID, model?.id ?? null)
    await new Promise((r) => setTimeout(r, 20))
    expect(h.m.state().rentals[0].inUse).toEqual(['setup'])
    await h.m.cancelSetup(ID)
    await vi.waitFor(() => expect(h.m.state().rentals[0].inUse).toEqual([]))
    const r = h.m.state().rentals[0]
    expect(part === 'engine' ? r.engine : r.models[0]).toMatchObject({ state: 'failed', error: 'Cancelled.' })
  })
})
