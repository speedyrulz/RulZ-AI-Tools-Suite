// Regressions of RentalManager (src/main/remote/rentals.ts) with a fake vast.ai and fake ssh: what a card shows after a
// failed setup, and the keepalive of a rental that stays in use.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { RemoteModelDef, Rental } from '@shared/remote'
import type { ProbeResult, RentalOps, Secrets } from '../src/main/remote/contract'
import { RentalManager } from '../src/main/remote/rentals'
import { VastApiError, type VastApiClient, type VastInstanceDetail } from '../src/main/remote/vastApi'

const ID = 900
const model: RemoteModelDef = { id: 'vast/m1', name: 'M1', createdAt: 0, source: { kind: 'hf', repo: 'a/b', bucket: false, revision: 'main', file: 'm.gguf', mmproj: '' } }

let dir = ''
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-audit-rental-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

function harness() {
  const h = {
    t: 1_700_000_000_000,
    inst: {
      id: ID,
      label: 'mine',
      status: 'running',
      statusMessage: '',
      gpuName: 'RTX 4090',
      numGpus: 1,
      gpuRamMiB: 24564,
      dollarsPerHour: 0.5,
      storageDollarsPerHour: null,
      diskGb: 60,
      startedAt: null,
      image: 'img',
      intended: 'running',
      routes: []
    } as VastInstanceDetail,
    probe: { gpus: [], diskFreeBytes: 200e9, foreignProcesses: false, engines: ['b12407'], watchdog: { armed: true }, models: [] } as ProbeResult,
    missing: 0,
    transferError: '',
    engineError: '',
    /** Whether the keepalive connection is held, as SshRentalOps would. */
    keepalive: false
  }
  const no = async (): Promise<never> => {
    throw new VastApiError('not in this test', 'client', true)
  }
  const api: VastApiClient = {
    searchOffers: no,
    findOffer: no,
    rent: no,
    startInstance: no,
    stopInstance: no,
    destroyInstance: no,
    showInstance: async () => ({ ...h.inst }),
    listInstances: async () => [{ ...h.inst }],
    sshKeys: async () => [],
    addSshKey: async () => undefined,
    currentUser: async () => ({ credit: 1 })
  }
  const ops: RentalOps = {
    probe: async () => h.probe,
    armWatchdog: async () => ({ armed: true }),
    onstartScript: () => '',
    installEngine: async () => {
      if (h.engineError) throw new Error(h.engineError)
    },
    transferModel: async () => {
      if (h.transferError) throw new Error(h.transferError)
    },
    removeModelFiles: async () => undefined,
    missingBytes: async () => h.missing,
    touch: async () => undefined,
    setInUse: (_id, v) => void (h.keepalive = v),
    disconnect: () => void (h.keepalive = false),
    log: () => []
  }
  const secrets: Secrets = { vastKey: async () => ({ value: 'k', source: 't' }), hfToken: async () => null, setVastKey: async () => undefined, setHfToken: async () => undefined, scrub: (s) => s }
  const m = new RentalManager({
    api,
    ops,
    secrets,
    models: { list: () => [model] },
    statePath: join(dir, 'remote.json'),
    localEngineBuild: async () => null,
    sshKey: async () => ({ available: false, publicKeyPath: null, publicKey: null }),
    now: () => h.t
  })
  const step = async (ms: number): Promise<void> => {
    h.t += ms
    await m.tick()
    await m.idle()
  }
  const rental = (): Rental => m.state().rentals[0]
  const attach = async (): Promise<void> => {
    await m.attach(ID)
    await step(10_000)
    expect(rental().ssh.state).toBe('ok')
  }
  return Object.assign(h, { m, step, rental, attach })
}

describe('a failed setup', () => {
  it('of a model stays on the card after the next look at the rental', async () => {
    const h = harness()
    await h.attach()
    h.transferError = 'm.gguf does not match its checksum.'
    await h.m.setup(ID, model.id)
    await h.m.idle()
    const failed = { modelId: model.id, state: 'failed', error: 'm.gguf does not match its checksum.' }
    expect(h.rental().models).toMatchObject([failed])
    await h.step(61_000)
    expect(h.rental().models).toMatchObject([failed])
    // Files that turn out complete there end it.
    h.probe = { ...h.probe, models: [model.id] }
    await h.step(61_000)
    expect(h.rental().models).toMatchObject([{ modelId: model.id, state: 'ready' }])
    expect(h.rental().models[0].error).toBeUndefined()
    await h.m.idle()
  })

  it('of the engine stays on the card after the next look at the rental', async () => {
    const h = harness()
    h.probe = { ...h.probe, engines: [] }
    await h.attach()
    h.engineError = 'Could not download llama.cpp (network or checksum)'
    await h.m.setup(ID, null)
    await h.m.idle()
    expect(h.rental().engine).toMatchObject({ state: 'failed', error: h.engineError })
    await h.step(61_000)
    expect(h.rental().engine).toMatchObject({ state: 'failed', error: h.engineError })
    // The next try fails before the install: that reason counts now.
    h.probe = { ...h.probe, diskFreeBytes: 1e9 }
    await h.m.setup(ID, null)
    await h.m.idle()
    expect(h.rental().engine).toMatchObject({ state: 'failed', error: expect.stringMatching(/Not enough free disk/) })
    // Installed after all.
    h.probe = { ...h.probe, engines: [h.rental().engine.tag] }
    await h.step(61_000)
    expect(h.rental().engine.state).toBe('ready')
    expect(h.rental().engine.error).toBeUndefined()
    await h.m.idle()
  })

  it('shows why the last try failed, not an earlier one', async () => {
    const h = harness()
    await h.attach()
    h.transferError = 'Hugging Face has no file m.gguf at this address (http 404).'
    await h.m.setup(ID, model.id)
    await h.m.idle()
    h.missing = 500e9
    await h.m.setup(ID, model.id)
    await h.m.idle()
    expect(h.rental().models[0].error).toMatch(/Not enough free disk/)
  })
})

describe('the keepalive of a rental that stays in use', () => {
  it('is held again after vast.ai showed another status for a moment', async () => {
    const h = harness()
    await h.attach()
    const release = h.m.use(ID, 'batch run', 'window')
    expect(h.keepalive).toBe(true)
    h.inst.status = 'offline'
    await h.step(61_000)
    expect(h.rental().rentalStatus).toBe('unknown')
    h.inst.status = 'running'
    await h.step(61_000)
    expect(h.rental()).toMatchObject({ rentalStatus: 'running', ssh: { state: 'ok' }, inUse: ['batch run'] })
    expect(h.keepalive).toBe(true)
    release()
    expect(h.keepalive).toBe(false)
    await h.m.idle()
  })

  it('starts when API requests are made to count while one runs', async () => {
    const h = harness()
    await h.attach()
    const release = h.m.use(ID, 'api chat', 'api')
    expect(h.keepalive).toBe(false)
    await h.m.setAutoStop(ID, { enabled: true, apiCountsAsUse: true })
    await h.m.idle()
    expect(h.keepalive).toBe(true)
    await h.m.setAutoStop(ID, { apiCountsAsUse: false })
    await h.m.idle()
    expect(h.keepalive).toBe(false)
    release()
    await h.m.idle()
  })
})

describe('attaching the same instance twice at once', () => {
  it('keeps the first one with its limits', async () => {
    const h = harness()
    const [a, b] = [h.m.attach(ID), h.m.attach(ID).catch((e: Error) => e.message)]
    await a
    await h.m.setAutoStop(ID, { capHours: 3 })
    expect(await b).toMatch(/already in the list/)
    expect(h.rental().autoStop.capHours).toBe(3)
    await h.m.idle()
  })
})
