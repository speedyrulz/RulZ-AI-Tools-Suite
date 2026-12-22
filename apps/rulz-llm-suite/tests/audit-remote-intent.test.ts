// Regression: a lost rent that the timer and the "check again" button find at the same moment is taken over once.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import type { RentalOps, Secrets } from '../src/main/remote/contract'
import { RentalManager } from '../src/main/remote/rentals'
import type { VastApiClient, VastInstanceDetail } from '../src/main/remote/vastApi'

it('a use that began after the first find is not lost to a second find', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-audit-intent-'))
  try {
    const label = 'rulz-llm-deadbeef'
    const statePath = join(dir, 'remote.json')
    writeFileSync(statePath, JSON.stringify({ version: 1, rentals: [], settings: {}, intents: [{ label, offerId: 1, dollarsPerHour: 0.5, createdAt: 1, state: 'checking', message: '', modelId: '', diskGb: 60 }] }))
    let t = 1_700_000_000_000
    const inst = { id: 5, label, status: 'running', statusMessage: '', gpuName: 'g', numGpus: 1, gpuRamMiB: 1, dollarsPerHour: 0.5, storageDollarsPerHour: null, diskGb: 60, startedAt: null, image: 'i', intended: 'running', routes: [] } as VastInstanceDetail
    const lists: Array<() => void> = []
    const api = {
      listInstances: () => new Promise<VastInstanceDetail[]>((r) => lists.push(() => r([{ ...inst }]))),
      showInstance: async () => ({ ...inst }),
      currentUser: async () => ({ credit: 1 })
    } as unknown as VastApiClient
    const ops = { probe: async () => ({ gpus: [], diskFreeBytes: 1, foreignProcesses: false, engines: [], watchdog: { armed: true }, models: [] }), armWatchdog: async () => ({ armed: true }), touch: async () => undefined, setInUse: () => undefined, disconnect: () => undefined, log: () => [] } as unknown as RentalOps
    const secrets = { vastKey: async () => null, hfToken: async () => null, scrub: (s: string) => s } as unknown as Secrets
    const m = new RentalManager({ api, ops, secrets, models: { list: () => [] }, statePath, localEngineBuild: async () => null, sshKey: async () => ({ available: false, publicKeyPath: null, publicKey: null }), now: () => t })
    await m.load()
    t += 6000
    const tick = m.tick()
    const check = m.checkIntent(label)
    expect(lists).toHaveLength(2)
    lists[1]()
    await check
    m.use(5, 'loading a model', 'window')
    await m.extendCap(5, 5)
    const cap = m.state().rentals[0].capAt
    lists[0]()
    // The tick goes on to refresh the list itself.
    const more = setInterval(() => lists.splice(2).forEach((f) => f()), 1)
    await tick
    clearInterval(more)
    await m.idle()
    expect(m.state().rentals).toHaveLength(1)
    expect(m.state().rentals[0]).toMatchObject({ inUse: ['loading a model'], capAt: cap })
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
