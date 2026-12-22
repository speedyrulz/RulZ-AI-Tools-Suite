// Regressions of loads on a rental with a fake ssh: a model split over the GPUs while an earlier server still holds
// memory there, a load from a batch run while a quality check has the GPU,
// and a changed host key. Nothing is rented, no ssh, no network.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { ATTACHED_AUTO_STOP, NINFER_ARTIFACTS, type RemoteModelDef } from '@shared/remote'
import type { GgufInfo, ModelEntry } from '@shared/types'
import type { RemoteLaunch } from '../src/main/engine/serverHandle'
import { rentalActions } from '../src/renderer/src/lib/remote'
import { toModelEntry } from '../src/main/remote/models'
import { createRemoteLauncher, type RemoteLauncherDeps } from '../src/main/remote/remoteServer'
import { createRemoteService, type RemoteService } from '../src/main/remote/service'
import { SshError, SshRunner, type RunResult } from '../src/main/remote/ssh'

const library: ModelEntry = {
  id: 'loop.gguf',
  name: 'Loop',
  folder: '',
  path: 'C:\\LLM\\loop.gguf',
  files: ['C:\\LLM\\loop.gguf'],
  sizeBytes: 1000,
  info: { architecture: 'inkling2_loop', blockCount: 24, loop: { start: 4, end: 20, count: 3 } } as unknown as GgufInfo,
  modifiedAt: 1
}
const def: RemoteModelDef = { id: 'vast/loop', name: 'Loop', source: { kind: 'local', modelId: library.id }, createdAt: 1 }

interface Run {
  id: string
  hash: string
}

/** A rental with two 24 GB GPUs; every server on it takes 20 GB of the first. */
function box(runs: Run[] = []) {
  const starts: string[] = []
  const stops: string[] = []
  const deps: RemoteLauncherDeps = {
    ssh: {
      run: async (_id, text) => {
        let stdout = ''
        if (text.includes('sup.sh')) {
          starts.push(text)
          runs.push({ id: /ID='([^']+)'/.exec(text)![1], hash: /printf '%s' '([0-9a-f]{64})' >"\$D\/hash"/.exec(text)![1] })
          stdout = '@rz PORT=31000\n@rz PID=1\n@rz STARTED=1\n'
        } else if (text.includes('kill -TERM')) {
          const id = /ID='([^']+)'/.exec(text)![1]
          stops.push(id)
          runs.splice(0, runs.length, ...runs.filter((r) => r.id !== id))
          stdout = '@rz STOPPED=1\n'
        } else if (text.includes('LOG_NEXT')) stdout = '@rz ALIVE=1\n@rz LOG=\n@rz LOG_NEXT=0\n'
        else if (text.includes('COMPLETE_B64')) {
          stdout = [
            '@rz ROOT=/workspace/rulz-llm',
            '@rz ENGINE_OK=1',
            `@rz COMPLETE_B64=${Buffer.from('loop.gguf\t1000\t-\t-\n').toString('base64')}`,
            '@rz FILE=loop.gguf|1000',
            `@rz GPU=0|NVIDIA Fake|24000|${runs.length ? 20000 : 0}|0`,
            '@rz GPU=1|NVIDIA Fake|24000|0|0',
            '@rz NVSMI=1',
            '@rz FOREIGN=0',
            ...runs.map((r) => `@rz RUN=${r.id}|31000|${r.hash}`)
          ].join('\n')
        }
        return { code: 0, stdout, stderr: '' }
      },
      tunnel: () => ({ kill: () => undefined, exited: new Promise(() => undefined) }),
      routeFailed: () => undefined
    },
    directory: {
      info: () => ({ rentalId: 7, label: 'r', origin: 'app', running: true, routes: [], engineTag: 'b12407', dollarsPerHour: 1 }),
      use: () => () => undefined,
      note: () => undefined
    },
    getDef: () => def,
    getModel: () => library,
    draftFor: () => undefined,
    pickPort: async () => 50111,
    portOpen: async () => true
  }
  const launch = (instanceId: string): RemoteLaunch => ({ model: toModelEntry(def, () => library), config: { ...DEFAULT_LOAD_CONFIG, splitMode: 'auto' }, alias: 'loop', adapters: [], instanceId, note: () => undefined })
  const load = async (id: string): Promise<void> => (await createRemoteLauncher(deps).start(7, launch(id))).detachSync()
  return { load, starts, stops, runs }
}

const splitOf = (script: string): string | undefined => /'--tensor-split' '([^']+)'/.exec(script)?.[1]

describe('a loop model split over two GPUs by free memory', () => {
  it('is split by what is free after the older server was stopped', async () => {
    const empty = box()
    await empty.load('inst-1')
    expect(splitOf(empty.starts[0])).toBeTruthy()
    const busy = box([{ id: 'old', hash: 'e'.repeat(64) }])
    await busy.load('inst-1')
    expect(busy.stops).toEqual(['old'])
    expect(splitOf(busy.starts[0])).toBe(splitOf(empty.starts[0]))
  })
})

const serviceIn = (dir: string): RemoteService =>
  createRemoteService({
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

describe('a quality check of a NInfer model', () => {
  it('keeps every load off the rental, also one of a batch run (which asks service.host)', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-audit-quality-'))
    const a = NINFER_ARTIFACTS[0]
    const inst = { id: 9, label: 'box', status: 'running', gpuName: a.gpuName, numGpus: 1, gpuRamMiB: 32000, dollarsPerHour: 1, diskGb: 100, image: 'i' }
    writeFileSync(join(dir, 'remote.json'), JSON.stringify({ version: 1, settings: {}, intents: [], rentals: [{ inst, origin: 'attached', rentalStatus: 'running', autoStop: ATTACHED_AUTO_STOP, models: [{ modelId: 'vast/q', state: 'ready' }] }] }))
    writeFileSync(join(dir, 'remote-models.json'), JSON.stringify({ version: 1, models: [{ id: 'vast/q', name: 'Q', createdAt: 1, source: { kind: 'hf', repo: a.repo, bucket: false, revision: 'main', file: a.file, mmproj: '' } }] }))
    let end!: (r: RunResult) => void
    const run = vi.spyOn(SshRunner.prototype, 'run').mockImplementation(() => new Promise((r) => (end = r)))
    const open = vi.spyOn(SshRunner.prototype, 'open').mockImplementation(() => ({ write: () => undefined, end: () => undefined, kill: () => undefined, done: new Promise(() => undefined) }))
    const svc = serviceIn(dir)
    try {
      await svc.load()
      expect(svc.host(9).label).toBe('box')
      const check = (svc.handlers['remote:ninferQuality'] as (r: number, m: string) => Promise<unknown>)(9, 'vast/q')
      await vi.waitFor(() => expect(run.mock.calls.some((c) => c[1].includes('ninfer-perplexity'))).toBe(true))
      expect(() => svc.host(9)).toThrow(/quality check is running/)
      end({ code: 0, stdout: '@rz TOKENS=100\n@rz PPL=9.1\n@rz SECONDS=60\n', stderr: '' })
      await check
      expect(svc.host(9).label).toBe('box')
    } finally {
      svc.rentals.dispose()
      run.mockRestore()
      open.mockRestore()
      rmSync(dir, { recursive: true, force: true })
    }
  })
})

describe('a rental that comes back with another ssh host key', () => {
  it('can be used again after Forget host key, and other failures do not offer it', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-audit-hostkey-'))
    const inst = { id: 9, label: 'box', status: 'running', gpuName: 'g', numGpus: 1, gpuRamMiB: 24000, dollarsPerHour: 1, diskGb: 100, image: 'i' }
    writeFileSync(join(dir, 'remote.json'), JSON.stringify({ version: 1, settings: {}, intents: [], rentals: [{ inst, origin: 'attached', rentalStatus: 'running', autoStop: ATTACHED_AUTO_STOP, models: [] }] }))
    const known = join(dir, 'ssh', 'known_hosts_9')
    mkdirSync(join(dir, 'ssh'))
    writeFileSync(known, 'old key')
    let failure = new SshError('unreachable', 'does not answer yet')
    const run = vi.spyOn(SshRunner.prototype, 'run').mockImplementation(async () => {
      if (existsSync(known)) throw failure
      return { code: 0, stdout: '', stderr: '' }
    })
    const svc = serviceIn(dir)
    try {
      await svc.rentals.load()
      const rental = () => svc.rentals.state().rentals[0]
      const forget = svc.handlers['remote:forgetHostKey'] as (r: number) => unknown
      const reconnect = async (): Promise<void> => {
        svc.rentals.reconnect(9)
        await svc.rentals.idle()
      }
      // The list cannot be read here (no key), so only the ssh side runs.
      await svc.rentals.tick()
      await svc.rentals.idle()
      expect(rental().ssh.state).toBe('failed')
      expect(rentalActions(rental()).forgetHostKey).toBe(false)
      failure = new SshError('hostkey', 'another key')
      await reconnect()
      expect(rental().ssh).toMatchObject({ state: 'failed', hostKeyChanged: true })
      expect(rentalActions(rental()).forgetHostKey).toBe(true)
      expect(() => forget(10)).toThrow(/not in your list/)
      forget(9)
      await svc.rentals.idle()
      expect(existsSync(known)).toBe(false)
      expect(rental().ssh).toEqual({ state: 'ok' })
      expect(rentalActions(rental()).forgetHostKey).toBe(false)
    } finally {
      svc.rentals.dispose()
      run.mockRestore()
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
