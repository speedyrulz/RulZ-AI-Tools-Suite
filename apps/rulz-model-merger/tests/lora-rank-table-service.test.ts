import { describe, expect, it } from 'vitest'
import type { LoraRankTable } from '../src/shared/loraMerge'
import { DEFAULT_SETTINGS } from '../src/shared/types'
import { LoraMergeService, type WorkerHandle } from '../src/main/loras/service'
import type { RankTableWorkerMessage, RankTableWorkerRequest } from '../src/main/loras/workerTypes'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import type { WslRunner } from '../src/main/server/wsl'

const MODELS = '/home/jeff/ComfyUI/models'

function loraHeader(): SafetensorsHeader {
  return {
    tensors: {
      'lora_unet_x.lora_down.weight': { dtype: 'F32', shape: [8, 16], offsets: [0, 0] },
      'lora_unet_x.lora_up.weight': { dtype: 'F32', shape: [12, 8], offsets: [0, 0] }
    },
    metadata: {},
    headerBytes: 1,
    fileBytes: 10,
    headerSha256: 'sha'
  }
}

const table: LoraRankTable = { rows: [{ rank: 8, mean: 1, min: 1 }], layers: 1, maxRank: 8 }

function setup() {
  const f = {
    req: null as RankTableWorkerRequest | null,
    onMessage: (_m: RankTableWorkerMessage): void => undefined,
    finish: (_m: RankTableWorkerMessage): void => undefined,
    terminated: 0,
    progress: [] as Array<{ id: string; done: number; total: number }>
  }
  const wsl: WslRunner = {
    run: async () => ({ code: 0, stdout: `${MODELS}\n`, stderr: '' }),
    spawn: () => {
      throw new Error('no spawn')
    }
  }
  const svc = new LoraMergeService({
    wsl,
    settings: () => DEFAULT_SETTINGS.ownServer,
    appVersion: '9.9.9',
    toUnc: (_d, p) => `UNC:${p}`,
    progressMs: 0,
    readHeader: async (p) => {
      if (p.includes('broken')) throw new Error('cannot read it')
      return loraHeader()
    },
    runRankTableWorker: (req, onMessage) => {
      f.req = req
      f.onMessage = onMessage
      let resolve!: (m: RankTableWorkerMessage) => void
      const done = new Promise<RankTableWorkerMessage>((r) => (resolve = r))
      f.finish = resolve
      const h: WorkerHandle<RankTableWorkerMessage> = {
        terminate: () => {
          f.terminated++
          resolve({ type: 'error', message: 'The merge was stopped.' })
        },
        done
      }
      return h
    }
  })
  svc.on('tableProgress', (p: { id: string; done: number; total: number }) => f.progress.push(p))
  return { f, svc }
}

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
async function settle(): Promise<void> {
  for (let i = 0; i < 10; i++) await tick()
}

describe('rank table service', () => {
  it('sends the weighted inputs to the worker and returns its table, with progress', async () => {
    const { f, svc } = setup()
    const p = svc.rankTable({ id: 'r1', names: ['a.safetensors', 'sub/b.safetensors'], weights: [1, -0.5], rank: 32 })
    await settle()
    expect(f.req).toEqual({
      kind: 'rankTable',
      rank: 32,
      inputs: [
        { name: 'a.safetensors', uncPath: `UNC:${MODELS}/loras/a.safetensors`, weight: 1 },
        { name: 'sub/b.safetensors', uncPath: `UNC:${MODELS}/loras/sub/b.safetensors`, weight: -0.5 }
      ]
    })
    f.onMessage({ type: 'progress', done: 1, total: 2 })
    f.finish({ type: 'tableDone', table })
    await expect(p).resolves.toEqual(table)
    expect(f.progress).toEqual([{ id: 'r1', done: 1, total: 2 }])
  })

  it('works for one LoRA and refuses inputs that cannot be merged', async () => {
    const { f, svc } = setup()
    const p = svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })
    await settle()
    expect(f.req?.inputs).toHaveLength(1)
    f.finish({ type: 'tableDone', table })
    await p
    const bad = setup()
    await expect(bad.svc.rankTable({ id: 'r1', names: ['broken.safetensors'], weights: [1], rank: 16 })).rejects.toThrow(/cannot read it/)
    expect(bad.f.req).toBeNull()
    // the failed call did not leave the service busy
    const next = bad.svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })
    await settle()
    bad.f.finish({ type: 'tableDone', table })
    await expect(next).resolves.toEqual(table)
  })

  it.each([
    [{ id: 'r1', names: [], weights: [], rank: 16 }, /at least one/],
    [{ id: 'r1', names: ['a'], weights: [], rank: 16 }, /weight/],
    [{ id: 'r1', names: ['a'], weights: [11], rank: 16 }, /from -10 to 10/],
    [{ id: 'r1', names: [' '], weights: [1], rank: 16 }, /file name/],
    [{ id: 'r1', names: ['a'], weights: [1], rank: 0 }, /rank/],
    [{ id: 'r1', names: Array.from({ length: 11 }, () => 'a'), weights: Array.from({ length: 11 }, () => 1), rank: 16 }, /At most 10/]
  ])('refuses %j', async (req, msg) => {
    const { svc } = setup()
    await expect(svc.rankTable(req)).rejects.toThrow(msg)
  })

  it('runs one table at a time and can be cancelled', async () => {
    const { f, svc } = setup()
    expect(svc.cancelRankTable()).toBe(false)
    const p = svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })
    const settled = p.catch((e: Error) => e)
    await settle()
    await expect(svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })).rejects.toThrow(/already being computed/)
    expect(svc.cancelRankTable()).toBe(true)
    const err = (await settled) as Error
    expect(err.name).toBe('AbortError')
    expect(err.message).toBe('The calculation was cancelled.')
    expect(f.terminated).toBe(1)
    expect(svc.cancelRankTable()).toBe(false)
  })

  it('reports an error of the worker', async () => {
    const { f, svc } = setup()
    const p = svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })
    await settle()
    f.finish({ type: 'error', message: 'out of memory' })
    await expect(p).rejects.toThrow('out of memory')
  })

  it('stops a table when the app quits', async () => {
    const { f, svc } = setup()
    const p = svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })
    const settled = p.catch((e: Error) => e)
    await settle()
    await svc.dispose()
    expect(((await settled) as Error).name).toBe('AbortError')
    expect(f.terminated).toBe(1)
    await expect(svc.rankTable({ id: 'r1', names: ['a.safetensors'], weights: [1], rank: 16 })).rejects.toThrow(/closing/)
  })
})
