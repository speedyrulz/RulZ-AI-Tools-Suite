// Speed audit 2026-12-23, LoRA merge: the blocked QR, the typed-array codec, copied down weights, and the helper threads.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { shrinkLayer } from '../src/main/loras/linalg'
import { HelperLost, computeRankTable, layerNeeds, mergeLoras, type MergedLayer, type MergeInput } from '../src/main/loras/merge'
import { helperCount, LayerPool } from '../src/main/loras/pool'
import type { LoraWorkerDone, LoraWorkerMessage, LoraWorkerRequest, RankTableWorkerMessage } from '../src/main/loras/workerTypes'
import type { SafetensorsHeader } from '../src/main/models/safetensors'
import { allFinite, encodeValues, readSafetensorsFile, tensorValues } from '../src/main/models/tensors'
import type { LoraMergeRecipe } from '../src/shared/loraMerge'
import { bundleWorker, randomValues, writeSmallLora } from './nested-worker-env'

const recipe = (over: Partial<LoraMergeRecipe> = {}): LoraMergeRecipe => ({ inputs: [], mode: 'shrink', rank: 4, dtype: 'source', outputName: 'm', ...over })

describe('shrinkLayer on hard shapes (blocked QR)', () => {
  function product(up: Float64Array, down: Float64Array, out: number, inFlat: number, rank: number): Float64Array {
    const r = new Float64Array(out * inFlat)
    for (let o = 0; o < out; o++) for (let c = 0; c < rank; c++) for (let i = 0; i < inFlat; i++) r[o * inFlat + i] += up[o * rank + c] * down[c * inFlat + i]
    return r
  }
  /** Relative distance of the shrunk layer to the original one. */
  function rebuiltError(up: Float64Array, down: Float64Array, out: number, inFlat: number, rank: number, keep: number): { error: number; k: number } {
    const s = shrinkLayer(up, down, out, inFlat, rank, keep)
    const want = product(up, down, out, inFlat, rank)
    const got = product(s.up, s.down, out, inFlat, s.k)
    let diff = 0
    let size = 0
    for (let i = 0; i < want.length; i++) {
      diff += (want[i] - got[i]) ** 2
      size += want[i] ** 2
    }
    return { error: Math.sqrt(diff / size), k: s.k }
  }

  for (const rank of [1, 3, 4, 5, 7, 9]) {
    it(`gives a layer of rank ${rank} back when nothing has to go`, () => {
      const r = rebuiltError(randomValues(23 * rank, 7), randomValues(rank * 31, 8), 23, 31, rank, rank)
      expect(r.k).toBe(rank)
      expect(r.error).toBeLessThan(1e-9)
    })
  }

  it('handles fewer rows than the rank', () => {
    for (const [out, inFlat] of [[3, 31], [23, 2], [3, 5], [1, 31]]) {
      const r = rebuiltError(randomValues(out * 7, 5), randomValues(7 * inFlat, 6), out, inFlat, 7, Math.min(out, inFlat))
      expect(r.k).toBe(Math.min(out, inFlat))
      expect(r.error).toBeLessThan(1e-9)
    }
  })

  it('handles duplicate columns and a component that is zero', () => {
    const [out, inFlat, rank] = [23, 31, 7]
    const up = randomValues(out * rank, 3)
    const down = randomValues(rank * inFlat, 4)
    for (let o = 0; o < out; o++) {
      up[o * rank + 5] = up[o * rank + 1] // the product has rank 6 at most
      up[o * rank + 2] = 0 // and now 5
    }
    const r = rebuiltError(up, down, out, inFlat, rank, 5)
    expect(r.k).toBe(5)
    expect(r.error).toBeLessThan(1e-9)
  })

  it('drops as much energy as it says', () => {
    const up = randomValues(40 * 9, 1)
    const down = randomValues(9 * 50, 2)
    const { error } = rebuiltError(up, down, 40, 50, 9, 5)
    expect(error ** 2).toBeCloseTo(1 - shrinkLayer(up, down, 40, 50, 9, 5).energyKept, 9)
  })
})

/** Header of one tensor that starts `at` bytes into the data. */
function one(dtype: string, n: number, at: number, bytes: number): SafetensorsHeader {
  return { tensors: { t: { dtype, shape: [n], offsets: [at, at + n * bytes] } }, metadata: {}, headerBytes: 1, fileBytes: at + n * bytes, headerSha256: 'h' }
}

describe('tensor values', () => {
  const codes = new Uint16Array(65536).map((_, i) => i)
  for (const dtype of ['BF16', 'F16'] as const) {
    it(`reads every ${dtype} code at even and odd offsets, and writes it back`, () => {
      const plain = tensorValues(one(dtype, 65536, 0, 2), Buffer.from(codes.buffer), 't')
      const view = new DataView(new ArrayBuffer(4))
      let wrong = 0
      for (let c = 0; c < 65536; c++) {
        let want: number
        if (dtype === 'BF16') {
          view.setUint32(0, (c << 16) >>> 0)
          want = view.getFloat32(0)
        } else {
          const [e, m] = [(c >> 10) & 31, c & 1023]
          want = (c >> 15 ? -1 : 1) * (e === 31 ? (m ? NaN : Infinity) : e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15))
        }
        if (!Object.is(plain[c], want)) wrong++
      }
      expect(wrong).toBe(0)
      for (const at of [1, 2, 3]) {
        const data = Buffer.concat([Buffer.alloc(at), Buffer.from(codes.buffer)])
        expect(tensorValues(one(dtype, 65536, at, 2), data, 't')).toEqual(plain)
      }
      const back = new Uint16Array(new Uint8Array(encodeValues(plain, dtype)).buffer)
      let changed = 0
      for (let c = 0; c < 65536; c++) if (back[c] !== c && !Number.isNaN(plain[c])) changed++
      expect(changed).toBe(0)
    })

    it(`finds each ${dtype} code that is not finite, at an odd offset too`, () => {
      const data = Buffer.alloc(5)
      let wrong = 0
      for (let c = 0; c < 65536; c++) {
        for (const at of [2, 3]) {
          data.writeUInt16LE(c, at)
          const h = one(dtype, 1, at, 2)
          if (allFinite(h, data, 't') !== Number.isFinite(tensorValues(h, data, 't')[0])) wrong++
        }
      }
      expect(wrong).toBe(0)
    })
  }

  it('reads F32 at an odd offset, and rounds BF16 to the nearest even code', () => {
    const values = randomValues(9, 5)
    const f32 = encodeValues(values, 'F32')
    expect(tensorValues(one('F32', 9, 3, 4), Buffer.concat([Buffer.alloc(3), f32]), 't')).toEqual(Float64Array.from(new Float32Array(values)))
    // 1 + 1/256 lies halfway between two codes (to even: down), 1 + 3/256 too (to even: up).
    const got = encodeValues(Float64Array.of(1, 1 + 1 / 256, 1 + 3 / 256, 1 + 1.01 / 256, NaN, -Infinity, 3.4e38), 'BF16')
    expect(Array.from({ length: 7 }, (_, i) => got.readUInt16LE(2 * i))).toEqual([0x3f80, 0x3f80, 0x3f82, 0x3f81, 0x7fc0, 0xff80, 0x7f80])
  })

  it('checks F32 values, and still refuses a tensor whose size is wrong', () => {
    expect(allFinite(one('F32', 2, 0, 4), encodeValues(Float64Array.of(1, 2), 'F32'), 't')).toBe(true)
    expect(allFinite(one('F32', 2, 0, 4), encodeValues(Float64Array.of(1, NaN), 'F32'), 't')).toBe(false)
    expect(() => allFinite(one('BF16', 4, 0, 2), Buffer.alloc(6), 't')).toThrow(/outside/)
  })
})

let dir: string
let worker: string
const file = (name: string): string => join(dir, name)
const LAYERS = 9

beforeAll(async () => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-speed2-'))
  worker = file('worker.cjs')
  bundleWorker('src/main/loras/worker.ts', worker)
  const size = { layers: LAYERS, out: 40, in: 30 }
  await writeSmallLora(file('a.safetensors'), { ...size, rank: 6, seed: 11 })
  await writeSmallLora(file('b.safetensors'), { ...size, rank: 5, seed: 99 })
  await writeSmallLora(file('b32.safetensors'), { ...size, rank: 5, seed: 99, dtype: 'F32' })
  await writeSmallLora(file('nan.safetensors'), { ...size, rank: 5, seed: 99, edit: (l, d) => void (l === 4 && (d[7] = NaN)) })
}, 60_000)
// Windows can hold on to a file of a thread that has just ended.
afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 }))

async function load(...names: string[]): Promise<MergeInput[]> {
  return Promise.all(names.map(async (name, i) => ({ name, ...(await readSafetensorsFile(file(name), true)), weight: i ? 0.7 : 1 })))
}
const opts = { appVersion: '0', inputHeaderSha256: [null, null] }

describe('an exact merge', () => {
  const bytes = (i: MergeInput, key: string): Buffer => i.data.subarray(...(i.header.tensors[key].offsets as [number, number]))

  it('copies the down weights that are stored in the type of the result', async () => {
    const inputs = await load('a.safetensors', 'b.safetensors')
    const m = await mergeLoras(inputs, recipe({ mode: 'concat' }), opts)
    const downs = m.tensors.filter((t) => t.key.endsWith('lora_down.weight'))
    expect(downs).toHaveLength(LAYERS)
    for (const t of downs) expect(t.data.equals(Buffer.concat(inputs.map((i) => bytes(i, t.key))))).toBe(true)
  })

  it('converts them when an input or the result has another type', async () => {
    const mixed = await load('a.safetensors', 'b32.safetensors')
    const same = await mergeLoras(await load('a.safetensors', 'b.safetensors'), recipe({ mode: 'concat' }), opts)
    const m = await mergeLoras(mixed, recipe({ mode: 'concat' }), opts)
    // b32 holds the values that b had before they were rounded to BF16, so the down weights come out the same.
    for (const [i, t] of m.tensors.entries()) if (t.key.endsWith('lora_down.weight')) expect(t.data.equals(same.tensors[i].data)).toBe(true)
    const wide = await mergeLoras(mixed, recipe({ mode: 'concat', dtype: 'fp32' }), opts)
    for (const t of wide.tensors.filter((x) => x.key.endsWith('lora_down.weight'))) {
      const want = encodeValues(Float64Array.from(mixed.flatMap((i) => [...tensorValues(i.header, i.data, t.key)])), 'F32')
      expect(t.dtype).toBe('F32')
      expect(t.data.equals(want)).toBe(true)
    }
  })

  it('still refuses the saved file when an input has a value that is not a number', async () => {
    const r = await runWorker({ files: ['a.safetensors', 'nan.safetensors'], recipe: recipe({ mode: 'concat' }) })
    expect((r.last as LoraWorkerDone).verify).toEqual({ ok: false, message: expect.stringContaining('not a finite number') })
  })
})

interface Run {
  last: LoraWorkerMessage | RankTableWorkerMessage
  progress: number[]
  bytes: Buffer | null
}
let runs = 0
/** Starts the bundled worker as the service does. */
async function runWorker(o: { files: string[]; recipe?: LoraMergeRecipe; table?: number; helpers?: number; workerPath?: string }): Promise<Run> {
  const inputs = o.files.map((name, i) => ({ name, path: file(name), weight: i ? 0.7 : 1 }))
  const outPath = file(`out-${++runs}.safetensors`)
  const threads = { workerPath: o.workerPath ?? worker, helpers: o.helpers }
  const request: LoraWorkerRequest = {
    inputs,
    recipe: { ...(o.recipe ?? recipe()), inputs: inputs.map(({ name, weight }) => ({ name, weight })) },
    outPath,
    ...opts,
    ...threads
  }
  const w = new Worker(worker, { workerData: o.table ? { kind: 'rankTable', inputs, rank: o.table, ...threads } : request })
  const progress: number[] = []
  const exited = new Promise((r) => w.once('exit', r))
  const last = await new Promise<Run['last']>((resolve, reject) => {
    w.on('message', (m: Run['last']) => (m.type === 'progress' ? progress.push(m.done) : resolve(m)))
    w.on('error', reject)
  })
  await exited // it must end by itself: no helper keeps it alive
  let bytes: Buffer | null = null
  if (last.type === 'done') {
    const all = readFileSync(outPath)
    bytes = all.subarray(8 + Number(all.readBigUInt64LE(0))) // the header holds the time of the merge
  }
  return { last, progress, bytes }
}
const inOrder = Array.from({ length: LAYERS }, (_, i) => i + 1)
const pair = ['a.safetensors', 'b.safetensors']

describe('helper threads through the bundled worker', () => {
  it('write the same bytes and the same table with 0, 1 and 3 helpers', async () => {
    const alone = await runWorker({ files: pair, helpers: 0 })
    expect(alone.last).toMatchObject({ type: 'done', helperLayers: 0, verify: { ok: true } })
    const table = await runWorker({ files: pair, table: 4, helpers: 0 })
    expect(table.last).toMatchObject({ type: 'tableDone', helperLayers: 0 })
    for (const helpers of [1, 3]) {
      const r = await runWorker({ files: pair, helpers })
      expect(r.last).toMatchObject({ type: 'done', helperLayers: LAYERS, verify: { ok: true } })
      expect(r.bytes!.equals(alone.bytes!)).toBe(true)
      expect(r.progress).toEqual(inOrder)
      const t = await runWorker({ files: pair, table: 4, helpers })
      expect(t.last).toEqual({ ...table.last, helperLayers: LAYERS })
    }
  }, 60_000)

  it("report a layer's own error once, with the text of a run on one thread", async () => {
    const files = ['a.safetensors', 'nan.safetensors']
    const message = 'nan.safetensors: the layer lora_unet_block_4 has a value that is not a finite number, so it cannot be shrunk.'
    for (const helpers of [0, 3]) {
      const r = await runWorker({ files, helpers })
      expect(r.last).toEqual({ type: 'error', message })
      expect(r.progress).toEqual([1, 2, 3, 4])
      expect((await runWorker({ files, table: 4, helpers })).last).toEqual({ type: 'error', message })
    }
  }, 60_000)

  it('are replaced by one thread when they cannot start, or stop halfway', async () => {
    const alone = await runWorker({ files: pair, helpers: 0 })
    const table = await runWorker({ files: pair, table: 4, helpers: 0 })
    const real = JSON.stringify(worker)
    const broken: Record<string, string> = {
      'throws.cjs': "throw new Error('no')",
      'exits.cjs': 'process.exit(0)',
      // Work as they should, but stop at the third job.
      'dies.cjs': `let n = 0; require('node:worker_threads').parentPort.on('message', () => { if (++n === 3) process.exit(1) }); require(${real})`,
      'memory.cjs': `let n = 0; require('node:worker_threads').parentPort.on('message', () => { if (++n === 3) new ArrayBuffer(2 ** 60) }); require(${real})`
    }
    for (const [name, code] of Object.entries(broken)) writeFileSync(file(name), code)
    for (const name of ['missing.cjs', ...Object.keys(broken)]) {
      for (const helpers of [1, 3]) {
        const r = await runWorker({ files: pair, helpers, workerPath: file(name) })
        expect(r.last, name).toMatchObject({ type: 'done', verify: { ok: true } })
        const { helperLayers } = r.last as LoraWorkerDone
        if (name === 'dies.cjs' || name === 'memory.cjs') expect(helperLayers, name).toBeGreaterThan(0)
        else expect(helperLayers, name).toBe(0)
        expect(helperLayers, name).toBeLessThan(LAYERS)
        expect(r.bytes!.equals(alone.bytes!), name).toBe(true)
        expect(r.progress, name).toEqual(inOrder)
      }
    }
    const t = await runWorker({ files: pair, table: 4, helpers: 2, workerPath: file('dies.cjs') })
    expect((t.last as { table: unknown }).table).toEqual((table.last as { table: unknown }).table)
  }, 120_000)

  it('are given up when none is ready in time, and end when the pool is closed', async () => {
    writeFileSync(file('silent.cjs'), 'setInterval(() => {}, 1000)')
    const inputs = await load(...pair)
    const silent = new LayerPool(file('silent.cjs'), 2, inputs, recipe(), 200)
    await expect(silent.run({ index: 0 })).rejects.toBeInstanceOf(HelperLost)
    await silent.close()
    const pool = new LayerPool(worker, 2, inputs, recipe())
    const layer = await pool.run<MergedLayer>({ index: 0 })
    expect(Buffer.isBuffer(layer.up) && Buffer.isBuffer(layer.down)).toBe(true)
    const open = pool.run({ index: 1 }).catch((e: unknown) => e)
    await pool.close()
    expect(await open).toBeInstanceOf(HelperLost)
    await expect(pool.run({ index: 2 })).rejects.toBeInstanceOf(HelperLost)
  }, 60_000)

  it('end with the worker when a merge is stopped', async () => {
    const inputs = pair.map((name) => ({ name, path: file(name), weight: 1 }))
    const w = new Worker(worker, {
      workerData: { inputs, recipe: { ...recipe(), inputs }, outPath: file('stopped.safetensors'), ...opts, workerPath: file('silent.cjs'), helpers: 2 }
    })
    await new Promise((r) => setTimeout(r, 500)) // now it waits for the silent helpers
    const exited = new Promise((r) => w.once('exit', r))
    await w.terminate()
    await exited
  }, 30_000)
})

describe('one thread and helpers share the order of the results', () => {
  it('works a lost layer out here, and only that one', async () => {
    const inputs = await load(...pair)
    const want = await computeRankTable(inputs, 4)
    const asked: number[] = []
    const done: number[] = []
    const got = await computeRankTable(inputs, 4, {
      onProgress: (n) => done.push(n),
      energy: async (index, ranks) => {
        asked.push(index)
        if (index % 2) throw new HelperLost('gone')
        return (await import('../src/main/loras/merge')).layerEnergies(inputs)(index, ranks)
      }
    })
    expect(got).toEqual(want)
    expect(asked).toHaveLength(LAYERS)
    expect(done).toEqual(inOrder)
  })
})

describe('helperCount', () => {
  const GB = 2 ** 30
  it('takes half the logical processors, 8 at most, and never more than the layers', () => {
    expect([1, 2, 3, 4, 8, 16, 32, 128].map((cores) => helperCount(500, 1, cores, 64 * GB))).toEqual([1, 1, 2, 2, 4, 8, 8, 8])
    expect(helperCount(3, 1, 32, 64 * GB)).toBe(3)
    expect(helperCount(0, 0, 32, 64 * GB)).toBe(1)
  })
  it('stays within half of the free memory, and is 1 when that is too little', () => {
    expect(helperCount(500, GB, 32, 6 * GB)).toBe(3)
    expect(helperCount(500, GB, 32, GB)).toBe(1)
  })
  it('counts six copies of the largest layer', async () => {
    expect(layerNeeds(await load(...pair))).toEqual({ layers: LAYERS, bytes: 6 * 8 * (40 + 30) * 11 })
  })
})
