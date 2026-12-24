// Works out the layers of a shrink, a rank table or a block table on several threads. Started by the merge worker; terminating that
// worker also ends these threads. When a helper cannot start or stops, every open layer is given back with HelperLost.
import { availableParallelism, freemem } from 'node:os'
import { Worker } from 'node:worker_threads'
import type { LoraMergeRecipe } from '@shared/loraMerge'
import { layerGrams } from './gram'
import { HelperLost, layerEnergies, layerMerger, type MergedLayer, type MergeInput } from './merge'

/** Half of the machine's logical processors (one per core), so the PC stays usable; more than 8 gives little. */
export function helperCount(layers: number, bytesPerLayer: number, cores = availableParallelism(), free = freemem()): number {
  const byMemory = Math.floor((free * 0.5) / Math.max(1, bytesPerLayer))
  return Math.max(1, Math.min(8, Math.ceil(cores / 2), layers, byMemory))
}

/** What the threads work out for each layer: the merged weights (the recipe), or what one of the two tables needs. */
export type HelperTask = LoraMergeRecipe | 'rankTable' | 'blockTable'

export interface HelperRequest {
  kind: 'layers'
  inputs: Array<Omit<MergeInput, 'data'> & { data: SharedArrayBuffer }>
  task: HelperTask
}
type Job = { index: number; ranks?: number[] }
/** `values`: the kept shares of a layer (rank table) or its inner products (block table). */
type Answer = { ready: true } | { index: number; layer?: MergedLayer; values?: number[]; error?: string }

/** If no helper is ready by then, the merge goes on without them. */
const READY_MS = 30_000

export class LayerPool {
  /** Layers the helpers have worked out. */
  answered = 0
  private readonly threads: Worker[] = []
  private readonly queue: Job[] = []
  private readonly open = new Map<number, { resolve: (v: never) => void; reject: (e: Error) => void }>()
  private readonly idle: Worker[] = []
  private readonly late: NodeJS.Timeout
  private broken: HelperLost | null = null

  constructor(workerPath: string, count: number, inputs: MergeInput[], task: HelperTask, readyMs = READY_MS) {
    const workerData: HelperRequest = {
      kind: 'layers',
      inputs: inputs.map((i) => ({ ...i, data: i.data.buffer as unknown as SharedArrayBuffer })),
      task
    }
    this.late = setTimeout(() => this.fail('no thread was ready in time'), readyMs)
    try {
      for (let i = 0; i < count; i++) {
        const w = new Worker(workerPath, { workerData })
        this.threads.push(w)
        w.on('message', (a: Answer) => this.take(w, a))
        w.on('messageerror', (e) => this.fail(e.message))
        w.on('error', (e) => this.fail(e instanceof Error ? e.message : String(e)))
        w.on('exit', (code) => this.fail(`code ${code}`))
      }
    } catch (e) {
      this.fail(e instanceof Error ? e.message : String(e))
    }
  }
  private take(w: Worker, a: Answer): void {
    if (this.broken) return
    this.idle.push(w)
    this.pump()
    if ('ready' in a) {
      clearTimeout(this.late)
      return
    }
    const p = this.open.get(a.index)
    this.open.delete(a.index)
    if (a.error !== undefined) {
      p?.reject(new Error(a.error))
      return
    }
    this.answered++
    // Buffers arrive as plain byte arrays.
    if (a.layer) p?.resolve({ ...a.layer, up: asBuffer(a.layer.up), down: asBuffer(a.layer.down) } as never)
    else p?.resolve(a.values as never)
  }
  /** One lost thread ends them all: that frees memory, which may be what it died of. */
  private fail(why: string): void {
    if (this.broken) return
    this.stop(new HelperLost(`A merge thread stopped unexpectedly (${why}).`))
    for (const w of this.threads) void w.terminate().catch(() => 0)
  }
  private stop(e: HelperLost): void {
    this.broken ??= e
    clearTimeout(this.late)
    for (const p of this.open.values()) p.reject(this.broken)
    this.open.clear()
    this.queue.length = 0
  }
  private pump(): void {
    while (this.idle.length && this.queue.length) this.idle.pop()!.postMessage(this.queue.shift())
  }
  /** Rejects with HelperLost when the threads are gone, and with a plain error when the layer itself has a problem. */
  run<T>(job: Job): Promise<T> {
    if (this.broken) return Promise.reject(this.broken)
    return new Promise<T>((resolve, reject) => {
      this.open.set(job.index, { resolve: resolve as (v: never) => void, reject })
      this.queue.push(job)
      this.pump()
    })
  }
  async close(): Promise<void> {
    this.stop(new HelperLost('The merge has ended.'))
    await Promise.all(this.threads.map((w) => w.terminate().catch(() => 0)))
  }
}

function asBuffer(b: Uint8Array): Buffer {
  return Buffer.from(b.buffer, b.byteOffset, b.length)
}

/** The body of a helper thread. */
export function serveLayers(req: HelperRequest, port: { on(e: 'message', f: (j: Job) => void): unknown; postMessage(m: Answer, transfer?: ArrayBuffer[]): void }): void {
  const inputs = req.inputs.map((i) => ({ ...i, data: Buffer.from(i.data) }))
  const { task } = req
  const merge = typeof task === 'object' ? layerMerger(inputs, task) : null
  const energies = task === 'rankTable' ? layerEnergies(inputs) : null
  const grams = task === 'blockTable' ? layerGrams(inputs) : null
  port.on('message', ({ index, ranks }) => {
    try {
      if (merge) {
        const layer = merge(index)
        port.postMessage({ index, layer }, [layer.up.buffer as ArrayBuffer, layer.down.buffer as ArrayBuffer])
      } else port.postMessage({ index, values: grams ? grams(index) : energies!(index, ranks!) })
    } catch (e) {
      // Memory that ran out with several threads may do for one: let this thread die, so the merge goes on without helpers.
      if (e instanceof RangeError) throw e
      port.postMessage({ index, error: e instanceof Error ? e.message : String(e) })
    }
  })
  port.postMessage({ ready: true })
}
