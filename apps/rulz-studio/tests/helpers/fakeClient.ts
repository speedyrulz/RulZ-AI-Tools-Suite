// An in-memory ComfyClient for scheduler tests: a queue, a history, events and a restart, all scriptable.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { ApiGraph } from '@shared/types'
import {
  ComfyHttpError,
  type ComfyClient,
  type ComfyEvent,
  type HistoryEntry,
  type QueueState,
  type SystemStats
} from '../../src/main/contracts'

/** A PNG with a valid signature and IHDR (the library reads only the header). */
export function makePng(width = 64, height = 48, marker = 0): Uint8Array {
  const b = new Uint8Array(8 + 25 + 12 + 1)
  const dv = new DataView(b.buffer)
  b.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0)
  dv.setUint32(8, 13)
  b.set([0x49, 0x48, 0x44, 0x52], 12)
  dv.setUint32(16, width)
  dv.setUint32(20, height)
  b[24] = 8
  b[25] = 2
  b[44] = marker
  return b
}

/** A PNG that is complete as far as the grid check looks: signature, IHDR with the size, and a closing IEND chunk. */
export function makeGridPng(width = 64, height = 48, marker = 0): Uint8Array {
  const head = makePng(width, height)
  const b = new Uint8Array(33 + 12)
  b.set(head.subarray(0, 33), 0)
  b[29] = marker // inside the IHDR CRC: any value will do for a fake
  b.set([0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82], 33)
  return b
}

/** An MP4 as far as the library looks: a box size, 'ftyp', a brand, and a marker byte (it is never decoded). */
export function makeMp4(marker = 0, size = 64): Uint8Array {
  const b = new Uint8Array(Math.max(size, 24))
  new DataView(b.buffer).setUint32(0, 24)
  b.set([0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d], 4) // 'ftypisom'
  b[23] = marker
  return b
}

export function makeTempDir(prefix = 'rulz-studio-test-'): string {
  return mkdtempSync(join(tmpdir(), prefix))
}

export function removeDir(dir: string): void {
  // a virus scanner can hold a just-written file for a moment on Windows (EBUSY, EPERM, ENOTEMPTY): retry
  rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 })
}

export async function waitFor(check: () => boolean, ms = 4000, what = 'condition'): Promise<void> {
  // ms is how long the condition takes on an idle machine; the suite also runs on loaded ones, so it gets four times that
  const end = Date.now() + ms * 4
  while (!check()) {
    if (Date.now() > end) throw new Error(`Timed out waiting for ${what}`)
    await new Promise((r) => setTimeout(r, 5))
  }
}

export interface FakeComfyOptions {
  name?: string
  clientId?: string
  gpuName?: string
  ramFreeGiB?: number
  vramFreeMiB?: number
  /** Output node id the fake writes pictures for (its filename_prefix input names the files). */
  outputNode?: string
  /** Pictures written per job. */
  outputs?: number
  /** 'video': the output node writes one .mp4 (history kind 'video' with SaveVideo's metadata) instead of pictures. */
  outputKind?: 'image' | 'video'
  /** The metadata the fake gives a video in its history (default 1024x1024, 124 frames at 24 fps). Null: none. */
  videoMeta?: NonNullable<HistoryEntry['outputs'][string][number]['meta']> | null
  /** When set, queued jobs start and finish by themselves, one at a time, each taking this many ms. */
  autoMs?: number
  /** The bytes a video job writes (default: the first bytes of an .mp4, with no index). */
  videoBytes?: Uint8Array
  /** A video job's history also lists this file as an output of another node with type 'input', as ComfyUI does for
   *  the input file of a LoadVideo ({ node: '20', file: 'rulz-studio/<sha>.mp4' }). */
  echoInput?: { node: string; file: string }
}

interface QItem {
  promptId: string
  clientId?: string
  graph?: ApiGraph
}

export class FakeComfy implements ComfyClient {
  readonly baseUrl: string
  readonly clientId: string
  online = true
  /** /system_stats fails while the rest answers. */
  statsFails = false
  stats: SystemStats
  autoMs?: number
  outputs: number
  outputKind: 'image' | 'video'
  videoMeta: NonNullable<HistoryEntry['outputs'][string][number]['meta']> | null
  videoBytes?: Uint8Array
  echoInput?: { node: string; file: string }
  outputNode: string
  pending: QItem[] = []
  running: QItem[] = []
  history_ = new Map<string, HistoryEntry>()
  files = new Map<string, Uint8Array>()
  listeners: ((e: ComfyEvent) => void)[] = []
  /** Everything the scheduler asked of this server, for the tests to look at. */
  log = {
    queued: [] as string[],
    extras: [] as { previewMethod?: string; promptId?: string }[],
    deleted: [] as string[],
    interrupted: [] as string[],
    fetched: [] as string[],
    historyCalls: [] as string[],
    uploads: [] as { name: string; subfolder: string; overwrite: boolean; bytes: number }[]
  }
  /** The next uploadImage call throws this (M3 input uploads). */
  uploadRejectNext?: Error
  /** uploadImage waits for this before it answers (e.g. to cancel a job while its upload runs). */
  uploadGate?: Promise<void>
  /** uploadImage answers with this name instead of the one it was given (a server that renamed the file). */
  uploadRenameTo?: string
  /** The next queuePrompt call throws this. */
  rejectNext?: Error
  /** An answer for every queuePrompt call. */
  rejectAll?: Error
  /** The next queuePrompt call is accepted by the server, but its answer is lost (a timeout). */
  loseAnswerNext = false
  /** Ignores the client-chosen prompt id and makes its own (an older server). */
  ownIds = false
  /** Leaves out latestHistoryId's answer: it throws. */
  historyListFails = false
  /** deletePending and interruptIfRunning fail (the server cannot be reached for them). */
  failStops = false
  /** The most prompts that were ever waiting in this server's queue at once (Studio's feed rule keeps it at 1). */
  maxPending = 0
  private n = 0
  private timer?: ReturnType<typeof setTimeout>
  private starts = new Map<string, number>()

  constructor(opts: FakeComfyOptions = {}) {
    const name = opts.name ?? 'fake'
    this.baseUrl = `http://${name}.test`
    this.clientId = opts.clientId ?? `studio-${name}`
    this.outputNode = opts.outputNode ?? '9'
    this.outputs = opts.outputs ?? 1
    this.outputKind = opts.outputKind ?? 'image'
    this.videoMeta = opts.videoMeta === undefined ? { width: 1024, height: 1024, duration: 124 / 24, fps: 24, frames: 124 } : opts.videoMeta
    this.autoMs = opts.autoMs
    this.videoBytes = opts.videoBytes
    this.echoInput = opts.echoInput
    this.stats = {
      comfyVersion: '0.0.0-test',
      ramTotalGiB: 96,
      ramFreeGiB: opts.ramFreeGiB ?? 70,
      gpuName: opts.gpuName ?? 'cuda:0 NVIDIA GeForce RTX 5060 Ti : cudaMallocAsync',
      vramTotalMiB: 16384,
      vramFreeMiB: opts.vramFreeMiB ?? 15000,
      argv: []
    }
  }

  private guard(): void {
    if (!this.online) throw new Error('fetch failed')
  }

  emit(e: ComfyEvent): void {
    for (const l of [...this.listeners]) l(e)
  }

  async systemStats(): Promise<SystemStats> {
    this.guard()
    if (this.statsFails) throw new Error('system_stats failed')
    return { ...this.stats }
  }
  async objectInfo(): Promise<Record<string, unknown>> {
    return {}
  }
  refresh(): void {}
  async listModels(): Promise<string[]> {
    return []
  }
  async viewMetadata(): Promise<Record<string, string> | null> {
    return null
  }
  async uploadImage(name: string, bytes: Uint8Array, opts: { subfolder?: string; overwrite?: boolean } = {}): Promise<{ name: string; subfolder: string }> {
    this.guard()
    const err = this.uploadRejectNext
    this.uploadRejectNext = undefined
    if (this.uploadGate) await this.uploadGate
    if (err) throw err
    const subfolder = opts.subfolder ?? ''
    this.log.uploads.push({ name, subfolder, overwrite: !!opts.overwrite, bytes: bytes.length })
    // like ComfyUI: without overwrite an identical file stays, and one with other content gets a new name
    const there = this.files.get(`input/${subfolder}/${name}`)
    if (!opts.overwrite && there && !Buffer.from(there).equals(Buffer.from(bytes))) {
      const renamed = name.replace(/(\.[^.]+)$/, ' (1)$1')
      this.files.set(`input/${subfolder}/${renamed}`, bytes)
      return { name: renamed, subfolder }
    }
    this.files.set(`input/${subfolder}/${name}`, bytes)
    return { name: this.uploadRenameTo ?? name, subfolder }
  }

  async queuePrompt(graph: ApiGraph, extra: { previewMethod?: string; promptId?: string }): Promise<{ promptId: string; number: number }> {
    this.guard()
    const err = this.rejectAll ?? this.rejectNext
    this.rejectNext = undefined
    if (err) throw err
    ++this.n
    const promptId = extra.promptId && !this.ownIds ? extra.promptId : `${this.baseUrl.slice(7, -5)}-p${this.n}`
    this.pending.push({ promptId, clientId: this.clientId, graph })
    this.maxPending = Math.max(this.maxPending, this.pending.length)
    this.log.queued.push(promptId)
    this.log.extras.push({ ...extra })
    this.pump()
    if (this.loseAnswerNext) {
      this.loseAnswerNext = false
      throw new ComfyHttpError('No answer from http://fake/prompt after 10 s.', 0, null)
    }
    return { promptId, number: this.n }
  }

  /** The prompt that finished last (ComfyUI keeps its history in finishing order). */
  async latestHistoryId(): Promise<string | null> {
    this.guard()
    if (this.historyListFails) throw new Error('history list failed')
    const keys = [...this.history_.keys()]
    return keys.length > 0 ? keys[keys.length - 1] : null
  }

  private addHistory(entry: HistoryEntry): void {
    this.history_.delete(entry.promptId)
    this.history_.set(entry.promptId, entry)
  }

  async queue(): Promise<QueueState> {
    this.guard()
    const pick = (x: QItem): { promptId: string; clientId?: string } => ({ promptId: x.promptId, clientId: x.clientId })
    return { running: this.running.map(pick), pending: this.pending.map(pick) }
  }

  async history(promptId: string): Promise<HistoryEntry | null> {
    this.guard()
    this.log.historyCalls.push(promptId)
    return this.history_.get(promptId) ?? null
  }

  async deletePending(ids: string[]): Promise<void> {
    this.guard()
    if (this.failStops) throw new Error('fetch failed')
    for (const id of ids) {
      this.log.deleted.push(id)
      this.pending = this.pending.filter((p) => p.promptId !== id)
    }
  }

  async interruptIfRunning(promptId: string): Promise<boolean> {
    this.guard()
    if (this.failStops) throw new Error('fetch failed')
    this.log.interrupted.push(promptId)
    const r = this.running.find((x) => x.promptId === promptId)
    if (!r) return false
    this.running = this.running.filter((x) => x !== r)
    this.addHistory({ promptId, status: 'error', error: 'Interrupted', outputs: {} })
    this.emit({ type: 'execution_interrupted', promptId })
    this.pump()
    return true
  }

  async fetchFile(file: { filename: string; subfolder: string; type: string }): Promise<Uint8Array | null> {
    this.guard()
    const key = `${file.subfolder}/${file.filename}`
    this.log.fetched.push(key)
    return this.files.get(key) ?? null
  }

  connect(onEvent: (e: ComfyEvent) => void): () => void {
    this.listeners.push(onEvent)
    queueMicrotask(() => onEvent({ type: 'socket', state: 'open' }))
    return () => {
      this.listeners = this.listeners.filter((l) => l !== onEvent)
    }
  }

  // ------------------------------------------------------------ scripting

  /** A prompt of another program: queued behind everything, or running now. */
  addForeign(state: 'running' | 'pending', promptId = `foreign-${++this.n}`): string {
    const item = { promptId, clientId: 'someone-else' }
    if (state === 'running') this.running.push(item)
    else this.pending.push(item)
    return promptId
  }

  /** Another program's prompt ends: it leaves the queue and (when it ran) enters the history. */
  finishForeign(promptId: string): void {
    const ran = this.running.some((x) => x.promptId === promptId)
    this.running = this.running.filter((x) => x.promptId !== promptId)
    this.pending = this.pending.filter((x) => x.promptId !== promptId)
    if (ran) this.addHistory({ promptId, status: 'success', outputs: {} })
    this.pump()
  }

  /** Another program's prompt is queued, runs and finishes between two looks at the queue. */
  runForeignQuietly(promptId = `foreign-${++this.n}`): string {
    this.addHistory({ promptId, status: 'success', outputs: {} })
    return promptId
  }

  /** Moves the first pending prompt to running (and tells the socket if it is Studio's). */
  startNext(): string | undefined {
    const item = this.pending.shift()
    if (!item) return undefined
    this.running.push(item)
    if (item.clientId === this.clientId) {
      this.starts.set(item.promptId, Date.now())
      this.emit({ type: 'execution_start', promptId: item.promptId })
      this.emit({ type: 'executing', promptId: item.promptId, node: '1' })
    }
    return item.promptId
  }

  progress(promptId: string, value: number, max: number): void {
    this.emit({ type: 'progress', promptId, node: '3', value, max })
  }

  /** Writes the picture files and the history entry for a Studio prompt. */
  private record(item: QItem, execMs: number): void {
    const prefix = String(item.graph?.[this.outputNode]?.inputs.filename_prefix ?? 'RulZ Studio/unknown')
    const slash = prefix.lastIndexOf('/')
    const subfolder = slash >= 0 ? prefix.slice(0, slash) : ''
    const base = slash >= 0 ? prefix.slice(slash + 1) : prefix
    const outs: HistoryEntry['outputs'][string] = []
    if (this.outputKind === 'video') {
      // SaveVideo: the file sits under `images` with animated:[true] and metadata (parse.ts classifies the .mp4 as video)
      const filename = `${base}_00001_.mp4`
      this.files.set(`${subfolder}/${filename}`, this.videoBytes ?? makeMp4(1))
      outs.push({ filename, subfolder, type: 'output', kind: 'video', ...(this.videoMeta ? { meta: { ...this.videoMeta } } : {}) })
    } else {
      for (let i = 1; i <= this.outputs; i++) {
        const filename = `${base}_${String(i).padStart(5, '0')}_.png`
        this.files.set(`${subfolder}/${filename}`, makePng(64, 48, i))
        outs.push({ filename, subfolder, type: 'output', kind: 'image' })
      }
    }
    const t = Date.now()
    this.addHistory({
      promptId: item.promptId,
      status: 'success',
      outputs: {
        [this.outputNode]: outs,
        ...(this.echoInput && this.outputKind === 'video'
          ? {
              [this.echoInput.node]: [
                {
                  filename: this.echoInput.file.slice(this.echoInput.file.lastIndexOf('/') + 1),
                  subfolder: this.echoInput.file.slice(0, Math.max(0, this.echoInput.file.lastIndexOf('/'))),
                  type: 'input' as const,
                  kind: 'video' as const
                }
              ]
            }
          : {})
      },
      execStartMs: t - execMs,
      execEndMs: t
    })
  }

  /** Finishes the running prompt: history, files and the success event (for Studio's prompts). */
  finishRunning(execMs = 1000): string | undefined {
    const item = this.running.shift()
    if (!item) return undefined
    if (item.clientId === this.clientId) {
      this.record(item, execMs)
      this.emit({ type: 'executed', promptId: item.promptId, node: this.outputNode })
      this.emit({ type: 'execution_success', promptId: item.promptId })
    }
    this.pump()
    return item.promptId
  }

  /** Finishes the running prompt as far as the server's history goes, but sends no event (a missed socket). */
  finishQuietly(execMs = 1000): string | undefined {
    const item = this.running.shift()
    if (!item) return undefined
    this.record(item, execMs)
    return item.promptId
  }

  failRunning(message = 'boom'): void {
    const item = this.running.shift()
    if (!item) return
    this.addHistory({ promptId: item.promptId, status: 'error', error: message, outputs: {} })
    this.emit({ type: 'execution_error', promptId: item.promptId, message, nodeType: 'KSampler', nodeId: '3' })
    this.pump()
  }

  /** Server restart: queue, running prompt and history are gone; the files on disk stay; the socket reconnects. */
  restart(): void {
    this.pending = []
    this.running = []
    this.history_.clear()
    this.emit({ type: 'socket', state: 'closed' })
    this.emit({ type: 'socket', state: 'open' })
  }

  private pump(): void {
    if (this.autoMs === undefined || this.timer) return
    if (this.running.length === 0) this.startNext()
    if (this.running.length === 0) return
    this.timer = setTimeout(() => {
      this.timer = undefined
      this.finishRunning(this.autoMs)
    }, this.autoMs)
  }

  stopAuto(): void {
    if (this.timer) clearTimeout(this.timer)
    this.timer = undefined
    this.autoMs = undefined
  }
}

export { ComfyHttpError }
