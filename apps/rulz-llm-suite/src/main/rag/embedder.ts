// Document folders (0.80.0): the embedding model runs as its own small llama-server (--embedding), on the CPU unless
// GPU layers are set (with 0 the GPUs are hidden from it, so it takes no VRAM at all). Started on first use and stopped
// after a few idle minutes.
import { spawn, type ChildProcess } from 'node:child_process'
import { basename } from 'node:path'
import { cutAt } from '@shared/tools'
import { engineEnv, freePort, killTree } from '../engine/process'

export const EMBED_BATCH = 16
const MAX_TOKENS = 8192
const IDLE_MS = 5 * 60_000
const START_TIMEOUT_MS = 180_000

export interface Embedder {
  /** Unit-length vectors, one per text, in order. */
  embed(texts: string[], signal?: AbortSignal): Promise<Float32Array[]>
  /** The model's name, for the index (null until one is chosen). */
  name(): string | null
  dispose(): void
}

export interface EmbeddingModel {
  path: string
  gpuLayers: number
  /** The model's own context length from its file, when known. */
  contextLength?: number | null
}

export interface ServerEmbedderDeps {
  resolveExe: () => Promise<string>
  /** The embedding model's file and settings, or null when none is chosen. */
  model: () => EmbeddingModel | null
  spawnProcess?: (cmd: string, args: string[], env: NodeJS.ProcessEnv) => ChildProcess
  fetch?: typeof fetch
  log?: (line: string) => void
}

export function normalize(v: number[]): Float32Array {
  let n = 0
  for (const x of v) n += x * x
  const s = n > 0 ? 1 / Math.sqrt(n) : 0
  return Float32Array.from(v, (x) => x * s)
}

/**
 * Tokens per text (and so per batch) that the server is sized for. llama-server refuses a text longer than the model's own
 * context anyway, but would still reserve memory (VRAM with GPU layers) for a batch of the size it is given.
 * Never less than the model's context: that would split texts that fit, which changes their vectors.
 */
export function embedBatchTokens(contextLength?: number | null): number {
  return contextLength && contextLength > 0 ? Math.min(MAX_TOKENS, contextLength) : MAX_TOKENS
}

/** llama-server arguments for an embedding server. */
export function embedServerArgs(model: string, port: number, gpuLayers: number, contextLength?: number | null): string[] {
  const n = String(embedBatchTokens(contextLength))
  return ['-m', model, '--embedding', '--host', '127.0.0.1', '--port', String(port), '--n-gpu-layers', String(gpuLayers), '-c', n, '-b', n, '-ub', n, '--parallel', '1']
}

/** llama-server's refusal of a text longer than the model's context (512 tokens for many embedding models). */
const TOO_LONG = /exceed_context_size|context size|too large to process/i
class TooLongError extends Error {}

const modelName = (path: string): string => basename(path).replace(/\.(?:gguf|basalt)$/i, '')

export class ServerEmbedder implements Embedder {
  private proc: ChildProcess | null = null
  private running: { key: string; ready: Promise<string> } | null = null
  private idle: NodeJS.Timeout | null = null
  private busy = 0
  /** Goes up with every dispose(), so that a start still under way can tell that it is not wanted any more. */
  private generation = 0
  private tail: string[] = []

  constructor(private readonly deps: ServerEmbedderDeps) {}

  name(): string | null {
    const m = this.deps.model()
    return m ? modelName(m.path) : null
  }

  private start(model: EmbeddingModel): Promise<string> {
    const key = `${model.path}|${model.gpuLayers}|${embedBatchTokens(model.contextLength)}`
    if (this.running?.key === key) return this.running.ready
    this.dispose()
    const generation = this.generation
    const ready = (async () => {
      const exe = await this.deps.resolveExe()
      const port = await freePort()
      // Disposed or replaced meanwhile: a server spawned now would not be tracked, and would hold its memory until the app closes.
      if (generation !== this.generation) throw new Error('The embedding server start was cancelled: it was stopped or the embedding model changed. Try again.')
      const env = { ...engineEnv() }
      // CPU only: hide the GPUs, so a CUDA build does not take memory on them either. An empty value does not hide them on Windows.
      if (model.gpuLayers === 0) env.CUDA_VISIBLE_DEVICES = '-1'
      const args = embedServerArgs(model.path, port, model.gpuLayers, model.contextLength)
      this.deps.log?.(`$ ${exe} ${args.join(' ')}`)
      const proc = this.deps.spawnProcess ? this.deps.spawnProcess(exe, args, env) : spawn(exe, args, { env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
      this.proc = proc
      this.tail = []
      const keep = (d: Buffer | string): void => {
        for (const l of String(d).split(/\r?\n/)) if (l.trim()) this.tail.push(l)
        if (this.tail.length > 12) this.tail.splice(0, this.tail.length - 12)
      }
      proc.stdout?.on('data', keep)
      proc.stderr?.on('data', keep)
      let exited: string | null = null
      proc.once('exit', (code) => {
        exited = `The embedding server ended (exit code ${code}). ${this.tail.slice(-3).join(' ')}`.trim()
        if (this.proc === proc) {
          this.proc = null
          this.running = null
        }
      })
      proc.once('error', (e) => (exited = `The embedding server could not start: ${e.message}`))
      const base = `http://127.0.0.1:${port}`
      const f = this.deps.fetch ?? fetch
      const until = Date.now() + START_TIMEOUT_MS
      while (Date.now() < until) {
        if (exited) throw new Error(exited)
        try {
          const r = await f(`${base}/health`, { signal: AbortSignal.timeout(2000) })
          if (r.ok) {
            return base
          }
        } catch {
          // not up yet
        }
        await new Promise((r) => setTimeout(r, 300))
      }
      throw new Error('The embedding server did not start within 3 minutes.')
    })()
    this.running = { key, ready }
    ready.catch(() => {
      if (this.running?.ready === ready) this.dispose()
    })
    return ready
  }

  async embed(texts: string[], signal?: AbortSignal): Promise<Float32Array[]> {
    const model = this.deps.model()
    if (!model) throw new Error('Choose an embedding model in Settings ▸ Document folders first.')
    // Basalt makes no embeddings, and llama-server cannot open its files.
    if (/\.basalt$/i.test(model.path)) throw new Error(`${modelName(model.path)} is a Basalt pack; document folders need a GGUF model. Choose another embedding model in Settings ▸ Document folders.`)
    this.busy++
    if (this.idle) clearTimeout(this.idle)
    try {
      const base = await this.start(model)
      const f = this.deps.fetch ?? fetch
      const request = async (batch: string[]): Promise<Float32Array[]> => {
        signal?.throwIfAborted()
        const res = await f(`${base}/v1/embeddings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input: batch, encoding_format: 'float' }),
          signal
        })
        if (!res.ok) {
          const body = await res.text()
          throw new (TOO_LONG.test(body) ? TooLongError : Error)(`The embedding server answered ${res.status}: ${body.slice(0, 300)}`)
        }
        const j = (await res.json()) as { data?: { index?: number; embedding?: number[] }[] }
        const data = [...(j.data ?? [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
        if (data.length !== batch.length || data.some((d) => !Array.isArray(d.embedding))) throw new Error('The embedding server gave an unexpected answer. Is the chosen model an embedding model?')
        return data.map((d) => normalize(d.embedding!))
      }
      // A batch with a text that is too long goes one text at a time, and that text in halves whose vectors are averaged.
      const embedAll = async (batch: string[]): Promise<Float32Array[]> => {
        try {
          return await request(batch)
        } catch (e) {
          if (!(e instanceof TooLongError)) throw e
          if (batch.length > 1) {
            const each: Float32Array[] = []
            for (const t of batch) each.push(...(await embedAll([t])))
            return each
          }
          const [text] = batch
          if (text.length < 40) throw e
          const mid = cutAt(text, text.length >> 1)
          const [a] = await embedAll([text.slice(0, mid)])
          const [b] = await embedAll([text.slice(mid)])
          return [normalize(Array.from(a, (x, i) => x + b[i]))]
        }
      }
      const out: Float32Array[] = []
      for (let i = 0; i < texts.length; i += EMBED_BATCH) out.push(...(await embedAll(texts.slice(i, i + EMBED_BATCH))))
      return out
    } finally {
      this.busy--
      if (!this.busy) {
        this.idle = setTimeout(() => this.dispose(), IDLE_MS)
        this.idle.unref?.()
      }
    }
  }

  dispose(sync = false): void {
    this.generation++
    if (this.idle) clearTimeout(this.idle)
    this.idle = null
    const p = this.proc
    this.proc = null
    this.running = null
    if (p) killTree(p.pid, sync)
  }
}
