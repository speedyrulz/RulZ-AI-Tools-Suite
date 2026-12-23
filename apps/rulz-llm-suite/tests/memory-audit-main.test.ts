// Memory use in the main process: servers that must not be spawned once they are unwanted, and buffers that must not be
// copied or kept, with the results unchanged.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import http from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { killTree } from '../src/main/engine/process'
import type { PdfJob, PdfJobResult } from '../src/main/pdf/extract'
import { runPdfJob } from '../src/main/pdf/extract'
import type { PdfReader } from '../src/main/pdf/reader'
import { ServerEmbedder } from '../src/main/rag/embedder'
import { writeVectors } from '../src/main/rag/service'
import { ApiServer } from '../src/main/server/apiServer'
import { DocumentCache, expandDocuments } from '../src/main/server/documents'
import { VoiceService, type VoiceDeps } from '../src/main/voice/service'
import { DEFAULT_VOICE_SETTINGS } from '../src/shared/voice'
import { buildPdf } from './helpers/pdfBuilder'

vi.mock('../src/main/engine/process', async (original) => ({ ...(await original<typeof import('../src/main/engine/process')>()), killTree: vi.fn() }))

afterEach(() => {
  vi.restoreAllMocks()
  vi.mocked(killTree).mockClear()
})

const fakeProc = (pid: number): ChildProcess => Object.assign(new EventEmitter(), { pid, stdout: new EventEmitter(), stderr: new EventEmitter(), exitCode: null, signalCode: null }) as unknown as ChildProcess

describe('the embedding server', () => {
  const setup = () => {
    let model = 'one.gguf'
    const exe: (() => void)[] = []
    const spawned: { model: string; pid: number }[] = []
    const embedder = new ServerEmbedder({
      resolveExe: () => new Promise<string>((r) => exe.push(() => r('llama-server'))),
      model: () => ({ path: model, gpuLayers: 0 }),
      spawnProcess: (_cmd, args) => {
        const pid = spawned.length + 1
        spawned.push({ model: args[args.indexOf('-m') + 1], pid })
        return fakeProc(pid)
      },
      fetch: (async (url: string) => (String(url).endsWith('/health') ? new Response('{}') : Response.json({ data: [{ index: 0, embedding: [1, 0] }] }))) as typeof fetch
    })
    return { embedder, exe, spawned, change: (m: string) => (model = m) }
  }

  it('spawns only the new model when it is changed while a start is under way', async () => {
    const t = setup()
    const first = t.embedder.embed(['a'])
    const stale = expect(first).rejects.toThrow(/start was cancelled/)
    t.change('two.gguf')
    const second = t.embedder.embed(['b'])
    const shared = t.embedder.embed(['c'])
    expect(t.exe).toHaveLength(2)
    // The newer start first, so the stale one comes to its spawn when there is a server to disturb.
    t.exe[1]()
    await expect(second).resolves.toHaveLength(1)
    await expect(shared).resolves.toHaveLength(1)
    t.exe[0]()
    await stale
    expect(t.spawned).toEqual([{ model: 'two.gguf', pid: 1 }])
    expect(killTree).not.toHaveBeenCalled()
    t.embedder.dispose()
    expect(killTree).toHaveBeenCalledTimes(1)
    expect(vi.mocked(killTree).mock.calls[0][0]).toBe(1)
  })

  it('spawns nothing when it is disposed while a start is under way', async () => {
    const t = setup()
    const stale = expect(t.embedder.embed(['a'])).rejects.toThrow(/start was cancelled/)
    t.embedder.dispose()
    t.exe[0]()
    await stale
    expect(t.spawned).toEqual([])
  })
})

describe('whisper-server', () => {
  const setup = () => {
    let language = 'en'
    const spawned: string[] = []
    const voice = new VoiceService({
      dataDir: tmpdir(),
      settings: () => ({ ...DEFAULT_VOICE_SETTINGS, language }),
      resolveEngineExe: async () => 'llama-server',
      onAudio: () => undefined,
      onDownload: () => undefined,
      spawnProcess: (_cmd, args) => {
        spawned.push(args[args.indexOf('-l') + 1])
        return fakeProc(spawned.length)
      },
      fetch: (async () => new Response('ok')) as unknown as typeof fetch
    } satisfies VoiceDeps)
    const start = (): Promise<string> => (voice as unknown as { startWhisper(s: string, m: string): Promise<string> }).startWhisper('whisper-server', 'model.bin')
    return { voice, start, spawned, change: (l: string) => (language = l) }
  }

  it('spawns nothing when it is disposed while a start is under way', async () => {
    const t = setup()
    const stale = expect(t.start()).rejects.toThrow(/start was cancelled/)
    t.voice.dispose()
    await stale
    expect(t.spawned).toEqual([])
  })

  it('spawns only the new settings when they change while a start is under way', async () => {
    const t = setup()
    const stale = expect(t.start()).rejects.toThrow(/start was cancelled/)
    t.change('de')
    await expect(t.start()).resolves.toMatch(/^http:/)
    await stale
    expect(t.spawned).toEqual(['de'])
    t.voice.dispose()
    expect(killTree).toHaveBeenCalledTimes(1)
  })
})

describe('documents in API requests', () => {
  it('hands the decoded file to the reader without a copy, and reads it again when it is sent again', async () => {
    const given: boolean[] = []
    const reader: PdfReader = {
      run: (data: Uint8Array, job: PdfJob): Promise<PdfJobResult> => {
        // Uint8Array.from() would make a plain array of the Buffer.
        given.push(Buffer.isBuffer(data))
        const own = Uint8Array.from(data)
        // Taken over, as the worker reader does.
        if (data.byteOffset === 0 && data.byteLength === data.buffer.byteLength) structuredClone(data.buffer, { transfer: [data.buffer as ArrayBuffer] })
        return runPdfJob(own, job)
      }
    }
    const file_data = buildPdf([['The answer is 42.']]).toString('base64')
    const request = { model: 'm', messages: [{ role: 'user', content: [{ type: 'file', file: { file_data } }] }] }
    const first = await expandDocuments('/v1/chat/completions', request, { reader, vision: false })
    const second = await expandDocuments('/v1/chat/completions', request, { reader, vision: false })
    expect(given).toEqual([true, true])
    expect(JSON.stringify(first!.json)).toContain('The answer is 42.')
    expect(second!.json).toEqual(first!.json)
  })

  const server = (port: number): ApiServer =>
    new ApiServer({
      getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: false }),
      getModels: () => [],
      instances: { list: () => [] },
      onStatus: () => undefined,
      onRequest: () => undefined
    } as unknown as ConstructorParameters<typeof ApiServer>[0])

  it('keeps no parsed documents once the server is stopped', async () => {
    const s = server(0)
    const cache = (s as unknown as { documents: DocumentCache }).documents
    cache.set('k', { items: [{ kind: 'text', text: 'x'.repeat(100) }], attrs: '', pages: 0, images: 0 })
    await s.stop()
    expect(cache.size).toBe(0)
    expect((cache as unknown as { chars: number }).chars).toBe(0)
  })

  it('does not keep the pieces of a request body once it is joined', async () => {
    const probe = http.createServer()
    await new Promise<void>((r) => probe.listen(0, '127.0.0.1', r))
    const port = (probe.address() as { port: number }).port
    await new Promise<void>((r) => probe.close(() => r()))
    const s = server(port)
    await s.start()
    try {
      const body = JSON.stringify({ model: 'none', messages: [{ role: 'user', content: 'piece '.repeat(50_000) }] })
      const concat = Buffer.concat.bind(Buffer)
      let pieces: readonly Uint8Array[] | null = null
      vi.spyOn(Buffer, 'concat').mockImplementation((list, length) => {
        const out = concat(list, length)
        if (out.toString() === body) pieces = list
        return out
      })
      await (await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body })).text()
      expect(pieces).toEqual([])
    } finally {
      await s.stop()
    }
  })
})

describe('the vectors file', () => {
  let dir: string
  beforeEach(() => (dir = mkdtempSync(join(tmpdir(), 'rulz-mem-'))))
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  it.each([
    ['nothing', 0, 0],
    ['no numbers', 3, 0],
    ['one block', 3, 64],
    ['several blocks', 1000, 700],
    ['exactly two blocks', 1024, 512],
    ['vectors bigger than a block', 300_000, 3]
  ])('holds the vectors one after the other: %s', async (_name, dim, count) => {
    const vecs = Array.from({ length: count }, (_, i) => Float32Array.from({ length: dim }, (_, k) => i + k / 7))
    const flat = new Float32Array(count * dim)
    vecs.forEach((v, i) => flat.set(v, i * dim))
    await writeVectors(join(dir, 'v.bin'), vecs, dim)
    expect(readFileSync(join(dir, 'v.bin')).equals(Buffer.from(flat.buffer))).toBe(true)
  })
})
