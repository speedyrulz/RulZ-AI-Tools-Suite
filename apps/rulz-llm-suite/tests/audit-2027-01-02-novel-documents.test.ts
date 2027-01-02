// Document folders: files that stay unreadable, a folder that comes back, a folder list that cannot be saved, searches
// that could not look everywhere, and what is read from Word files and PDFs. Also adventures that cannot be read.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, promises as fs, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { strToU8, zipSync } from 'fflate'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_RAG_SETTINGS, type RagFolder } from '@shared/rag'
import { AdventureStore } from '../src/main/adventure/store'
import { readOffice } from '../src/main/pdf/office'
import { matchesOnPage, PdfProblem } from '../src/main/pdf/text'
import { ServerEmbedder, type Embedder } from '../src/main/rag/embedder'
import { documentRetriever } from '../src/main/rag/retriever'
import { RagService, type RagDeps } from '../src/main/rag/service'

const h = vi.hoisted(() => ({ watchers: [] as { path: string; fail: () => void; closed: boolean }[] }))
vi.mock('node:fs', async (original) => {
  const real = await original<typeof import('node:fs')>()
  const watch = (path: string): unknown => {
    if (!real.existsSync(path)) throw new Error('ENOENT')
    let onError = (): void => undefined
    const w = { path, closed: false, fail: () => onError() }
    h.watchers.push(w)
    return { on: (_e: string, fn: () => void) => void (onError = fn), close: () => void (w.closed = true) }
  }
  return { ...real, watch, default: { ...real, watch } }
})

let root = ''
let docs = ''
let model = 'model-a'
let dim = 2
let embed: Embedder['embed']
const embedder: Embedder = { name: () => model, embed: (t, s) => embed(t, s), dispose: () => undefined }
const service = (extra: Partial<RagDeps> = {}): RagService => new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined, ...extra })
const added = async (rag: RagService): Promise<RagFolder> => {
  const r = await rag.add(docs)
  await rag.idle()
  if (!r.ok) throw new Error(r.error)
  return r.folder
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'rulz-docs-'))
  docs = join(root, 'docs')
  mkdirSync(docs)
  model = 'model-a'
  dim = 2
  embed = async (t) => t.map(() => new Float32Array(dim).fill(0.5))
  h.watchers.length = 0
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
})

describe('the index of a document folder', () => {
  it('reads a password-protected or damaged file again only when it changed', async () => {
    writeFileSync(join(docs, 'a.txt'), 'Plain text.')
    writeFileSync(join(docs, 'locked.pdf'), '%PDF-1.7')
    writeFileSync(join(docs, 'slow.pdf'), '%PDF-1.7')
    const reads: string[] = []
    const readPdf: RagDeps['readPdf'] = async (path) => {
      reads.push(path.includes('locked') ? 'locked' : 'slow')
      throw path.includes('locked') ? new PdfProblem('password', 'This PDF is password-protected.') : new PdfProblem('timeout', 'Too slow.')
    }
    const { id } = await added(service({ readPdf }))
    const again = async (): Promise<RagService> => {
      const rag = service({ readPdf })
      await rag.init()
      rag.reindex(id)
      await rag.idle()
      return rag
    }
    reads.length = 0
    expect((await again()).list()[0]).toMatchObject({ files: 1, skipped: 2 })
    // One that may be readable next time is still tried.
    expect(reads).toEqual(['slow'])
    writeFileSync(join(docs, 'locked.pdf'), '%PDF-1.7 saved again')
    await again()
    expect(reads.filter((r) => r === 'locked')).toHaveLength(1)
  })

  it('gives no line numbers for a web page, as they would be those of its text', async () => {
    writeFileSync(join(docs, 'page.html'), '<html>\n<head>\n<title>t</title>\n</head>\n<body>\n<p>Knives are in the drawer.</p>\n</body>\n</html>')
    writeFileSync(join(docs, 'a.txt'), 'Knives are in the drawer.')
    const rag = service()
    const { id } = await added(rag)
    const hits = await rag.search([id], 'knives', 5)
    expect(hits.find((x) => x.file === 'page.html')).toMatchObject({ text: expect.stringContaining('Knives') })
    expect(hits.find((x) => x.file === 'page.html')).not.toHaveProperty('lines')
    expect(hits.find((x) => x.file === 'a.txt')).toMatchObject({ lines: [1, 1] })
  })

  it('is watched once a folder that was missing at the start is back, and after watching it failed', async () => {
    writeFileSync(join(docs, 'a.txt'), 'First.')
    const first = service({ watch: true })
    const { id } = await added(first)
    first.dispose()
    renameSync(docs, `${docs}-away`)
    h.watchers.length = 0
    const rag = service({ watch: true })
    await rag.init()
    expect(h.watchers).toHaveLength(0)
    renameSync(`${docs}-away`, docs)
    const update = async (): Promise<void> => {
      rag.reindex(id)
      await rag.idle()
    }
    await update()
    expect(h.watchers).toMatchObject([{ path: docs, closed: false }])
    await update()
    expect(h.watchers).toHaveLength(1)
    h.watchers[0].fail()
    expect(h.watchers[0].closed).toBe(true)
    await update()
    expect(h.watchers).toHaveLength(2)
    // Gone and back again while the app runs.
    renameSync(docs, `${docs}-away`)
    await update()
    expect(rag.list()[0].error).toBe('The folder is gone.')
    expect(h.watchers[1].closed).toBe(true)
    renameSync(`${docs}-away`, docs)
    await update()
    expect(h.watchers).toHaveLength(3)
    rag.dispose()
  })

  it('says so when the list of folders cannot be saved, and keeps things as they were', async () => {
    writeFileSync(join(docs, 'a.txt'), 'First.')
    const rag = service()
    await rag.init()
    const full = (): unknown => vi.spyOn(fs, 'writeFile').mockRejectedValue(Object.assign(new Error('no space left on the disk'), { code: 'ENOSPC' }))
    full()
    expect(await rag.add(docs)).toMatchObject({ ok: false, error: expect.stringContaining('no space left') })
    expect(rag.list()).toEqual([])
    vi.restoreAllMocks()
    const { id } = await added(rag)
    full()
    await expect(rag.remove(id)).rejects.toThrow('no space left')
    vi.restoreAllMocks()
    expect(await rag.search([id], 'first', 1)).toHaveLength(1)
    await rag.remove(id)
    expect(rag.list()).toEqual([])
    expect(existsSync(join(root, 'data', id))).toBe(false)
    const reopened = service()
    await reopened.init()
    expect(reopened.list()).toEqual([])
  })
})

describe('a search of document folders', () => {
  const settings = { ...DEFAULT_RAG_SETTINGS, allowCloud: false }
  const signal = (): AbortSignal => new AbortController().signal

  it('tells why a folder was not searched', async () => {
    writeFileSync(join(docs, 'a.txt'), 'The launch code is 4711.')
    const rag = service()
    const { id } = await added(rag)
    const ask = documentRetriever(rag, () => settings)
    const good = await ask([id], 'launch code', false, signal())
    expect(good.sources).toHaveLength(1)
    expect(good).not.toHaveProperty('note')
    dim = 3
    expect(await ask([id], 'launch code', false, signal())).toMatchObject({ block: '', sources: [], note: expect.stringMatching(/"docs" was not searched.*same name/) })
    model = 'model-b'
    expect(await ask([id], 'launch code', false, signal())).toMatchObject({ block: '', sources: [], note: expect.stringMatching(/"docs" was not searched.*another embedding model/) })
    expect(await ask([id], 'launch code', true, signal())).toMatchObject({ sources: [], note: expect.stringContaining('OpenRouter') })
    // A folder that was removed is still ticked in the chats that used it.
    await rag.remove(id)
    for (const cloud of [false, true]) expect(await ask([id], 'launch code', cloud, signal())).toEqual({ block: '', sources: [] })
  })

  it('tells that it failed, but not when the reply was stopped', async () => {
    writeFileSync(join(docs, 'a.txt'), 'The launch code is 4711.')
    const rag = service()
    const { id } = await added(rag)
    const ask = documentRetriever(rag, () => settings)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    embed = async () => {
      throw new Error('The embedding server ended.')
    }
    expect(await ask([id], 'launch code', false, signal())).toMatchObject({ block: '', sources: [], note: expect.stringContaining('The embedding server ended.') })
    expect(await ask([id], 'launch code', false, AbortSignal.abort())).toEqual({ block: '', sources: [] })
  })

  it('lets the rest of the app go on while it compares a big folder, and can be stopped there', async () => {
    writeFileSync(join(docs, 'a.txt'), `${'word '.repeat(240)}\n\n`.repeat(700))
    const rag = service()
    const folder = await added(rag)
    expect(rag.list()[0].chunks).toBeGreaterThan(600)
    // Every look at the clock finds that much time has passed.
    let now = 0
    vi.spyOn(performance, 'now').mockImplementation(() => (now += 100))
    const ctrl = new AbortController()
    embed = async (t) => {
      setImmediate(() => ctrl.abort())
      return t.map(() => new Float32Array(dim).fill(0.5))
    }
    await expect(rag.search([folder.id], 'word', 3, ctrl.signal)).rejects.toThrow()
  })
})

it('an embedding server without GPU layers is started with the GPUs hidden in the way that works on Windows', async () => {
  const envs: NodeJS.ProcessEnv[] = []
  const proc = Object.assign(new EventEmitter(), { pid: undefined, stdout: null, stderr: null }) as unknown as ChildProcess
  const server = new ServerEmbedder({
    resolveExe: async () => 'llama-server',
    model: () => ({ path: 'bge-small.gguf', gpuLayers: 0 }),
    spawnProcess: (_exe, _args, env) => (envs.push(env), proc),
    fetch: (async (url: string) => (String(url).endsWith('/health') ? new Response('{}') : Response.json({ data: [{ index: 0, embedding: [1, 0] }] }))) as typeof fetch
  })
  await server.embed(['a'])
  server.dispose()
  expect(envs.map((e) => e.CUDA_VISIBLE_DEVICES)).toEqual(['-1'])
})

describe('text read from documents', () => {
  const docx = (body: string): Uint8Array => zipSync({ 'word/document.xml': strToU8(`<w:document><w:body>${body}</w:body></w:document>`) })

  it('keeps the non-breaking hyphens of a Word file', async () => {
    const r = await readOffice(docx('<w:p><w:r><w:t>Call 555</w:t></w:r><w:r><w:noBreakHyphen/><w:t>1234</w:t></w:r></w:p>'), {})
    expect(r.text).toContain('Call 555-1234')
  })

  it('leaves out what Track Changes deleted, hyphens and tabs too', async () => {
    const r = await readOffice(docx('<w:p><w:r><w:t>Call</w:t></w:r><w:del><w:r><w:noBreakHyphen/><w:tab/><w:delText>me</w:delText></w:r></w:del><w:r><w:t> now</w:t></w:r></w:p>'), {})
    expect(r.text.trim()).toBe('Call now')
  })

  it('a PDF that failed for an unknown reason is not taken for a damaged one, which would never be read again', async () => {
    const codeFor = async (error: Error): Promise<string> => {
      vi.resetModules()
      vi.doMock('pdfjs-dist/legacy/build/pdf.mjs', () => ({ getDocument: () => ({ promise: Promise.reject(error), destroy: async () => undefined }) }))
      const { runPdfJob } = await import('../src/main/pdf/extract')
      return runPdfJob(strToU8('%PDF-1.7'), { type: 'text' } as never, {}).then(() => 'read', (e: PdfProblem) => e.code)
    }
    try {
      expect(await codeFor(new RangeError('Array buffer allocation failed'))).toBe('crash')
      expect(await codeFor(Object.assign(new Error('bad'), { name: 'InvalidPDFException' }))).toBe('damaged')
    } finally {
      vi.doUnmock('pdfjs-dist/legacy/build/pdf.mjs')
      vi.resetModules()
    }
  })

  it('has a paragraph moved with Track Changes once, at its new place', async () => {
    const moved = '<w:r><w:t>Moved line.</w:t></w:r>'
    const mark = (name: string): string => `<w:pPr><w:rPr><w:${name} w:id="1"/></w:rPr></w:pPr>`
    const r = await readOffice(docx(`<w:p>${mark('moveFrom')}<w:moveFrom>${moved}</w:moveFrom></w:p><w:p><w:r><w:t>Middle.</w:t></w:r></w:p><w:p>${mark('moveTo')}<w:moveTo>${moved}</w:moveTo></w:p>`), {})
    expect(r.text).toMatch(/Middle\.\s+Moved line\.\s*$/)
    expect(r.text.match(/Moved line/g)).toHaveLength(1)
  })

  it('shows the match of a PDF search after Turkish capitals, and finds capitals with plain letters', () => {
    expect(matchesOnPage(1, `${'İ'.repeat(150)} the treaty was signed ${'x'.repeat(400)}`, 'treaty')!.snippets[0]).toContain('treaty')
    expect(matchesOnPage(1, 'Flights to İstanbul', 'istanbul')).toMatchObject({ count: 1 })
    expect(matchesOnPage(1, 'ο δρόμος ΟΔΟΣ', 'οδος')).toMatchObject({ count: 1 })
  })
})

it('the list of adventures counts the ones that could not be read', async () => {
  const dir = join(root, 'adventures')
  const store = new AdventureStore({ dir })
  expect(await store.list()).toEqual([])
  const adv = await store.create({ title: 'One' })
  // A folder in the place of a file cannot be read, as a locked file cannot.
  mkdirSync(join(dir, 'locked-file-1234.json'))
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  expect((await store.list()).map((m) => m.id)).toEqual([adv.id])
  expect(store.unread()).toBe(1)
  rmSync(join(dir, 'locked-file-1234.json'), { recursive: true })
  await store.list()
  expect(store.unread()).toBe(0)
  vi.spyOn(fs, 'readdir').mockRejectedValue(Object.assign(new Error('locked'), { code: 'EBUSY' }))
  await expect(store.list()).rejects.toThrow('locked')
})
