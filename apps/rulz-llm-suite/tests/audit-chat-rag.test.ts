// The document index when the embedding server refuses one part, when the model is changed while indexing, when files
// and folders change, and the headings of parts that start with overlap.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, promises as fs, readdirSync, readFileSync, renameSync, rmdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join, parse } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { chunkText } from '../src/main/rag/chunk'
import { normalize, ServerEmbedder, type Embedder } from '../src/main/rag/embedder'
import { RagService, watchMatters } from '../src/main/rag/service'

describe('the document index', () => {
  let root: string
  let docs: string
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-rag-audit-'))
    docs = join(root, 'docs')
    mkdirSync(docs)
  })
  afterEach(() => rmSync(root, { recursive: true, force: true }))

  it('indexes a part longer than the model takes in pieces, and the other files as they are', async () => {
    writeFileSync(join(docs, 'a.txt'), 'plain notes about tomatoes')
    writeFileSync(join(docs, 'dense.txt'), 'DENSE '.repeat(200))
    writeFileSync(join(docs, 'z.txt'), 'plain notes about knives')
    const sent: string[] = []
    // llama-server with a model of 512 tokens: a request with a longer text is refused as a whole.
    const f = (async (url: string, init?: RequestInit) => {
      if (String(url).endsWith('/health')) return new Response('{}')
      const { input } = JSON.parse(String(init!.body)) as { input: string[] }
      if (input.some((t) => t.length > 512)) return new Response('{"error":{"code":400,"message":"request (1201 tokens) exceeds the available context size (512 tokens), try increasing it","type":"exceed_context_size_error"}}', { status: 400 })
      sent.push(...input)
      return Response.json({ data: input.map((t, index) => ({ index, embedding: t.includes('knives') ? [0, 1] : [1, 0] })) })
    }) as typeof fetch
    const proc = Object.assign(new EventEmitter(), { pid: undefined, stdout: null, stderr: null }) as unknown as ChildProcess
    const embedder = new ServerEmbedder({ resolveExe: async () => 'llama-server', model: () => ({ path: 'bge-small.gguf', gpuLayers: 0 }), spawnProcess: () => proc, fetch: f })
    try {
      const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
      await s.add(docs)
      await s.idle()
      expect(s.list()[0]).toMatchObject({ state: 'idle', files: 3, skipped: 0 })
      // Nothing of the long part is left out.
      expect(sent.filter((t) => t.includes('DENSE')).join('').trim()).toBe('DENSE '.repeat(200).trim())
      const hits = await s.search([s.list()[0].id], 'knives', 5)
      expect(hits[0]).toMatchObject({ file: 'z.txt', score: 1 })
      expect(hits).toHaveLength(3)
    } finally {
      embedder.dispose()
    }
  })

  it('still stops at any other answer of the embedding server', async () => {
    let calls = 0
    const f = (async (url: string) => {
      if (String(url).endsWith('/health')) return new Response('{}')
      calls++
      return new Response('{"error":{"code":400,"message":"Pooling type \'none\' is not OAI compatible"}}', { status: 400 })
    }) as typeof fetch
    const proc = Object.assign(new EventEmitter(), { pid: undefined, stdout: null, stderr: null }) as unknown as ChildProcess
    const embedder = new ServerEmbedder({ resolveExe: async () => 'llama-server', model: () => ({ path: 'chat.gguf', gpuLayers: 0 }), spawnProcess: () => proc, fetch: f })
    try {
      await expect(embedder.embed(['a'.repeat(1000), 'b'])).rejects.toThrow(/Pooling type/)
      expect(calls).toBe(1)
    } finally {
      embedder.dispose()
    }
  })

  it('does not store vectors of two models as one index when the model is changed while indexing', async () => {
    for (const n of ['a', 'b', 'c']) writeFileSync(join(docs, `${n}.txt`), `notes ${n}`)
    let model = 'one'
    let calls = 0
    const embedder: Embedder = {
      name: () => model,
      dispose: () => undefined,
      embed: async (texts) => {
        const v = model === 'one' ? [1, 0] : [0, 1]
        if (++calls === 1) model = 'two'
        return texts.map(() => normalize(v))
      }
    }
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    await s.add(docs)
    await s.idle()
    // The user goes back to the first model: every hit must have been embedded with it.
    model = 'one'
    const id = s.list()[0].id
    expect(s.list()[0]).toMatchObject({ state: 'error', error: expect.stringContaining('changed while indexing') })
    expect(await s.search([id], 'notes', 5)).toEqual([])
    s.reindex(id)
    await s.idle()
    expect((await s.search([id], 'notes', 5)).map((h) => h.score)).toEqual([1, 1, 1])
  })

  it('takes the root of a drive', async () => {
    // Without an embedding model the folder is only listed: nothing on the disk is read.
    const embedder: Embedder = { name: () => null, dispose: () => undefined, embed: async () => [] }
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    const drive = parse(root).root
    expect(await s.add(drive)).toMatchObject({ ok: true, folder: { path: drive } })
    await s.idle()
  })
})

describe('changes in a document folder', () => {
  it('counts files it reads and folders that come, go or are renamed', () => {
    expect(watchMatters('change', 'sub\\a.md')).toBe(true)
    expect(watchMatters('rename', 'notes')).toBe(true)
    expect(watchMatters('rename', 'sub/notes')).toBe(true)
    expect(watchMatters('change', 'notes')).toBe(false)
    // Unknown extension: a file, or a folder with a dot in its name.
    expect(watchMatters('rename', 'photo.jpg')).toBe('folder')
    expect(watchMatters('change', 'photo.jpg')).toBe(false)
    expect(watchMatters('rename', 'node_modules/x')).toBe(false)
    expect(watchMatters('rename', '.git')).toBe(false)
  })

  it('takes in what changed while the app was closed, but starts no full index for another model', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-rag-audit-'))
    try {
      const docs = join(root, 'docs')
      mkdirSync(docs)
      writeFileSync(join(docs, 'a.txt'), 'one')
      writeFileSync(join(docs, 'b.txt'), 'two')
      let model = 'm'
      let sent: string[] = []
      const embedder: Embedder = { name: () => model, dispose: () => undefined, embed: async (t) => (sent.push(...t), t.map(() => normalize([1, 0]))) }
      const open = async (): Promise<RagService> => {
        const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
        await s.init()
        return s
      }
      const first = await open()
      await first.add(docs)
      await first.idle()
      rmSync(join(docs, 'a.txt'))
      writeFileSync(join(docs, 'c.txt'), 'three')
      sent = []
      const second = await open()
      second.catchUp()
      await second.idle()
      expect(sent).toEqual(['three'])
      expect((await second.search([second.list()[0].id], 'q', 5)).map((h) => h.file).sort()).toEqual(['b.txt', 'c.txt'])
      // Only a file removed: nothing to embed, but its parts must go.
      rmSync(join(docs, 'b.txt'))
      const third = await open()
      third.catchUp()
      await third.idle()
      expect((await third.search([third.list()[0].id], 'q', 5)).map((h) => h.file)).toEqual(['c.txt'])
      sent = []
      model = 'other'
      const fourth = await open()
      fourth.catchUp()
      await fourth.idle()
      expect(sent).toEqual([])
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })
})

describe('a watched document folder', () => {
  it('follows a folder with a dot in its name that is moved in, renamed and moved out', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-rag-watch-'))
    const docs = join(root, 'docs')
    mkdirSync(docs)
    writeFileSync(join(docs, 'a.txt'), 'plain notes')
    mkdirSync(join(root, 'v1.2'))
    writeFileSync(join(root, 'v1.2', 'b.txt'), 'more notes')
    const embedder: Embedder = { name: () => 'one', dispose: () => undefined, embed: async (texts) => texts.map(() => normalize([1, 0])) }
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined, watch: true })
    const files = async (): Promise<string[]> => (await s.search([s.list()[0].id], 'notes', 9)).map((h) => h.file).sort()
    try {
      await s.add(docs)
      await s.idle()
      expect(await files()).toEqual(['a.txt'])
      renameSync(join(root, 'v1.2'), join(docs, 'v1.2'))
      await vi.waitFor(async () => expect(await files()).toEqual(['a.txt', 'v1.2/b.txt']), { timeout: 15_000, interval: 100 })
      renameSync(join(docs, 'v1.2'), join(docs, 'v1.3'))
      await vi.waitFor(async () => expect(await files()).toEqual(['a.txt', 'v1.3/b.txt']), { timeout: 15_000, interval: 100 })
      await s.idle()
      renameSync(join(docs, 'v1.3'), join(root, 'v1.3'))
      await vi.waitFor(async () => expect(await files()).toEqual(['a.txt']), { timeout: 15_000, interval: 100 })
    } finally {
      s.dispose()
      await s.idle()
      rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  })
})

describe('the files of an index that Windows does not let go of', () => {
  let root: string
  beforeEach(() => (root = mkdtempSync(join(tmpdir(), 'rulz-rag-locked-'))))
  afterEach(() => {
    vi.restoreAllMocks()
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  })
  const setup = async (): Promise<{ s: RagService; docs: string; files: () => Promise<string[]> }> => {
    const docs = join(root, 'docs')
    mkdirSync(docs)
    writeFileSync(join(docs, 'a.txt'), 'plain notes')
    const embedder: Embedder = { name: () => 'one', dispose: () => undefined, embed: async (texts) => texts.map(() => normalize([1, 0])) }
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    await s.add(docs)
    await s.idle()
    return { s, docs, files: async () => (await s.search([s.list()[0].id], 'notes', 9)).map((h) => h.file).sort() }
  }
  const locked = (path: unknown): Error => Object.assign(new Error(`EPERM: operation not permitted, rename '${String(path)}'`), { code: 'EPERM' })

  it('are replaced once the lock is gone, also the list of folders', async () => {
    const { s, docs, files } = await setup()
    const rename = fs.rename.bind(fs)
    const refused = new Map<string, number>()
    vi.spyOn(fs, 'rename').mockImplementation(async (from, to) => {
      const name = basename(String(to))
      refused.set(name, (refused.get(name) ?? 0) + 1)
      if (refused.get(name)! <= 2) throw locked(to)
      return rename(from, to)
    })
    writeFileSync(join(docs, 'b.txt'), 'more notes')
    s.reindex(s.list()[0].id)
    await s.idle()
    expect(s.list()[0].error).toBeUndefined()
    expect(await files()).toEqual(['a.txt', 'b.txt'])
    expect(Object.fromEntries(refused)).toEqual({ 'vectors.bin': 3, 'index.json': 3, 'folders.json': 3 })
    expect(JSON.parse(readFileSync(join(root, 'data', 'folders.json'), 'utf8'))[0].files).toBe(2)
    expect(readdirSync(join(root, 'data', s.list()[0].id)).sort()).toEqual(['index.json', 'vectors.bin'])
  })

  it('are not opened by a search while they are replaced, and one that stays locked leaves the old index', async () => {
    const { s, docs, files } = await setup()
    const read = vi.spyOn(fs, 'readFile')
    const reads = (): string[] => read.mock.calls.map((c) => basename(String(c[0]))).filter((n) => n === 'index.json' || n === 'vectors.bin')
    const during: string[][] = []
    vi.spyOn(fs, 'rename').mockImplementation(async (_from, to) => {
      if (!String(to).endsWith('.bin')) return
      during.push(await files())
      throw locked(to)
    })
    writeFileSync(join(docs, 'b.txt'), 'more notes')
    s.reindex(s.list()[0].id)
    await s.idle()
    expect(during.length).toBeGreaterThan(1)
    expect(during.every((f) => f.join() === 'a.txt')).toBe(true)
    expect(reads()).toEqual([])
    expect(s.list()[0].error).toContain('EPERM')
    // From the disk, as nothing of the update got there.
    expect(await files()).toEqual(['a.txt'])
    expect(reads().sort()).toEqual(['index.json', 'vectors.bin'])
  })
})

describe('an index update at app start', () => {
  let root: string
  let sent: string[]
  let embedder: Embedder
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-rag-audit-'))
    sent = []
    embedder = { name: () => 'm', dispose: () => undefined, embed: async (t) => (sent.push(...t), t.map(() => normalize([1, 0]))) }
  })
  afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }))
  const folder = (name: string): string => {
    const p = join(root, name)
    mkdirSync(p)
    return p
  }

  it('does not read files without text again, only ones that failed', async () => {
    const docs = folder('docs')
    for (const n of ['scan.pdf', 'broken.pdf']) writeFileSync(join(docs, n), n)
    writeFileSync(join(docs, 'a.txt'), 'one')
    const read: string[] = []
    const open = (): RagService =>
      new RagService({
        dataDir: join(root, 'data'), embedder, onChange: () => undefined,
        readPdf: async (p) => {
          read.push(basename(p))
          if (p.endsWith('broken.pdf')) throw new Error('locked')
          return [{ page: 1, text: '' }]
        }
      })
    const first = open()
    await first.add(docs)
    await first.idle()
    expect(read.sort()).toEqual(['broken.pdf', 'scan.pdf'])
    read.length = 0
    const second = open()
    await second.init()
    second.catchUp()
    await second.idle()
    expect(read).toEqual(['broken.pdf'])
    expect(second.list()[0]).toMatchObject({ files: 1, skipped: 1 })
    writeFileSync(join(docs, 'scan.pdf'), 'changed scan')
    second.catchUp()
    await second.idle()
    expect(read).toContain('scan.pdf')
  })

  it('keeps a copy of a folder list that is damaged', async () => {
    const data = folder('data')
    writeFileSync(join(data, 'folders.json'), '[{"id":"abc123","path":')
    const s = new RagService({ dataDir: data, embedder, onChange: () => undefined })
    await s.init()
    expect(s.list()).toEqual([])
    await s.add(folder('docs'))
    await s.idle()
    const kept = readdirSync(data).filter((n) => n.startsWith('folders.json.corrupt-'))
    expect(kept).toHaveLength(1)
    expect(readFileSync(join(data, kept[0]), 'utf8')).toBe('[{"id":"abc123","path":')
  })

  it('never writes over a folder list it could not read, and takes it in once it can', async () => {
    const data = folder('data')
    const docs = folder('docs')
    const other = folder('other')
    // A folder in the file's place stands for a file that is locked.
    mkdirSync(join(data, 'folders.json'))
    const changes: number[] = []
    const s = new RagService({ dataDir: data, embedder, onChange: (f) => changes.push(f.length) })
    try {
      await s.init()
      s.catchUp()
      expect(await s.add(other)).toEqual({ ok: false, error: expect.stringContaining('could not be read') })
      expect(s.list()).toEqual([])
      rmdirSync(join(data, 'folders.json'))
      writeFileSync(join(data, 'folders.json'), JSON.stringify([{ id: 'abc123', path: docs, indexedAt: null, model: 'm', files: 0, chunks: 0, skipped: 0 }]))
      writeFileSync(join(docs, 'a.txt'), 'one')
      expect(await s.add(other)).toMatchObject({ ok: true })
      await s.idle()
      expect(s.list().map((f) => f.path)).toEqual([docs, other])
      expect(changes[0]).toBe(1)
      // The update of files changed meanwhile, asked for while the list was missing, was made too.
      expect(sent).toContain('one')
      expect(JSON.parse(readFileSync(join(data, 'folders.json'), 'utf8'))).toHaveLength(2)
    } finally {
      s.dispose()
    }
  })

  it('keeps the index of a folder that cannot be listed', async () => {
    const docs = folder('docs')
    writeFileSync(join(docs, 'a.txt'), 'one')
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    await s.add(docs)
    await s.idle()
    // A file in the folder's place exists and cannot be listed, on every system.
    rmSync(docs, { recursive: true })
    writeFileSync(docs, '')
    s.catchUp()
    await s.idle()
    expect(s.list()[0].state).toBe('error')
    expect(await s.search([s.list()[0].id], 'q', 5)).toHaveLength(1)
  })

  it('starts no other folder once the app is closing', async () => {
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    for (const n of ['x', 'y']) {
      const p = folder(n)
      writeFileSync(join(p, 'a.txt'), n)
      await s.add(p)
      await s.idle()
      writeFileSync(join(p, 'new.txt'), `new ${n}`)
    }
    sent = []
    s.catchUp()
    s.dispose()
    await s.idle()
    await new Promise((r) => setTimeout(r, 100))
    expect(sent).toEqual([])
  })
})

describe('Markdown parts', () => {
  it('start with the heading they sit under, also when they begin with overlap', () => {
    const para = (n: number): string => `Paragraph ${n}. ${'word '.repeat(30)}`.trim()
    const md = ['# Garden', '## Watering', ...Array.from({ length: 14 }, (_, i) => `\n${para(i)}`)].join('\n')
    const c = chunkText(md, 'md')
    expect(c.length).toBeGreaterThan(1)
    for (const x of c.slice(1)) expect(x.text).toContain('Watering')
  })
})
