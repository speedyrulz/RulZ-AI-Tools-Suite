// Document folders (0.80.0): chunking, the file walk, the index (built, reused, rebuilt) and search with a fake embedder,
// the token budget, and how the chunks go into a request. No model.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_RAG_SETTINGS, embedPrefixes, isRagFile, ragBlock, sourceLabel, withinBudget, type RagFolder, type RagHit } from '../src/shared/rag'
import { CHUNK_MAX, chunkPages, chunkText } from '../src/main/rag/chunk'
import { embedServerArgs, normalize, type Embedder } from '../src/main/rag/embedder'
import { parseIndex, writeIndex } from '../src/main/rag/indexFile'
import { listRagFiles, RAG_INDEX_VERSION, RagService } from '../src/main/rag/service'
import { lastUserText, withRagBlock } from '../src/main/chat/service'
import { settingsSchema } from '../src/main/settings/schema'

describe('chunking', () => {
  it('keeps Markdown sections apart, with their headings and lines', () => {
    const md = ['# Garden', '', 'Tomatoes need sun.', '', '## Watering', '', 'Water in the morning.', 'Not at noon.', '', '# Kitchen', '', 'Knives go left.'].join('\n')
    const c = chunkText(md, 'md')
    expect(c.map((x) => [x.line0, x.line1])).toEqual([
      [1, 3],
      [5, 8],
      [10, 12]
    ])
    expect(c[1].text.startsWith('Garden\n## Watering')).toBe(true)
    expect(c[2].text).toContain('Knives go left.')
  })

  it('packs paragraphs up to the size and repeats a little across a cut', () => {
    const para = (n: number) => `Paragraph ${n} ` + 'word '.repeat(60)
    const text = Array.from({ length: 12 }, (_, i) => para(i + 1)).join('\n\n')
    const c = chunkText(text, 'txt')
    expect(c.length).toBeGreaterThan(2)
    for (const x of c) expect(x.text.length).toBeLessThanOrEqual(CHUNK_MAX + 50)
    // Every paragraph is in some chunk.
    for (let i = 1; i <= 12; i++) expect(c.some((x) => x.text.includes(`Paragraph ${i} `))).toBe(true)
  })

  it('splits one huge line and ignores headings inside code fences', () => {
    const c = chunkText('x'.repeat(5000), 'txt')
    expect(c.length).toBe(3)
    expect(c.every((x) => x.line0 === 1 && x.line1 === 1)).toBe(true)
    const fenced = chunkText(['# A', '```', '# not a heading', '```'].join('\n'), 'md')
    expect(fenced).toHaveLength(1)
  })

  it('chunks PDF pages and skips pages without text', () => {
    const c = chunkPages([
      { page: 1, text: 'Intro text.' },
      { page: 2, text: '(no readable text on this page; it may be a scan)' },
      { page: 3, text: 'More.' }
    ])
    expect(c.map((x) => x.page)).toEqual([1, 3])
  })
})

describe('shared helpers', () => {
  const hit = (n: number, len: number): RagHit => ({ folderId: 'f', folder: 'notes', file: `a${n}.md`, lines: [1, 2], score: 1 - n / 10, text: 'x'.repeat(len) })

  it('keeps hits within the budget, best first, cutting a single huge one', () => {
    expect(withinBudget([hit(1, 1000), hit(2, 1000), hit(3, 200)], 400).map((h) => h.file)).toEqual(['a1.md', 'a3.md'])
    const one = withinBudget([hit(1, 10_000)], 300)
    expect(one).toHaveLength(1)
    expect(one[0].text.length).toBe(1050)
  })

  it('labels sources and builds the block', () => {
    expect(sourceLabel({ file: 'a.md', lines: [3, 9] })).toBe('a.md, lines 3-9')
    expect(sourceLabel({ file: 'a.md', lines: [3, 3] })).toBe('a.md, line 3')
    expect(sourceLabel({ file: 'b.pdf', page: 4 })).toBe('b.pdf, page 4')
    const block = ragBlock([{ ...hit(1, 5), text: 'Tomatoes need sun.' }])
    expect(block).toContain('[1] notes/a1.md, lines 1-2\nTomatoes need sun.')
    expect(block).toContain('<documents>')
  })

  it('knows the prefixes some embedding models want', () => {
    expect(embedPrefixes('nomic-embed-text-v1.5.Q8_0')).toEqual({ doc: 'search_document: ', query: 'search_query: ' })
    expect(embedPrefixes('multilingual-e5-large-instruct').query).toBe('query: ')
    expect(embedPrefixes('bge-small-en-v1.5').query).toMatch(/^Represent/)
    expect(embedPrefixes('bge-m3')).toEqual({ doc: '', query: '' })
    expect(embedPrefixes('Qwen3-Embedding-0.6B')).toEqual({ doc: '', query: '' })
  })

  it('reads the files it should', () => {
    expect(isRagFile('a/b/notes.MD')).toBe(true)
    expect(isRagFile('x.pdf')).toBe(true)
    expect(isRagFile('photo.jpg')).toBe(false)
    expect(isRagFile('Makefile')).toBe(false)
  })

  it('has CPU-only, off-for-OpenRouter defaults and keeps settings in range', () => {
    expect(settingsSchema.parse({}).rag).toEqual(DEFAULT_RAG_SETTINGS)
    expect(DEFAULT_RAG_SETTINGS.gpuLayers).toBe(0)
    expect(DEFAULT_RAG_SETTINGS.allowCloud).toBe(false)
    expect(settingsSchema.parse({ rag: { ...DEFAULT_RAG_SETTINGS, topK: 500 } }).rag.topK).toBe(DEFAULT_RAG_SETTINGS.topK)
  })

  it.each([
    [512, '512'],
    [2048, '2048'],
    [8192, '8192'],
    [32768, '8192'],
    [0, '8192'],
    [null, '8192'],
    [undefined, '8192']
  ])('sizes the embedding server for a model context of %s: %s tokens', (contextLength, tokens) => {
    const a = embedServerArgs('m.gguf', 5000, 99, contextLength)
    for (const flag of ['-c', '-b', '-ub']) expect(a[a.indexOf(flag) + 1]).toBe(tokens)
  })

  it('starts the embedding server on this PC only', () => {
    const a = embedServerArgs('m.gguf', 5000, 0)
    expect(a).toContain('--embedding')
    expect(a.slice(a.indexOf('--host'), a.indexOf('--host') + 2)).toEqual(['--host', '127.0.0.1'])
    expect(a.slice(a.indexOf('--n-gpu-layers'), a.indexOf('--n-gpu-layers') + 2)).toEqual(['--n-gpu-layers', '0'])
    const v = normalize([3, 4])
    expect(Array.from(v)).toEqual([0.6000000238418579, 0.800000011920929])
  })
})

describe('the request', () => {
  it('puts the block before the last user message only', () => {
    const msgs = [
      { role: 'system' as const, content: 'sys' },
      { role: 'user' as const, content: 'first' },
      { role: 'assistant' as const, content: 'ok' },
      { role: 'user' as const, content: 'second' },
      { role: 'tool' as const, content: 'result', tool_call_id: 't' }
    ]
    expect(lastUserText(msgs)).toBe('second')
    const out = withRagBlock(msgs, 'DOCS\n')
    expect(out[3].content).toBe('DOCS\nsecond')
    expect(out[1].content).toBe('first')
    expect(withRagBlock(msgs, '')).toBe(msgs)
    const img = withRagBlock([{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:' } }, { type: 'text', text: 'q' }] }], 'D')
    expect(img[0].content).toEqual([{ type: 'text', text: 'D' }, { type: 'image_url', image_url: { url: 'data:' } }, { type: 'text', text: 'q' }])
  })
})

/** A fake embedder: a bag of words hashed into 64 numbers, so texts sharing words are near each other. */
class FakeEmbedder implements Embedder {
  calls: string[] = []
  model: string | null = 'fake-embed'
  name(): string | null {
    return this.model
  }
  async embed(texts: string[]): Promise<Float32Array[]> {
    this.calls.push(...texts)
    return texts.map((t) => {
      const v = new Array(64).fill(0)
      for (const w of t.toLowerCase().match(/[a-z]+/g) ?? []) {
        let h = 0
        for (const ch of w) h = (h * 31 + ch.charCodeAt(0)) >>> 0
        v[h % 64] += 1
      }
      return normalize(v)
    })
  }
  dispose(): void {}
}

describe('the index', () => {
  let root: string
  let docs: string
  let data: string
  let embedder: FakeEmbedder
  let events: RagFolder[][]
  const service = () => new RagService({ dataDir: data, embedder, onChange: (f) => events.push(f) })

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-rag-'))
    docs = join(root, 'docs')
    data = join(root, 'data')
    mkdirSync(join(docs, 'garden'), { recursive: true })
    mkdirSync(join(docs, 'node_modules'), { recursive: true })
    mkdirSync(join(docs, '.hidden'), { recursive: true })
    writeFileSync(join(docs, 'garden', 'tomatoes.md'), '# Tomatoes\n\nTomatoes need full sun and deep watering twice a week.\n')
    writeFileSync(join(docs, 'kitchen.txt'), 'Knives are kept in the left drawer of the kitchen.\n')
    writeFileSync(join(docs, 'code.py'), 'def add(a, b):\n    return a + b\n')
    writeFileSync(join(docs, 'photo.jpg'), 'not text')
    writeFileSync(join(docs, 'node_modules', 'x.js'), 'ignored')
    writeFileSync(join(docs, '.hidden', 'secret.md'), 'ignored')
    writeFileSync(join(docs, 'binary.txt'), Buffer.from([0, 1, 2, 3]))
    embedder = new FakeEmbedder()
    events = []
  })
  afterEach(() => rmSync(root, { recursive: true, force: true }))

  it('walks only readable files, skipping hidden and build folders', async () => {
    expect(await listRagFiles(docs)).toEqual(['binary.txt', 'code.py', 'garden/tomatoes.md', 'kitchen.txt'])
  })

  it('indexes a folder and finds the right file first', async () => {
    const rag = service()
    await rag.init()
    const r = await rag.add(docs)
    expect(r.ok).toBe(true)
    const id = r.ok ? r.folder.id : ''
    await rag.idle()
    const f = rag.list()[0]
    expect(f).toMatchObject({ state: 'idle', files: 3, chunks: 3, skipped: 1, model: 'fake-embed' })
    const hits = await rag.search([id], 'where are the knives kept in the kitchen', 2)
    expect(hits[0]).toMatchObject({ file: 'kitchen.txt', lines: [1, 1], folder: 'docs' })
    expect(hits[0].score).toBeGreaterThan(hits[1].score)
    expect(events.some((e) => e[0]?.state === 'indexing')).toBe(true)
    // Nothing was written into the folder itself.
    expect(await listRagFiles(docs)).toEqual(['binary.txt', 'code.py', 'garden/tomatoes.md', 'kitchen.txt'])
  })

  it('re-embeds only changed files, and everything for a new model or format', async () => {
    const rag = service()
    await rag.init()
    const r = await rag.add(docs)
    const id = r.ok ? r.folder.id : ''
    await rag.idle()
    expect(embedder.calls).toHaveLength(3)
    embedder.calls = []
    rag.reindex(id)
    await rag.idle()
    expect(embedder.calls).toHaveLength(0)
    writeFileSync(join(docs, 'kitchen.txt'), 'Spoons are kept in the right drawer.\n')
    utimesSync(join(docs, 'kitchen.txt'), new Date(), new Date(Date.now() + 5000))
    rag.reindex(id)
    await rag.idle()
    expect(embedder.calls).toEqual(['Spoons are kept in the right drawer.'])
    expect((await rag.search([id], 'spoons drawer', 1))[0].file).toBe('kitchen.txt')
    embedder.calls = []
    embedder.model = 'other-embed'
    rag.reindex(id)
    await rag.idle()
    expect(embedder.calls).toHaveLength(3)
    // An index from an older format is rebuilt.
    const idx = join(data, id, 'index.json')
    writeFileSync(idx, JSON.stringify({ ...JSON.parse(readFileSync(idx, 'utf8')), version: RAG_INDEX_VERSION - 1 }))
    const again = service()
    await again.init()
    embedder.calls = []
    again.reindex(id)
    await again.idle()
    expect(embedder.calls).toHaveLength(3)
  })

  it('reads UTF-16 and Windows-1252 text files, and keeps a UTF-8 file with a damaged letter as it is', async () => {
    const utf16 = Buffer.from('\uFEFFDer Schlüssel liegt im Büro.', 'utf16le')
    writeFileSync(join(docs, 'le.txt'), utf16)
    writeFileSync(join(docs, 'be.txt'), Buffer.from(utf16).swap16())
    writeFileSync(join(docs, 'ansi.txt'), Buffer.from('Öl für 5 \x80 in der Küche.', 'latin1'))
    writeFileSync(join(docs, 'damaged.txt'), Buffer.concat([Buffer.from('Größe über '), Buffer.from([0xfc]), Buffer.from(' Öl')]))
    const rag = service()
    await rag.init()
    await rag.add(docs)
    await rag.idle()
    // Only binary.txt is no text.
    expect(rag.list()[0]).toMatchObject({ files: 7, skipped: 1 })
    expect(embedder.calls).toEqual(expect.arrayContaining(['Öl für 5 € in der Küche.', 'Größe über \uFFFD Öl']))
    expect(embedder.calls.filter((c) => c === 'Der Schlüssel liegt im Büro.')).toHaveLength(2)
  })

  it('reads again only the files an older index got wrong', async () => {
    writeFileSync(join(docs, 'ansi.txt'), Buffer.from('Öl für die Küche.', 'latin1'))
    writeFileSync(join(docs, 'utf16.txt'), Buffer.from('\uFEFFIm Büro.', 'utf16le'))
    const rag = service()
    await rag.init()
    const r = await rag.add(docs)
    const id = r.ok ? r.folder.id : ''
    await rag.idle()
    // The index as 0.107.1 wrote it: one file with lost letters, one taken for no text.
    const idx = join(data, id, 'index.json')
    const { index } = await parseIndex(readFileSync(idx))
    const at = Object.keys(index.files).indexOf('utf16.txt')
    expect(at).toBe(Object.keys(index.files).length - 1)
    const { mtimeMs, size } = index.files['utf16.txt']
    delete index.files['utf16.txt']
    delete index.reading
    index.files['ansi.txt'].chunks[0].text = '\uFFFDl f\uFFFDr die K\uFFFDche.'
    index.empty!['utf16.txt'] = { mtimeMs, size, skipped: true }
    await writeIndex(idx, index)
    const vectors = readFileSync(join(data, id, 'vectors.bin'))
    writeFileSync(join(data, id, 'vectors.bin'), vectors.subarray(0, vectors.length - 64 * 4))
    const again = service()
    await again.init()
    embedder.calls = []
    again.reindex(id)
    await again.idle()
    expect(embedder.calls.sort()).toEqual(['Im Büro.', 'Öl für die Küche.'])
    expect(again.list()[0]).toMatchObject({ files: 5, skipped: 1 })
    embedder.calls = []
    again.reindex(id)
    await again.idle()
    expect(embedder.calls).toEqual([])
  })

  it('refuses bad folders, keeps the list across restarts and deletes only the index', async () => {
    const rag = service()
    await rag.init()
    expect(await rag.add('relative/path')).toMatchObject({ ok: false })
    expect(await rag.add(join(root, 'missing'))).toMatchObject({ ok: false, error: 'That folder does not exist.' })
    const r = await rag.add(docs)
    expect(await rag.add(docs)).toMatchObject({ ok: false, error: 'That folder is already added.' })
    await rag.idle()
    const reopened = service()
    await reopened.init()
    expect(reopened.list().map((f) => f.path)).toEqual([docs])
    await reopened.remove(r.ok ? r.folder.id : '')
    expect(reopened.list()).toEqual([])
    expect(await listRagFiles(docs)).toHaveLength(4)
  })

  it('says what is missing without an embedding model, and searches nothing', async () => {
    embedder.model = null
    const rag = service()
    await rag.init()
    await rag.add(docs)
    await rag.idle()
    expect(rag.list()[0]).toMatchObject({ state: 'error', error: expect.stringContaining('embedding model') })
    await expect(rag.search([rag.list()[0].id], 'x', 3)).rejects.toThrow(/embedding model/)
  })
})
