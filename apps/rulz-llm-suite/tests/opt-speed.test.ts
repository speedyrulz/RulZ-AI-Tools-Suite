// The faster ways of 0.95.5 give the same answers as the plain ones they replaced (kept here as references), and do the
// work once where they are meant to.
import { mkdirSync, mkdtempSync, promises as fs, readdirSync, readFileSync, realpathSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { childrenByParent, childrenOf, descendantsOf, emptyState, noChanges, type Adventure, type AdventureNode } from '../src/shared/adventure'
import { fitStory, LEFT_OUT_LINE, type StoryMessage } from '../src/shared/adventurePrompts'
import { grepFiles } from '../src/main/files/fileTools'
import { FIT_MARGIN, solveFill, type FillCosts } from '../src/main/models/fillSplit'
import { readGgufHeader, readGgufHeaderAsync } from '../src/main/models/gguf'
import { itemsToText } from '../src/main/pdf/text'
import type { Embedder } from '../src/main/rag/embedder'
import { parseIndex, readHead, writeIndex, type IndexFile } from '../src/main/rag/indexFile'
import { RagService } from '../src/main/rag/service'
import { TraceStore } from '../src/main/re/traces'
import { writeJsonAtomic } from '../src/main/util/jsonFile'
import { siblingIndex } from '../src/renderer/src/lib/adventure'
import { LIVE_CODE_TAIL, LIVE_CODE_WHOLE, liveCodeHead } from '../src/renderer/src/lib/mdBlocks'
import { canJumpTo, NEWEST_FIRST, nextStep, olderFrom, openFrom, shownFrom } from '../src/renderer/src/lib/messageWindow'

/** The same numbers on every run. */
function random(seed: number): (below: number) => number {
  let s = seed
  return (below) => {
    s = (s * 1664525 + 1013904223) >>> 0
    return Math.floor((s / 2 ** 32) * below)
  }
}

let dir: string
beforeEach(() => {
  // The long name: Windows can give the temporary folder as RUNNER~1, which the grep tool refuses.
  dir = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-speed-')))
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
})

describe('the adventure tree', () => {
  const tree = (count: number, seed: number): Adventure => {
    const rnd = random(seed)
    const nodes: Record<string, AdventureNode> = {}
    for (let i = 0; i < count; i++) {
      const parentId = i === 0 ? null : `n${rnd(i)}`
      nodes[`n${i}`] = { id: `n${i}`, parentId, input: { kind: 'begin' }, text: '', choices: [], ended: false, changes: noChanges(), state: emptyState(), edited: false, rev: 1, createdAt: rnd(5) } as unknown as AdventureNode
    }
    return { nodes } as unknown as Adventure
  }

  it('gives the same children, siblings and descendants, in the same order', () => {
    for (let seed = 1; seed <= 20; seed++) {
      const adv = tree(60, seed)
      const children = childrenByParent(adv.nodes)
      for (const id of Object.keys(adv.nodes)) {
        const plain = childrenOf(adv, id)
        expect(children.get(id) ?? []).toEqual(plain)
        const below: string[] = []
        const queue = [id]
        while (queue.length) for (const c of childrenOf(adv, queue.shift()!)) (below.push(c.id), queue.push(c.id))
        expect(descendantsOf(adv, id)).toEqual(below)
        plain.forEach((c, i) => expect(siblingIndex(adv, c.id)).toEqual({ index: i, count: plain.length, prev: plain[i - 1]?.id ?? null, next: plain[i + 1]?.id ?? null }))
      }
    }
  })

  it('stops on a circle, and sees a node added in a new state', () => {
    const adv = tree(4, 3)
    adv.nodes.n0.parentId = 'n3'
    expect(new Set(descendantsOf(adv, 'n1')).size).toBe(descendantsOf(adv, 'n1').length)
    const before = tree(2, 1)
    expect(siblingIndex(before, 'n1').count).toBe(1)
    const after = { ...before, nodes: { ...before.nodes, n9: { ...before.nodes.n1, id: 'n9', createdAt: 99 } } }
    expect(siblingIndex(after, 'n1')).toMatchObject({ count: 2, next: 'n9' })
  })
})

describe('fitting a story into the context', () => {
  const chars = (m: StoryMessage[]): number => m.reduce((n, x) => n + x.content.length, 0)
  const path = (lengths: number[]): AdventureNode[] =>
    lengths.map((l, i) => ({ id: `n${i}`, parentId: i ? `n${i - 1}` : null, input: { kind: 'free', text: `s${i}` }, text: 'x'.repeat(l), createdAt: i }) as unknown as AdventureNode)

  it('keeps as much as trying every cut one after the other, with far fewer counts', async () => {
    const rnd = random(7)
    for (let round = 0; round < 300; round++) {
      const nodes = path(Array.from({ length: 1 + rnd(90) }, () => 40 + rnd(400)))
      const n = nodes.length
      const keepNewest = rnd(2) === 0
      const limit = 50 + rnd(24000)
      // Every cut in the order they are preferred, each counted by asking for exactly that much.
      const sizes: number[] = []
      const seen = async (m: StoryMessage[]): Promise<number> => (sizes.push(chars(m)), Infinity)
      await fitStory({ system: 'S', path: nodes, final: 'F', limit: 0, keepNewest, countMessages: seen })
      const cuts: { opening: boolean; from: number }[] = []
      for (let from = 1; from === 1 || from <= n - 1; from += 8) cuts.push({ opening: true, from })
      for (let from = 8; from < n - 1; from += 8) cuts.push({ opening: false, from })
      cuts.push({ opening: false, from: Math.max(0, n - 1) })
      if (!keepNewest) cuts.push({ opening: false, from: n })
      const droppedBy = (c: { opening: boolean; from: number }): number => (c.opening ? c.from - 1 : c.from)
      let counts = 0
      const fit = await fitStory({ system: 'S', path: nodes, final: 'F', limit, keepNewest, countMessages: async (m) => (counts++, chars(m)) })
      const sizeOf = (c: { opening: boolean; from: number }): number => {
        const kept = nodes.map((_, i) => i).filter((i) => (c.opening && i === 0) || i >= c.from)
        const steps = kept.reduce((s, i) => s + (i === 0 ? 'Begin the story.'.length : `The reader does: s${i}`.length) + nodes[i].text.length, 0)
        return 1 + steps + 1 + (kept.length < n ? LEFT_OUT_LINE.length + 1 : 0)
      }
      const want = cuts.find((c) => sizeOf(c) <= limit)
      expect(fit.tooBig).toBe(!want)
      if (want) {
        expect(fit.dropped).toBe(droppedBy(want))
        expect(chars(fit.messages)).toBe(sizeOf(want))
      }
      // One by one it took up to 24.
      expect(counts).toBeLessThanOrEqual(1 + 6)
    }
  })
})

describe('GGUF headers', () => {
  const u32 = (n: number): Buffer => {
    const b = Buffer.alloc(4)
    b.writeUInt32LE(n)
    return b
  }
  const u64 = (n: number | bigint): Buffer => {
    const b = Buffer.alloc(8)
    b.writeBigUInt64LE(BigInt(n))
    return b
  }
  const str = (s: string): Buffer => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)])
  const header = (words: Buffer[]): Buffer =>
    Buffer.concat([
      u32(0x46554747), u32(3), u64(0), u64(3),
      str('general.architecture'), u32(8), str('llama'),
      str('tokenizer.ggml.tokens'), u32(9), u32(8), u64(words.length), ...words,
      str('llama.block_count'), u32(4), u32(32)
    ])
  const words = Array.from({ length: 5000 }, (_, i) => str(i % 97 ? `tök${i}` : ''))
  const save = (b: Buffer): string => {
    const p = join(dir, 'm.gguf')
    writeFileSync(p, b)
    return p
  }

  it('skips a vocabulary whatever the size of the first read', async () => {
    const p = save(header(words))
    const whole = readGgufHeader(p)
    expect(JSON.stringify(whole)).toContain('"llama.block_count":32')
    for (const first of [24, 100, 1001, 4096, 1 << 20]) expect(await readGgufHeaderAsync(p, first)).toEqual(whole)
  })

  it('refuses a file that ends inside the vocabulary, or has a string of an impossible length', async () => {
    const full = header(words)
    for (const end of [200, 201, 207, 1000, 30_000, full.length - 1]) await expect(readGgufHeaderAsync(save(full.subarray(0, end)), 64)).rejects.toThrow(/end of GGUF/)
    for (const bad of [2 ** 31, 2 ** 31 - 1, 2 ** 27, 2n ** 40n, 2n ** 63n]) {
      const p = save(header([...words.slice(0, 100), u64(bad), ...words]))
      expect(() => readGgufHeader(p)).toThrow()
      await expect(readGgufHeaderAsync(p, 64)).rejects.toThrow()
    }
  })
})

describe('the text of a PDF page', () => {
  type Item = Parameters<typeof itemsToText>[0][number]
  /** 0.95.4: one string for the whole page. */
  const plain = (items: Item[]): string => {
    const clean = (s: string): string => s.replace(/\u0000/g, '').replace(/[\u00a0\u2000-\u200a\u202f]/g, ' ')
    let out = ''
    let prev: { y: number; end: number; size: number } | null = null
    const atBreak = (): boolean => out === '' || out.endsWith('\n')
    for (const it of items) {
      const s = clean(it.str as string)
      const t = it.transform as number[]
      const size = Math.abs(t[3]) || Math.abs(t[0]) || it.height || 10
      const [x, y] = [t[4], t[5]]
      if (prev && s) {
        const dy = Math.abs(y - prev.y)
        const max = Math.max(prev.size, size)
        if (dy > max * 0.5) {
          out = out.replace(/ +$/, '')
          if (!atBreak()) out += dy > max * 1.9 ? '\n\n' : '\n'
          else if (dy > max * 1.9 && !out.endsWith('\n\n')) out += '\n'
        } else if (!atBreak() && !/\s$/.test(out) && !/^\s/.test(s) && x - prev.end > max * 0.15) out += ' '
      }
      out += s
      if (s.length) prev = { y, end: x + (it.width || 0), size }
      if (it.hasEOL) {
        out = out.replace(/ +$/, '')
        if (!atBreak()) out += '\n'
      }
    }
    return out.split('\n').map((l) => l.replace(/[ \t]+$/, '')).join('\n').replace(/\n{3,}/g, '\n\n').trim()
  }

  it('is the same as when it was built in one string', () => {
    const rnd = random(11)
    const strs = ['a', 'word', ' ', '  ', '', 'a b ', ' c', '\t', 'x\n', '\n', '\n\n', 'end \n  ']
    for (let round = 0; round < 4000; round++) {
      let y = 700
      const items = Array.from({ length: rnd(14) }, () => {
        y -= [0, 0, 0, 3, 12, 30][rnd(6)]
        return { str: strs[rnd(strs.length)], transform: [10, 0, 0, 10, rnd(200), y], width: rnd(60), height: 10, hasEOL: rnd(4) === 0 } as unknown as Item
      })
      expect(itemsToText(items)).toBe(plain(items))
    }
  })
})

describe('the grep tool', () => {
  it('finds the same in small, big, UTF-16 and binary files, and reads on after a short read', async () => {
    const at = (name: string, data: string | Buffer): void => writeFileSync(join(dir, name), data)
    const filler = 'nothing here\r\n'
    at('small.txt', `one\r\nNeedle two\n`)
    at('empty.txt', '')
    at('big.txt', filler.repeat(9000) + 'the needle\n')
    at('edge.txt', 'y'.repeat(65536 - 7) + '\nneedle')
    at('wide.txt', Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(filler.repeat(9000) + 'needle', 'utf16le')]))
    at('late.txt', Buffer.concat([Buffer.alloc(9000, 97), Buffer.from('\0\nneedle')]))
    at('bin.dat', Buffer.from('needle\0needle'))
    const found = async (pattern: string, regex = false): Promise<string> => JSON.stringify(await grepFiles({ pattern, path: dir, regex }))
    const plain = await found('needle')
    for (const f of ['small', 'big', 'edge', 'wide', 'late']) expect(plain).toContain(`${f}.txt`)
    expect(plain).not.toContain('empty.txt')
    expect(plain).toContain('9001')
    expect(await found('^needle$', true)).toContain('edge.txt')
    expect(await found('not anywhere')).not.toContain('.txt')

    // A network drive may give less than asked for.
    const open = fs.open.bind(fs)
    vi.spyOn(fs, 'open').mockImplementation(async (...a: Parameters<typeof fs.open>) => {
      const fh = await open(...a)
      const read = fh.read.bind(fh) as (b: Buffer, o: number, l: number, p: number | null) => Promise<{ bytesRead: number; buffer: Buffer }>
      fh.read = ((b: Buffer, o: number, l: number, p: number | null) => read(b, o, Math.min(l, 5), p)) as unknown as typeof fh.read
      return fh
    })
    expect(await found('needle two')).toContain('small.txt')
  })
})

describe('the "fill one GPU" plan', () => {
  it('is within the budgets it was given, for layers of any size', () => {
    const rnd = random(5)
    for (let round = 0; round < 200; round++) {
      const weight = Array.from({ length: 20 + rnd(40) }, () => 1 + rnd(9))
      const gpus = 2 + rnd(3)
      const costs: FillCosts = {
        positions: weight.length,
        bytes: (counts) => {
          let at = weight.length - counts.reduce((a, b) => a + b, 0)
          return counts.map((c) => weight.slice(at, (at += c)).reduce((a, b) => a + b, 0))
        },
        cpuBytes: (cpu) => weight.slice(0, cpu).reduce((a, b) => a + b, 0)
      }
      const freeBytes = Array.from({ length: gpus }, () => 40 + rnd(150))
      const plan = solveFill({ costs: () => costs, freeBytes, main: rnd(gpus), capBytes: null, fixedLayers: null, positions: weight.length, contextLength: 4096, trained: null, kvKnown: false })
      expect(plan.counts.reduce((a, b) => a + b, 0)).toBe(plan.gpuLayers)
      expect(plan.feasible).toBe(true)
      costs.bytes(plan.counts).forEach((b, i) => expect(b).toBeLessThanOrEqual(freeBytes[i] * FIT_MARGIN))
    }
  })
})

describe('recorded RE data', () => {
  const round = (over: object = {}): Parameters<TraceStore['record']>[1] =>
    ({ requestId: 'r', at: 5, model: 'm', messages: [{ role: 'user', content: 'x' }], tools: [], trimmed: false, response: { content: 'ok', reasoning: '', toolCalls: [] }, ...over }) as never

  it('is listed whole and in the order of the folders, a damaged one too', async () => {
    const s = new TraceStore(dir)
    const ids = Array.from({ length: 20 }, (_, i) => `s${String(i).padStart(2, '0')}`)
    for (const [i, id] of ids.entries()) await s.record(id, round({ at: i, trimmed: i % 2 === 1 }))
    writeFileSync(join(dir, 's05', 'request.json'), '{"requestId":')
    const list = await new TraceStore(dir).list()
    expect(list.map((i) => i.conversationId)).toEqual(ids)
    expect(list[7]).toMatchObject({ trimmed: true, updatedAt: 7, models: ['m'] })
    expect(list[5]).toMatchObject({ trimmed: false, models: [], responses: 1 })
  })
})

describe('the index file of a document folder', () => {
  const readIndex = async (p: string): ReturnType<typeof parseIndex> => parseIndex(readFileSync(p))
  const index: IndexFile = {
    version: 1, model: 'm "x"', dim: 2, skipped: 1,
    files: { 'a.txt': { mtimeMs: 1.5, size: 3, chunks: [{ text: 'line\nbreak },\n' }] }, 'ü/"b".md': { mtimeMs: 2, size: 4, chunks: [{ text: 'x', line0: 1, line1: 2 }, { text: 'y', page: 3 }] } },
    empty: { 'c.pdf': { mtimeMs: 3, size: 5, skipped: true } }
  }

  it('comes back as it was written, is ordinary JSON, and has the dates in front', async () => {
    const p = join(dir, 'index.json')
    for (const x of [index, { ...index, files: {} }]) {
      await writeIndex(p, x)
      expect(await readIndex(p)).toEqual({ index: x, stamped: true })
      expect(JSON.parse(readFileSync(p, 'utf8'))).toMatchObject(x)
    }
    await writeIndex(p, index)
    expect(await readHead(p)).toEqual({ version: 1, model: 'm "x"', dim: 2, skipped: 1, empty: index.empty, chunks: 3, stamps: { 'a.txt': [1.5, 3], 'ü/"b".md': [2, 4] } })
  })

  it('reads an index of 0.95.4, and refuses a damaged one', async () => {
    const p = join(dir, 'index.json')
    writeFileSync(p, JSON.stringify(index))
    expect(await readIndex(p)).toEqual({ index, stamped: false })
    expect(await readHead(p)).toBeNull()
    expect(await readHead(join(dir, 'missing'))).toBeNull()
    await writeIndex(p, index)
    const text = readFileSync(p, 'utf8')
    writeFileSync(p, text.slice(0, text.length - 40) + '\n')
    await expect(readIndex(p)).rejects.toThrow()
    expect(await readHead(p)).toBeNull()
    // Cut exactly after a file: every line is whole, the end is missing.
    writeFileSync(p, text.slice(0, text.lastIndexOf('\n')))
    await expect(readIndex(p)).rejects.toThrow()
  })

  describe('in use', () => {
    const embedder: Embedder = { name: () => 'm', dispose: () => undefined, embed: async (t) => t.map((x) => Float32Array.from([x.length, 1])) }
    const services: RagService[] = []
    const open = async (): Promise<RagService> => {
      const s = new RagService({ dataDir: join(dir, 'data'), embedder, onChange: () => undefined })
      services.push(s)
      await s.init()
      return s
    }
    afterEach(() => services.splice(0).forEach((s) => s.dispose()))
    const added = async (): Promise<string> => {
      mkdirSync(join(dir, 'docs'))
      for (const n of ['a', 'b', 'c']) writeFileSync(join(dir, 'docs', `${n}.txt`), `text of ${n}`)
      writeFileSync(join(dir, 'docs', 'blank.txt'), '')
      const s = await open()
      const r = await s.add(join(dir, 'docs'))
      if (!r.ok) throw new Error(r.error)
      await s.idle()
      return r.folder.id
    }
    const wholeReads = (spy: { mock: { calls: unknown[][] } }): string[] => spy.mock.calls.map((c) => String(c[0])).filter((p) => /index\.json$|vectors\.bin$/.test(p))

    it('is left on the disk at a start when nothing changed, and read when something did', async () => {
      const id = await added()
      const s = await open()
      const spy = vi.spyOn(fs, 'readFile')
      s.catchUp()
      await s.idle()
      expect(wholeReads(spy)).toEqual([])
      expect(s.list()[0]).toMatchObject({ files: 3, chunks: 3 })
      expect(s.list()[0].error).toBeUndefined()
      // Same size, other date; then one more file; then one less.
      writeFileSync(join(dir, 'docs', 'a.txt'), 'TEXT of a')
      utimesSync(join(dir, 'docs', 'a.txt'), 1, 1)
      const again = await open()
      again.catchUp()
      await again.idle()
      expect((await again.search([id], 'q', 9)).map((h) => h.text).sort()).toEqual(['TEXT of a', 'text of b', 'text of c'])
      rmSync(join(dir, 'docs', 'b.txt'))
      const third = await open()
      third.catchUp()
      await third.idle()
      expect(third.list()[0]).toMatchObject({ files: 2, chunks: 2 })
    })

    it('of 0.95.4 is written once in the new form', async () => {
      const id = await added()
      const find = join(dir, 'data', id, 'index.json')
      const { index: now } = await readIndex(find)
      writeFileSync(find, JSON.stringify(now))
      const s = await open()
      s.catchUp()
      await s.idle()
      expect(await readIndex(find)).toEqual({ index: now, stamped: true })
      expect(await s.search([id], 'q', 9)).toHaveLength(3)
    })

    /** The one index directory. */
    const at = (id: string, name: string): string => join(dir, 'data', id, name)

    it('is made again when it is damaged, although its first line looks right', async () => {
      const id = await added()
      const text = readFileSync(at(id, 'index.json'), 'utf8')
      writeFileSync(at(id, 'index.json'), text.replace('text of b', 'text \u0000 "b'))
      const s = await open()
      s.catchUp()
      await s.idle()
      expect(await s.search([id], 'q', 9)).toEqual([])
      await s.idle()
      expect(await s.search([id], 'q', 9)).toHaveLength(3)
      expect(readFileSync(at(id, 'index.json'), 'utf8')).toBe(text)
    })

    it('goes on with the files done before an update was cut off', async () => {
      mkdirSync(join(dir, 'big'))
      for (let i = 0; i < 10; i++) writeFileSync(join(dir, 'big', `f${i}.txt`), `file ${i} ${'x'.repeat(i)}`)
      let done: string[] = []
      let stopAt = 6
      const failing: Embedder = {
        ...embedder,
        embed: async (t) => {
          if (done.length === stopAt) throw new Error('The server ended.')
          done.push(t[0])
          return t.map((x) => Float32Array.from([x.length, 1]))
        }
      }
      const start = async (): Promise<RagService> => {
        const s = new RagService({ dataDir: join(dir, 'data'), embedder: failing, onChange: () => undefined, checkpointMs: 0 })
        services.push(s)
        await s.init()
        return s
      }
      const first = await start()
      const r = await first.add(join(dir, 'big'))
      if (!r.ok) throw new Error(r.error)
      await first.idle()
      expect(first.list()[0]).toMatchObject({ state: 'error', error: 'The server ended.' })
      expect(await first.search([r.folder.id], 'q', 9)).toEqual([])
      // The next start goes on by itself. One of the files done has changed since, and is embedded again.
      writeFileSync(join(dir, 'big', 'f1.txt'), 'other')
      done = []
      stopAt = Infinity
      const second = await start()
      second.catchUp()
      await second.idle()
      expect(done.map((x) => x.replace(/^.*: /, '').slice(0, 6)).sort()).toEqual(['file 6', 'file 7', 'file 8', 'file 9', 'other'])
      expect(second.list()[0]).toMatchObject({ state: 'idle', files: 10, chunks: 10 })
      const hits = await second.search([r.folder.id], 'q', 20)
      expect(hits.map((h) => h.file).sort()).toEqual(Array.from({ length: 10 }, (_, i) => `f${i}.txt`))
      expect(readdirSync(join(dir, 'data', r.folder.id)).sort()).toEqual(['index.json', 'vectors.bin'])
      expect(readFileSync(join(dir, 'data', 'folders.json'), 'utf8')).not.toContain('partial')
      // The same as an index made in one go.
      const before = readFileSync(at(r.folder.id, 'vectors.bin'))
      second.reindex(r.folder.id, true)
      await second.idle()
      expect(readFileSync(at(r.folder.id, 'vectors.bin')).equals(before)).toBe(true)
    })

    it('keeps the work of an update before the last one, also when new files come first', async () => {
      mkdirSync(join(dir, 'big'))
      const put = (n: string): void => writeFileSync(join(dir, 'big', n), n)
      for (let i = 0; i < 6; i++) put(`f${i}.txt`)
      const done: string[] = []
      let left = 5
      const s = new RagService({
        dataDir: join(dir, 'data'), onChange: () => undefined, checkpointMs: 0,
        embedder: { ...embedder, embed: async (t) => {
          if (!left--) throw new Error('The server ended.')
          done.push(t[0].slice(-6))
          return embedder.embed(t)
        } }
      })
      services.push(s)
      await s.init()
      const r = await s.add(join(dir, 'big'))
      if (!r.ok) throw new Error(r.error)
      await s.idle()
      put('a1.txt')
      put('a2.txt')
      left = 1
      s.reindex(r.folder.id)
      await s.idle()
      left = Infinity
      s.reindex(r.folder.id)
      await s.idle()
      expect(done).toEqual(['f0.txt', 'f1.txt', 'f2.txt', 'f3.txt', 'f4.txt', 'a1.txt', 'a2.txt', 'f5.txt'])
      expect(s.list()[0]).toMatchObject({ state: 'idle', files: 8, chunks: 8 })
      expect((await s.search([r.folder.id], 'q', 20)).every((h) => h.file === h.text)).toBe(true)
    })

    it('clears up what was half written when the app was closed', async () => {
      const id = await added()
      for (const n of ['partial.bin.0a1b2c', 'partial.json.0a1b2c', 'vectors.bin.0a1b2c', 'index.json.0a1b2c', 'partial.bin', 'partial.json']) writeFileSync(at(id, n), 'x')
      const s = await open()
      s.catchUp()
      await s.idle()
      expect(readdirSync(join(dir, 'data', id)).sort()).toEqual(['index.json', 'vectors.bin'])
    })

    // The first and the last time its work so far is written, and the index itself.
    it.each([['partial.bin', 1], ['partial.bin', 5], ['partial.json', 5], ['vectors.bin', 1], ['index.json', 1]])('leaves nothing behind when the folder is removed while %s is written (%i)', async (name, nth) => {
      const s = new RagService({ dataDir: join(dir, 'data'), embedder, onChange: () => undefined, checkpointMs: 0 })
      services.push(s)
      await s.init()
      mkdirSync(join(dir, 'docs'))
      for (let i = 0; i < 5; i++) writeFileSync(join(dir, 'docs', `f${i}.txt`), `t${i}`)
      const real = fs.rename.bind(fs)
      let seen = 0
      vi.spyOn(fs, 'rename').mockImplementation(async (a, b) => {
        if (String(b).endsWith(name) && ++seen === nth) await s.remove(s.list()[0].id)
        return real(a, b)
      })
      await s.add(join(dir, 'docs'))
      await s.idle()
      expect(seen).toBe(nth)
      expect(readdirSync(join(dir, 'data'))).toEqual(['folders.json'])
    })

    it('is read once for searches that arrive together', async () => {
      const id = await added()
      const s = await open()
      const spy = vi.spyOn(fs, 'readFile')
      await Promise.all(['a', 'b', 'c'].map((q) => s.search([id], q, 3)))
      expect(wholeReads(spy)).toHaveLength(2)
    })
  })
})

describe('JSON files', () => {
  it('are indented unless asked otherwise', async () => {
    const p = join(dir, 'x.json')
    await writeJsonAtomic(p, { a: [1] })
    expect(readFileSync(p, 'utf8')).toBe('{\n  "a": [\n    1\n  ]\n}')
    await writeJsonAtomic(p, { a: [1] }, true)
    expect(readFileSync(p, 'utf8')).toBe('{"a":[1]}')
  })
})

describe('the chat window', () => {
  it('shows the newest messages first and ends with all of them', () => {
    expect(openFrom(3)).toBe(0)
    let from = openFrom(100)
    expect(from).toBe(100 - NEWEST_FIRST)
    // Messages deleted meanwhile: the newest are still shown.
    expect(shownFrom(from, 20)).toBe(20 - NEWEST_FIRST)
    // Added ones do not hide what is on the screen.
    expect(shownFrom(from, 120)).toBe(from)
    // A search jumps to a message once a few above it are there too, or the whole chat is.
    expect([50, 51, 52].map((target) => canJumpTo(target, 50))).toEqual([false, false, true])
    expect([canJumpTo(49, 50), canJumpTo(0, 0), canJumpTo(-1, 0)]).toEqual([false, true, false])
    let steps = 0
    while (from > 0 && steps++ < 50) from = olderFrom(from, 3)
    expect(from).toBe(0)
    // Steps follow the time they take, and never stop.
    expect([nextStep(2, 5), nextStep(32, 5), nextStep(8, 30), nextStep(8, 90), nextStep(1, 900)]).toEqual([4, 32, 8, 4, 1])
  })

  it('highlights only the end of a code block being written, cut at a line', () => {
    let head = ''
    let moves = 0
    let code = ''
    for (let i = 0; i < 3000; i++) {
      code += i % 4 === 3 ? '\n' : 'const x = 1; '
      const now = liveCodeHead(code, head)
      expect(code.startsWith(now)).toBe(true)
      expect(now === '' || now.endsWith('\n')).toBe(true)
      expect(code.length - now.length).toBeLessThanOrEqual(code.length > LIVE_CODE_WHOLE ? LIVE_CODE_TAIL + 50 : LIVE_CODE_WHOLE)
      if (now !== head) moves++
      head = now
    }
    expect(moves).toBeLessThan(code.length / 1500)
    // Blank lines at the cut are kept.
    const blank = `${'a\n'.repeat(5000)}\n\n`
    expect(liveCodeHead(blank, '')).toBe(blank)
    // Another block in its place starts again; one long line stays in one piece.
    expect(liveCodeHead('other', head)).toBe('')
    expect(liveCodeHead('y'.repeat(9500), '')).toBe('')
  })
})
