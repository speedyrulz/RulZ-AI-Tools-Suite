// Document folders: an index nobody searches does not stay in memory, one just written is not read back from the disk,
// and a search picks the same parts as sorting them all.
import { existsSync, mkdirSync, mkdtempSync, promises as fs, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Embedder } from '../src/main/rag/embedder'
import { RagService } from '../src/main/rag/service'

/** Few distinct values, so many parts have equal scores. */
const vec = (t: string): Float32Array => Float32Array.from([(t.length * 7) % 5, t.charCodeAt(t.length - 1) % 3, 1])

describe('the index of a document folder', () => {
  let root: string
  let onEmbed: (texts: string[]) => void | Promise<void>
  let services: RagService[]
  const embedder: Embedder = {
    name: () => 'm',
    dispose: () => undefined,
    embed: async (t) => {
      await onEmbed(t)
      return t.map(vec)
    }
  }
  const open = async (): Promise<RagService> => {
    const s = new RagService({ dataDir: join(root, 'data'), embedder, onChange: () => undefined })
    services.push(s)
    await s.init()
    return s
  }
  const held = (s: RagService): number => (s as unknown as { loaded: Map<string, unknown> }).loaded.size
  const folder = (name: string, files: number): string => {
    const p = join(root, name)
    mkdirSync(p)
    for (let i = 0; i < files; i++) writeFileSync(join(p, `f${i}.txt`), `${name} ${'x'.repeat(i % 9)}${i}`)
    return p
  }
  const added = async (s: RagService, path: string): Promise<string> => {
    const r = await s.add(path)
    if (!r.ok) throw new Error(r.error)
    await s.idle()
    return r.folder.id
  }
  /** The index files read while `fn` runs. */
  const reads = async (fn: () => Promise<unknown>): Promise<string[]> => {
    const spy = vi.spyOn(fs, 'readFile')
    try {
      await fn()
      return spy.mock.calls.map((c) => String(c[0])).filter((p) => /index\.json$|vectors\.bin$/.test(p))
    } finally {
      spy.mockRestore()
    }
  }
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'rulz-opt-rag-'))
    onEmbed = () => undefined
    services = []
  })
  afterEach(() => {
    vi.useRealTimers()
    for (const s of services) s.dispose()
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  })

  it('is let go after the check at app start when nothing changed', async () => {
    const id = await added(await open(), folder('docs', 3))
    const s = await open()
    s.catchUp()
    await s.idle()
    expect(held(s)).toBe(0)
    expect(await s.search([id], 'q', 5)).toHaveLength(3)
    // One in use stays through such a check.
    s.catchUp()
    await s.idle()
    expect(held(s)).toBe(1)
  })

  it('is let go some minutes after the last search, and read again by the next one', async () => {
    const id = await added(await open(), folder('docs', 3))
    const s = await open()
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const first = await s.search([id], 'q', 5)
    expect(held(s)).toBe(1)
    vi.advanceTimersByTime(4 * 60_000)
    await s.search([id], 'q', 5)
    vi.advanceTimersByTime(4 * 60_000)
    expect(held(s)).toBe(1)
    vi.advanceTimersByTime(60_000)
    expect(held(s)).toBe(0)
    expect(await s.search([id], 'q', 5)).toEqual(first)
    s.dispose()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('is not read back from the disk after an update, and answers like a new start', async () => {
    const docs = folder('docs', 4)
    const s = await open()
    const id = await added(s, docs)
    writeFileSync(join(docs, 'f1.txt'), 'a changed text of another length')
    rmSync(join(docs, 'f2.txt'))
    s.reindex(id)
    await s.idle()
    let hits: unknown
    expect(await reads(async () => (hits = await s.search([id], 'q', 9)))).toEqual([])
    expect(hits).toHaveLength(3)
    expect(hits).toEqual(await (await open()).search([id], 'q', 9))
  })

  it('does not come back when the folder is removed while its index is written', async () => {
    const s = await open()
    const real = fs.rename.bind(fs)
    let removed: Promise<void> | undefined
    const spy = vi.spyOn(fs, 'rename').mockImplementation(async (a, b) => {
      if (String(b).endsWith('vectors.bin')) removed = s.remove(s.list()[0].id)
      return real(a, b)
    })
    try {
      await s.add(folder('docs', 2))
      await s.idle()
      await removed
    } finally {
      spy.mockRestore()
    }
    expect(removed).toBeDefined()
    expect(held(s)).toBe(0)
  })

  it('is not kept from before when the new one could not be put in place', async () => {
    const docs = folder('docs', 2)
    const s = await open()
    const id = await added(s, docs)
    await s.search([id], 'q', 5)
    writeFileSync(join(docs, 'new.txt'), 'new')
    const real = fs.rename.bind(fs)
    const spy = vi.spyOn(fs, 'rename').mockImplementation(async (a, b) => {
      if (String(b).endsWith('index.json')) throw new Error('locked')
      return real(a, b)
    })
    s.reindex(id)
    await s.idle()
    spy.mockRestore()
    expect(s.list()[0].error).toBe('locked')
    expect(held(s)).toBe(0)
  })

  it('finds the same parts in the same order as sorting them all', async () => {
    const s = await open()
    const ids = [await added(s, folder('one', 40)), await added(s, folder('two', 40))]
    const q = vec('query')
    const all: { file: string; folder: string; score: number }[] = []
    for (const id of ids) {
      const dir = join(root, 'data', id)
      const index = JSON.parse(await fs.readFile(join(dir, 'index.json'), 'utf8')) as { files: Record<string, { chunks: { text: string }[] }> }
      for (const [file, f] of Object.entries(index.files)) {
        for (const c of f.chunks) all.push({ file, folder: s.list().find((x) => x.id === id)!.name, score: vec(c.text).reduce((n, x, j) => n + x * q[j], 0) })
      }
    }
    all.sort((a, b) => b.score - a.score)
    expect(new Set(all.map((x) => x.score)).size).toBeLessThan(all.length / 2)
    for (const k of [0, 1, 6, 30, 500]) {
      expect((await s.search(ids, 'query', k)).map(({ file, folder, score }) => ({ file, folder, score })), `k ${k}`).toEqual(all.slice(0, k))
    }
    expect(existsSync(join(root, 'data'))).toBe(true)
  })
})
