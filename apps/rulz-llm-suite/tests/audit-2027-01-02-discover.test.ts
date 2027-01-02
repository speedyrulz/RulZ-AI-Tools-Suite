// Discover: update checks that overlap, files replaced by hand, repositories that cannot be read, a locked list of sources,
// and downloads that do not fit together. Fake Hub (no network), temp folders.
import { mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ModelEntry } from '../src/shared/types'
import { DownloadManager, type EnqueueFile } from '../src/main/discover/downloads'
import { compareFile, ModelUpdates } from '../src/main/discover/updates'
import { bytesOf, fakeHub, sha256 } from './helpers/discoverFakes'

const REPO = 'acme/model-GGUF'
const REV = 'a'.repeat(40)
const MiB = 1024 * 1024
const dirs: string[] = []
const live: { flush(): Promise<void> }[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  await Promise.all(live.splice(0).map((u) => u.flush()))
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function env(files: Record<string, Buffer>): { root: string; models: string; put: (rel: string, data: Buffer) => string; model: (rel: string, extra?: Partial<ModelEntry>) => ModelEntry; updates: (list: ModelEntry[]) => ModelUpdates } {
  const root = mkdtempSync(join(tmpdir(), 'rulz-discover-'))
  dirs.push(root)
  const models = join(root, 'models')
  mkdirSync(models)
  return {
    root,
    models,
    put: (rel, data) => {
      const p = join(models, ...rel.split('/'))
      mkdirSync(dirname(p), { recursive: true })
      writeFileSync(p, data)
      return p
    },
    model: (rel, extra = {}) => {
      const path = join(models, ...rel.split('/'))
      return { id: rel, name: rel, folder: '', path, files: [path], sizeBytes: 0, info: null, modifiedAt: 0, ...extra }
    },
    updates: (list) => {
      const u = new ModelUpdates({ hub: { fetch: fakeHub({ files }).fetch, token: async () => null }, userData: root, modelsDir: () => models, models: () => list, onChange: () => undefined })
      live.push(u)
      return u
    }
  }
}

describe('model updates', () => {
  it('updates a model, and checks all of them, while another one is being checked', async () => {
    const e = env({ 'a.gguf': bytesOf(100), 'b.gguf': bytesOf(120, 2) })
    for (const f of ['a', 'b']) e.put(`${REPO}/${f}.gguf`, bytesOf(100))
    const u = e.updates([e.model(`${REPO}/a.gguf`), e.model(`${REPO}/b.gguf`)])
    await u.init()
    const first = u.check(`${REPO}/a.gguf`)
    expect(u.check(`${REPO}/a.gguf`)).toBe(first)
    const [files, all] = await Promise.all([u.updateFiles(`${REPO}/b.gguf`), u.check()])
    expect(files.map((f) => f.path)).toEqual(['b.gguf'])
    expect(all.models.map((m) => m.state)).toEqual(['current', 'updated'])
  })

  it('compares a file that was replaced by hand by its size, not by the hash of the old download', () => {
    const hash = 'c'.repeat(64)
    const t = { localPath: '/m/a.gguf', rel: 'acme/r/a.gguf', role: 'model' as const, repo: 'acme/r', path: 'a.gguf', record: { repo: 'acme/r', revision: REV, path: 'a.gguf', size: 100, at: 0, sha256: hash } }
    expect(compareFile(t, 77, [{ path: 'a.gguf', size: 100, sha256: hash }])).toMatchObject({ state: 'changed', by: 'size' })
    expect(compareFile(t, 100, [{ path: 'a.gguf', size: 100, sha256: hash }])).toMatchObject({ state: 'same', by: 'sha256' })
  })

  it('does not call a model current when one of its repositories could not be read', async () => {
    const e = env({ 'm.gguf': bytesOf(100) })
    e.put(`${REPO}/m.gguf`, bytesOf(100))
    const projector = e.put(`${REPO}/mmproj.gguf`, bytesOf(50, 3))
    const u = e.updates([e.model(`${REPO}/m.gguf`, { mmproj: { path: projector, sizeBytes: 50 } as ModelEntry['mmproj'] })])
    await u.init()
    u.record({ target: projector, repo: 'other/gone', revision: REV, path: 'mmproj.gguf', size: 50, sha256: null })
    expect((await u.check()).models[0]).toMatchObject({ state: 'unknown', error: expect.stringContaining('no such repository') })
    // Nor once the file that had an update was downloaded.
    writeFileSync(join(e.models, REPO, 'm.gguf'), bytesOf(90))
    expect((await u.check()).models[0]).toMatchObject({ state: 'updated', error: expect.any(String) })
    u.record({ target: join(e.models, REPO, 'm.gguf'), repo: REPO, revision: REV, path: 'm.gguf', size: 100, sha256: null })
    expect(u.get().models[0].state).toBe('unknown')
  })

  it('keeps the saved sources when their file was locked at the start', async () => {
    const e = env({})
    const path = join(e.root, 'model-sources.json')
    const old = { repo: 'a/b', revision: REV, path: 'x.gguf', sha256: 'c'.repeat(64), size: 1, at: 1 }
    writeFileSync(path, JSON.stringify({ version: 1, files: { 'a/b/x.gguf': old } }))
    const real = fs.readFile
    let locked = true
    vi.spyOn(fs, 'readFile').mockImplementation(((f: string, ...rest: unknown[]) =>
      locked && f === path ? Promise.reject(Object.assign(new Error('EIO: i/o error'), { code: 'EIO' })) : (real as (...a: unknown[]) => unknown)(f, ...rest)) as never)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const u = e.updates([])
    await u.init()
    const add = (name: string): void => u.record({ target: join(e.models, 'n', 'm', name), repo: 'n/m', revision: REV, path: name, sha256: null, size: 2 })
    const saved = (): string[] => Object.keys(JSON.parse(readFileSync(path, 'utf8')).files).sort()
    add('y.gguf')
    await u.flush()
    // Still locked: nothing is written over it.
    expect(saved()).toEqual(['a/b/x.gguf'])
    locked = false
    add('z.gguf')
    await u.flush()
    expect(saved()).toEqual(['a/b/x.gguf', 'n/m/y.gguf', 'n/m/z.gguf'])
    expect(u.sourceOf(join(e.models, 'a', 'b', 'x.gguf'))).toEqual(old)
  })
})

describe('downloads', () => {
  const file = (name: string, data: Buffer, over: Partial<EnqueueFile> = {}): EnqueueFile => ({ repo: REPO, revision: REV, path: name, target: `${REPO}/${name}`, size: data.length, sha256: sha256(data), role: 'model', group: name, ...over })
  const manager = (e: ReturnType<typeof env>, hub: ReturnType<typeof fakeHub>, over: Partial<ConstructorParameters<typeof DownloadManager>[0]> = {}): DownloadManager => {
    const m = new DownloadManager({ fetch: hub.fetch, token: async () => null, modelsDir: () => e.models, statePath: join(e.root, 'downloads.json'), trash: async () => undefined, freeBytes: async () => 1e15, onChange: () => undefined, retryDelaysMs: [0], sleep: async () => undefined, ...over })
    live.push(m)
    return m
  }
  const settled = (m: DownloadManager): Promise<void> => expect.poll(() => m.list().every((d) => d.state === 'done' || d.state === 'failed'), { timeout: 10_000, interval: 5 }).toBe(true)

  it('refuses a second download that does not fit beside the running one, and counts what that one has taken', async () => {
    const e = env({})
    const a = bytesOf(600 * 1024)
    const b = bytesOf(600 * 1024, 2)
    let open!: () => void
    const opened = new Promise<void>((r) => (open = r))
    let reach!: () => void
    const reached = new Promise<void>((r) => (reach = r))
    const hub = fakeHub({
      files: { 'a.gguf': a, 'b.gguf': b },
      onChunk: async ({ sent }) => {
        if (sent < 1) return
        reach()
        await opened
      }
    })
    const m = manager(e, hub, { freeBytes: async () => 257 * MiB })
    await m.enqueue([file('a.gguf', a)])
    await reached
    await expect(m.enqueue([file('b.gguf', b)])).rejects.toThrow(/Not enough free space.*other downloads/)
    // The partial file holds its whole room already, as Windows reserves it: nothing is counted twice.
    const stat = fs.stat
    vi.spyOn(fs, 'stat').mockImplementation((async (p: string) => {
      const st = await stat(p)
      if (p.endsWith('a.gguf.part')) st.blocks = Math.ceil(a.length / 512)
      return st
    }) as never)
    await m.enqueue([file('b.gguf', b)])
    open()
    await settled(m)
    expect(m.list().map((d) => d.state)).toEqual(['done', 'done'])
  })

  it('says why the old file could not go to the Recycle Bin', async () => {
    const e = env({})
    const fresh = bytesOf(160, 5)
    e.put(`${REPO}/m.gguf`, bytesOf(100))
    const m = manager(e, fakeHub({ files: { 'm.gguf': fresh } }), { trash: () => Promise.reject(new Error('The drive has no Recycle Bin')) })
    await m.enqueue([file('m.gguf', fresh, { replace: true })])
    await settled(m)
    expect(m.list()[0]).toMatchObject({ state: 'failed', error: expect.stringContaining('The drive has no Recycle Bin') })
  })
})
