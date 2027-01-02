// Discover: the download manager. Fake Hub and storage (no network), a temp models folder, a fake Recycle Bin.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { promises as fsp } from 'node:fs'
import type { DiscoverDownload } from '../src/shared/discover'
import { cleanItem, DownloadManager, planChunks, resolveTarget, targetSegments, type EnqueueFile } from '../src/main/discover/downloads'
import { bytesOf, CDN_HOST, fakeHub, sha256, type FakeHubOptions } from './helpers/discoverFakes'

const REPO = 'acme/model-GGUF'
const REV = 'a'.repeat(40)
const dirs: string[] = []
const managers: DownloadManager[] = []
afterEach(async () => {
  // A list that is still being saved would put its file back into a folder that is being removed.
  await Promise.all(managers.splice(0).map((m) => m.flush()))
  // Windows can still hold a file the manager just closed (ENOTEMPTY): retry the cleanup.
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

interface Env {
  root: string
  models: string
  trashDir: string
  statePath: string
  trashed: string[]
  done: DiscoverDownload[]
  events: DiscoverDownload[][]
  make: (hub: ReturnType<typeof fakeHub>, over?: Partial<ConstructorParameters<typeof DownloadManager>[0]>) => DownloadManager
}

function env(): Env {
  const root = mkdtempSync(join(tmpdir(), 'rulz-discover-'))
  dirs.push(root)
  const models = join(root, 'models')
  const trashDir = join(root, 'trash')
  mkdirSync(models)
  mkdirSync(trashDir)
  const e: Env = {
    root,
    models,
    trashDir,
    statePath: join(root, 'data', 'discover-downloads.json'),
    trashed: [],
    done: [],
    events: [],
    make: (hub, over = {}) => {
      const m = new DownloadManager({
        fetch: hub.fetch,
        token: async () => null,
        modelsDir: () => models,
        statePath: e.statePath,
        trash: async (p) => {
          e.trashed.push(p)
          await rename(p, join(trashDir, `${e.trashed.length}-${basename(p)}`))
        },
        freeBytes: async () => 1e15,
        onChange: (l) => e.events.push(l),
        onDone: (d) => e.done.push(d),
        connections: 4,
        minChunkBytes: 1024,
        retryDelaysMs: [0],
        sleep: async () => undefined,
        ...over
      })
      managers.push(m)
      return m
    }
  }
  return e
}

const file = (data: Buffer, over: Partial<EnqueueFile> = {}): EnqueueFile => ({
  repo: REPO,
  revision: REV,
  path: 'm-Q4_K_M.gguf',
  target: `${REPO}/m-Q4_K_M.gguf`,
  size: data.length,
  sha256: sha256(data),
  role: 'model',
  group: 'm-Q4_K_M.gguf',
  ...over
})

async function until(m: DownloadManager, pred: (l: DiscoverDownload[]) => boolean, what = 'the condition'): Promise<DiscoverDownload[]> {
  for (let i = 0; i < 2000; i++) {
    const l = m.list()
    if (pred(l)) {
      await m.flush()
      return l
    }
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error(`timed out waiting for ${what}: ${JSON.stringify(m.list().map((d) => [d.name, d.state, d.error]))}`)
}
const settled = (l: DiscoverDownload[]): boolean => l.length > 0 && l.every((d) => ['done', 'failed', 'paused', 'cancelled'].includes(d.state))
const target = (e: Env, name = 'm-Q4_K_M.gguf'): string => join(e.models, 'acme', 'model-GGUF', name)

/** A gate that holds a transfer once `after` bytes of a response are sent, until opened. */
function gate(after: number): { hold: FakeHubOptions['onChunk']; open: () => void; reached: Promise<void> } {
  let open!: () => void
  const opened = new Promise<void>((r) => (open = r))
  let reach!: () => void
  const reached = new Promise<void>((r) => (reach = r))
  return {
    hold: async ({ sent }) => {
      if (sent >= after) {
        reach()
        await opened
      }
    },
    open,
    reached
  }
}

describe('a download', () => {
  it('splits the file over several ranged connections, checks the sha256 and renames it into place', async () => {
    const e = env()
    const data = bytesOf(100 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    const [d] = await m.enqueue([file(data)])
    expect(d.state === 'queued' || d.state === 'downloading').toBe(true)
    const l = await until(m, settled)
    expect(l[0]).toMatchObject({ state: 'done', bytesDone: data.length, bytesTotal: data.length, verified: true, error: null })
    expect(readFileSync(target(e)).equals(data)).toBe(true)
    expect(existsSync(`${target(e)}.part`)).toBe(false)
    expect(e.done).toHaveLength(1)
    // Four connections, four different ranges that together cover the file.
    const ranges = hub.storageRequests().map((r) => /^bytes=(\d+)-(\d+)$/.exec(r.range ?? '')!.slice(1).map(Number))
    expect(ranges).toHaveLength(4)
    expect(new Set(ranges.map((r) => r[0])).size).toBe(4)
    expect(ranges.reduce((s, r) => s + (r[1] - r[0] + 1), 0)).toBe(data.length)
    // Finished entries are not kept for the next run.
    expect(JSON.parse(readFileSync(e.statePath, 'utf8')).items).toEqual([])
  })

  it('falls back to one connection when the server ignores Range', async () => {
    const e = env()
    const data = bytesOf(60 * 1024, 7)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, noRange: true })
    const m = e.make(hub)
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('done')
    expect(readFileSync(target(e)).equals(data)).toBe(true)
    // The last request is the single whole-file one.
    expect(hub.storageRequests().at(-1)?.range).toBe(`bytes=0-${data.length - 1}`)
  })

  it('does not split a small file', async () => {
    const e = env()
    const data = bytesOf(1500)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await m.enqueue([file(data)])
    await until(m, settled)
    expect(hub.storageRequests()).toHaveLength(1)
    expect(planChunks(1500, 4, 1024)).toHaveLength(1)
    expect(planChunks(10_000, 4, 1024)).toHaveLength(4)
    expect(planChunks(10_000, 4, 1024).at(-1)?.end).toBe(10_000)
  })

  it('resumes after a break and after an app restart, fetching only what is missing', async () => {
    const e = env()
    const data = bytesOf(200 * 1024, 3)
    // The first storage response is cut after 20 KiB; with no retry left the download fails and keeps its progress.
    const broken = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, dropAfter: 20 * 1024, dropTimes: 1 })
    const m1 = e.make(broken, { retryDelaysMs: [] })
    await m1.enqueue([file(data)])
    const failed = await until(m1, settled)
    expect(failed[0].state).toBe('failed')
    expect(failed[0].error).toBeTruthy()
    expect(existsSync(`${target(e)}.part`)).toBe(true)
    expect(existsSync(target(e))).toBe(false)
    const saved = JSON.parse(readFileSync(e.statePath, 'utf8')).items[0]
    const savedBytes = saved.chunks.reduce((s: number, c: { done: number }) => s + c.done, 0)
    expect(savedBytes).toBeGreaterThan(0)
    expect(savedBytes).toBeLessThan(data.length)

    // A new manager (the app started again) reads the saved list, and resuming fetches the rest.
    const healthy = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m2 = e.make(healthy)
    await m2.init()
    expect(m2.list()).toHaveLength(1)
    expect(m2.list()[0].state).toBe('failed')
    expect(m2.list()[0].bytesDone).toBe(savedBytes)
    m2.resume(m2.list()[0].id)
    const l = await until(m2, (x) => x.every((d) => d.state === 'done'))
    expect(l[0].verified).toBe(true)
    expect(readFileSync(target(e)).equals(data)).toBe(true)
    const fetched = healthy.storageRequests().reduce((s, r) => {
      const [a, b] = /^bytes=(\d+)-(\d+)$/.exec(r.range ?? '')!.slice(1).map(Number)
      return s + (b - a + 1)
    }, 0)
    expect(fetched).toBe(data.length - savedBytes)
  })

  it('retries a broken connection by itself', async () => {
    const e = env()
    const data = bytesOf(100 * 1024, 5)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, dropAfter: 10 * 1024, dropTimes: 2 })
    const m = e.make(hub, { retryDelaysMs: [0, 0, 0] })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('done')
    expect(hub.dropped()).toBe(2)
    expect(readFileSync(target(e)).equals(data)).toBe(true)
  })

  it('pauses, keeps the partial file, and resumes', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 11)
    const g = gate(16 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold })
    const m = e.make(hub)
    const [d] = await m.enqueue([file(data)])
    await g.reached
    m.pause(d.id)
    const paused = await until(m, (l) => l[0].state === 'paused', 'paused')
    expect(paused[0].speedBps).toBe(0)
    expect(existsSync(`${target(e)}.part`)).toBe(true)
    g.open()
    m.resume(d.id)
    const l = await until(m, (x) => x[0].state === 'done', 'done')
    expect(l[0].verified).toBe(true)
    expect(readFileSync(target(e)).equals(data)).toBe(true)
  })

  it('continues a partial file of a one-connection download that has no saved progress', async () => {
    const e = env()
    const data = bytesOf(900, 13)
    mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
    writeFileSync(`${target(e)}.part`, data.subarray(0, 300))
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('done')
    expect(hub.storageRequests().map((r) => r.range)).toEqual(['bytes=300-899'])
    expect(readFileSync(target(e)).equals(data)).toBe(true)
  })

  it('downloads the shards of a split model one after another into the repository folder', async () => {
    const e = env()
    const a = bytesOf(5000, 1)
    const b = bytesOf(4000, 2)
    const hub = fakeHub({ files: { 'Q4_K_M/m-00001-of-00002.gguf': a, 'Q4_K_M/m-00002-of-00002.gguf': b, 'mmproj-F16.gguf': bytesOf(800, 3) } })
    const m = e.make(hub)
    const mm = bytesOf(800, 3)
    await m.enqueue([
      file(a, { path: 'Q4_K_M/m-00001-of-00002.gguf', target: `${REPO}/Q4_K_M/m-00001-of-00002.gguf`, group: 'g' }),
      file(b, { path: 'Q4_K_M/m-00002-of-00002.gguf', target: `${REPO}/Q4_K_M/m-00002-of-00002.gguf`, group: 'g' }),
      // An extra goes beside the model's first file.
      file(mm, { path: 'mmproj-F16.gguf', target: `${REPO}/Q4_K_M/mmproj-F16.gguf`, role: 'mmproj', group: 'g' })
    ])
    const l = await until(m, (x) => x.length === 3 && x.every((d) => d.state === 'done'))
    expect(l.map((d) => d.role)).toEqual(['model', 'model', 'mmproj'])
    expect(readdirSync(join(e.models, 'acme', 'model-GGUF', 'Q4_K_M')).sort()).toEqual(['m-00001-of-00002.gguf', 'm-00002-of-00002.gguf', 'mmproj-F16.gguf'])
    expect(e.done).toHaveLength(3)
  })
})

describe('checks and refusals', () => {
  it('keeps a file whose sha256 does not match out of place and moves the partial file to the Recycle Bin', async () => {
    const e = env()
    const data = bytesOf(50 * 1024, 9)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await m.enqueue([file(data, { sha256: 'f'.repeat(64) })])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(l[0].error).toMatch(/checksum/)
    expect(l[0].error).toMatch(/Recycle Bin/)
    expect(existsSync(target(e))).toBe(false)
    expect(existsSync(`${target(e)}.part`)).toBe(false)
    expect(e.trashed).toEqual([`${target(e)}.part`])
    expect(readdirSync(e.trashDir)).toHaveLength(1)
    expect(e.done).toHaveLength(0)
  })

  it('refuses a download whose size is not what the Hub listed', async () => {
    const e = env()
    const data = bytesOf(8 * 1024, 4)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await m.enqueue([file(data, { size: data.length + 100 })])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(existsSync(target(e))).toBe(false)
  })

  it('cancels a running download and moves its partial file to the Recycle Bin', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 21)
    const g = gate(16 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold })
    const m = e.make(hub)
    const [d] = await m.enqueue([file(data)])
    await g.reached
    await m.cancel(d.id)
    await m.flush()
    g.open()
    expect(m.list()[0].state).toBe('cancelled')
    expect(existsSync(`${target(e)}.part`)).toBe(false)
    expect(existsSync(target(e))).toBe(false)
    expect(e.trashed).toEqual([`${target(e)}.part`])
    // Nothing is kept for the next run, and clearing takes the entry away.
    expect(JSON.parse(readFileSync(e.statePath, 'utf8')).items).toEqual([])
    m.clear()
    expect(m.list()).toEqual([])
  })

  it('cancels a paused download too', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 22)
    const g = gate(16 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold })
    const m = e.make(hub)
    const [d] = await m.enqueue([file(data)])
    await g.reached
    m.pause(d.id)
    await until(m, (l) => l[0].state === 'paused')
    g.open()
    await m.cancel(d.id)
    expect(m.list()[0].state).toBe('cancelled')
    expect(e.trashed).toEqual([`${target(e)}.part`])
  })

  it('refuses a download that does not fit on the disk, and queues nothing', async () => {
    const e = env()
    const data = bytesOf(50 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub, { freeBytes: async () => 1000 })
    await expect(m.enqueue([file(data)])).rejects.toThrow(/Not enough free space/)
    expect(m.list()).toEqual([])
    expect(hub.seen).toHaveLength(0)
  })

  it('checks the space again when the download starts', async () => {
    const e = env()
    const data = bytesOf(50 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    let calls = 0
    const m = e.make(hub, { freeBytes: async () => (++calls === 1 ? 1e15 : 1000) })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(l[0].error).toMatch(/Not enough free space/)
    expect(hub.storageRequests()).toHaveLength(0)
  })

  it('refuses a target outside the models folder', async () => {
    const e = env()
    const data = bytesOf(2000)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    for (const bad of ['../evil.gguf', 'acme/../../evil.gguf', '/evil.gguf', 'C:/evil.gguf', 'a\\b.gguf', 'acme//x.gguf', 'con.gguf', 'x./y.gguf', '', 'a/./b.gguf']) {
      await expect(m.enqueue([file(data, { target: bad })]), bad).rejects.toThrow(/not allowed|outside|models folder/)
    }
    expect(m.list()).toEqual([])
    expect(existsSync(join(e.root, 'evil.gguf'))).toBe(false)
    expect(hub.seen).toHaveLength(0)
    expect(() => targetSegments('ok/fine.gguf')).not.toThrow()
  })

  it('refuses a target that leaves the models folder through a link', async () => {
    const e = env()
    const outside = join(e.root, 'outside')
    mkdirSync(outside)
    try {
      symlinkSync(outside, join(e.models, 'acme'), 'junction')
    } catch {
      return // links need a privilege this machine does not give; the other cases cover the path checks
    }
    const data = bytesOf(2000)
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }))
    await expect(m.enqueue([file(data)])).rejects.toThrow(/outside the models folder/)
    expect(readdirSync(outside)).toEqual([])
  })

  it('needs an absolute models folder', async () => {
    await expect(resolveTarget('', 'a/b.gguf')).rejects.toThrow(/models folder/)
    await expect(resolveTarget('models', 'a/b.gguf')).rejects.toThrow(/models folder/)
  })

  it('never overwrites a file that is already there', async () => {
    const e = env()
    const data = bytesOf(3000, 2)
    mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
    writeFileSync(target(e), Buffer.from('someone else'))
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await expect(m.enqueue([file(data)])).rejects.toThrow(/different file/)
    expect(readFileSync(target(e), 'utf8')).toBe('someone else')
    expect(m.list()).toEqual([])
    expect(hub.seen).toHaveLength(0)
  })

  it('lists a file that is already there with the right size as done, without fetching it', async () => {
    const e = env()
    const data = bytesOf(3000, 2)
    mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
    writeFileSync(target(e), data)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    const [d] = await m.enqueue([file(data)])
    expect(d).toMatchObject({ state: 'done', note: 'Already in the models folder.', verified: false })
    expect(hub.seen).toHaveLength(0)
    expect(e.done).toHaveLength(1)
  })

  it('does not queue the same target twice, and asking again continues a paused one', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 31)
    const g = gate(16 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold })
    const m = e.make(hub)
    const [a] = await m.enqueue([file(data)])
    const [b] = await m.enqueue([file(data)])
    expect(b.id).toBe(a.id)
    expect(m.list()).toHaveLength(1)
    await g.reached
    m.pause(a.id)
    await until(m, (l) => l[0].state === 'paused')
    g.open()
    await m.enqueue([file(data)])
    const l = await until(m, (x) => x[0].state === 'done')
    expect(l).toHaveLength(1)
  })
})

describe('review fixes', () => {
  it('queues one entry when two requests for the same target arrive together', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 51)
    const g = gate(16 * 1024)
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold }))
    const [a, b] = await Promise.all([m.enqueue([file(data)]), m.enqueue([file(data)])])
    expect(a[0].id).toBe(b[0].id)
    expect(m.list()).toHaveLength(1)
    await m.cancel(a[0].id)
    g.open()
  })

  it('does not trust a bare partial file when there is no hash to check it against', async () => {
    const e = env()
    const data = bytesOf(900, 13)
    mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
    writeFileSync(`${target(e)}.part`, data.subarray(0, 300))
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data } })
    const m = e.make(hub)
    await m.enqueue([file(data, { sha256: null })])
    await until(m, settled)
    expect(hub.storageRequests().map((r) => r.range)).toEqual(['bytes=0-899'])
    expect(readFileSync(target(e)).equals(data)).toBe(true)
  })

  it('refuses a partial path that is a folder', async () => {
    const e = env()
    const data = bytesOf(900, 14)
    mkdirSync(`${target(e)}.part`, { recursive: true })
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }))
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(l[0].error).toMatch(/not a plain file/)
  })

  it('does not replace a file that appears while downloading', async () => {
    const e = env()
    const data = bytesOf(60 * 1024, 15)
    let planted = false
    const hub = fakeHub({
      files: { 'm-Q4_K_M.gguf': data },
      onChunk: () => {
        if (!planted) {
          planted = true
          mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
          writeFileSync(target(e), 'mine')
        }
      }
    })
    const m = e.make(hub)
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(readFileSync(target(e), 'utf8')).toBe('mine')
  })

  it('says so when the Recycle Bin refused a bad file and it was deleted', async () => {
    const e = env()
    const data = bytesOf(5000, 16)
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }), { trash: async () => { throw new Error('no bin') } })
    await m.enqueue([file(data, { sha256: 'f'.repeat(64) })])
    const l = await until(m, settled)
    expect(l[0].error).toMatch(/Recycle Bin refused it, so it was deleted/)
    expect(existsSync(`${target(e)}.part`)).toBe(false)
  })
})

describe('the final move', () => {
  // EISDIR: what Node reports for a hard link on exFAT or FAT32 (Windows' ERROR_INVALID_FUNCTION).
  it.each(['EPERM', 'EISDIR'])('without hard links (%s), claims the name first and renames over its own placeholder', async (code) => {
    const e = env()
    const data = bytesOf(5000, 61)
    const spy = vi.spyOn(fsp, 'link').mockRejectedValue(Object.assign(new Error('no links'), { code }))
    try {
      const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }))
      await m.enqueue([file(data)])
      const l = await until(m, settled)
      expect(l[0].state).toBe('done')
      expect(readFileSync(target(e)).equals(data)).toBe(true)
      expect(existsSync(`${target(e)}.part`)).toBe(false)
    } finally {
      spy.mockRestore()
    }
  })

  it('without hard links, still does not replace a file that appeared meanwhile', async () => {
    const e = env()
    const data = bytesOf(5000, 62)
    const spy = vi.spyOn(fsp, 'link').mockRejectedValue(Object.assign(new Error('no links'), { code: 'EPERM' }))
    try {
      const hub = fakeHub({
        files: { 'm-Q4_K_M.gguf': data },
        onChunk: () => {
          mkdirSync(join(e.models, 'acme', 'model-GGUF'), { recursive: true })
          if (!existsSync(target(e))) writeFileSync(target(e), 'mine')
        }
      })
      const m = e.make(hub)
      await m.enqueue([file(data)])
      const l = await until(m, settled)
      expect(l[0].state).toBe('failed')
      expect(readFileSync(target(e), 'utf8')).toBe('mine')
    } finally {
      spy.mockRestore()
    }
  })

  it('is done, with a note, when the verified file is in place but the leftover partial file cannot be removed', async () => {
    const e = env()
    const data = bytesOf(5000, 63)
    const real = fsp.unlink.bind(fsp)
    const spy = vi.spyOn(fsp, 'unlink').mockImplementation(async (p) => {
      if (String(p).endsWith('.part')) throw Object.assign(new Error('locked'), { code: 'EBUSY' })
      return real(p)
    })
    try {
      const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }), { trash: async () => { throw new Error('no bin') } })
      await m.enqueue([file(data)])
      const l = await until(m, settled)
      expect(l[0]).toMatchObject({ state: 'done', verified: true })
      expect(l[0].note).toMatch(/leftover partial file could not be removed/)
      expect(l[0].note).toContain('.part')
      expect(readFileSync(target(e)).equals(data)).toBe(true)
    } finally {
      spy.mockRestore()
    }
  })

  it('does not save progress when the partial file cannot be flushed', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 64)
    const g = gate(16 * 1024)
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold }))
    await m.enqueue([file(data)])
    await g.reached
    await m.flush()
    const before = readFileSync(e.statePath, 'utf8')
    const orig = (await fsp.open(join(e.root, 'probe'), 'w'))
    const proto = Object.getPrototypeOf(orig)
    await orig.close()
    const spy = vi.spyOn(proto, 'datasync').mockRejectedValue(new Error('disk gone'))
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    try {
      m.pause(m.list()[0].id)
      await until(m, (l) => l[0].state === 'failed')
    } finally {
      spy.mockRestore()
      warn.mockRestore()
      g.open()
    }
    // The failure forgot the progress instead of saving bytes that may not be on disk.
    const saved = JSON.parse(readFileSync(e.statePath, 'utf8')).items[0]
    expect(saved.chunks).toEqual([])
    expect(saved.error).toMatch(/flushed/)
    expect(before).toContain('"chunks"')
  })
})

describe('the token', () => {
  it('is sent to huggingface.co for a gated file and never to the storage host', async () => {
    const e = env()
    const data = bytesOf(40 * 1024, 6)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, gated: true, token: 'hf_secret' })
    const m = e.make(hub, { token: async () => 'hf_secret' })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('done')
    const resolves = hub.seen.filter((s) => s.host === 'huggingface.co' && s.url.includes('/resolve/'))
    expect(resolves.some((s) => s.authorization === 'Bearer hf_secret')).toBe(true)
    expect(hub.seen.filter((s) => s.host === CDN_HOST).every((s) => s.authorization === null)).toBe(true)
    expect(hub.seen.filter((s) => s.host !== 'huggingface.co' && s.host !== CDN_HOST)).toEqual([])
    expect(JSON.stringify(m.list())).not.toContain('hf_secret')
  })

  it('says a gated repository needs access when there is no token, without any token text', async () => {
    const e = env()
    const data = bytesOf(2000)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, gated: true, token: 'hf_secret' })
    const m = e.make(hub, { token: async () => null })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].state).toBe('failed')
    expect(l[0].error).toMatch(/gated or private/)
    expect(l[0].error).toMatch(/vast\.ai page/)
  })

  it('says the saved token was refused when it has no access', async () => {
    const e = env()
    const data = bytesOf(2000)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, gated: true, token: 'hf_right' })
    const m = e.make(hub, { token: async () => 'hf_wrong_one' })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    expect(l[0].error).toMatch(/refused access with the saved token/)
    expect(l[0].error).not.toContain('hf_wrong_one')
  })

  it('with a line break in it is named as the problem and never shown or saved', async () => {
    const e = env()
    const data = bytesOf(2000)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, gated: true, token: 'hf_right' })
    // Node's fetch refuses such a header with an error that quotes it.
    const strict = { ...hub, fetch: (async (u: string, init?: RequestInit) => (new Headers(init?.headers), hub.fetch(u, init))) as typeof fetch }
    const m = e.make(strict, { token: async () => 'hf_SECRETTOKEN\nsecondline' })
    await m.enqueue([file(data)])
    const l = await until(m, settled)
    await m.flush()
    expect(l[0].error).toMatch(/Hugging Face token has characters that are not allowed/)
    expect(readFileSync(e.statePath, 'utf8')).not.toContain('SECRETTOKEN')
    // The list of an older version may hold the error that quotes it: it is taken out at the next start.
    const old = JSON.parse(readFileSync(e.statePath, 'utf8')) as { items: { error: string }[] }
    old.items[0].error = 'Headers.append: "Bearer hf_SECRETTOKEN secondline" is an invalid header value.'
    writeFileSync(e.statePath, JSON.stringify(old))
    const m2 = e.make(strict)
    await m2.init()
    await m2.flush()
    expect(m2.list()[0].error).toMatch(/Hugging Face token has characters that are not allowed/)
    expect(readFileSync(e.statePath, 'utf8')).not.toContain('SECRETTOKEN')
  })
})

describe('the saved list', () => {
  it('is not written over when it was locked at the start, and comes back with the next save', async () => {
    const e = env()
    const saved = {
      id: 'old1', repo: REPO, revision: REV, path: 'old.gguf', name: 'old.gguf', role: 'model', group: 'old.gguf',
      target: join(e.models, 'acme', 'model-GGUF', 'old.gguf'), size: 100, sha256: 'a'.repeat(64), state: 'paused',
      chunks: [{ start: 0, end: 100, done: 10 }], createdAt: 5
    }
    // A folder in the file's place cannot be read as a file, like one that stays locked.
    mkdirSync(e.statePath, { recursive: true })
    const data = bytesOf(2000)
    const m = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }))
    await m.init()
    expect(m.list()).toEqual([])
    rmSync(e.statePath, { recursive: true })
    writeFileSync(e.statePath, JSON.stringify({ version: 1, items: [saved] }))
    await m.enqueue([file(data)])
    await until(m, (l) => l.some((i) => i.state === 'done'))
    await m.flush()
    expect(m.list().map((i) => i.id)).toContain('old1')
    expect(JSON.parse(readFileSync(e.statePath, 'utf8')).items.map((i: { id: string }) => i.id)).toEqual(['old1'])
  })

  it('brings running and waiting downloads back paused, and a failed one as failed', async () => {
    const e = env()
    const good = {
      id: 'i1', repo: REPO, revision: REV, path: 'x.gguf', name: 'x.gguf', role: 'model', group: 'x.gguf',
      target: join(e.models, 'acme', 'model-GGUF', 'x.gguf'), size: 100, sha256: 'a'.repeat(64), state: 'downloading',
      chunks: [{ start: 0, end: 50, done: 10 }, { start: 50, end: 100, done: 0 }], createdAt: 5
    }
    expect(cleanItem(good)).toMatchObject({ state: 'paused', error: null })
    expect(cleanItem({ ...good, state: 'queued' })?.state).toBe('paused')
    expect(cleanItem({ ...good, state: 'failed', error: 'x' })).toMatchObject({ state: 'failed', error: 'x' })
    expect(cleanItem({ ...good, state: 'done' })).toBeNull()
    // Ranges that do not tile the file are dropped (the download starts over); a relative target is refused.
    expect(cleanItem({ ...good, chunks: [{ start: 0, end: 40, done: 0 }] })?.chunks).toEqual([])
    expect(cleanItem({ ...good, chunks: [{ start: 0, end: 100, done: 101 }] })?.chunks).toEqual([])
    expect(cleanItem({ ...good, target: 'models/x.gguf' })).toBeNull()
    expect(cleanItem({ ...good, size: -1 })).toBeNull()
    expect(cleanItem('nope')).toBeNull()
  })

  it('stops what runs when disposed and leaves the partial file and the list for the next start', async () => {
    const e = env()
    const data = bytesOf(120 * 1024, 41)
    const g = gate(16 * 1024)
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': data }, onChunk: g.hold })
    const m = e.make(hub)
    await m.enqueue([file(data)])
    await g.reached
    await m.dispose()
    g.open()
    expect(existsSync(`${target(e)}.part`)).toBe(true)
    const saved = JSON.parse(readFileSync(e.statePath, 'utf8')).items
    expect(saved).toHaveLength(1)
    expect(saved[0].state).toBe('paused')
    const m2 = e.make(fakeHub({ files: { 'm-Q4_K_M.gguf': data } }))
    await m2.init()
    m2.resume(m2.list()[0].id)
    const l = await until(m2, (x) => x[0].state === 'done')
    expect(l[0].verified).toBe(true)
    expect(readFileSync(target(e)).equals(data)).toBe(true)
  })
})
