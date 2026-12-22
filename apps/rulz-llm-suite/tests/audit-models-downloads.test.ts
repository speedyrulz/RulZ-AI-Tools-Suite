// Discover downloads: a cancel that waits for the Recycle Bin, and a leftover download of another version of the file.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DownloadManager, type EnqueueFile } from '../src/main/discover/downloads'
import type { DiscoverDownload } from '../src/shared/discover'
import { bytesOf, fakeHub, sha256, type FakeHubOptions } from './helpers/discoverFakes'

const REPO = 'acme/model-GGUF'
const dirs: string[] = []
const managers: DownloadManager[] = []
afterEach(async () => {
  for (const m of managers.splice(0)) await m.dispose()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function setup(opts: FakeHubOptions, trash?: (p: string) => Promise<void>) {
  const root = mkdtempSync(join(tmpdir(), 'rulz-audit-dl-'))
  dirs.push(root)
  const models = join(root, 'models')
  const bin = join(root, 'trash')
  mkdirSync(models)
  mkdirSync(bin)
  const hub = fakeHub(opts)
  let n = 0
  const toBin = (p: string): Promise<void> => rename(p, join(bin, `${++n}-${basename(p)}`))
  const make = (): DownloadManager => {
    const m = new DownloadManager({
      fetch: hub.fetch,
      token: async () => null,
      modelsDir: () => models,
      statePath: join(root, 'downloads.json'),
      trash: async (p) => {
        await trash?.(p)
        await toBin(p)
      },
      freeBytes: async () => 1e15,
      onChange: () => undefined,
      connections: 1,
      retryDelaysMs: [0],
      sleep: async () => undefined
    })
    managers.push(m)
    return m
  }
  return { root, models, hub, make }
}
const file = (name: string, data: Buffer, revision: string): EnqueueFile => ({
  repo: REPO, revision, path: name, target: `${REPO}/${name}`, size: data.length, sha256: sha256(data), role: 'model', group: name
})
async function until(m: DownloadManager, pred: (l: DiscoverDownload[]) => boolean): Promise<void> {
  await expect.poll(() => pred(m.list()), { timeout: 10_000, interval: 5 }).toBe(true)
}
function latch(): { wait: Promise<void>; open: () => void } {
  let open!: () => void
  return { wait: new Promise<void>((r) => (open = r)), open }
}

describe('Discover downloads', () => {
  it('does not start a waiting download that is being cancelled', async () => {
    const a = bytesOf(40_000)
    const b = bytesOf(50_000, 2)
    const holdA = latch()
    const holdTrash = latch()
    const inTrash = latch()
    const { models, hub, make } = setup(
      { files: { 'a.gguf': a, 'b.gguf': b }, onChunk: ({ path }) => (path === 'a.gguf' ? holdA.wait : undefined) },
      async () => {
        inTrash.open()
        await holdTrash.wait
      }
    )
    const m = make()
    const rev = 'a'.repeat(40)
    const [first, second] = await m.enqueue([file('a.gguf', a, rev), file('b.gguf', b, rev)])
    // What an earlier try of the second file left behind.
    const part = join(models, 'acme', 'model-GGUF', 'b.gguf.part')
    mkdirSync(dirname(part), { recursive: true })
    writeFileSync(part, b.subarray(0, 1000))
    const cancelled = m.cancel(second.id)
    await inTrash.wait
    // The first download ends while the Recycle Bin still works on the second one's partial file.
    holdA.open()
    await until(m, (l) => l.find((d) => d.id === first.id)?.state === 'done')
    await new Promise((r) => setTimeout(r, 50))
    holdTrash.open()
    await cancelled
    await new Promise((r) => setTimeout(r, 100))
    expect(hub.storageRequests().filter((s) => s.url.includes('b.gguf'))).toEqual([])
    expect(m.list().find((d) => d.id === second.id)?.state).toBe('cancelled')
  })

  it('downloads the version that was asked for, not a paused older version of the same file', async () => {
    const old = bytesOf(30_000)
    const fresh = bytesOf(45_000, 7)
    const newRev = 'b'.repeat(40)
    const { root, models, make } = setup({ sha: newRev, files: { 'm.gguf': fresh } })
    const target = join(models, 'acme', 'model-GGUF', 'm.gguf')
    writeFileSync(
      join(root, 'downloads.json'),
      JSON.stringify({ version: 1, items: [{ ...file('m.gguf', old, 'a'.repeat(40)), id: 'old', name: 'm.gguf', target, state: 'paused', replace: false, chunks: [], createdAt: 1 }] })
    )
    const m = make()
    await m.init()
    expect(m.list()).toHaveLength(1)
    await m.enqueue([file('m.gguf', fresh, newRev)])
    await until(m, (l) => l.every((d) => ['done', 'failed', 'cancelled'].includes(d.state)))
    expect(m.list().filter((d) => d.state === 'done').map((d) => [d.revision, d.bytesTotal])).toEqual([[newRev, fresh.length]])
    expect(readFileSync(target).equals(fresh)).toBe(true)
  })

  it('continues a paused download when the newer revision has the same file', async () => {
    const data = bytesOf(30_000)
    const newRev = 'b'.repeat(40)
    const { root, models, hub, make } = setup({ sha: newRev, files: { 'm.gguf': data } })
    const target = join(models, 'acme', 'model-GGUF', 'm.gguf')
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(`${target}.part`, data.subarray(0, 10_000))
    writeFileSync(
      join(root, 'downloads.json'),
      JSON.stringify({ version: 1, items: [{ ...file('m.gguf', data, 'a'.repeat(40)), id: 'old', name: 'm.gguf', target, state: 'paused', replace: false, chunks: [{ start: 0, end: 30_000, done: 10_000 }], createdAt: 1 }] })
    )
    const m = make()
    await m.init()
    await m.enqueue([file('m.gguf', data, newRev)])
    await until(m, (l) => l.every((d) => ['done', 'failed', 'cancelled'].includes(d.state)))
    expect(m.list().map((d) => [d.id, d.state, d.revision])).toEqual([['old', 'done', newRev]])
    expect(hub.storageRequests().map((s) => s.range)).toEqual(['bytes=10000-29999'])
    expect(readFileSync(target).equals(data)).toBe(true)
  })

  it('a cancel does not take the partial file of a request for the same file that was already under way', async () => {
    const data = bytesOf(30_000)
    const rev = 'a'.repeat(40)
    const trashed: string[] = []
    const { root, models, make } = setup({ sha: rev, files: { 'm.gguf': data } }, async (p) => void trashed.push(p))
    const target = join(models, 'acme', 'model-GGUF', 'm.gguf')
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(`${target}.part`, data.subarray(0, 10_000))
    writeFileSync(
      join(root, 'downloads.json'),
      JSON.stringify({ version: 1, items: [{ ...file('m.gguf', data, rev), id: 'old', name: 'm.gguf', target, state: 'paused', replace: false, chunks: [], createdAt: 1 }] })
    )
    const m = make()
    await m.init()
    // The request has not looked at the list yet when the cancel comes; its download then goes on with the .part file.
    const asked = m.enqueue([file('m.gguf', data, rev)])
    const cancelled = m.cancel('old')
    await asked
    await cancelled
    await until(m, (l) => l.some((d) => d.id !== 'old' && ['done', 'failed'].includes(d.state)))
    expect(m.list().find((d) => d.id !== 'old')).toMatchObject({ state: 'done', error: null })
    expect(trashed).toEqual([])
    expect(readFileSync(target).equals(data)).toBe(true)
  })
})
