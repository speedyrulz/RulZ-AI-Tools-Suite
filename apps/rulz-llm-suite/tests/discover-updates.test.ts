// Model update notices (0.71.0): which repository a model came from, the comparison with the Hub's newest files, and an
// update that replaces the old file only once the new one is checked. Fake Hub (no network), temp folders.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { ModelUpdateFile, ModelUpdateReport } from '../src/shared/discover'
import type { ModelEntry } from '../src/shared/types'
import { DownloadManager } from '../src/main/discover/downloads'
import { compareFile, inferSource, ModelUpdates, overallState, relToModels } from '../src/main/discover/updates'
import { bytesOf, fakeHub, sha256 } from './helpers/discoverFakes'

const REPO = 'acme/model-GGUF'
const REV = 'a'.repeat(40)
const dirs: string[] = []
/** Checkers whose state files may still be being written: the folders go only after they are on disk. */
const live: ModelUpdates[] = []
afterEach(async () => {
  await Promise.all(live.splice(0).map((u) => u.flush()))
  // Windows can still hold a file the service just closed (ENOTEMPTY): retry the cleanup.
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function tmp(): { root: string; models: string; data: string; trash: string } {
  const root = mkdtempSync(join(tmpdir(), 'rulz-updates-'))
  dirs.push(root)
  const models = join(root, 'models')
  const data = join(root, 'data')
  const trash = join(root, 'trash')
  for (const d of [models, data, trash]) mkdirSync(d)
  return { root, models, data, trash }
}

function model(models: string, rel: string, extra: Partial<ModelEntry> = {}): ModelEntry {
  const path = join(models, ...rel.split('/'))
  return { id: rel, name: basename(rel), folder: rel.split('/').slice(0, -1).join('/'), path, files: [path], sizeBytes: 0, info: null, modifiedAt: 0, ...extra }
}

function put(models: string, rel: string, data: Buffer): string {
  const p = join(models, ...rel.split('/'))
  mkdirSync(join(p, '..'), { recursive: true })
  writeFileSync(p, data)
  return p
}

describe('where a model came from', () => {
  it('reads owner/repo/path from a path in the models folder, and refuses other shapes', () => {
    expect(inferSource('acme/model-GGUF/Q4/m-Q4.gguf')).toEqual({ repo: 'acme/model-GGUF', path: 'Q4/m-Q4.gguf' })
    expect(inferSource('m.gguf')).toBeNull()
    expect(inferSource('folder/m.gguf')).toBeNull()
    expect(inferSource('a b/c/m.gguf')).toBeNull()
  })

  it('gives a path relative to the models folder only for a file inside it', () => {
    const root = join(tmpdir(), 'models-x')
    expect(relToModels(root, join(root, 'a', 'b.gguf'))).toBe('a/b.gguf')
    expect(relToModels(root, join(tmpdir(), 'other', 'b.gguf'))).toBeNull()
    expect(relToModels('', join(root, 'b.gguf'))).toBeNull()
  })
})

describe('comparing a file', () => {
  const t = { localPath: '/m/a.gguf', rel: 'acme/r/a.gguf', role: 'model' as const, repo: 'acme/r', path: 'a.gguf' }
  const listing = [{ path: 'a.gguf', size: 100, sha256: 'c'.repeat(64) }]

  it('uses the sha256 a Discover download recorded', () => {
    const rec = { repo: 'acme/r', revision: REV, path: 'a.gguf', size: 100, at: 0 }
    expect(compareFile({ ...t, record: { ...rec, sha256: 'c'.repeat(64) } }, 100, listing)).toMatchObject({ state: 'same', by: 'sha256' })
    // Same size, other hash: a changed file the size alone would miss.
    expect(compareFile({ ...t, record: { ...rec, sha256: 'd'.repeat(64) } }, 100, listing)).toMatchObject({ state: 'changed', by: 'sha256', remoteBytes: 100 })
  })

  it('falls back to the size for a file from elsewhere, and says when the repository no longer has it', () => {
    expect(compareFile({ ...t, record: null }, 100, listing)).toMatchObject({ state: 'same', by: 'size' })
    expect(compareFile({ ...t, record: null }, 99, listing)).toMatchObject({ state: 'changed', by: 'size' })
    expect(compareFile({ ...t, path: 'gone.gguf', record: null }, 99, listing)).toMatchObject({ state: 'removed', remoteBytes: null })
  })

  it('rates a model by its files: a changed one wins over a removed one', () => {
    const f = (state: ModelUpdateFile['state']): ModelUpdateFile => ({ localPath: '', path: '', role: 'model', state, by: 'size', localBytes: 0, remoteBytes: 0 })
    expect(overallState([f('same'), f('same')])).toBe('current')
    expect(overallState([f('same'), f('removed')])).toBe('removed')
    expect(overallState([f('removed'), f('changed')])).toBe('updated')
  })
})

describe('the update check', () => {
  function setup(files: Record<string, Buffer>, models: () => ModelEntry[], dirsOf = tmp()) {
    const hub = fakeHub({ files })
    const reports: ModelUpdateReport[] = []
    const u = new ModelUpdates({ hub: { fetch: hub.fetch, token: async () => null }, userData: dirsOf.data, modelsDir: () => dirsOf.models, models, onChange: (r) => reports.push(r) })
    live.push(u)
    return { u, hub, reports, ...dirsOf }
  }

  it('finds a newer file by size, a current one, and leaves out models that are not in an owner/repo folder', async () => {
    const d = tmp()
    put(d.models, `${REPO}/old-Q4.gguf`, bytesOf(100))
    put(d.models, `${REPO}/same-Q8.gguf`, bytesOf(200, 2))
    put(d.models, 'loose.gguf', bytesOf(10))
    const list = [model(d.models, `${REPO}/old-Q4.gguf`), model(d.models, `${REPO}/same-Q8.gguf`), model(d.models, 'loose.gguf')]
    const { u, hub } = setup({ 'old-Q4.gguf': bytesOf(120), 'same-Q8.gguf': bytesOf(200, 2) }, () => list, d)
    await u.init()
    const r = await u.check()
    expect(r.skipped).toBe(1)
    expect(r.models.map((m) => [m.modelId, m.state])).toEqual([
      [`${REPO}/old-Q4.gguf`, 'updated'],
      [`${REPO}/same-Q8.gguf`, 'current']
    ])
    expect(r.models[0]).toMatchObject({ repo: REPO, revision: REV })
    // One listing for the repository, not one per model.
    expect(hub.seen.filter((s) => s.url.includes('/tree/')).length).toBe(1)
    // Kept between runs.
    await u.flush()
    const again = new ModelUpdates({ hub: { fetch: hub.fetch, token: async () => null }, userData: d.data, modelsDir: () => d.models, models: () => list, onChange: () => undefined })
    live.push(again)
    await again.init()
    expect(again.get().models.map((m) => m.state)).toEqual(['updated', 'current'])
  })

  it('says unknown with a reason when the repository is gone', async () => {
    const d = tmp()
    put(d.models, 'other/missing/m.gguf', bytesOf(10))
    const list = [model(d.models, 'other/missing/m.gguf')]
    const { u } = setup({}, () => list, d)
    const r = await u.check()
    expect(r.models[0].state).toBe('unknown')
    expect(r.models[0].error).toMatch(/no such repository/)
  })

  it('ties a projector to its repository only through a record, and a record makes a same-size change visible', async () => {
    const d = tmp()
    const local = bytesOf(100)
    const p = put(d.models, `${REPO}/m-Q4.gguf`, local)
    const proj = put(d.models, `${REPO}/mmproj-renamed.gguf`, bytesOf(50, 3))
    const list = [model(d.models, `${REPO}/m-Q4.gguf`, { mmproj: { path: proj, sizeBytes: 50 } })]
    // Same size on the Hub, other bytes.
    const { u } = setup({ 'm-Q4.gguf': bytesOf(100, 9), 'mmproj-F16.gguf': bytesOf(50, 3) }, () => list, d)
    let r = await u.check()
    expect(r.models[0].files.map((f) => [f.role, f.state, f.by])).toEqual([['model', 'same', 'size']])
    u.record({ repo: REPO, revision: REV, path: 'm-Q4.gguf', target: p, size: 100, sha256: sha256(local) })
    u.record({ repo: REPO, revision: REV, path: 'mmproj-F16.gguf', target: proj, size: 50, sha256: sha256(bytesOf(50, 3)) })
    r = await u.check()
    expect(r.models[0].files.map((f) => [f.role, f.state, f.by])).toEqual([
      ['model', 'changed', 'sha256'],
      ['mmproj', 'same', 'sha256']
    ])
    expect(r.models[0].state).toBe('updated')
  })

  it('queues the changed files to replace the old ones, and refuses when nothing changed', async () => {
    const d = tmp()
    put(d.models, `${REPO}/m-Q4.gguf`, bytesOf(100))
    const list = [model(d.models, `${REPO}/m-Q4.gguf`)]
    const remote = bytesOf(130)
    const { u } = setup({ 'm-Q4.gguf': remote }, () => list, d)
    const files = await u.updateFiles(`${REPO}/m-Q4.gguf`)
    expect(files).toEqual([
      { repo: REPO, revision: REV, path: 'm-Q4.gguf', target: `${REPO}/m-Q4.gguf`, size: 130, sha256: sha256(remote), role: 'model', group: `update:${REPO}/m-Q4.gguf`, replace: true }
    ])
    const d2 = tmp()
    put(d2.models, `${REPO}/m-Q4.gguf`, remote)
    const list2 = [model(d2.models, `${REPO}/m-Q4.gguf`)]
    const s2 = setup({ 'm-Q4.gguf': remote }, () => list2, d2)
    await expect(s2.u.updateFiles(`${REPO}/m-Q4.gguf`)).rejects.toThrow(/already the newest/)
  })
})

describe('an update download', () => {
  async function run(trashFails: boolean) {
    const d = tmp()
    const old = bytesOf(100)
    const p = put(d.models, `${REPO}/m-Q4.gguf`, old)
    const fresh = bytesOf(160, 5)
    const hub = fakeHub({ files: { 'm-Q4.gguf': fresh } })
    const trashed: string[] = []
    let refuse = trashFails
    const finished: unknown[] = []
    const m = new DownloadManager({
      fetch: hub.fetch,
      token: async () => null,
      modelsDir: () => d.models,
      statePath: join(d.data, 'dl.json'),
      trash: async (path) => {
        if (refuse && path === p) throw new Error('in use')
        trashed.push(path)
        await rename(path, join(d.trash, `${trashed.length}-${basename(path)}`))
      },
      freeBytes: async () => 1e15,
      onChange: () => undefined,
      onDone: (_v, f) => finished.push(f),
      minChunkBytes: 1024,
      retryDelaysMs: [0],
      sleep: async () => undefined
    })
    const file = { repo: REPO, revision: REV, path: 'm-Q4.gguf', target: `${REPO}/m-Q4.gguf`, size: fresh.length, sha256: sha256(fresh), role: 'model' as const, group: 'u', replace: true }
    const wait = async (): Promise<string> => {
      for (let i = 0; i < 2000; i++) {
        const s = m.list()[0]?.state
        if (s === 'done' || s === 'failed') return s
        await new Promise((r) => setTimeout(r, 5))
      }
      throw new Error('timeout')
    }
    await m.enqueue([file])
    return { d, p, old, fresh, m, wait, trashed, finished, allow: () => (refuse = false) }
  }

  it('is allowed over the old file, and sends the old one to the Recycle Bin only after the new one is checked', async () => {
    const r = await run(false)
    expect(await r.wait()).toBe('done')
    expect(readFileSync(r.p)).toEqual(r.fresh)
    expect(r.trashed).toEqual([r.p])
    expect(readFileSync(join(r.d.trash, readdirSync(r.d.trash)[0]))).toEqual(r.old)
    expect(r.finished).toEqual([{ repo: REPO, revision: REV, path: 'm-Q4.gguf', target: r.p, size: r.fresh.length, sha256: sha256(r.fresh) }])
    await r.m.dispose()
  })

  it('keeps the old file and the checked download when the old file is in use, and finishes on resume', async () => {
    const r = await run(true)
    expect(await r.wait()).toBe('failed')
    expect(r.m.list()[0].error).toMatch(/Unload the model/)
    expect(readFileSync(r.p)).toEqual(r.old)
    expect(existsSync(`${r.p}.part`)).toBe(true)
    r.allow()
    r.m.resume(r.m.list()[0].id)
    expect(await r.wait()).toBe('done')
    expect(readFileSync(r.p)).toEqual(r.fresh)
    await r.m.dispose()
  })

  it('without replace still refuses a different file of the same name', async () => {
    const d = tmp()
    put(d.models, `${REPO}/m-Q4.gguf`, bytesOf(100))
    const hub = fakeHub({ files: { 'm-Q4.gguf': bytesOf(160) } })
    const m = new DownloadManager({ fetch: hub.fetch, token: async () => null, modelsDir: () => d.models, statePath: join(d.data, 'dl.json'), trash: async () => undefined, freeBytes: async () => 1e15, onChange: () => undefined })
    await expect(m.enqueue([{ repo: REPO, revision: REV, path: 'm-Q4.gguf', target: `${REPO}/m-Q4.gguf`, size: 160, sha256: null, role: 'model', group: 'g' }])).rejects.toThrow(/different file/)
    await m.dispose()
  })
})
