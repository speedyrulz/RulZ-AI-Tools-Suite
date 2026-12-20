// Discover: the service (repository listing, choices, verdicts, queueing with extras) and the IPC table, on the fake Hub.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import type { DiscoverDownload } from '../src/shared/discover'
import { discoverHandlers } from '../src/main/discover/ipc'
import { DiscoverService, type DiscoverDeps } from '../src/main/discover/service'
import { estimateMemory } from '../src/main/models/estimate'
import { buildGguf, bytesOf, fakeHub, LLAMA_KV } from './helpers/discoverFakes'

const GiB = 1024 ** 3
const REPO = 'acme/model-GGUF'
const dirs: string[] = []
afterEach(() => {
  // Windows can still hold a file the service just closed (ENOTEMPTY): retry the cleanup.
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function setup(hubOpts: Parameters<typeof fakeHub>[0], over: Partial<DiscoverDeps> = {}): { svc: DiscoverService; hub: ReturnType<typeof fakeHub>; models: string; scans: number[]; list: () => DiscoverDownload[] } {
  const root = mkdtempSync(join(tmpdir(), 'rulz-discover-svc-'))
  dirs.push(root)
  const models = join(root, 'models')
  mkdirSync(models)
  mkdirSync(join(root, 'trash'))
  const hub = fakeHub(hubOpts)
  const scans: number[] = []
  let latest: DiscoverDownload[] = []
  const svc = new DiscoverService({
    fetch: hub.fetch,
    hfToken: async () => null,
    userData: join(root, 'data'),
    modelsDir: () => models,
    defaultLoad: () => ({ ...DEFAULT_LOAD_CONFIG }),
    fit: (m, c) => estimateMemory(m, c, { vramBytes: 24 * GiB, ramBytes: 64 * GiB, gpus: [{ index: 0, name: 'GPU', totalBytes: 24 * GiB, freeBytes: 24 * GiB }] }),
    trash: async (p) => rename(p, join(root, 'trash', basename(p))),
    onDownloaded: () => scans.push(1),
    onChange: (l) => (latest = l),
    freeBytes: async () => 1e15,
    minChunkBytes: 1024,
    retryDelaysMs: [0],
    sleep: async () => undefined,
    ...over
  })
  return { svc, hub, models, scans, list: () => latest }
}

async function settle(svc: DiscoverService): Promise<DiscoverDownload[]> {
  for (let i = 0; i < 2000; i++) {
    const l = svc.downloads()
    if (l.length && l.every((d) => d.state === 'done' || d.state === 'failed')) return l
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('timed out')
}

const GGUF = buildGguf(LLAMA_KV, [['token_embd.weight', 0], ['blk.0.attn_q.weight', 512]], 2048)
const files = (): Record<string, Buffer> => ({
  'README.md': Buffer.from('hello'),
  'm-Q4_K_M.gguf': GGUF,
  'm-Q8_0.gguf': bytesOf(5000, 2),
  'mmproj-F16.gguf': bytesOf(1200, 3),
  'MTP/mtp-m-Q4_K_M.gguf': bytesOf(1100, 4)
})

describe('repo()', () => {
  it('lists the choices of the newest commit, smallest first, with extras', async () => {
    const { svc } = setup({ files: files() })
    const r = await svc.repo(REPO)
    expect(r.revision).toBe('a'.repeat(40))
    expect(r.gated).toBe(false)
    expect(r.choices.map((c) => [c.label, c.sizeBytes, c.onDisk])).toEqual([
      ['Q4_K_M', GGUF.length, false],
      ['Q8_0', 5000, false]
    ])
    expect(r.extras.map((e) => [e.path, e.kind])).toEqual([
      ['mmproj-F16.gguf', 'mmproj'],
      ['MTP/mtp-m-Q4_K_M.gguf', 'draft']
    ])
    expect(r.choices[0].files[0].sha256).toMatch(/^[0-9a-f]{64}$/)
  })

  it('says which choices are already in the models folder', async () => {
    const { svc } = setup({ files: files() })
    const first = await svc.repo(REPO)
    await svc.download({ repo: REPO, revision: first.revision, choiceId: 'm-Q8_0.gguf' })
    await settle(svc)
    const again = await svc.repo(REPO)
    expect(again.choices.map((c) => [c.label, c.onDisk])).toEqual([
      ['Q4_K_M', false],
      ['Q8_0', true]
    ])
  })

  it('refuses a repository name that is not owner/name', async () => {
    const { svc } = setup({ files: files() })
    await expect(svc.repo('no-slash')).rejects.toThrow(/owner\/name/)
    await expect(svc.repo('a/../b')).rejects.toThrow(/owner\/name/)
    await expect(svc.repo(REPO, 'bad rev')).rejects.toThrow(/revision/)
  })
})

describe('verdict()', () => {
  it('reads the header over HTTP and rates the choice', async () => {
    const { svc, hub } = setup({ files: files() })
    const r = await svc.repo(REPO)
    const v = await svc.verdict({ repo: REPO, revision: r.revision, choiceId: 'm-Q4_K_M.gguf' })
    expect(v.basis).toBe('header')
    expect(v.state).toBe('fits')
    expect(v.architecture).toBe('llama')
    expect(hub.storageRequests().length).toBeGreaterThan(0)
    expect(hub.storageRequests()[0].range).toMatch(/^bytes=0-/)
  })

  it('refuses a choice that is not in the repository', async () => {
    const { svc } = setup({ files: files() })
    const r = await svc.repo(REPO)
    await expect(svc.verdict({ repo: REPO, revision: r.revision, choiceId: 'nope.gguf' })).rejects.toThrow(/not in the repository/)
  })
})

describe('download()', () => {
  it('saves the choice under owner/repo/ and an extra beside it, then tells My Models to look again', async () => {
    const { svc, models, scans } = setup({ files: files() })
    const r = await svc.repo(REPO)
    const queued = await svc.download({ repo: REPO, revision: r.revision, choiceId: 'm-Q4_K_M.gguf', extras: ['mmproj-F16.gguf', 'MTP/mtp-m-Q4_K_M.gguf'] })
    expect(queued.map((d) => [d.role, d.name])).toEqual([
      ['model', 'm-Q4_K_M.gguf'],
      ['mmproj', 'mmproj-F16.gguf'],
      ['draft', 'mtp-m-Q4_K_M.gguf']
    ])
    const l = await settle(svc)
    expect(l.every((d) => d.state === 'done' && d.verified === true)).toBe(true)
    const dir = join(models, 'acme', 'model-GGUF')
    expect(readFileSync(join(dir, 'm-Q4_K_M.gguf')).equals(GGUF)).toBe(true)
    expect(existsSync(join(dir, 'mmproj-F16.gguf'))).toBe(true)
    expect(existsSync(join(dir, 'mtp-m-Q4_K_M.gguf'))).toBe(true)
    expect(scans).toHaveLength(3)
  })

  it('keeps a quantization that lives in a folder in that folder, with its extra beside it', async () => {
    const a = bytesOf(3000, 1)
    const b = bytesOf(2000, 2)
    const { svc, models } = setup({ files: { 'Q4_K_M/m-Q4_K_M-00001-of-00002.gguf': a, 'Q4_K_M/m-Q4_K_M-00002-of-00002.gguf': b, 'mmproj-F16.gguf': bytesOf(900, 3) } })
    const r = await svc.repo(REPO)
    expect(r.choices).toHaveLength(1)
    expect(r.choices[0].sizeBytes).toBe(5000)
    expect(r.choices[0].suggestedExtras).toEqual(['mmproj-F16.gguf'])
    await svc.download({ repo: REPO, revision: r.revision, choiceId: r.choices[0].id, extras: ['mmproj-F16.gguf'] })
    await settle(svc)
    const dir = join(models, 'acme', 'model-GGUF', 'Q4_K_M')
    expect(existsSync(join(dir, 'm-Q4_K_M-00001-of-00002.gguf'))).toBe(true)
    expect(existsSync(join(dir, 'm-Q4_K_M-00002-of-00002.gguf'))).toBe(true)
    expect(existsSync(join(dir, 'mmproj-F16.gguf'))).toBe(true)
  })

  it('refuses a split choice with a missing shard, and an extra that is not in the repository', async () => {
    const { svc } = setup({ files: { 'm-Q4_K_M-00001-of-00003.gguf': bytesOf(100), 'm-Q4_K_M-00003-of-00003.gguf': bytesOf(100) } })
    const r = await svc.repo(REPO)
    await expect(svc.download({ repo: REPO, revision: r.revision, choiceId: r.choices[0].id })).rejects.toThrow(/missing 1 file/)
    const ok = setup({ files: files() })
    const r2 = await ok.svc.repo(REPO)
    await expect(ok.svc.download({ repo: REPO, revision: r2.revision, choiceId: 'm-Q4_K_M.gguf', extras: ['../../evil.gguf'] })).rejects.toThrow(/not in the repository/)
    expect(ok.svc.downloads()).toEqual([])
  })

  it('stops a gated repository before queueing when there is no token', async () => {
    const { svc } = setup({ files: files(), gated: true, token: 'tok' })
    const r = await svc.repo(REPO)
    expect(r.gated).toBe(true)
    await expect(svc.download({ repo: REPO, revision: r.revision, choiceId: 'm-Q4_K_M.gguf' })).rejects.toThrow(/gated or private/)
    expect(svc.downloads()).toEqual([])
  })

  it('downloads from a gated repository with the saved token', async () => {
    const { svc, hub } = setup({ files: files(), gated: true, token: 'tok' }, { hfToken: async () => 'tok' })
    const r = await svc.repo(REPO)
    await svc.download({ repo: REPO, revision: r.revision, choiceId: 'm-Q8_0.gguf' })
    const l = await settle(svc)
    expect(l[0].state).toBe('done')
    expect(hub.seen.filter((s) => s.host !== 'huggingface.co').every((s) => s.authorization === null)).toBe(true)
  })
})

describe('incomplete choices', () => {
  it('are not rated, and say which shards are missing', async () => {
    const { svc, hub } = setup({ files: { 'm-Q4_K_M-00001-of-00003.gguf': bytesOf(100), 'm-Q4_K_M-00003-of-00003.gguf': bytesOf(100) } })
    const r = await svc.repo(REPO)
    const v = await svc.verdict({ repo: REPO, revision: r.revision, choiceId: r.choices[0].id })
    expect(v.state).toBe('unknown')
    expect(v.reason).toMatch(/m-Q4_K_M-00002-of-00003\.gguf/)
    expect(hub.storageRequests()).toHaveLength(0)
  })
})

describe('the IPC table', () => {
  it('checks its input before the service sees it', async () => {
    const { svc } = setup({ files: files() })
    const h = discoverHandlers(svc)
    expect(() => h['discover:verdict']({ repo: '', revision: 'x', choiceId: 'y' })).toThrow(/not valid/)
    expect(() => h['discover:download']({ repo: REPO, revision: 'a'.repeat(40), choiceId: 'x', extras: 'nope' as never })).toThrow(/not valid/)
    expect(() => h['discover:download']({ repo: REPO, revision: 'a'.repeat(40), choiceId: 'x', extras: Array(21).fill('a') })).toThrow(/not valid/)
    expect(() => h['discover:pause'](42 as never)).toThrow(/not valid/)
    expect(() => h['discover:search'](null as never)).toThrow(/not valid/)
    expect(() => h['discover:resume']('no-such-id')).toThrow(/not in the list/)
    expect(h['discover:downloads']()).toEqual([])
    const repo = await h['discover:repo'](REPO)
    expect(repo.choices).toHaveLength(2)
  })
})
