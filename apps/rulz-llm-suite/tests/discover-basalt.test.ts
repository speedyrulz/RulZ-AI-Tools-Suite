// Discover, Basalt packs: the search, which files make one choice, the download with its checks, updates, and what can be
// said about a pack before it is downloaded. On the fake Hub, with packs built by basaltFakes.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import { choicesOf, type DiscoverDownload } from '../src/shared/discover'
import type { ModelEntry } from '../src/shared/types'
import { groupRepoFiles } from '../src/main/discover/choices'
import { cleanSearch, searchUrl } from '../src/main/discover/hub'
import { checkPackPath, DiscoverService, type DiscoverDeps } from '../src/main/discover/service'
import { estimateMemory } from '../src/main/models/estimate'
import { validateSource } from '../src/main/remote/models'
import { buildBasalt, buildBasaltParts } from './helpers/basaltFakes'
import { buildGguf, bytesOf, fakeHub, LLAMA_KV, sha256 } from './helpers/discoverFakes'

const GiB = 1024 ** 3
const REPO = 'acme/Test-Basalt'
const REV = 'a'.repeat(40)
const RTX_5060 = 'NVIDIA GeForce RTX 5060 Ti'
const RTX_4060 = 'NVIDIA GeForce RTX 4060 Ti'

const services: DiscoverService[] = []
const dirs: string[] = []
afterEach(async () => {
  for (const s of services.splice(0)) await s.dispose()
  // Windows can still hold a file the service just closed (ENOTEMPTY): retry the cleanup.
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

interface Pc {
  gpus?: string[]
  freeVram?: number
  freeRam?: number
}

function setup(hubOpts: Omit<Parameters<typeof fakeHub>[0], 'repo'>, pc: Pc = {}, over: Partial<DiscoverDeps> = {}) {
  const root = mkdtempSync(join(tmpdir(), 'rulz-discover-basalt-'))
  dirs.push(root)
  const models = join(root, 'models')
  mkdirSync(models)
  mkdirSync(join(root, 'trash'))
  const hub = fakeHub({ repo: REPO, ...hubOpts })
  const gpus = (pc.gpus ?? [RTX_5060]).map((name, index) => ({ index, name, totalBytes: 16 * GiB, freeBytes: pc.freeVram ?? 15 * GiB }))
  const svc = new DiscoverService({
    fetch: hub.fetch,
    hfToken: async () => null,
    userData: join(root, 'data'),
    modelsDir: () => models,
    // The default load settings of a llama.cpp model (one card, the second) must not matter for a pack.
    defaultLoad: () => ({ ...DEFAULT_LOAD_CONFIG, splitMode: 'single', mainGpu: 1 }),
    fit: (m, c) => estimateMemory(m, c, { vramBytes: gpus.length ? gpus.reduce((sum, g) => sum + g.freeBytes, 0) : null, ramBytes: pc.freeRam ?? 40 * GiB, gpus }),
    trash: async (p) => rename(p, join(root, 'trash', basename(p))),
    onDownloaded: () => undefined,
    onChange: () => undefined,
    freeBytes: async () => 1e15,
    minChunkBytes: 1024,
    retryDelaysMs: [0],
    sleep: async () => undefined,
    ...over
  })
  services.push(svc)
  return { svc, hub, models, folder: join(models, 'acme', 'Test-Basalt') }
}

async function settle(svc: DiscoverService, states: DiscoverDownload['state'][] = ['done', 'failed']): Promise<DiscoverDownload[]> {
  for (let i = 0; i < 2000; i++) {
    const l = svc.downloads()
    if (l.length && l.every((d) => states.includes(d.state))) return l
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('timed out')
}

/** A pack as Discover sees one of Qwen4: 17 GB of experts named in the header, none of them in the test. */
const moePack = (expertBytes = 17 * GiB): Buffer => buildBasalt({ sections: { experts: expertBytes, 'experts.layout': 400, gguf: 11 * GiB, 'mtp/experts': GiB }, headOnly: true })
const densePack = (): Buffer => buildBasalt({ sections: { gguf: 13 * GiB }, headOnly: true })

describe('the search', () => {
  it('asks the Hub for the format, GGUF when none is given', () => {
    const filter = (req: unknown): string[] => new URL(searchUrl(cleanSearch(req))).searchParams.getAll('filter')
    expect(filter({ query: '', format: 'basalt', sort: 'downloads' })).toEqual(['basalt'])
    expect(filter({ query: '', format: 'gguf', sort: 'downloads' })).toEqual(['gguf'])
    expect(filter({ query: '', sort: 'downloads' })).toEqual(['gguf'])
    expect(filter({ query: '', format: 'safetensors&filter=x', sort: 'downloads' })).toEqual(['gguf'])
  })

  it('without a text lists the packs in the chosen order, like the GGUF list', () => {
    const u = new URL(searchUrl(cleanSearch({ query: '', format: 'basalt', sort: 'likes' })))
    expect(u.searchParams.has('search')).toBe(false)
    expect(u.searchParams.get('sort')).toBe('likes')
    expect(u.searchParams.get('direction')).toBe('-1')
  })
})

describe('the choices of a repository', () => {
  const f = (path: string, size: number): { path: string; size: number; sha256: string | null } => ({ path, size, sha256: null })

  it('names each pack by its file, so several models in one repository can be told apart', () => {
    const { choices, extras } = groupRepoFiles([
      f('README.md', 10),
      f('Gemma-4-31B-it-NVFP4-F8.basalt', 260),
      f('Gemma-4-26B-A4B-it-NVFP4-F8.basalt', 184),
      f('Gemma-4-12B-it-F8.basalt', 144)
    ])
    expect(choices.map((c) => [c.label, c.engine, c.sizeBytes, c.complete])).toEqual([
      ['Gemma-4-12B-it-F8', 'basalt', 144, true],
      ['Gemma-4-26B-A4B-it-NVFP4-F8', 'basalt', 184, true],
      ['Gemma-4-31B-it-NVFP4-F8', 'basalt', 260, true]
    ])
    expect(extras).toEqual([])
  })

  it('makes one choice of a split pack, beside other packs in its folder', () => {
    const { choices } = groupRepoFiles([
      f('DeepSeek/DS-1214-02.basalt', 220),
      f('DeepSeek/DS-1214-01.basalt', 290),
      f('DeepSeek/DS-1214-UD-IQ1_M.basalt', 260),
      f('DS-1214-02.basalt', 7)
    ])
    expect(choices.map((c) => [c.id, c.label, c.folder, c.files.map((x) => x.name), c.sizeBytes, c.complete])).toEqual([
      // Numbered, but not a file of the pack in the other folder.
      ['DS-1214-02.basalt', 'DS-1214-02', '', ['DS-1214-02.basalt'], 7, true],
      ['DeepSeek/DS-1214-UD-IQ1_M.basalt', 'DS-1214-UD-IQ1_M', 'DeepSeek', ['DS-1214-UD-IQ1_M.basalt'], 260, true],
      ['DeepSeek/DS-1214-01.basalt', 'DS-1214', 'DeepSeek', ['DS-1214-01.basalt', 'DS-1214-02.basalt'], 510, true]
    ])
  })

  it('does not offer a split pack with a file missing', () => {
    const first = groupRepoFiles([f('M-01.basalt', 5)]).choices
    expect(first).toHaveLength(1)
    expect(first[0]).toMatchObject({ label: 'M', complete: false, missing: ['M-02.basalt'] })
    const middle = groupRepoFiles([f('x/M-01.basalt', 5), f('x/M-03.basalt', 5)]).choices
    expect(middle).toHaveLength(1)
    expect(middle[0]).toMatchObject({ complete: false, missing: ['x/M-02.basalt'] })
  })

  it('leaves the GGUF choices as they are when a repository has both, and shows each format alone', () => {
    const gguf = [f('GGUF/M-UD-Q4_K_M.gguf', 40), f('GGUF/M-Q8_0-00001-of-00002.gguf', 50), f('GGUF/M-Q8_0-00002-of-00002.gguf', 40), f('mmproj-F16.gguf', 2)]
    const alone = groupRepoFiles(gguf)
    const both = groupRepoFiles([...gguf, f('Basalt/M-NVFP4.basalt', 45)])
    expect(both.extras).toEqual(alone.extras)
    const files = { choices: both.choices.map((c) => ({ ...c, onDisk: false })) }
    expect(choicesOf(files, 'gguf')).toEqual(alone.choices.map((c) => ({ ...c, onDisk: false })))
    expect(choicesOf(files, 'basalt').map((c) => c.id)).toEqual(['Basalt/M-NVFP4.basalt'])
    // The projector is for llama.cpp.
    expect(choicesOf(files, 'basalt')[0].suggestedExtras).toEqual([])
  })
})

describe('the path check', () => {
  it('takes a .basalt path and nothing that leaves the folder', () => {
    expect(() => checkPackPath('Basalt/M-NVFP4.basalt')).not.toThrow()
    for (const bad of ['../M.basalt', 'a//M.basalt', '/M.basalt', 'a/./M.basalt', 'a\\M.basalt', 'M\u0000.basalt', 'M.gguf', 'M.basalt.exe', '']) {
      expect(() => checkPackPath(bad), bad).toThrow()
    }
  })

  it('does not open the vast.ai page for packs: a rental has no Basalt', () => {
    expect(() => validateSource({ kind: 'hf', repo: REPO, revision: REV, file: 'M-NVFP4.basalt' })).toThrow(/must be a/)
  })
})

describe('the download', () => {
  it('saves a pack under owner/repo with its checksum checked, and knows it is there afterwards', async () => {
    const pack = buildBasalt({ sections: { gguf: 5000 } })
    const { svc, folder } = setup({ files: { 'sub/M-NVFP4.basalt': pack } })
    await svc.download({ repo: REPO, revision: REV, choiceId: 'sub/M-NVFP4.basalt' })
    const [d] = await settle(svc)
    expect(d).toMatchObject({ state: 'done', verified: true, role: 'model', name: 'M-NVFP4.basalt' })
    expect(readFileSync(join(folder, 'sub', 'M-NVFP4.basalt')).equals(pack)).toBe(true)
    expect((await svc.repo(REPO)).choices[0].onDisk).toBe(true)
  })

  it('refuses a file whose checksum is not the one of the Hub', async () => {
    const { svc, folder } = setup({ files: { 'M.basalt': buildBasalt() }, shaOverride: { 'M.basalt': 'c'.repeat(64) } })
    await svc.download({ repo: REPO, revision: REV, choiceId: 'M.basalt' })
    const [d] = await settle(svc)
    expect(d.state).toBe('failed')
    expect(d.error).toMatch(/does not match its checksum/)
    expect(existsSync(join(folder, 'M.basalt'))).toBe(false)
  })

  it('queues all files of a split pack, the first one first, and none of an incomplete one', async () => {
    const [one, two] = buildBasaltParts([{ experts: 3000 }, { gguf: 2000 }])
    const { svc, folder } = setup({ files: { 'M-02.basalt': two, 'M-01.basalt': one, 'Half-01.basalt': one } })
    const queued = await svc.download({ repo: REPO, revision: REV, choiceId: 'M-01.basalt' })
    expect(queued.map((d) => [d.name, d.group])).toEqual([
      ['M-01.basalt', 'M-01.basalt'],
      ['M-02.basalt', 'M-01.basalt']
    ])
    await settle(svc)
    expect(readFileSync(join(folder, 'M-01.basalt')).equals(one)).toBe(true)
    expect(readFileSync(join(folder, 'M-02.basalt')).equals(two)).toBe(true)
    await expect(svc.download({ repo: REPO, revision: REV, choiceId: 'Half-01.basalt' })).rejects.toThrow(/missing 1 file/)
  })

  it('pauses, and goes on from where it stopped', async () => {
    const pack = buildBasalt({ sections: { gguf: bytesOf(200 * 1024) } })
    let stop: (() => void) | null = null
    const { svc, hub, folder } = setup({ files: { 'M.basalt': pack }, onChunk: ({ sent }) => (sent >= 64 * 1024 ? stop?.() : undefined) }, {}, { connections: 1 })
    stop = () => {
      stop = null
      svc.pause(svc.downloads()[0].id)
    }
    await svc.download({ repo: REPO, revision: REV, choiceId: 'M.basalt' })
    const [paused] = await settle(svc, ['paused'])
    expect(paused.bytesDone).toBeGreaterThan(0)
    // Half a pack never has the name of a pack.
    expect(existsSync(join(folder, 'M.basalt'))).toBe(false)
    svc.resume(paused.id)
    const [done] = await settle(svc)
    expect(done).toMatchObject({ state: 'done', verified: true })
    expect(hub.storageRequests().at(-1)?.range).toBe(`bytes=${paused.bytesDone}-${pack.length - 1}`)
    expect(readFileSync(join(folder, 'M.basalt')).equals(pack)).toBe(true)
  })

  it('is refused when the disk has too little room', async () => {
    const { svc } = setup({ files: { 'M.basalt': buildBasalt() } }, {}, { freeBytes: async () => 1000 })
    await expect(svc.download({ repo: REPO, revision: REV, choiceId: 'M.basalt' })).rejects.toThrow(/Not enough free space/)
  })
})

describe('the update check', () => {
  it('finds the changed files of a split pack and replaces only those', async () => {
    const [one, two] = buildBasaltParts([{ experts: 3000 }, { gguf: 2000 }])
    // Uploaded again with other weights: the same size, so only the checksum tells.
    const [, newTwo] = buildBasaltParts([{ experts: 3000 }, { gguf: bytesOf(2000) }])
    const files: Record<string, Buffer> = { 'M-01.basalt': one, 'M-02.basalt': two }
    let list: ModelEntry[] = []
    let now = 1000
    const { svc, folder } = setup({ files }, {}, { models: () => list, now: () => now })
    await svc.download({ repo: REPO, revision: REV, choiceId: 'M-01.basalt' })
    await settle(svc)
    const id = `${REPO}/M-01.basalt`
    const paths = [join(folder, 'M-01.basalt'), join(folder, 'M-02.basalt')]
    list = [{ id, name: 'M', folder: REPO, path: paths[0], files: paths, sizeBytes: one.length + two.length, info: null, modifiedAt: 0, engine: 'basalt' }]
    expect((await svc.checkUpdates()).models.map((m) => [m.modelId, m.state])).toEqual([[id, 'current']])

    files['M-02.basalt'] = newTwo
    now += 60 * 60 * 1000
    const [status] = (await svc.checkUpdates()).models
    expect(status.state).toBe('updated')
    expect(status.files.map((x) => [x.path, x.state, x.by])).toEqual([
      ['M-01.basalt', 'same', 'sha256'],
      ['M-02.basalt', 'changed', 'sha256']
    ])
    svc.clear()
    const queued = await svc.downloadUpdate(id)
    expect(queued.map((d) => d.name)).toEqual(['M-02.basalt'])
    expect((await settle(svc))[0]).toMatchObject({ state: 'done', verified: true })
    expect(sha256(readFileSync(paths[1]))).toBe(sha256(newTwo))
    expect(readFileSync(paths[0]).equals(one)).toBe(true)
    expect(svc.updateReport().models[0].state).toBe('current')
  })
})

describe('what is said about a pack before the download', () => {
  const rate = async (files: Record<string, Buffer>, choiceId: string, pc: Pc = {}, over: Partial<DiscoverDeps> = {}) => {
    const s = setup({ files }, pc, over)
    return { ...s, v: await s.svc.verdict({ repo: REPO, revision: REV, choiceId }) }
  }

  it('says it cannot run here without an RTX 50-series card, and reads nothing of the file', async () => {
    const none = await rate({ 'M.basalt': moePack() }, 'M.basalt', { gpus: [RTX_4060] })
    expect(none.v).toMatchObject({ state: 'cannotRun', freeVramBytes: null, estimate: null })
    expect(none.v.reason).toBe('Basalt needs an RTX 50-series card, and this PC has none (RTX 4060 Ti).')
    expect(none.hub.storageRequests()).toHaveLength(0)
    const noGpu = await rate({ 'M.basalt': moePack() }, 'M.basalt', { gpus: [] })
    expect(noGpu.v.state).toBe('cannotRun')
    expect(noGpu.v.reason).toMatch(/no NVIDIA card was found/)
  })

  it('finds the right card beside another one and says what may stay in RAM, but never that it fits', async () => {
    const { v, svc, hub } = await rate({ 'M.basalt': moePack() }, 'M.basalt', { gpus: [RTX_4060, RTX_5060], freeVram: 14 * GiB, freeRam: 40 * GiB })
    expect(v).toMatchObject({ state: 'afterDownload', basis: 'header', estimate: null, freeVramBytes: 14 * GiB, totalVramBytes: 16 * GiB })
    // The drafter's own experts are not part of the 17 GB.
    expect(v.reason).toBe('Basalt runs on your RTX 5060 Ti. Of the 17.0 GB of expert weights, what does not fit on the card (14.0 GB free) stays in RAM (40.0 GB free), which is slower.')
    // The header is all that is read, and only once.
    expect(hub.storageRequests().map((r) => r.range)).toEqual(['bytes=0-65535'])
    await svc.verdict({ repo: REPO, revision: REV, choiceId: 'M.basalt' })
    expect(hub.storageRequests()).toHaveLength(1)
  })

  it('says so when the experts alone are more than the card and the RAM have free', async () => {
    const { v } = await rate({ 'M.basalt': moePack(120 * GiB) }, 'M.basalt', { freeVram: 15 * GiB, freeRam: 40 * GiB })
    expect(v.state).toBe('wontFit')
    expect(v.reason).toMatch(/\(120 GB\).*RTX 5060 Ti.*\(55\.0 GB\).*read from the disk, which is very slow/)
  })

  it('says of a pack without experts that it must fit in GPU memory', async () => {
    const { v } = await rate({ 'M.basalt': densePack() }, 'M.basalt')
    expect(v.state).toBe('afterDownload')
    expect(v.reason).toMatch(/no expert weights that could stay in RAM, so nearly all of it must fit in GPU memory \(15\.0 GB free\)/)
  })

  it('compares the size with the free disk space, and leaves out what is saved already', async () => {
    const pack = buildBasalt({ sections: { gguf: 1000 } })
    const full = await rate({ 'M.basalt': pack }, 'M.basalt', {}, { freeBytes: async () => 200 * 1024 ** 2 })
    expect(full.v.state).toBe('wontFit')
    expect(full.v.reason).toMatch(/^Not enough free disk space: .* to download, 0\.2 GB free/)
    expect(full.hub.storageRequests()).toHaveLength(0)
    mkdirSync(full.folder, { recursive: true })
    writeFileSync(join(full.folder, 'M.basalt'), pack)
    const v = await full.svc.verdict({ repo: REPO, revision: REV, choiceId: 'M.basalt' })
    expect(v.state).toBe('unknown')
    expect(v.reason).toMatch(/on this PC already/)
  })

  it('does not rate files that are not one whole pack', async () => {
    const [one, two] = buildBasaltParts([{ experts: 3000 }, { gguf: 2000 }])
    const later = await rate({ 'M-02.basalt': two }, 'M-02.basalt')
    expect(later.v).toMatchObject({ state: 'unknown', reason: 'Not rated: this is file 2 of a split pack, and its first file is not in the repository.' })
    const renamed = await rate({ 'M.basalt': one }, 'M.basalt')
    expect(renamed.v).toMatchObject({ state: 'unknown', reason: 'Not rated: the pack says it has 2 files, but the repository has 1 with its name.' })
    const half = await rate({ 'M-01.basalt': one }, 'M-01.basalt')
    expect(half.v).toMatchObject({ state: 'unknown', reason: 'Not rated: 1 file is missing in the repository (M-02.basalt).' })
    expect(half.hub.storageRequests()).toHaveLength(0)
    const both = await rate({ 'M-01.basalt': one, 'M-02.basalt': two }, 'M-01.basalt')
    expect(both.v.state).toBe('afterDownload')
  })

  it('says why when the file is not a pack, and does not guess from its size', async () => {
    const { v } = await rate({ 'M.basalt': bytesOf(90 * 1024) }, 'M.basalt')
    expect(v.state).toBe('unknown')
    expect(v.basis).toBe('header')
    expect(v.reason).toBe("Not rated, because the pack's header could not be read. Not a Basalt pack.")
  })

  it('leaves the verdict of a GGUF to the estimate of llama.cpp, on the cards of the default settings', async () => {
    const { v } = await rate({ 'M-Q4_K_M.gguf': buildGguf(LLAMA_KV, [['token_embd.weight', 0]], 2048), 'M.basalt': moePack() }, 'M-Q4_K_M.gguf', { gpus: [RTX_5060, RTX_4060] })
    expect(v.state).toBe('fits')
    expect(v.estimate?.perGpu.map((g) => g.name)).toEqual([RTX_4060])
  })
})
