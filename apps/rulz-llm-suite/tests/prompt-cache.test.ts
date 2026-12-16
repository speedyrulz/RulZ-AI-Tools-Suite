// Fast resume: which loads use llama-server's disk prompt cache, who the saved files belong to, that nothing of a deleted chat
// stays on disk, and that nothing that is not ours is ever deleted. No real llama-server runs here.
import { existsSync, mkdirSync, mkdtempSync, promises as fsp, readdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SETTINGS } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import { ownerOf, PromptCache, promptCacheBlocked, validityFolder, type CacheLoad, type PromptCacheOptions } from '../src/main/engine/promptCache'
import { settingsSchema } from '../src/main/settings/schema'
import { writeJsonAtomic } from '../src/main/util/jsonFile'

// These work on real files and timers, which can take several seconds on a PC that is busy with other work.
vi.setConfig({ testTimeout: 60_000 })

const GB = 1024 ** 3
const NEW_HELP = '--cache-disk DIR\n--cache-disk-max-size N\n--cache-disk-min-tokens N'
/** A file name as llama-server makes them; another number is another prompt. */
const name = (n: number): string => `${'a'.repeat(16)}-${n.toString(16).padStart(32, '0')}.cache`

let base: string
let root: string
let exe: string
let settings: { enabled: boolean; maxGB: number }
let free: number

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'rulz-cache-'))
  root = join(base, 'prompt-cache')
  mkdirSync(join(base, 'engine'))
  exe = join(base, 'engine', 'llama-server.exe')
  writeFileSync(exe, 'exe')
  writeFileSync(join(base, 'engine', 'ggml.dll'), 'dll')
  settings = { enabled: true, maxGB: 50 }
  free = 500 * GB
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(base, { recursive: true, force: true, maxRetries: 5 })
})

const make = (over: Partial<PromptCacheOptions> = {}): PromptCache =>
  new PromptCache({ root, settings: () => settings, capture: async () => ({ code: 0, output: NEW_HELP }), freeBytes: async () => free, ...over })
const load = (over: Partial<CacheLoad> = {}): CacheLoad => ({ exe, extraArgs: '', env: {}, ...over })
/** Starts a run and returns the folder llama-server would write to. */
const begin = async (c: PromptCache, id: string, over: Partial<CacheLoad> = {}): Promise<string> => {
  const grant = await c.begin(id, load(over))
  expect(grant).not.toBeNull()
  return grant!.dir
}
const write = (dir: string, file: string, text = 'chat text'): void => writeFileSync(join(dir, file), text)
const caches = (dir: string): string[] => (existsSync(dir) ? readdirSync(dir).filter((n) => n.includes('.cache')).sort() : [])
interface IndexFile {
  files: Record<string, string[]>
  runs: Record<string, { owners: string[]; present: string[]; discard?: boolean }>
  pending: string[]
}
const index = (): IndexFile => JSON.parse(readFileSync(join(root, 'index.json'), 'utf8'))
const quiet = (): void => void vi.spyOn(console, 'error').mockImplementation(() => undefined)

describe('the engine check', () => {
  it('asks a build once, and again when the file has changed', async () => {
    const capture = vi.fn(async (_exe: string, _args: string[]) => ({ code: 0, output: NEW_HELP }))
    const c = make({ capture })
    expect(await Promise.all([c.supports(exe), c.supports(exe)])).toEqual(['yes', 'yes'])
    expect(await c.supports(exe)).toBe('yes')
    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture.mock.calls[0].slice(0, 2)).toEqual([exe, ['--help']])
    writeFileSync(exe, 'another build')
    await c.supports(exe)
    expect(capture).toHaveBeenCalledTimes(2)
  })

  it('a build without the option, one that fails and one that cannot be found take no part', async () => {
    const old = make({ capture: async () => ({ code: 0, output: '--cache-ram N\n--slot-save-path PATH' }) })
    expect(await old.supports(exe)).toBe('no')
    expect(await old.begin('i', load())).toBeNull()
    const capture = vi.fn(async () => ({ code: null as number | null, output: `${NEW_HELP}\n[timed out]` }))
    const slow = make({ capture })
    expect(await slow.supports(exe)).toBe('failed')
    // Not remembered: the next load asks again.
    expect(await slow.begin('i', load())).toBeNull()
    expect(capture).toHaveBeenCalledTimes(2)
    expect(await make({ capture: async () => Promise.reject(new Error('no')) }).supports(exe)).toBe('failed')
    expect(await make().supports(join(base, 'gone.exe'))).toBe('failed')
    expect(existsSync(root)).toBe(false)
  })
})

describe('which loads take part', () => {
  it.each(['-cram 0', '--cache-ram 0', '--cache-ram=0', '--cache_ram 0', '-cdisk D:\\x', '--cache-disk D:\\x', '--cache-disk-max-size 1', '--cache-disk-min-tokens=5', '--embedding', '--embeddings', '--rerank', '--reranking', '--pooling mean'])(
    'not with the extra argument %s',
    async (extraArgs) => {
      expect(promptCacheBlocked({ extraArgs, env: {} })).toMatch(/extra argument/)
      expect(await make().begin('i', load({ extraArgs }))).toBeNull()
    }
  )

  it.each(['LLAMA_ARG_CACHE_RAM', 'LLAMA_ARG_CACHE_DISK', 'LLAMA_ARG_CACHE_DISK_MAX_SIZE', 'LLAMA_ARG_EMBEDDINGS', 'LLAMA_ARG_RERANKING', 'llama_arg_cache_ram'])('not with the environment variable %s', async (key) => {
    expect(await make().begin('i', load({ env: { [key]: '1' } }))).toBeNull()
  })

  it('other cache options and variables do not matter', () => {
    expect(promptCacheBlocked({ extraArgs: '--cache-reuse 256 --cache-type-k q8_0 --cache-idle-slots --cache-prompt --override-kv a=int:1', env: { PATH: 'x', LLAMA_ARG_THREADS: '4' } })).toBeNull()
  })

  it('not with the setting off, nor in a folder with other characters than ASCII', async () => {
    settings.enabled = false
    expect(await make().begin('i', load())).toBeNull()
    settings.enabled = true
    expect(await make({ root: join(base, `cach${String.fromCharCode(0xe9)}`) }).begin('i', load())).toBeNull()
    expect(await make().begin('i', load())).not.toBeNull()
  })

  it('gets the limit minus what other folders use, less when the drive is nearly full, and nothing under 1 GB', async () => {
    const c = make()
    expect((await c.begin('i', load()))).toEqual({ dir: join(root, await validityFolder(load())), maxMiB: 50 * 1024 })
    await c.end('i')
    free = 30 * GB
    expect((await c.begin('a', load()))?.maxMiB).toBe(20 * 1024)
    await c.end('a')
    free = 10.5 * GB
    expect(await c.begin('b', load())).toBeNull()
    expect(index().runs).toEqual({})
    // A running model with other arguments counts with what it may write when it closes, not with its whole limit.
    free = 500 * GB
    expect((await c.begin('first', load()))?.maxMiB).toBe(50 * 1024)
    expect((await c.begin('second', load({ extraArgs: '--seed 1' })))?.maxMiB).toBe(42 * 1024)
    await c.end('first')
    await c.end('second')
    settings.maxGB = 2
    expect((await c.begin('c', load()))?.maxMiB).toBe(2048)
    expect(await c.begin('d', load({ extraArgs: '--seed 1' }))).toBeNull()
  })

  it('the folder changes with the engine files, the extra arguments and the llama.cpp environment, not with PATH', async () => {
    const id = await validityFolder(load({ env: { PATH: 'a' } }))
    expect(id).toMatch(/^[0-9a-f]{64}$/)
    expect(await validityFolder(load({ env: { PATH: 'b' } }))).toBe(id)
    const seen = new Set([id])
    seen.add(await validityFolder(load({ extraArgs: '--override-kv a=int:1' })))
    seen.add(await validityFolder(load({ env: { LLAMA_ARG_THREADS: '4' } })))
    seen.add(await validityFolder(load({ env: { GGML_X: '4' } })))
    writeFileSync(join(base, 'engine', 'ggml.dll'), 'a newer dll')
    seen.add(await validityFolder(load()))
    writeFileSync(join(base, 'engine', 'extra.dll'), 'x')
    seen.add(await validityFolder(load()))
    utimesSync(exe, 1, 1)
    seen.add(await validityFolder(load()))
    expect(seen.size).toBe(7)
  })

  it('the arguments come before the extra ones, and only with a grant', () => {
    const model: ModelEntry = { id: 'a', name: 'a', folder: '', path: 'C:\\a.gguf', files: [], sizeBytes: 1, info: null, modifiedAt: 0 }
    const config = { ...DEFAULT_LOAD_CONFIG, extraArgs: '--mine 1' }
    const args = buildServerArgs({ model, config, port: 1, alias: 'a', cacheDisk: { dir: 'C:\\d\\x', maxMiB: 99 } })
    expect(args.slice(-8)).toEqual(['--cache-disk', 'C:\\d\\x', '--cache-disk-min-tokens', '8000', '--cache-disk-max-size', '99', '--mine', '1'])
    expect(buildServerArgs({ model, config, port: 1, alias: 'a' }).join(' ')).not.toContain('--cache-disk')
  })

  it('the settings default to on with 50 GB, and a bad value falls back', () => {
    expect(DEFAULT_SETTINGS.promptCache).toEqual({ enabled: true, maxGB: 50 })
    expect(settingsSchema.parse({}).promptCache).toEqual({ enabled: true, maxGB: 50 })
    expect(settingsSchema.parse({ promptCache: { enabled: false, maxGB: 0 } }).promptCache).toEqual({ enabled: false, maxGB: 50 })
  })
})

describe('who a saved file belongs to', () => {
  it('only known kinds of owner are kept apart', () => {
    expect(['chat:1', 'writing:2', 'compare:3', 'adventure:4', 'api', 'chat:', 'else:1', undefined].map(ownerOf)).toEqual(['chat:1', 'writing:2', 'compare:3', 'adventure:4', 'api', 'other', 'other', 'other'])
  })

  it('the owner is on disk before the request goes out; a run ends with its new files tagged with all of them', async () => {
    const c = make()
    const dir = await begin(c, 'i')
    expect(await c.noteOwner('i', 'chat:1')).toBe(true)
    expect(index().runs.i.owners).toEqual(['chat:1'])
    await c.noteOwner('i', 'api')
    write(dir, name(1))
    write(dir, name(2))
    await c.end('i')
    const folder = dir.slice(root.length + 1)
    expect(index().runs).toEqual({})
    expect(index().files).toEqual({ [`${folder}/${name(1)}`]: ['chat:1', 'api'], [`${folder}/${name(2)}`]: ['chat:1', 'api'] })
    // A later run does not take over the files that were there.
    await begin(c, 'j')
    await c.noteOwner('j', 'chat:9')
    write(dir, name(3))
    await c.end('j')
    expect(index().files[`${folder}/${name(1)}`]).toEqual(['chat:1', 'api'])
    expect(index().files[`${folder}/${name(3)}`]).toEqual(['chat:9'])
  })

  it('when the owner cannot be written, the run saves nothing: its new files go', async () => {
    quiet()
    let fail = false
    const c = make({ writeIndex: async (p, d) => (fail ? Promise.reject(new Error('disk full')) : writeJsonAtomic(p, d)) })
    const dir = await begin(c, 'i')
    fail = true
    expect(await c.noteOwner('i', 'chat:1')).toBe(false)
    expect(c.keeps('i')).toBe(false)
    fail = false
    expect(await c.noteOwner('i', 'chat:2')).toBe(false)
    // The mark is on disk as soon as it can be written.
    expect(index().runs.i).toMatchObject({ owners: ['chat:1', 'chat:2'], discard: true })
    write(dir, name(1))
    await c.end('i')
    expect(caches(dir)).toEqual([])
  })

  it('a run that cannot be recorded at all does not take part', async () => {
    quiet()
    const c = make({ writeIndex: async () => Promise.reject(new Error('disk full')) })
    expect(await c.begin('i', load())).toBeNull()
    expect(await c.noteOwner('i', 'chat:1')).toBe(false)
  })

  it('after a crash the files are tagged from the record on disk', async () => {
    const before = make()
    const dir = await begin(before, 'i')
    await before.noteOwner('i', 'chat:1')
    write(dir, name(1))
    const after = make()
    await after.init()
    expect(index().runs).toEqual({})
    expect(Object.values(index().files)).toEqual([['chat:1']])
    await after.deleteOwner('chat:1')
    expect(caches(dir)).toEqual([])
  })

  it('with two runs in one folder a new file gets the owners of both, whichever ends first', async () => {
    const c = make()
    const dir = await begin(c, 'a')
    await c.noteOwner('a', 'chat:a')
    write(dir, name(1))
    expect(await begin(c, 'b')).toBe(dir)
    await c.noteOwner('b', 'chat:b')
    write(dir, name(2))
    await c.end('a')
    await c.noteOwner('b', 'chat:late')
    await c.end('b')
    const owners = (n: number): string[] => [...index().files[`${dir.slice(root.length + 1)}/${name(n)}`]].sort()
    // 1 was there when b started, but had no owner yet.
    expect(owners(1)).toEqual(['chat:a', 'chat:b'])
    expect(owners(2)).toEqual(['chat:a', 'chat:b', 'chat:late'])
  })

  it('files no one is known to own are deleted at the start, also when the index cannot be read', async () => {
    const c = make()
    const dir = await begin(c, 'i')
    await c.noteOwner('i', 'chat:1')
    write(dir, name(1))
    await c.end('i')
    write(dir, name(2))
    await make().init()
    expect(caches(dir)).toEqual([name(1)])
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    writeFileSync(join(root, 'index.json'), '{ broken')
    await make().init()
    expect(existsSync(dir)).toBe(false)
  })
})

describe('deleting', () => {
  /** One idle saved file of `owner`. */
  const saved = async (c: PromptCache, owner: string, n: number): Promise<string> => {
    const dir = await begin(c, `s${n}`)
    await c.noteOwner(`s${n}`, owner)
    write(dir, name(n))
    await c.end(`s${n}`)
    return dir
  }

  it('a deleted chat takes its files and leaves the others; an empty folder goes with its lock file', async () => {
    const c = make()
    const dir = await saved(c, 'chat:1', 1)
    await saved(c, 'chat:2', 2)
    write(dir, '.lock')
    await c.deleteOwner('chat:1')
    expect(caches(dir)).toEqual([name(2)])
    await c.deleteOwner('chat:2')
    expect(existsSync(dir)).toBe(false)
  })

  it('also with the setting off, and for every project when one has no readable id', async () => {
    const c = make()
    const dir = await saved(c, 'writing:1', 1)
    await saved(c, 'writing:2', 2)
    await saved(c, 'chat:1', 3)
    settings.enabled = false
    await c.deleteOwnersOfKind('writing:')
    expect(caches(dir)).toEqual([name(3)])
  })

  it('while its model is loaded: new files go now and at the end, and the mark is on disk', async () => {
    const c = make()
    const old = await saved(c, 'chat:keep', 1)
    const dir = await begin(c, 'i')
    expect(dir).toBe(old)
    await c.noteOwner('i', 'chat:1')
    await c.noteOwner('i', 'chat:2')
    write(dir, name(2))
    await c.deleteOwner('chat:1')
    expect(caches(dir)).toEqual([name(1)])
    expect(index().runs.i.discard).toBe(true)
    expect(c.keeps('i')).toBe(false)
    write(dir, name(3))
    await c.end('i')
    expect(caches(dir)).toEqual([name(1)])
  })

  it('while its model is loaded, then a crash: the next start deletes what was written after', async () => {
    const c = make()
    const dir = await begin(c, 'i')
    await c.noteOwner('i', 'chat:1')
    await c.deleteOwner('chat:1')
    write(dir, name(1))
    await make().init()
    expect(existsSync(dir)).toBe(false)
  })

  it('a file deleted while a model is loaded goes again when that model writes it again', async () => {
    const c = make()
    const dir = await saved(c, 'chat:1', 1)
    await begin(c, 'i')
    await c.noteOwner('i', 'chat:2')
    await c.deleteOwner('chat:1')
    expect(caches(dir)).toEqual([])
    // The model had read it into memory before; the same name is the same text.
    write(dir, name(1))
    write(dir, name(2))
    await c.end('i')
    expect(caches(dir)).toEqual([name(2)])
  })

  it('a request of a chat that was just deleted makes its run save nothing', async () => {
    const c = make()
    await c.deleteOwner('chat:1')
    const dir = await begin(c, 'i')
    expect(await c.noteOwner('i', 'chat:1')).toBe(false)
    write(dir, name(1))
    await c.end('i')
    expect(existsSync(dir)).toBe(false)
  })

  it('a file that cannot be deleted stays on the list and goes at the next clean-up', async () => {
    const c = make()
    const dir = await saved(c, 'chat:1', 1)
    const locked = vi.spyOn(fsp, 'unlink').mockRejectedValue(Object.assign(new Error('locked'), { code: 'EBUSY' }))
    await c.deleteOwner('chat:1')
    await expect(c.clear()).rejects.toThrow(/could not be deleted yet/)
    expect(caches(dir)).toEqual([name(1)])
    expect(index().pending).toHaveLength(1)
    expect(index().files).toEqual({})
    locked.mockRestore()
    await make().init()
    expect(index().pending).toEqual([])
    expect(existsSync(dir)).toBe(false)
  })

  it('Clear deletes everything; what a loaded model writes afterwards counts as new', async () => {
    const c = make()
    const dir = await saved(c, 'chat:1', 1)
    const other = join(root, 'b'.repeat(64))
    mkdirSync(other)
    write(other, name(5))
    write(other, `${name(5)}.tmp`)
    await begin(c, 'i')
    await c.noteOwner('i', 'chat:2')
    await c.clear()
    expect(await c.usage()).toEqual({ bytes: 0, files: 0 })
    expect(index().runs.i.present).toEqual([])
    expect(existsSync(other)).toBe(false)
    write(dir, name(1))
    await c.end('i')
    expect(Object.values(index().files)).toEqual([['chat:2']])
  })

  it('temporary files go when no run uses their folder, not before', async () => {
    const c = make()
    const dir = await begin(c, 'i')
    write(dir, `${name(1)}.tmp`)
    await c.clear()
    expect(caches(dir)).toEqual([`${name(1)}.tmp`])
    await c.end('i')
    expect(existsSync(dir)).toBe(false)
  })

  it('a server that may still be running keeps its record: the next start deletes what it wrote', async () => {
    const c = make()
    const dir = await begin(c, 'i')
    await c.noteOwner('i', 'chat:1')
    write(dir, name(1))
    await c.end('i', true)
    expect(caches(dir)).toEqual([])
    write(dir, name(2))
    await make().init()
    expect(existsSync(dir)).toBe(false)
  })

  it("leaves everything alone that is not llama-server's", async () => {
    const c = make()
    const dir = await saved(c, 'chat:1', 1)
    const outside = join(base, 'outside')
    mkdirSync(outside)
    write(outside, name(7))
    const keep = ['notes.txt', 'my.cache', `${name(1)}.bak`, `x${name(1)}`]
    for (const f of keep) write(dir, f)
    mkdirSync(join(dir, name(8)))
    write(join(dir, name(8)), name(9))
    mkdirSync(join(root, 'not-ours'))
    write(join(root, 'not-ours'), name(1))
    write(root, name(1))
    symlinkSync(outside, join(root, 'c'.repeat(64)), 'junction')
    symlinkSync(outside, join(dir, name(10)), 'junction')
    await c.clear()
    await make().init()
    expect(readdirSync(dir).sort()).toEqual([...keep, name(8), name(10)].sort())
    expect(readdirSync(outside)).toEqual([name(7)])
    expect(readdirSync(join(root, 'not-ours'))).toEqual([name(1)])
    expect(existsSync(join(root, name(1)))).toBe(true)
    expect(existsSync(join(dir, name(8), name(9)))).toBe(true)
  })

  it('a junction in place of the whole folder is not used at all', async () => {
    quiet()
    const outside = join(base, 'outside')
    const inside = join(outside, 'd'.repeat(64))
    mkdirSync(inside, { recursive: true })
    write(inside, name(1))
    symlinkSync(outside, root, 'junction')
    const c = make()
    await c.init()
    expect(await c.begin('i', load())).toBeNull()
    await c.clear()
    expect(readdirSync(outside)).toEqual(['d'.repeat(64)])
    expect(caches(inside)).toEqual([name(1)])
  })

  it('names in the index that lead elsewhere are ignored', async () => {
    const outside = join(base, 'victim.cache')
    writeFileSync(outside, 'x')
    mkdirSync(root)
    const bad = { version: 1, files: { '../victim.cache': ['chat:1'] }, runs: { x: { folder: '..', present: [], owners: ['chat:1'] } }, pending: ['../victim.cache', `${'e'.repeat(64)}/../../victim.cache`] }
    writeFileSync(join(root, 'index.json'), JSON.stringify(bad))
    const c = make()
    await c.deleteOwner('chat:1')
    expect(existsSync(outside)).toBe(true)
    expect(index()).toMatchObject({ files: {}, runs: {}, pending: [] })
  })
})

describe('the size limit over all folders', () => {
  it('deletes the files used longest ago first, and never in a folder with a running model', async () => {
    const c = make()
    const dirs: string[] = []
    const big = 'x'.repeat(400 * 1024)
    for (const n of [1, 2, 3, 4]) {
      const dir = await begin(c, `r${n}`, { extraArgs: `--seed ${n}` })
      await c.noteOwner(`r${n}`, `chat:${n}`)
      write(dir, name(n), big)
      utimesSync(join(dir, name(n)), 1000 + n, 1000 + n)
      dirs.push(dir)
      await c.end(`r${n}`)
    }
    // Number 1 was read again, so it is the newest.
    utimesSync(join(dirs[0], name(1)), 5000, 5000)
    await begin(c, 'live', { extraArgs: '--seed 2' })
    // 1 MB: room for two of them.
    settings.maxGB = 1 / 1024
    await c.enforceLimit()
    expect(dirs.map((d) => caches(d).length)).toEqual([1, 1, 0, 0])
    await c.end('live')
    expect(dirs.map((d) => caches(d).length)).toEqual([1, 1, 0, 0])
    settings.maxGB = 0.5 / 1024
    await make().init()
    expect(dirs.map((d) => caches(d).length)).toEqual([1, 0, 0, 0])
    expect(Object.values(index().files)).toEqual([['chat:1']])
  })
})
