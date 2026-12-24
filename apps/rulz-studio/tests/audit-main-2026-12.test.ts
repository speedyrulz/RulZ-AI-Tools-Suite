// Audit 2026-12, main process: five regressions (jobs.json not saved before a send, an input copy that hides a
// failure as "nothing there", the LoRA catalog replaced by the last server scanned, a picture fetch that fails the
// job, and a damaged trigger-word file that is overwritten).
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { JobState, ServerConfig } from '@shared/types'
import type { ServerHandle } from '../src/main/contracts'
import { createInputStore } from '../src/main/inputs'
import { createLoraCatalog } from '../src/main/integrations/loras'
import type { StudioSettings } from '../src/shared/types'
import { waitFor, removeDir } from './helpers/fakeClient'
import { createHarness, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

// node:fs/promises passes through, except where a test asks for an ENOENT from mkdir or copyFile (B2)
const hooks = vi.hoisted(() => ({ mkdirEnoent: '', copyEnoent: '' }))
vi.mock('node:fs/promises', async (orig) => {
  const m = await orig<typeof import('node:fs/promises')>()
  const enoent = (p: unknown): Error => Object.assign(new Error(`ENOENT: no such file or directory, '${String(p)}'`), { code: 'ENOENT' })
  return {
    ...m,
    mkdir: ((p: string, ...rest: unknown[]) =>
      hooks.mkdirEnoent && String(p).includes(hooks.mkdirEnoent)
        ? Promise.reject(enoent(p))
        : (m.mkdir as (...a: unknown[]) => Promise<unknown>)(p, ...rest)) as typeof m.mkdir,
    copyFile: ((src: string, ...rest: unknown[]) =>
      hooks.copyEnoent && String(src).includes(hooks.copyEnoent)
        ? Promise.reject(enoent(src))
        : (m.copyFile as (...a: unknown[]) => Promise<unknown>)(src, ...rest)) as typeof m.copyFile
  }
})

const open: Harness[] = []
const roots = new Set<string>()

afterEach(() => {
  vi.restoreAllMocks()
  hooks.mkdirEnoent = ''
  hooks.copyEnoent = ''
  for (const x of open.splice(0)) x.close(true)
  for (const r of roots) removeDir(r)
  roots.clear()
})

function harness(o: HarnessOptions): Harness {
  const h = createHarness(o)
  open.push(h)
  roots.add(h.root)
  return h
}

const waitState = (h: Harness, id: string, s: JobState): Promise<void> =>
  waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)

describe('B1: a send waits for jobs.json to be written', () => {
  it('does not send while jobs.json cannot be saved, puts the job back to waiting, and sends once it can', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const h = harness({ servers: [{ name: 'only' }], uploadRetryMs: 60 })
    await h.scheduler.start()
    // a folder where the temp file goes: every write of jobs.json fails
    const block = join(h.appData, 'jobs.json.tmp')
    mkdirSync(join(block, 'inside'), { recursive: true })
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitFor(() => /could not be saved/i.test(h.job(id).waitReason ?? ''), 4000, 'the save failure to be shown')
    expect(h.job(id).state).toBe('waiting')
    expect(h.job(id).promptId).toBeUndefined()
    expect(h.job(id).serverId).toBeUndefined()
    expect(h.fakes[0].log.queued).toEqual([]) // nothing reached the server
    // the disk works again: the retry sends it
    rmSync(block, { recursive: true, force: true })
    await waitState(h, id, 'queued')
    expect(h.fakes[0].log.queued).toHaveLength(1)
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')) as { jobs: { id: string; promptId?: string }[] }
    expect(saved.jobs.find((j) => j.id === id)?.promptId).toBe(h.job(id).promptId)
  })
})

describe('B2: a failed copy of stored pictures keeps the old folder in the list', () => {
  let root: string
  let libraryDir: string
  const SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
  const png = (salt: number): Uint8Array => Uint8Array.from([...SIG, 0, 30, 0, 20, salt])
  const decode = (b: Uint8Array): { width: number; height: number } | null => (b.length < 13 ? null : { width: (b[8] << 8) | b[9], height: (b[10] << 8) | b[11] })

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'studio-audit-inputs-'))
    libraryDir = join(root, 'lib')
  })
  afterEach(() => rmSync(root, { recursive: true, force: true }))

  const make = (errors: string[]): ReturnType<typeof createInputStore> =>
    createInputStore({
      getSettings: () => ({ libraryDir }) as StudioSettings,
      decodeImage: decode,
      toPng: () => null,
      appDataDir: join(root, 'appdata'),
      onCopyError: (m) => errors.push(m)
    })
  const folders = (): string[] => JSON.parse(readFileSync(join(root, 'appdata', 'inputs-folders.json'), 'utf8')).folders

  it('when the new folder cannot be created (ENOENT from mkdir)', async () => {
    const errors: string[] = []
    const s = make(errors)
    const a = await s.add(png(1), 'image')
    const old = libraryDir
    libraryDir = join(root, 'driveGone', 'lib')
    hooks.mkdirEnoent = 'driveGone'
    s.libraryChanged()
    await s.whenCopied()
    expect(errors.length).toBeGreaterThan(0)
    expect(folders()).toEqual([old])
    expect(s.info(a.ref)).toMatchObject({ width: 30 }) // still found in the old folder
  })

  it('when a single picture vanished before it was copied (ENOENT from copyFile)', async () => {
    const errors: string[] = []
    const s = make(errors)
    const a = await s.add(png(2), 'image')
    const old = libraryDir
    libraryDir = join(root, 'new')
    hooks.copyEnoent = a.ref.slice(6)
    s.libraryChanged()
    await s.whenCopied()
    expect(errors.length).toBeGreaterThan(0)
    expect(folders()).toEqual([old])
  })

  it('still treats an old folder that is not there as nothing to copy', async () => {
    const errors: string[] = []
    const s = make(errors)
    await s.add(png(3), 'image')
    const old = libraryDir
    rmSync(join(old, 'Inputs'), { recursive: true, force: true })
    libraryDir = join(root, 'new')
    s.libraryChanged()
    await s.whenCopied()
    expect(errors).toEqual([])
    expect(folders()).toEqual([])
  })
})

describe('B3 and B5: the LoRA catalog', () => {
  let appData: string
  beforeEach(() => {
    appData = mkdtempSync(join(tmpdir(), 'studio-audit-loras-'))
  })
  afterEach(() => rmSync(appData, { recursive: true, force: true }))

  const handle = (id: string, files: string[]): ServerHandle =>
    ({
      config: { id, name: id, url: `http://127.0.0.1:1/${id}`, source: 'manual', enabled: true, wslComfyRoot: '/fake/comfy', wslDistro: 'TestDistro' } as ServerConfig,
      client: { listModels: async () => files, viewMetadata: async () => null }
    }) as unknown as ServerHandle

  const catalog = (keysOf: (p: string) => string[] = () => ['a.lora_A.weight']): ReturnType<typeof createLoraCatalog> =>
    createLoraCatalog({
      appDataDir: appData,
      readHeader: async (p) => ({ keys: keysOf(p), metadata: {}, headerHash: `hash-${p.length}-${p.slice(-12)}` }),
      fileInfoOf: async () => ({ size: 10 }),
      readModelLibrary: () => []
    })

  it('B3: a LoRA that only the first server has keeps its adapter after the second server is listed', async () => {
    const cat = catalog((p) => (p.endsWith('x.safetensors') ? ['rz2_lokr.t.alpha', 'a.oft_blocks'] : ['a.lora_A.weight']))
    await cat.list(handle('s1', ['x.safetensors']))
    expect(cat.get('x.safetensors')?.adapter).toBe('rulz-combined')
    await cat.list(handle('s2', ['y.safetensors']))
    expect(cat.get('x.safetensors')?.adapter).toBe('rulz-combined')
    expect(cat.get('y.safetensors')?.adapter).toBe('lora')
  })

  it('B3: a file both servers have takes the newest scan', async () => {
    let keys = ['a.lora_A.weight']
    const cat = catalog(() => keys)
    await cat.list(handle('s1', ['z.safetensors']))
    expect(cat.get('z.safetensors')?.adapter).toBe('lora')
    keys = ['a.lokr_w1']
    await cat.list(handle('s2', ['z.safetensors']))
    expect(cat.get('z.safetensors')?.adapter).toBe('lokr')
  })

  it('B5: a trigger file that cannot be parsed is moved aside, not overwritten, and the words still show as empty', async () => {
    const file = join(appData, 'triggers.json')
    const damaged = '{"version":1,"byHash":{"h":["precious"]'
    writeFileSync(file, damaged, 'utf8')
    const cat = catalog()
    const list = await cat.list(handle('s1', ['a.safetensors']))
    expect(list[0].triggerSource).toBe('none') // reading for display does not throw
    await cat.setTriggers('a.safetensors', ['new'])
    const aside = readdirSync(appData).filter((f) => f.startsWith('triggers.json.corrupt-'))
    expect(aside).toHaveLength(1)
    expect(readFileSync(join(appData, aside[0]), 'utf8')).toBe(damaged)
    const saved = JSON.parse(readFileSync(file, 'utf8')) as { byHash: Record<string, string[]>; byFile: Record<string, string[]> }
    expect(Object.values(saved.byHash).concat(Object.values(saved.byFile))).toEqual([['new']])
  })

  it('B5: a trigger file that exists but cannot be read stops setTriggers, and display keeps working', async () => {
    const file = join(appData, 'triggers.json')
    mkdirSync(file) // reading a folder fails with EISDIR, not ENOENT
    const cat = catalog()
    const list = await cat.list(handle('s1', ['a.safetensors']))
    expect(list[0].triggers).toEqual([])
    expect(cat.get('a.safetensors')).toBeDefined()
    await expect(cat.setTriggers('a.safetensors', ['new'])).rejects.toThrow(/trigger words.*could not be read/i)
    expect(existsSync(file)).toBe(true)
    expect(readdirSync(appData).filter((f) => f.includes('corrupt'))).toEqual([])
  })

  it('B5: a missing trigger file is simply empty', async () => {
    const cat = catalog()
    await cat.list(handle('s1', ['a.safetensors']))
    await expect(cat.setTriggers('a.safetensors', ['new'])).resolves.toMatchObject({ triggers: ['new'], triggerSource: 'studio' })
    expect(readdirSync(appData).filter((f) => f.includes('corrupt'))).toEqual([])
  })
})

describe('B4: a picture fetch that throws is tried again', () => {
  it('keeps the job collecting with a reason and files the picture when the server answers again', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    const real = h.fakes[0].fetchFile.bind(h.fakes[0])
    let fails = 2
    h.fakes[0].fetchFile = async (f) => {
      if (fails > 0) {
        fails--
        throw new Error('connection reset')
      }
      return real(f)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => !!h.job(id).waitReason || h.job(id).state === 'failed', 4000, 'a reason or a failure')
    expect(h.job(id).state).toBe('collecting')
    expect(h.job(id).waitReason).toMatch(/connection reset/)
    for (let i = 0; i < 6 && h.job(id).state === 'collecting'; i++) await h.scheduler.refresh()
    await waitState(h, id, 'done')
    expect(h.library.get(`${id}-1`)).not.toBeNull()
  })

  it('gives up after a few tries and fails with the error', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].fetchFile = async () => {
      throw new Error('connection reset')
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => !!h.job(id).waitReason || h.job(id).state === 'failed', 4000, 'a reason or a failure')
    expect(h.job(id).state).toBe('collecting')
    for (let i = 0; i < 12 && h.job(id).state === 'collecting'; i++) await h.scheduler.refresh()
    expect(h.job(id).state).toBe('failed')
    expect(h.job(id).error).toMatch(/connection reset/)
  })

  it('counts the tries per picture, and announces pictures filed before a retry', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].outputs = 2
    const real = h.fakes[0].fetchFile.bind(h.fakes[0])
    // each of the two pictures fails three times first: six failures in all, more than the five tries of one picture
    const left = new Map<string, number>()
    h.fakes[0].fetchFile = async (f) => {
      const n = left.get(f.filename) ?? 3
      if (n > 0) {
        left.set(f.filename, n - 1)
        throw new Error('connection reset')
      }
      return real(f)
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => !!h.job(id).waitReason || h.job(id).state === 'failed', 4000, 'a reason or a failure')
    for (let i = 0; i < 12 && h.job(id).state === 'collecting'; i++) {
      await h.scheduler.refresh()
      // once the first picture is filed and the second is still being tried, the first is already announced
      if (h.job(id).state === 'collecting' && h.library.get(`${id}-1`)) {
        expect(h.added.flat().map((it) => it.id)).toContain(`${id}-1`)
      }
    }
    await waitState(h, id, 'done')
    const ids = h.added.flat().map((it) => it.id)
    expect(ids.filter((x) => x === `${id}-1`)).toHaveLength(1)
    expect(ids.filter((x) => x === `${id}-2`)).toHaveLength(1)
  })

  it('still fails at once when the server no longer has the file (404)', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    h.fakes[0].fetchFile = async () => null
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitState(h, id, 'failed')
    expect(h.job(id).error).toMatch(/no longer has/)
  })
})
