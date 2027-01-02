// The upscaled clip in the library, the calls of the window, and the settings.
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ClipUpscaleApi } from '../src/shared/clipUpscale'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'
import type { Job, LibraryItem } from '../src/shared/types'
import { createClipUpscaleHandlers } from '../src/main/clipUpscale/handlers'
import type { Library } from '../src/main/contracts'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import { createLibrary } from '../src/main/library'
import { loadSettings } from '../src/main/settings'
import { makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'
import { makeFactsMp4 } from './helpers/mp4'

const HOW = { size: '2k', speed: 'full' } as const
const NOW = new Date(2026, 11, 31, 10, 20, 30).getTime()
let root: string
let libs: Library[]
const open = (): Library => {
  const lib = createLibrary({
    appDataDir: join(root, 'app'),
    getSettings: () => ({ libraryDir: join(root, 'studio') }) as never,
    trash: async () => undefined,
    makeThumbnail: async () => undefined
  })
  libs.push(lib)
  return lib
}
beforeEach(() => {
  root = makeTempDir()
  mkdirSync(join(root, 'app'))
  libs = []
})
afterEach(() => {
  for (const l of libs) l.close()
  removeDir(root)
})

const SMALL = { width: 1024, height: 576, frames: 226, fps: 24.003 }
async function source(lib: Library): Promise<LibraryItem> {
  const id = '20261231-101010-abcd'
  const job = { id, batchId: 'b1', index: 0, settings: makeSettings(), sentPrompt: 'a red boat', state: 'collecting', promptId: 'p', createdAt: 1, finishedAt: NOW - 1000, resultIds: [], tags: ['video', 'sea'], testId: 't1', promptPattern: { text: 'a {red|blue} boat', mode: 'random', seed: 1, seedMode: 'fixed', count: 1 } } as unknown as Job
  const item = await lib.add({ job, outputIndex: 1, bytes: makeFactsMp4(SMALL), ext: 'mp4', video: SMALL, clip: { joins: [124] }, apiPrompt: { '1': { class_type: 'X', inputs: {} } }, server: { id: 's', name: 'fast', url: 'http://127.0.0.1:8188' }, recipeLabel: 'H3 video', family: 'h3' })
  return lib.setRating(item.id, 4)
}
const result = (bytes: Uint8Array = makeFactsMp4({ width: 2048, height: 1152, frames: 226 }), name = 'result.mp4'): string => {
  const file = join(root, name)
  writeFileSync(file, bytes)
  return file
}

describe('the library item', () => {
  it('is a copy with the facts of its own file and the settings of the original', async () => {
    const lib = open()
    const from = await source(lib)
    const file = result()
    const item = await lib.addUpscaled({ source: from, file, how: HOW, now: NOW })
    expect(item).toMatchObject({
      kind: 'video',
      upscaled: HOW,
      sourceItemId: from.id,
      batchId: 'b1',
      width: 2048,
      height: 1152,
      video: { fps: 24, frames: 226, durationS: 9.417 },
      createdAt: NOW,
      rating: 0,
      tags: ['video', 'sea', 'upscaled'],
      recipeLabel: 'H3 video (upscaled)',
      settings: from.settings,
      sentPrompt: 'a red boat',
      promptPattern: from.promptPattern,
      family: 'h3',
      server: from.server,
      apiPrompt: from.apiPrompt
    })
    expect(item.id).toBe(`${item.jobId}-1`)
    expect(item.jobId).toMatch(/^20261231-102030-[0-9a-z]{4}$/)
    expect(item).not.toHaveProperty('testId')
    expect(item).not.toHaveProperty('clip')
    expect(readFileSync(item.file)).toEqual(readFileSync(file)) // and the other app keeps its own
    expect(lib.get(item.id)).toEqual(item)
    expect(lib.get(from.id)).toEqual(from)
  })

  it('never takes the name of a file that is there', async () => {
    const lib = open()
    const from = await source(lib)
    const both = await Promise.all([1, 2].map(() => lib.addUpscaled({ source: from, file: result(), how: HOW, now: NOW })))
    expect(new Set(both.flatMap((i) => [i.id, i.file, i.sidecar])).size).toBe(6)
    expect(readdirSync(dirname(both[0].file)).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('survives a restart and a rebuild, and a damaged note of it is dropped', async () => {
    let lib = open()
    const item = await lib.addUpscaled({ source: await source(lib), file: result(), how: HOW, now: NOW })
    lib.close()
    lib = open()
    expect(lib.get(item.id)?.upscaled).toEqual(HOW)
    await lib.rebuild()
    expect(lib.get(item.id)).toEqual(item)
    for (const bad of [true, null, { size: '8k', speed: 'fast' }, { size: '2k' }]) {
      writeFileSync(item.sidecar, JSON.stringify({ ...item, upscaled: bad }))
      await lib.rebuild()
      expect(lib.get(item.id)).toBeTruthy()
      expect(lib.get(item.id)).not.toHaveProperty('upscaled')
    }
  })

  it('refuses a file that is cut off, no video, or not there, and leaves nothing behind', async () => {
    const lib = open()
    const from = await source(lib)
    const whole = makeFactsMp4({ width: 2048, height: 1152, frames: 226 })
    const before = readdirSync(dirname(from.file))
    for (const bytes of [whole.slice(0, -1), whole.slice(0, 80), new Uint8Array(0), new Uint8Array(500).fill(7), makeFactsMp4({ width: 0, height: 0, frames: 5 })]) {
      await expect(lib.addUpscaled({ source: from, file: result(bytes, 'bad.mp4'), how: HOW, now: NOW })).rejects.toThrow('could not be read')
    }
    await expect(lib.addUpscaled({ source: from, file: join(root, 'nothing.mp4'), how: HOW, now: NOW })).rejects.toThrow()
    if (existsSync(dirname(from.file))) expect(readdirSync(dirname(from.file))).toEqual(before)
  })

  it('cannot be extended', async () => {
    const addClip = vi.fn()
    const h = createHandlers({
      library: { get: () => ({ id: 'x-1', kind: 'video', upscaled: HOW, settings: makeSettings(), video: { fps: 24, frames: 124, durationS: 5 } }) },
      recipes: { get: () => ({ task: 'text-to-video' }) },
      inputs: { addClip }
    } as unknown as IpcDeps)
    await expect(h['inputs.clipFromItem']('x-1')).rejects.toThrow('An upscaled clip cannot be extended')
    expect(addClip).not.toHaveBeenCalled()
  })
})

describe('the calls of the window', () => {
  it('checks everything that comes in', () => {
    const svc = Object.fromEntries(['state', 'list', 'add', 'cancel', 'retry', 'clearFinished', 'getSettings', 'setSettings'].map((k) => [k, vi.fn()])) as unknown as Record<keyof ClipUpscaleApi, ReturnType<typeof vi.fn>>
    const h = createClipUpscaleHandlers(svc as unknown as ClipUpscaleApi)
    h['clipUpscale.add'](['a-1', 'b-1'], { ...HOW, more: 1 })
    expect(svc.add).toHaveBeenCalledWith(['a-1', 'b-1'], HOW)
    for (const [ids, how] of [[[], HOW], ['a-1', HOW], [['../a'], HOW], [Array(201).fill('a'), HOW], [['a-1'], undefined], [['a-1'], { size: '4k', speed: 'fast' }], [['a-1'], { size: '2k', speed: 'slow' }]]) {
      expect(() => h['clipUpscale.add'](ids, how), JSON.stringify(how)).toThrow()
    }
    expect(svc.add).toHaveBeenCalledTimes(1)
    h['clipUpscale.setSettings']({ ...HOW, auto: true, more: 1 })
    expect(svc.setSettings).toHaveBeenCalledWith({ ...HOW, auto: true })
    expect(() => h['clipUpscale.setSettings']({ ...HOW, auto: 'yes' })).toThrow()
    expect(() => h['clipUpscale.setSettings'](null)).toThrow()
    for (const name of ['cancel', 'retry'] as const) {
      h[`clipUpscale.${name}`]('u1')
      expect(svc[name]).toHaveBeenCalledWith('u1')
      expect(() => h[`clipUpscale.${name}`]('a b')).toThrow()
    }
    for (const name of ['state', 'list', 'clearFinished', 'getSettings'] as const) {
      h[`clipUpscale.${name}`]()
      expect(svc[name]).toHaveBeenCalledTimes(1)
    }
  })

  it('has a handler for every call of the preload, and none for the phone', () => {
    const names = Object.keys(createClipUpscaleHandlers({} as ClipUpscaleApi))
    const preload = [...readFileSync(join(__dirname, '../src/preload/index.ts'), 'utf8').matchAll(/call\('(clipUpscale\.\w+)'\)/g)].map((m) => m[1])
    expect(names.sort()).toEqual(preload.sort())
    expect([...PHONE_INVOKE, ...PHONE_EVENTS].filter((n) => /clipUpscale/i.test(n))).toEqual([])
    expect(Object.keys(createHandlers({} as IpcDeps)).filter((n) => /clipUpscale/i.test(n))).toEqual([])
  })
})

describe('the settings', () => {
  const load = () => loadSettings(join(root, 'settings.json'), { defaultLibraryDir: root })

  it('are off at first, kept in the file, and not part of the other settings', () => {
    const s = load()
    expect(s.clipUpscale()).toEqual({ size: 'fullhd', speed: 'fast', auto: false })
    s.setClipUpscale({ ...HOW, auto: true })
    s.set({ theme: 'light' })
    s.setNotifications({ rental: false })
    s.setPhone({ trayNoteShown: true })
    expect(s.get()).not.toHaveProperty('clipUpscale')
    expect(load().clipUpscale()).toEqual({ ...HOW, auto: true })
    expect(load().notifications()).toEqual({ rental: false })
  })

  it('fall back one by one when the file is damaged', () => {
    load()
    const file = join(root, 'settings.json')
    const raw = JSON.parse(readFileSync(file, 'utf8')) as object
    writeFileSync(file, JSON.stringify({ ...raw, clipUpscale: { size: '8k', speed: 'full', auto: 'yes' } }))
    expect(load().clipUpscale()).toEqual({ size: 'fullhd', speed: 'full', auto: false })
  })
})
