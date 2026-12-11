// A date folder that cannot be read during a rebuild must not drop its pictures from the index.
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

const fsHook = vi.hoisted(() => ({ failDir: undefined as string | undefined }))

vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  const readdirSync = ((p: string, o?: unknown) => {
    if (fsHook.failDir && String(p).endsWith(fsHook.failDir)) {
      throw Object.assign(new Error(`EIO: i/o error, scandir '${String(p)}'`), { code: 'EIO' })
    }
    return (real.readdirSync as (p: string, o?: unknown) => unknown)(p, o)
  }) as typeof real.readdirSync
  return { ...real, readdirSync, default: { ...real, readdirSync } }
})

const libs: Library[] = []
const roots: string[] = []

afterEach(() => {
  fsHook.failDir = undefined
  for (const l of libs.splice(0)) l.close()
  for (const r of roots.splice(0)) removeDir(r)
})

function job(id: string, finishedAt: number): Job {
  return {
    id,
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat on a roof',
    state: 'collecting',
    promptId: `p-${id}`,
    createdAt: 1,
    finishedAt,
    resultIds: []
  }
}

describe('rebuild with an unreadable date folder', () => {
  it('throws with the folder name and keeps the index as it was', async () => {
    const root = makeTempDir()
    roots.push(root)
    const appData = join(root, 'appdata')
    mkdirSync(appData, { recursive: true })
    const settings = { libraryDir: join(root, 'studio') } as StudioSettings
    const lib = createLibrary({
      appDataDir: appData,
      getSettings: () => settings,
      trash: async () => undefined,
      makeThumbnail: async () => undefined
    })
    libs.push(lib)
    const add = (id: string, at: number): Promise<unknown> =>
      lib.add({
        job: job(id, at),
        outputIndex: 1,
        bytes: makePng(64, 64, 1),
        ext: 'png',
        apiPrompt: {},
        server: { id: 'test:fast', name: 'fast', url: 'http://test-server' },
        recipeLabel: 'Test Recipe',
        family: 'testfam'
      })
    await add('20261209-140507-000a', new Date(2026, 11, 9, 14, 5, 7).getTime())
    await add('20261210-140507-000b', new Date(2026, 11, 10, 14, 5, 7).getTime())
    expect(lib.query({}).total).toBe(2)
    fsHook.failDir = '2026-12-09' // one date folder cannot be read (a damaged disk, a network share hiccup)
    await expect(lib.rebuild()).rejects.toThrow(/2026-12-09 cannot be read/)
    expect(lib.query({}).total).toBe(2)
    fsHook.failDir = undefined
    expect((await lib.rebuild()).items).toBe(2)
  })
})
