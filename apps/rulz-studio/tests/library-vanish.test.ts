// The library folder going away while it is being read (a drive pulled out) must not count as a scan.
import { mkdirSync, renameSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

/** After the first settings file under the Library folder has been read (so the listing is complete), `armed` moves the
 *  folder away (once): the scan then ends with a folder that is no longer there. */
const hook = vi.hoisted(() => ({ armed: undefined as string | undefined }))
vi.mock('node:fs', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs')>()
  const readFileSync = ((p: unknown, o?: unknown) => {
    const out = (real.readFileSync as (p: unknown, o?: unknown) => unknown)(p, o)
    if (hook.armed && typeof p === 'string' && p.startsWith(hook.armed) && p.endsWith('.json')) {
      const dir = hook.armed
      hook.armed = undefined
      real.renameSync(dir, `${dir}-away`)
    }
    return out
  }) as typeof real.readFileSync
  return { ...real, readFileSync, default: { ...real, readFileSync } }
})

const libs: Library[] = []
const roots: string[] = []
afterEach(() => {
  hook.armed = undefined
  for (const l of libs.splice(0)) l.close()
  for (const r of roots.splice(0)) removeDir(r)
})

function job(id: string): Job {
  return { id, batchId: 'b1', index: 0, settings: makeSettings(), sentPrompt: 'a cat', state: 'collecting', promptId: `p-${id}`, createdAt: 1, finishedAt: 5, resultIds: [] }
}

function open(root: string): Library {
  const appData = join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  const settings = { libraryDir: join(root, 'studio') } as StudioSettings
  const lib = createLibrary({ appDataDir: appData, getSettings: () => settings, trash: async () => undefined, makeThumbnail: async () => undefined })
  libs.push(lib)
  return lib
}

const add = (lib: Library, id: string): Promise<unknown> =>
  lib.add({
    job: job(id),
    outputIndex: 1,
    bytes: makePng(64, 64, 1),
    ext: 'png',
    apiPrompt: {},
    server: { id: 'test:fast', name: 'fast', url: 'http://test-server' },
    recipeLabel: 'Test Recipe',
    family: 'testfam'
  })

describe('a library folder that goes away during a scan', () => {
  it('rebuild keeps the index as it was and does not count as a scan', async () => {
    const root = makeTempDir()
    roots.push(root)
    const lib = open(root)
    await add(lib, '20261210-140507-000a')
    expect(lib.query({}).total).toBe(1)
    const dir = join(root, 'studio', 'Library')
    hook.armed = dir
    await expect(lib.rebuild()).rejects.toThrow(/cannot be read/)
    expect(lib.query({}).total).toBe(1)
    renameSync(`${dir}-away`, dir)
    expect((await lib.rebuild()).items).toBe(1)
  })

  it('the first scan of a new index is repeated at the next start', async () => {
    const root = makeTempDir()
    roots.push(root)
    const first = open(root)
    await add(first, '20261210-140507-000a')
    first.close()
    libs.length = 0
    // the index is lost (new file), and the folder goes away while the new one is being filled
    for (const s of ['', '-wal', '-shm', '-journal']) rmSync(join(root, 'appdata', `library.sqlite${s}`), { force: true })
    const dir = join(root, 'studio', 'Library')
    hook.armed = dir
    const second = open(root)
    expect(hook.armed).toBeUndefined() // the folder did go away during the scan
    second.close()
    libs.length = 0
    renameSync(`${dir}-away`, dir)
    const third = open(root)
    expect(third.query({}).total).toBe(1) // scanned again, because the empty scan was not marked as done
  })
})
