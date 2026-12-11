// M3: an edit's result keeps the gallery picture it started from (LibraryItem.sourceItemId), through the settings
// file, the index and a rebuild; settings files from before M3 still load.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

let root: string
let settings: StudioSettings
let libs: Library[] = []

function open(appData = join(root, 'appdata')): Library {
  const lib = createLibrary({
    appDataDir: appData,
    getSettings: () => settings,
    trash: async () => undefined,
    makeThumbnail: async (_src, dest) => {
      mkdirSync(join(dest, '..'), { recursive: true })
      writeFileSync(dest, 'thumb')
    }
  })
  libs.push(lib)
  return lib
}

const jid = (name: string): string => `20261210-120000-${name.padStart(4, '0')}`

function job(name: string, over: Partial<Job> = {}): Job {
  return {
    id: jid(name),
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat',
    state: 'collecting',
    promptId: `p-${name}`,
    createdAt: 1,
    finishedAt: new Date(2026, 11, 10, 12, 0, 0).getTime(),
    resultIds: [],
    ...over
  }
}

const add = (lib: Library, j: Job) =>
  lib.add({
    job: j,
    outputIndex: 1,
    bytes: makePng(64, 48),
    ext: 'png',
    apiPrompt: {},
    server: { id: 'test:fast', name: 'fast', url: 'http://127.0.0.1:8188' },
    recipeLabel: 'Test',
    family: 'testfam'
  })

beforeEach(() => {
  root = makeTempDir()
  settings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'c',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
  }
})

afterEach(() => {
  for (const l of libs) l.close()
  libs = []
  removeDir(root)
})

describe('library: sourceItemId', () => {
  it('is written to the settings file, kept by the index, and read back by a rebuild', async () => {
    const lib = open()
    const src = `${jid('src')}-1`
    const item = await add(lib, job('ed1', { sourceItemId: src, tags: ['edit', 'edit: inpaint'] }))
    expect(item.sourceItemId).toBe(src)
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).sourceItemId).toBe(src)
    expect(lib.get(item.id)?.sourceItemId).toBe(src)
    expect(lib.get(item.id)?.tags).toEqual(['edit', 'edit: inpaint'])
    await lib.rebuild()
    expect(lib.get(item.id)?.sourceItemId).toBe(src)
    // a fresh index (another appData) built from the files alone
    lib.close()
    const again = open(join(root, 'appdata2'))
    expect(again.get(item.id)?.sourceItemId).toBe(src)
  })

  it('a text-to-image result and an old settings file without it load with no sourceItemId', async () => {
    const lib = open()
    const plain = await add(lib, job('t2i'))
    expect(plain.sourceItemId).toBeUndefined()
    // an old (or hand-edited) file with an empty value: dropped on read
    const raw = JSON.parse(readFileSync(plain.sidecar, 'utf8'))
    raw.sourceItemId = ''
    writeFileSync(plain.sidecar, JSON.stringify(raw))
    await lib.rebuild()
    const back = lib.get(plain.id)
    expect(back).not.toBeNull()
    expect(back && 'sourceItemId' in back).toBe(false)
  })
})
