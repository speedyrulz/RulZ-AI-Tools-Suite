// Another program creates a file between Studio's choice of a name and its write: Studio must not replace it.
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job, StudioSettings } from '@shared/types'
import type { Library, NewResult } from '../src/main/contracts'
import { createExclusive } from '../src/main/library/files'
import { makePng, makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

const race = vi.hoisted(() => ({ hook: undefined as ((dir: string, stem: string) => void) | undefined }))

vi.mock('../src/main/library/files', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/main/library/files')>()
  return {
    ...real,
    uniqueStem: (dir: string, base: string): string => {
      const stem = real.uniqueStem(dir, base)
      const h = race.hook
      race.hook = undefined // only the first choice races
      h?.(dir, stem)
      return stem
    }
  }
})

const { createLibrary } = await import('../src/main/library')

let root: string
let lib: Library

const JOB = '20261209-140507-0001'

function result(): NewResult {
  const t = new Date(2026, 11, 9, 14, 5, 7).getTime()
  const job: Job = {
    id: JOB,
    batchId: 'b1',
    index: 0,
    settings: makeSettings(),
    sentPrompt: 'a cat',
    state: 'collecting',
    promptId: 'p',
    createdAt: 1,
    finishedAt: t,
    resultIds: []
  }
  return {
    job,
    outputIndex: 1,
    bytes: makePng(8, 8, 1),
    ext: 'png',
    apiPrompt: {},
    server: { id: 's', name: 's', url: 'http://127.0.0.1:8188' },
    recipeLabel: 'Test Recipe',
    family: 'testfam'
  }
}

beforeEach(() => {
  root = makeTempDir()
  const settings: StudioSettings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'c',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
  }
  mkdirSync(join(root, 'appdata'), { recursive: true })
  lib = createLibrary({
    appDataDir: join(root, 'appdata'),
    getSettings: () => settings,
    trash: async () => undefined,
    makeThumbnail: async () => undefined
  })
})

afterEach(() => {
  race.hook = undefined
  lib.close()
  removeDir(root)
})

describe('library names under a race', () => {
  it('leaves a picture another program created at the chosen name alone, and takes the next name', async () => {
    race.hook = (dir, stem) => writeFileSync(join(dir, `${stem}.png`), 'foreign picture')
    const item = await lib.add(result())
    const dir = join(root, 'studio', 'Library', '2026-12-09')
    expect(readFileSync(join(dir, '140507_test-recipe_100.png'), 'utf8')).toBe('foreign picture')
    expect(existsSync(join(dir, '140507_test-recipe_100.json'))).toBe(false)
    expect(item.file).toBe(join(dir, '140507_test-recipe_100_2.png'))
    expect(existsSync(item.sidecar)).toBe(true)
    expect(readdirSync(dir).some((f) => f.endsWith('.tmp'))).toBe(false)
  })

  it('leaves a settings file another program created alone, and removes only its own picture', async () => {
    race.hook = (dir, stem) => writeFileSync(join(dir, `${stem}.json`), 'foreign settings')
    const item = await lib.add(result())
    const dir = join(root, 'studio', 'Library', '2026-12-09')
    expect(readFileSync(join(dir, '140507_test-recipe_100.json'), 'utf8')).toBe('foreign settings')
    expect(existsSync(join(dir, '140507_test-recipe_100.png'))).toBe(false) // Studio's own, taken back
    expect(item.sidecar).toBe(join(dir, '140507_test-recipe_100_2.json'))
    expect(JSON.parse(readFileSync(item.sidecar, 'utf8')).id).toBe(`${JOB}-1`)
  })

  it('createExclusive never replaces a file', async () => {
    const dir = join(root, 'x')
    mkdirSync(dir)
    const dest = join(dir, 'a.png')
    expect(await createExclusive(dest, 'one')).toBe(true)
    expect(await createExclusive(dest, 'two')).toBe(false)
    expect(readFileSync(dest, 'utf8')).toBe('one')
    expect(readdirSync(dir)).toEqual(['a.png'])
  })
})
