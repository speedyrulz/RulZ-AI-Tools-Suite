// The state of a LoRA test's cells comes from the library when their jobs were cleared. Only the ids of the pictures are
// read for that, not their settings: a list of tests with thousands of pictures took seconds at every start. Counted.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LibraryItem, StudioSettings, TestRun } from '@shared/types'
import type { Library, Scheduler } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { LibraryIndex } from '../src/main/library/db'
import { createTestService } from '../src/main/tests'
import { createFakeRecipes, makeSettings } from './helpers/fakeRecipes'

const cleanup: (() => void)[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const f of cleanup.splice(0).reverse()) f()
})

let made = 0
function item(jobId: string, more: Partial<LibraryItem> = {}): LibraryItem {
  made++
  return {
    id: `${jobId}-1`, file: `/lib/${made}.png`, sidecar: `/lib/${made}.json`, kind: 'image', width: 64, height: 64, createdAt: 1000 + made,
    jobId, batchId: jobId, promptId: `p${made}`, settings: makeSettings(), sentPrompt: 'ein Boot 🚣', family: 'f', recipeLabel: 'r',
    server: { id: 's', name: 's', url: 'u' }, timings: {}, rating: 0, tags: [], apiPrompt: {}, ...more
  } as LibraryItem
}

const run = (id: string, jobs: string[], more: Partial<TestRun> = {}): TestRun =>
  ({
    id, createdAt: 1, spec: { name: id, base: makeSettings(), x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [1], gpu: 'both' },
    cols: jobs.map((_, i) => `c${i}`), rows: [''], cells: jobs.map((jobId, col) => ({ col, row: 0, jobId })), ...more
  }) as TestRun

function setup(items: LibraryItem[], runs: TestRun[]): { library: Library; list: () => ReturnType<ReturnType<typeof createTestService>['list']> } {
  const root = mkdtempSync(join(tmpdir(), 'rulz-cells-'))
  cleanup.push(() => rmSync(root, { recursive: true, force: true }))
  const appDataDir = join(root, 'appdata')
  mkdirSync(appDataDir)
  const index = LibraryIndex.open(join(appDataDir, 'library.sqlite'))
  index.replaceAll(items)
  index.markScanned()
  index.close()
  writeFileSync(join(appDataDir, 'tests.json'), JSON.stringify({ version: 1, tests: runs }))
  const settings = { libraryDir: join(root, 'studio') } as StudioSettings
  const library = createLibrary({ appDataDir, getSettings: () => settings, trash: async () => undefined, makeThumbnail: async () => undefined })
  cleanup.push(() => library.close())
  const service = createTestService({ appDataDir, recipes: createFakeRecipes(), scheduler: { list: () => [] } as unknown as Scheduler, library, loras: async () => [], onTests: () => undefined })
  return { library, list: () => service.list() }
}

describe('the cells of a test whose jobs were cleared', () => {
  it('are found without reading the settings of their pictures', () => {
    const jobs = Array.from({ length: 30 }, (_, i) => `job${i}`)
    const s = setup([...jobs.map((j) => item(j, { testId: 'T1' })), item('T1', { kind: 'grid', testId: 'T1' })], [run('T1', [...jobs, 'nowhere'], { gridItemId: 'T1-1' })])
    let read = 0
    const real = JSON.parse
    vi.spyOn(JSON, 'parse').mockImplementation((text, ...more) => {
      const v = real(text, ...more)
      if (v && typeof v === 'object' && 'sentPrompt' in v) read++
      return v
    })
    const [t] = s.list()
    expect(t.cells.map((c) => c.state)).toEqual([...jobs.map(() => 'done'), 'gone'])
    expect(t.cells.slice(0, 30).map((c) => c.itemId)).toEqual(jobs.map((j) => `${j}-1`))
    expect(t.run.gridItemId).toBe('T1-1')
    expect(read).toBe(0)
  })

  it('show the first picture of a job, also one another test made, and never a clip or a grid', () => {
    const s = setup(
      [
        item('a', { id: 'a-2', testId: 'T1', createdAt: 50 }),
        item('a', { id: 'a-1', testId: 'T1', createdAt: 50 }), // the same moment: the lower id is the first
        item('ünï', { testId: 'T0', createdAt: 40 }), // reused
        item('clip', { testId: 'T1', kind: 'video' }),
        item('T1', { testId: 'T1', kind: 'grid' }),
        item('other', { testId: 'T9' })
      ],
      [run('T1', ['a', 'ünï', 'clip', "it's"]), run('T2', ['a'])]
    )
    const cells = (id: string): (string | undefined)[] => s.list().find((t) => t.run.id === id)!.cells.map((c) => (c.state === 'done' ? c.itemId : c.state))
    expect(cells('T1')).toEqual(['a-1', 'ünï-1', 'gone', 'gone'])
    expect(cells('T2')).toEqual(['a-1'])
    expect(s.list().find((t) => t.run.id === 'T1')!.run.gridItemId).toBe('T1-1')
  })

  it('are the pictures the gallery query finds, in its order', () => {
    const s = setup([item('b', { testId: 'T1', createdAt: 9 }), item('a', { testId: 'T1', createdAt: 9 }), item('c', { createdAt: 1 }), item('d', { testId: 'T1', kind: 'video' })], [])
    for (const [testId, jobIds] of [['T1', []], ['T1', ['c']], ['T1', ['a', 'c', 'nowhere']], ['none', []], ['none', ['c', 'd']]] as [string, string[]][]) {
      const found = s.library.query({ testId, kind: 'image', sort: 'oldest', limit: 5000 }, { jobIds }).items.map((i) => ({ id: i.id, jobId: i.jobId }))
      expect(s.library.testPictures(testId, jobIds)).toEqual(found)
    }
    expect(s.library.testPictures('T1', ['c'])).toEqual([{ id: 'c-1', jobId: 'c' }, { id: 'a-1', jobId: 'a' }, { id: 'b-1', jobId: 'b' }])
    expect([s.library.hasItem('a-1'), s.library.hasItem('a'), s.library.hasItem('')]).toEqual([true, false, false])
  })
})
