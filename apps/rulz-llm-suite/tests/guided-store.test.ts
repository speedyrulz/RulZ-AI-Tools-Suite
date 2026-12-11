// The guided story file (src/main/guided/store.ts) on a temp folder: start, setSetup with its rev check, unknown keys
// kept, a damaged file reported and never written over, writes serialized per project.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import { GUIDED_STALE_MESSAGE, type GuidedChange } from '../src/shared/guided'
import { checkSetupPatch, GuidedStaleError, GuidedStore, NOT_GUIDED_MESSAGE } from '../src/main/guided/store'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

function setup() {
  const folder = mkdtempSync(join(tmpdir(), 'guided-store-'))
  dirs.push(folder)
  const changes: GuidedChange[] = []
  const store = new GuidedStore({ emit: (c) => changes.push(c), now: () => new Date('2026-12-11T10:00:00.000Z') })
  const file = join(folder, '.rulz', 'guided', 'guided.json')
  return { folder, store, changes, file }
}

describe('guided.json', () => {
  it('a project without the file is not a guided story; start makes one with rev 1', async () => {
    const t = setup()
    expect(await t.store.read(t.folder)).toEqual({ story: null, damaged: null })
    const story = await t.store.start(t.folder, { length: 'short' })
    expect(story).toEqual({ format: 1, rev: 1, createdAt: '2026-12-11T10:00:00.000Z', setup: { planning: 'chapters', length: 'short', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null } })
    expect(JSON.parse(readFileSync(t.file, 'utf8'))).toEqual(story)
    expect(t.changes).toEqual([{ folder: t.folder, story }])
    expect((await t.store.read(t.folder)).story).toEqual(story)
    // Written through .rulz/tmp, which is left empty.
    expect(readdirSync(join(t.folder, '.rulz', 'tmp'))).toEqual([])
    await expect(t.store.start(t.folder, {})).rejects.toThrow('already a guided story')
  })

  it('setSetup raises rev by one, keeps unknown keys (also inside setup) and refuses a stale rev', async () => {
    const t = setup()
    mkdirSync(join(t.folder, '.rulz', 'guided'), { recursive: true })
    writeFileSync(t.file, JSON.stringify({ format: 1, rev: 3, createdAt: 'x', setup: { planning: 'full', length: 'novel', continuityModelId: null, later: 1 }, chapterGuide: { a: [1, 2] } }))
    const next = await t.store.setSetup(t.folder, 3, { length: 'novella' })
    expect(next.rev).toBe(4)
    const disk = JSON.parse(readFileSync(t.file, 'utf8'))
    expect(disk).toEqual({ format: 1, rev: 4, createdAt: 'x', setup: { planning: 'full', length: 'novella', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, later: 1 }, chapterGuide: { a: [1, 2] } })
    await expect(t.store.setSetup(t.folder, 3, { length: 'short' })).rejects.toThrow(GUIDED_STALE_MESSAGE)
    await expect(t.store.setSetup(t.folder, 3, { length: 'short' })).rejects.toBeInstanceOf(GuidedStaleError)
    expect(JSON.parse(readFileSync(t.file, 'utf8')).rev).toBe(4)
    // A patch that changes nothing is not written.
    const same = await t.store.setSetup(t.folder, 4, { length: 'novella' })
    expect(same.rev).toBe(4)
    expect(t.changes).toHaveLength(1)
  })

  it('two changes based on the same rev: the second is refused as stale (writes run one after the other)', async () => {
    const t = setup()
    await t.store.start(t.folder, {})
    const results = await Promise.allSettled([t.store.setSetup(t.folder, 1, { length: 'short' }), t.store.setSetup(t.folder, 1, { length: 'novella' })])
    expect(results[0].status).toBe('fulfilled')
    expect(results[1].status).toBe('rejected')
    expect((results[1] as PromiseRejectedResult).reason.message).toBe(GUIDED_STALE_MESSAGE)
    expect(JSON.parse(readFileSync(t.file, 'utf8')).setup.length).toBe('short')
  })

  it('a damaged file is reported and never written over', async () => {
    const t = setup()
    mkdirSync(join(t.folder, '.rulz', 'guided'), { recursive: true })
    for (const bad of ['{ not json', '[1,2]', '{"format":1}', '{"format":9,"rev":1}']) {
      writeFileSync(t.file, bad)
      const r = await t.store.read(t.folder)
      expect(r.story).toBeNull()
      expect(r.damaged).toMatch(/^The guided story file is damaged/)
      await expect(t.store.start(t.folder, {})).rejects.toThrow('damaged')
      await expect(t.store.setSetup(t.folder, 1, { length: 'short' })).rejects.toThrow('damaged')
      expect(readFileSync(t.file, 'utf8')).toBe(bad)
    }
    expect(t.changes).toEqual([])
  })

  it('setSetup on a project that is not a guided story is refused, and nothing is created', async () => {
    const t = setup()
    await expect(t.store.setSetup(t.folder, 1, { length: 'short' })).rejects.toThrow(NOT_GUIDED_MESSAGE)
    expect(existsSync(t.file)).toBe(false)
  })

  it('refuses wrong setup values instead of quietly using the default', async () => {
    expect(() => checkSetupPatch({ planning: 'all' })).toThrow('planning style')
    expect(() => checkSetupPatch({ length: 'epic' })).toThrow('story length')
    expect(() => checkSetupPatch({ continuityModelId: 5 })).toThrow('continuity model')
    expect(() => checkSetupPatch({ colour: 'red' })).toThrow('not a guided story setting')
    expect(() => checkSetupPatch(null)).toThrow('missing')
    expect(checkSetupPatch({ continuityModelId: '  ', planning: 'full' })).toEqual({ continuityModelId: null, planning: 'full' })
    const t = setup()
    await t.store.start(t.folder, {})
    await expect(t.store.setSetup(t.folder, '1' as unknown as number, { length: 'short' })).rejects.toThrow('which version')
    await expect(t.store.start(t.folder, { length: 'huge' as never })).rejects.toThrow('story length')
  })

  it('a check passed to setSetup can refuse the change; nothing is written', async () => {
    const t = setup()
    await t.store.start(t.folder, {})
    await expect(
      t.store.setSetup(t.folder, 1, { planning: 'full' }, () => {
        throw new Error('no')
      })
    ).rejects.toThrow('no')
    expect(JSON.parse(readFileSync(t.file, 'utf8')).rev).toBe(1)
  })
})
