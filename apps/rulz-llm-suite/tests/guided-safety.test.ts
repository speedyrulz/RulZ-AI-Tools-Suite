// S3 data-safety fixes from the phase-1 review: guided JSON is decoded strictly (invalid UTF-8 = damaged, never
// rewritten), and Approve never succeeds over an Editor journal that holds other unsaved text.
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_APPROVE_JOURNAL_MESSAGE, type GuidedSceneView } from '../src/shared/guidedScene'
import { cleanDirs, indexOf, project, seedReview } from './helpers/guidedScene'

afterEach(cleanDirs)

/** Replaces the first occurrence of `ascii` in a file's bytes with an invalid UTF-8 byte sequence of the same length. */
function corrupt(path: string, ascii: string): Buffer {
  const b = readFileSync(path)
  const i = b.indexOf(Buffer.from(ascii, 'utf8'))
  expect(i).toBeGreaterThanOrEqual(0)
  b[i] = 0xff
  writeFileSync(path, b)
  return b
}

describe('Guided JSON is decoded strictly (review A1)', () => {
  it('an index.json with an invalid byte inside a string is damaged and is never rewritten', async () => {
    const p = await project()
    await seedReview(p, p.A.id, 'Mara rowed out.')
    const path = join(p.sceneDir(p.A.id), 'index.json')
    const bad = corrupt(path, indexOf(p, p.A.id).createdAt.slice(0, 4))
    const v = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(v.damaged).toContain('not valid UTF-8')
    const r = await p.w.call<GuidedSceneResult>('guided:backToPlan', { folder: p.folder, sceneId: p.A.id, versionId: null })
    expect(r.ok).toBe(false)
    expect(readFileSync(path).equals(bad)).toBe(true)
  })

  it('a continuity.json with invalid UTF-8 reads as damaged', async () => {
    const p = await project()
    await seedReview(p, p.A.id, 'Mara rowed out.')
    const cpath = join(p.sceneDir(p.A.id), 'continuity.json')
    writeFileSync(cpath, Buffer.concat([Buffer.from('{"format":1,"note":"'), Buffer.from([0xc3, 0x28]), Buffer.from('"}')]))
    const disk = await p.w.store.readScene(p.folder, p.A.id)
    expect(disk.continuityDamaged).toContain('not valid UTF-8')
  })

  it('guided.json and plan.json with invalid UTF-8 read as damaged', async () => {
    const p = await project()
    await p.w.call('guided:start', p.folder, { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null })
    const gpath = join(p.folder, '.rulz', 'guided', 'guided.json')
    corrupt(gpath, '"planning"')
    const g = await p.w.store.read(p.folder)
    expect(g.story).toBeNull()
    expect(g.damaged).toContain('not valid UTF-8')
    const ppath = join(p.folder, '.rulz', 'guided', 'plan.json')
    writeFileSync(ppath, Buffer.from([0x7b, 0xff, 0x7d]))
    const pl = await p.w.store.readPlan(p.folder)
    expect(pl.plan).toBeNull()
    expect(pl.damaged).toContain('not valid UTF-8')
  })
})

describe('Approve and the Editor journal (review A2)', () => {
  it('refuses when the file already holds the version text but the journal holds other unsaved edits', async () => {
    const p = await project()
    const text = 'Mara rowed out at dawn.\n'
    // The file holds the version text; the index's base is older, so saveFile sees a hash conflict first.
    const v = await seedReview(p, p.A.id, text, { fileBase: 'f'.repeat(64) })
    writeFileSync(p.fileOf(p.A), text)
    await p.w.novel.journal(p.folder, `manuscript/${p.A.file}`, 'Typing something else...\n', p.hashOf(p.A))
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE })
    expect(indexOf(p, p.A.id).approved).toBeNull()
  })
})
