// S3 engine phase 1: delete and restore carry the scene folders (docs/guided-writing-design.md 11.1 "Delete and
// restore"): scene and chapter, the trash pattern, busy scenes, and delete or restore against Write this scene and
// Approve started at the same moment.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_SCENE_DELETE_BUSY_MESSAGE, type GuidedSceneView } from '../src/shared/guidedScene'
import { cleanDirs, indexOf, project, seedReview, type Project } from './helpers/guidedScene'

afterEach(cleanDirs)

/** Every file under a folder, relative, sorted. */
function tree(dir: string, rel = ''): string[] {
  if (!existsSync(dir)) return []
  return readdirSync(dir, { withFileTypes: true })
    .flatMap((e) => (e.isDirectory() ? tree(join(dir, e.name), `${rel}${e.name}/`) : [`${rel}${e.name}`]))
    .sort()
}

/** A guided folder with every kind of file the trash pattern lets back in. */
async function fullFolder(p: Project, sceneId: string): Promise<string[]> {
  await seedReview(p, sceneId, 'Mara rowed.\n')
  const dir = p.sceneDir(sceneId)
  writeFileSync(join(dir, 'continuity.json'), '{"format":1}\n')
  writeFileSync(join(dir, 'continuity.damaged-20261210T153002123.json'), '{}\n')
  mkdirSync(join(dir, 'replies'), { recursive: true })
  writeFileSync(join(dir, 'replies', 'r-abcdefghij.txt'), 'raw reply')
  mkdirSync(join(dir, 'rounds'), { recursive: true })
  writeFileSync(join(dir, 'rounds', 'r-0123456789.json'), '{}\n')
  return tree(dir)
}

async function lastTrashId(p: Project): Promise<string> {
  const items = await p.w.novel.trash(p.folder)
  return items[0].id
}

describe('delete and restore carry the guided folders', () => {
  it('a scene: its folder goes to the same trash item and comes back with it', async () => {
    const p = await project()
    const files = await fullFolder(p, p.B.id)
    // a stray file a sync client left is not moved and does not block the restore
    writeFileSync(join(p.sceneDir(p.B.id), 'index (conflict copy).json'), 'x')
    await p.w.novel.deleteScene(p.folder, p.B.id)
    expect(tree(p.sceneDir(p.B.id))).toEqual(['index (conflict copy).json'])
    const id = await lastTrashId(p)
    const m = JSON.parse(readFileSync(join(p.folder, '.rulz', 'trash', id, 'manifest.json'), 'utf8'))
    expect(m.files.map((f: { from: string }) => f.from).filter((x: string) => x.startsWith('.rulz/')).length).toBe(files.length)
    await p.w.novel.restoreTrash(p.folder, id)
    expect(tree(p.sceneDir(p.B.id))).toEqual([...files, 'index (conflict copy).json'].sort())
    const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.B.id)
    expect(view.index?.step).toBe('review')
  })

  it('a chapter: every scene folder goes and comes back', async () => {
    const p = await project()
    const a = await fullFolder(p, p.A.id)
    const b = await fullFolder(p, p.B.id)
    await p.w.novel.deleteChapter(p.folder, p.c1)
    expect(tree(p.sceneDir(p.A.id))).toEqual([])
    expect(tree(p.sceneDir(p.B.id))).toEqual([])
    await p.w.novel.restoreTrash(p.folder, await lastTrashId(p))
    expect(tree(p.sceneDir(p.A.id))).toEqual(a)
    expect(tree(p.sceneDir(p.B.id))).toEqual(b)
  })

  it('the trash pattern refuses any other .rulz path', async () => {
    const p = await project()
    await fullFolder(p, p.B.id)
    await p.w.novel.deleteScene(p.folder, p.B.id)
    const id = await lastTrashId(p)
    const mf = join(p.folder, '.rulz', 'trash', id, 'manifest.json')
    const m = JSON.parse(readFileSync(mf, 'utf8'))
    const guided = m.files.find((f: { from: string }) => f.from.endsWith('index.json'))
    for (const evil of [guided.from.replace('index.json', 'evil.txt'), '.rulz/guided/guided.json', '.rulz/settings.json']) {
      const bad = { ...m, files: m.files.map((f: { from: string; to: string }) => (f === guided ? { from: evil, to: `.rulz/trash/${id}/${evil}` } : f)) }
      writeFileSync(mf, JSON.stringify(bad))
      await expect(p.w.novel.restoreTrash(p.folder, id)).rejects.toThrow(/damaged/)
    }
    // inner and from must be the same guided path
    const other = { ...m, files: m.files.map((f: { from: string; to: string }) => (f === guided ? { from: guided.from.replace(p.B.id, p.A.id), to: guided.to } : f)) }
    writeFileSync(mf, JSON.stringify(other))
    await expect(p.w.novel.restoreTrash(p.folder, id)).rejects.toThrow(/damaged/)
    expect(existsSync(p.sceneDir(p.A.id))).toBe(false)
  })

  it('is refused while a guided job runs for the scene', async () => {
    const p = await project()
    p.w.busy.mark(p.folder, p.B.id, 'job-1')
    await expect(p.w.novel.deleteScene(p.folder, p.B.id)).rejects.toThrow(GUIDED_SCENE_DELETE_BUSY_MESSAGE)
    await expect(p.w.novel.deleteChapter(p.folder, p.c1)).rejects.toThrow(GUIDED_SCENE_DELETE_BUSY_MESSAGE)
    p.w.busy.unmark(p.folder, p.B.id, 'job-1')
    await p.w.novel.deleteScene(p.folder, p.B.id)
  })
})

/** After a restore and the first read (its settle included): nothing half done. */
async function consistent(p: Project, sceneId: string): Promise<void> {
  await p.w.call<GuidedSceneView>('guided:scene', p.folder, sceneId)
  for (let i = 0; i < 100 && indexOf(p, sceneId).approving; i++) await new Promise((r) => setTimeout(r, 10))
  const ix = indexOf(p, sceneId)
  expect(ix.approving).toBeNull()
  if (ix.approved) {
    const rec = JSON.parse(readFileSync(join(p.sceneDir(sceneId), 'continuity.json'), 'utf8'))
    expect(rec.approvalId).toBe(ix.approved.id)
    expect(sha256Of(p.fileOf(p.A))).toBe(ix.approved.fileHash)
  }
}
import { createHash } from 'node:crypto'
const sha256Of = (f: string): string => createHash('sha256').update(readFileSync(f)).digest('hex')

describe('delete and restore against Approve and Write this scene at the same moment', () => {
  it('Approve and a scene delete: each runs first or is refused; after a restore nothing is half done', async () => {
    const seen = new Set<string>()
    for (let round = 0; round < 4; round++) {
      const p = await project()
      const v = await seedReview(p, p.A.id, 'Mara rowed out at dawn.\n\nThe fog lifted.\n', { fileBase: p.hashOf(p.A) })
      const approve = p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
      if (round % 2) await new Promise((r) => setTimeout(r, round))
      const del = p.w.novel.deleteScene(p.folder, p.A.id).then(
        () => 'deleted',
        (e) => (e as Error).message
      )
      const [a, d] = await Promise.all([approve, del])
      const outcome = (a as GuidedSceneResult).ok ? 'ok' : (a as { reason: string }).reason
      seen.add(outcome)
      expect(['ok', 'gone']).toContain(outcome)
      expect(d).toBe('deleted')
      await p.w.novel.restoreTrash(p.folder, await lastTrashId(p))
      await consistent(p, p.A.id)
    }
  })

  it('a restore and Approve or Import at the same moment: each runs first or is refused; nothing is half done', async () => {
    for (let round = 0; round < 4; round++) {
      const p = await project()
      const v = await seedReview(p, p.A.id, 'Mara rowed out at dawn.\n\nThe fog lifted.\n', { fileBase: p.hashOf(p.A) })
      const fileHash = p.hashOf(p.A)
      await p.w.novel.deleteScene(p.folder, p.A.id)
      const id = await lastTrashId(p)
      const restore = p.w.novel.restoreTrash(p.folder, id)
      if (round % 2) await new Promise((r) => setTimeout(r, round))
      const call =
        round < 2
          ? p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
          : p.w.call('guided:importFile', { folder: p.folder, sceneId: p.A.id, fileHash })
      const [, r] = await Promise.all([restore, call])
      // before the restore the scene is gone; after it the call runs on the restored folder (import: stale, a version exists)
      expect(r.ok ? 'ok' : (r as { reason: string }).reason).toMatch(/^(ok|gone|stale)$/)
      expect(existsSync(p.sceneDir(p.A.id))).toBe(true)
      await consistent(p, p.A.id)
    }
  })

  it('Write this scene and a scene delete: the outline write either lands before the delete or is refused', async () => {
    const p = await project()
    // a plan to write (stored through the store, as a plan job would)
    await p.w.store.scene(p.folder, p.B.id, async (tx) => {
      const plan = { beats: ['Arrive', 'Argue', 'Leave'], pov: null, present: [], missingPov: null, missingPresent: [], where: '', mood: '', mustInclude: [], avoid: [], targetWords: 900, ending: '' }
      await tx.writePlan({ id: 'p-0000000001', at: tx.now(), from: 'edit', jobId: null, modelId: null, roundIds: [], note: '', plan, basis: [], warnings: [] })
      const { newSceneIndex } = await import('../src/shared/guidedScene')
      await tx.writeIndex({ ...newSceneIndex(p.B.id, 'plan', tx.now()), plans: [{ id: 'p-0000000001', at: tx.now(), from: 'edit' }], activePlan: 'p-0000000001' })
    })
    const shown = { beats: p.B.beats, pov: p.B.pov, present: p.B.present, targetWords: p.B.targetWords }
    const write = p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.B.id, planId: 'p-0000000001', shown })
    const del = p.w.novel.deleteScene(p.folder, p.B.id)
    const [w] = await Promise.all([write, del])
    expect(w.ok || (w as { reason: string }).reason === 'gone').toBe(true)
    await p.w.novel.restoreTrash(p.folder, await lastTrashId(p))
    expect(indexOf(p, p.B.id)).toMatchObject({ step: 'plan', activePlan: 'p-0000000001' })
  })
})
