// S3 engine phase 1: the scene folder files (docs/guided-writing-design.md 11.1, 11.2): atomic writes, a damaged
// index blocks only its scene, leftover .part with and without a live job, size limits, ids refused by pattern, and
// writes for a scene no longer in the outline.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneList, GuidedSceneView } from '../src/shared/guidedScene'
import {
  GUIDED_SCENE_BAD_ID_MESSAGE,
  GUIDED_SCENE_BUSY_MESSAGE,
  GUIDED_SCENE_GONE_MESSAGE,
  GUIDED_SCENE_NEWER_MESSAGE,
  GUIDED_SCENE_VERSIONS_FULL_MESSAGE,
  guidedTextHash,
  newSceneIndex
} from '../src/shared/guidedScene'
import { SceneGoneError } from '../src/main/novel/store'
import { cleanDirs, indexOf, liveJob, project, seedReview } from './helpers/guidedScene'

afterEach(cleanDirs)

describe('scene folder writes', () => {
  it('writes LF JSON with a trailing newline through .rulz/tmp, keeps unknown keys, and raises rev', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, 'One.\n\nTwo.\n')
    const raw = readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')
    expect(raw.endsWith('}\n')).toBe(true)
    expect(raw).not.toContain('\r')
    // a newer app's key survives our writes
    const ix = JSON.parse(raw)
    writeFileSync(join(p.sceneDir(p.A.id), 'index.json'), JSON.stringify({ ...ix, check: { kept: true } }) + '\n')
    const r = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: 'Three.\r\n' })
    expect(r.ok).toBe(true)
    const after = indexOf(p, p.A.id)
    expect(after.check).toEqual({ kept: true })
    expect(after.rev).toBe(ix.rev + 1)
    expect(after.versions).toHaveLength(2)
    // the version text is stored with LF
    expect(readFileSync(join(p.sceneDir(p.A.id), 'versions', `${after.activeVersion}.md`), 'utf8')).toBe('Three.\n')
    const tmp = join(p.folder, '.rulz', 'tmp')
    expect(existsSync(tmp) ? readdirSync(tmp) : []).toEqual([])
    // a version file is written once
    await expect(p.w.store.scene(p.folder, p.A.id, (tx) => tx.writeVersion(v.versionId, 'again'))).rejects.toThrow(/already stored/)
  })

  it('refuses a scene step for a scene that is no longer in the outline, and a bad scene id', async () => {
    const p = await project()
    await p.w.novel.deleteScene(p.folder, p.B.id)
    await expect(p.w.store.scene(p.folder, p.B.id, async () => 1)).rejects.toBeInstanceOf(SceneGoneError)
    expect(existsSync(p.sceneDir(p.B.id))).toBe(false)
    const r = await p.w.call('guided:importFile', { folder: p.folder, sceneId: p.B.id, fileHash: '' })
    expect(r).toEqual({ ok: false, reason: 'gone', message: GUIDED_SCENE_GONE_MESSAGE })
    const bad = await p.w.call('guided:importFile', { folder: p.folder, sceneId: 'bad id!', fileHash: '' })
    expect(bad).toEqual({ ok: false, reason: 'error', error: GUIDED_SCENE_BAD_ID_MESSAGE })
    await expect(p.w.call('guided:scene', p.folder, 'bad id!')).rejects.toThrow(GUIDED_SCENE_BAD_ID_MESSAGE)
  })

  it('refuses ids that do not fit their pattern before any path is built', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, 'Text.\n')
    await expect(p.w.store.scene(p.folder, p.A.id, (tx) => tx.writeVersion('v-../../x', 'x'))).rejects.toThrow(/not valid/)
    const r = await p.w.call<{ ok: false; reason: string; view: GuidedSceneView }>('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: '../../index' })
    expect(r.reason).toBe('stale')
    expect(r.view.index?.activeVersion).toBe(v.versionId)
  })

  it('size limits: version text, 100 versions, a 256 KB index', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, 'Text.\n')
    const big = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: 'x'.repeat(200_001) })
    expect(big).toEqual({ ok: false, reason: 'error', error: 'A version can hold at most 200,000 characters.' })
    // 100 versions
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const ix = (await tx.read()).index!
      const versions = [...ix.versions]
      for (let i = versions.length; i < 100; i++) {
        const id = `v-${i.toString().padStart(10, '0')}`
        await tx.writeVersion(id, `v${i}\n`)
        versions.push({ ...versions[0], id, textHash: guidedTextHash(`v${i}\n`) })
      }
      await tx.writeIndex({ ...ix, versions })
    })
    const full = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: 'More.' })
    expect(full).toEqual({ ok: false, reason: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE })
    await expect(
      p.w.store.scene(p.folder, p.A.id, async (tx) => {
        const ix = (await tx.read()).index!
        await tx.writeIndex({ ...ix, pad: 'x'.repeat(300 * 1024) })
      })
    ).rejects.toThrow(/256 KB/)
  })
})

describe('a damaged index blocks only its scene', () => {
  for (const [what, text, message] of [
    ['does not parse', '{ broken', /damaged/],
    ['has a newer format', JSON.stringify({ ...newSceneIndex('s-x', 'review', 'now'), format: 99 }), new RegExp(GUIDED_SCENE_NEWER_MESSAGE.replace(/\./g, '\\.'))],
    ['is over 256 KB', JSON.stringify({ ...newSceneIndex('s-x', 'review', 'now'), pad: 'x'.repeat(260 * 1024) }), /256 KB/]
  ] as const) {
    it(`an index that ${what}`, async () => {
      const p = await project()
      await seedReview(p, p.A.id, 'Text.\n')
      const v = await seedReview(p, p.B.id, 'Other.\n')
      const file = join(p.sceneDir(p.A.id), 'index.json')
      writeFileSync(file, text.replace(/"s-x"/g, JSON.stringify(p.A.id)))
      const before = readFileSync(file)
      const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
      expect(view.damaged).toMatch(message)
      const r = await p.w.call('guided:backToPlan', { folder: p.folder, sceneId: p.A.id, versionId: null })
      expect(r).toMatchObject({ ok: false, reason: 'damaged' })
      expect(readFileSync(file).equals(before)).toBe(true)
      const list = await p.w.call<GuidedSceneList>('guided:scenes', p.folder)
      expect(list.scenes[p.A.id].damaged).toMatch(message)
      expect(list.scenes[p.A.id].started).toBe(true)
      // the next scene stops at the damaged one
      expect(list.next).toBeNull()
      // the other scene works
      const ok = await p.w.call('guided:backToPlan', { folder: p.folder, sceneId: p.B.id, versionId: v.versionId })
      expect(ok.ok).toBe(true)
      // and the damaged scene still counts as started for the blank guards
      await expect(p.w.novel.deleteScene(p.folder, p.A.id, { ifUnwritten: true })).rejects.toThrow()
    })
  }
})

describe('a leftover .part', () => {
  async function drafting(p: Awaited<ReturnType<typeof project>>, sceneId: string, text: string, withVersion = false) {
    const prev = withVersion ? await seedReview(p, sceneId, 'Earlier.\n') : null
    const dir = p.sceneDir(sceneId)
    if (!prev) {
      mkdirSync(dir, { recursive: true })
      writeFileSync(join(dir, 'index.json'), JSON.stringify({ ...newSceneIndex(sceneId, 'drafting', '2026-12-10T10:00:00.000Z'), activePlan: null }) + '\n')
    } else {
      const ix = indexOf(p, sceneId)
      writeFileSync(join(dir, 'index.json'), JSON.stringify({ ...ix, step: 'drafting' }) + '\n')
    }
    mkdirSync(join(dir, 'versions'), { recursive: true })
    writeFileSync(join(dir, 'versions', 'v-part000001.part'), text)
    return prev
  }

  it('with no live job: shown as a stopped version in review, and finished by the next changing call', async () => {
    const p = await project()
    await drafting(p, p.B.id, 'Half a scene')
    const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.B.id)
    expect(view.index?.step).toBe('review')
    expect(view.index?.activeVersion).toBe('v-part000001')
    expect(view.index?.versions[0]).toMatchObject({ id: 'v-part000001', finish: 'stopped', from: 'draft', words: 3, textHash: guidedTextHash('Half a scene') })
    // the read wrote nothing
    expect(existsSync(join(p.sceneDir(p.B.id), 'versions', 'v-part000001.part'))).toBe(true)
    expect(indexOf(p, p.B.id).step).toBe('drafting')
    const r = await p.w.call('guided:selectVersion', { folder: p.folder, sceneId: p.B.id, versionId: 'v-part000001' })
    expect(r.ok).toBe(true)
    expect(existsSync(join(p.sceneDir(p.B.id), 'versions', 'v-part000001.part'))).toBe(false)
    expect(readFileSync(join(p.sceneDir(p.B.id), 'versions', 'v-part000001.md'), 'utf8')).toBe('Half a scene')
    const ix = indexOf(p, p.B.id)
    expect(ix.step).toBe('review')
    expect(ix.versions[0]).toMatchObject({ id: 'v-part000001', finish: 'stopped', textHash: guidedTextHash('Half a scene') })
  })

  it('with no text: removed, back to the plan for a first draft, back to review for Write it again', async () => {
    const p = await project()
    await drafting(p, p.B.id, '')
    const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.B.id)
    expect(view.index?.step).toBe('plan')
    expect(view.index?.versions).toEqual([])
    await p.w.call('guided:backToPlan', { folder: p.folder, sceneId: p.B.id, versionId: null })
    expect(existsSync(join(p.sceneDir(p.B.id), 'versions', 'v-part000001.part'))).toBe(false)
    expect(indexOf(p, p.B.id).step).toBe('plan')

    const prev = await drafting(p, p.C.id, '   ', true)
    const r = await p.w.call('guided:backToPlan', { folder: p.folder, sceneId: p.C.id, versionId: prev!.versionId })
    expect(r.ok).toBe(true) // settled to review with the previous version, then Back to the plan
    expect(existsSync(join(p.sceneDir(p.C.id), 'versions', 'v-part000001.part'))).toBe(false)
    expect(indexOf(p, p.C.id)).toMatchObject({ step: 'plan', activeVersion: prev!.versionId })
  })

  it('with a live job: left alone, shown as drafting, and every action but Stop is busy', async () => {
    const p = await project()
    await drafting(p, p.B.id, 'Streaming')
    p.w.jobs.set(p.B.id, liveJob(p.folder, p.B.id))
    const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.B.id)
    expect(view.index?.step).toBe('drafting')
    expect(view.job?.status).toBe('writing')
    const r = await p.w.call('guided:selectVersion', { folder: p.folder, sceneId: p.B.id, versionId: 'v-part000001' })
    expect(r).toEqual({ ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE })
    expect(readFileSync(join(p.sceneDir(p.B.id), 'versions', 'v-part000001.part'), 'utf8')).toBe('Streaming')
    expect(indexOf(p, p.B.id).step).toBe('drafting')
  })
})
