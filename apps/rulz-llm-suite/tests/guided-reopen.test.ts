// S4 engine phase 1: Reopen, Cancel reopen, Approve after Reopen and Update continuity (docs/guided-writing-design.md
// 12.4): the writes, the stale guards, the snapshots and the rerun record, crashes on both sides of the writes and the
// replays, a damaged old record, the size refusal and two screens.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import {
  GUIDED_CARRY_MISSING_NOTE,
  GUIDED_UPDATE_EMPTY_MESSAGE,
  guidedTextHash,
  parseSceneIndex,
  snapshotName,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedSceneIndex,
  type GuidedSceneList
} from '../src/shared/guidedScene'
import type { ApprovePoint } from '../src/main/guided/scenes'
import { cleanDirs, indexOf, project, seedReview, wire, type Project } from './helpers/guidedScene'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'
const EDITED = 'Mara rowed out at noon.\n\nThe fog stayed.\n'

const record = (p: Project): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8'))
const rawIndex = (p: Project): string => readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')
const oldDir = (p: Project): string => join(p.sceneDir(p.A.id), 'continuity-old')
const snapshots = (p: Project): string[] => (existsSync(oldDir(p)) ? readdirSync(oldDir(p)).filter((n) => n.endsWith('.json')).sort() : [])

const approve = (p: Project, v: { versionId: string; textHash: string }, owner = 'window'): Promise<GuidedSceneResult> =>
  p.w.callAs(owner, 'guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
const reopen = (p: Project, approvalId: string, fileHash = p.hashOf(p.A), owner = 'window'): Promise<GuidedSceneResult> =>
  p.w.callAs(owner, 'guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash })
const cancelReopen = (p: Project, approvalId: string): Promise<GuidedSceneResult> => p.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId })
const update = (p: Project, approvalId: string, fileHash = p.hashOf(p.A), owner = 'window'): Promise<GuidedSceneResult> =>
  p.w.callAs(owner, 'guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash })

/** A saved summary item, as a finished first run leaves it. */
function savedSummary(p: Project, approvalId: string): GuidedContinuityItem {
  return {
    id: 'k-summary001',
    kind: 'summary',
    label: 'Summary of Scene 1',
    status: 'saved',
    rev: 0,
    reason: null,
    target: { kind: 'scene', sceneId: p.A.id },
    before: { summary: '', summaryOf: null },
    after: { summary: 'Mara rows out.', summaryOf: approvalId },
    savedAt: '2026-12-10T10:00:00.000Z',
    pending: null
  }
}

/** An approved scene A whose record holds one saved item. */
async function approvedScene(p: Project): Promise<{ approvalId: string; v: { versionId: string; textHash: string } }> {
  const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
  const r = await approve(p, v)
  expect(r.ok, JSON.stringify(r)).toBe(true)
  const approvalId = indexOf(p, p.A.id).approved!.id
  // A finished first run: saved, one item.
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const rec = (await tx.read()).continuity as GuidedContinuityRecord
    await tx.writeContinuity({ ...rec, status: 'saved', runId: null, steps: { summary: 'done', entries: 'done', state: 'done', chapter: 'done' }, items: [savedSummary(p, approvalId)] })
  })
  return { approvalId, v }
}

describe('Reopen and Cancel reopen', () => {
  it('reopens an unchanged scene on the approved version (format 2), and Cancel reopen brings the approval back at format 1', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    const before = rawIndex(p)
    const r = await reopen(p, approvalId)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ format: 2, step: 'review', approved: null, activeVersion: v.versionId, reopened: { approval: { id: approvalId } } })
    expect(ix.versions).toHaveLength(1)
    // the record still belongs to the reopened approval and its summary is shown as reopened
    expect(record(p).approvalId).toBe(approvalId)
    const list = await p.w.call<GuidedSceneList>('guided:scenes', p.folder)
    expect(list.scenes[p.A.id]).toMatchObject({ reopened: true, approvalId, fileHash: p.hashOf(p.A) })
    const c = await cancelReopen(p, approvalId)
    expect(c.ok, JSON.stringify(c)).toBe(true)
    const back = indexOf(p, p.A.id)
    expect(back).toMatchObject({ format: 1, step: 'approved', approved: { id: approvalId } })
    expect('reopened' in back).toBe(false)
    expect('earlier' in back).toBe(false)
    // only rev, updatedAt and fileBase (now the approved file's hash, which Approve compares against) moved
    expect(back.fileBase).toBe(back.approved!.fileHash)
    const strip = (s: string): unknown => {
      const j = JSON.parse(s)
      delete j.rev
      delete j.updatedAt
      delete j.fileBase
      return j
    }
    expect(strip(rawIndex(p))).toEqual(strip(before))
  })

  it('a scene edited in the Editor reopens with the file text as a new version; nothing is lost', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    writeFileSync(p.fileOf(p.A), EDITED)
    const r = await reopen(p, approvalId)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix.versions).toHaveLength(2)
    const added = ix.versions[1]
    expect(added).toMatchObject({ from: 'file', textHash: guidedTextHash(EDITED) })
    expect(ix.activeVersion).toBe(added.id)
    expect(ix.fileBase).toBe(p.hashOf(p.A))
    expect(readFileSync(join(p.sceneDir(p.A.id), 'versions', `${added.id}.md`), 'utf8')).toBe(EDITED)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'versions', `${v.versionId}.md`), 'utf8')).toBe(TEXT)
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(EDITED)
  })

  it('a stale approval id or file hash is refused, and so is a second screen', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    expect(await reopen(p, 'a-zzzzzzzzzz')).toMatchObject({ ok: false, reason: 'stale' })
    expect(await reopen(p, approvalId, 'not-the-hash')).toMatchObject({ ok: false, reason: 'stale' })
    const [a, b] = await Promise.all([reopen(p, approvalId), reopen(p, approvalId, p.hashOf(p.A), 'phone:p1')])
    expect([a.ok, b.ok].sort()).toEqual([false, true])
    expect(indexOf(p, p.A.id).reopened?.approval.id).toBe(approvalId)
  })

  it('is refused while continuity runs for the scene', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...rec, status: 'running', runId: 'run-1' })
    })
    p.w.jobs.set(p.A.id, { id: 'job-1', folder: p.folder, sceneId: p.A.id, kind: 'continuity', status: 'writing', versionId: null, progress: null, chars: 0, stream: null, raw: null, error: null, warnings: [], result: null, then: null, startedAt: 0, endedAt: null })
    const r = await reopen(p, approvalId)
    expect(r.ok).toBe(false)
    expect(indexOf(p, p.A.id).approved?.id).toBe(approvalId)
  })
})

describe('Approve after Reopen', () => {
  it('publishes a snapshot of the old record, writes a rerun record carrying its items, and lists the old approval in earlier', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    expect((await reopen(p, approvalId)).ok).toBe(true)
    const r = await approve(p, v)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix = indexOf(p, p.A.id)
    const nid = ix.approved!.id
    expect(nid).not.toBe(approvalId)
    expect(ix).toMatchObject({ format: 2, step: 'approved', approving: null, earlier: [{ id: approvalId, supersededBy: nid, snapshot: true }] })
    expect('reopened' in ix && ix.reopened !== null).toBe(false)
    expect(snapshots(p)).toEqual([snapshotName(approvalId, nid)])
    const snap = JSON.parse(readFileSync(join(oldDir(p), snapshotName(approvalId, nid)), 'utf8'))
    expect(snap).toMatchObject({ approvalId, supersededBy: nid, items: [{ id: 'k-summary001', status: 'saved' }] })
    const rec = record(p)
    expect(rec).toMatchObject({ format: 2, approvalId: nid, mode: 'rerun', previous: { approvalId }, status: 'waiting' })
    expect(rec.items).toEqual([{ ...savedSummary(p, approvalId), carriedFrom: approvalId }])
    // the superseded record reads through earlier
    const old = await p.w.call<{ record: unknown; damaged: string | null }>('guided:supersededRecord', p.folder, p.A.id, approvalId)
    expect(old).toMatchObject({ damaged: null, record: { approvalId, supersededBy: nid } })
    // the list shows it approved again
    const list = await p.w.call<GuidedSceneList>('guided:scenes', p.folder)
    expect(list.scenes[p.A.id]).toMatchObject({ reapproved: true, approvalId: nid })
  })

  it('a damaged old record is moved aside: nothing carried, and the note says why', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    expect((await reopen(p, approvalId)).ok).toBe(true)
    writeFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), '{ not json')
    const r = await approve(p, v)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix.earlier).toMatchObject([{ id: approvalId, snapshot: false }])
    const rec = record(p)
    expect(rec).toMatchObject({ mode: 'rerun', items: [], notes: [GUIDED_CARRY_MISSING_NOTE] })
    expect(snapshots(p)).toEqual([])
  })

  const points: ApprovePoint[] = ['beforeApproving', 'afterApproving', 'afterManuscript', 'afterSnapshot', 'afterRecord', 'afterApproved']
  for (const at of points) {
    it(`a crash at ${at} settles by 12.4's table on the next call`, async () => {
      const p = await project()
      const { approvalId, v } = await approvedScene(p)
      expect((await reopen(p, approvalId)).ok).toBe(true)
      p.w.crash.at = at
      const res = await approve(p, v).then(
        (x) => JSON.stringify(x),
        (e) => String(e)
      )
      expect(res).toContain(`crash at ${at}`)
      // a fresh app on the same disk; Approve again settles first
      const w2 = wire(p.base)
      await w2.novel.openProject(p.folder)
      const p2 = { ...p, w: w2 }
      const again = await approve(p2, v)
      expect(again.ok, JSON.stringify(again)).toBe(true)
      const ix = indexOf(p2, p.A.id)
      expect(ix).toMatchObject({ step: 'approved', approving: null })
      expect(ix.reopened ?? null).toBeNull()
      expect(ix.earlier).toHaveLength(1)
      expect(ix.earlier![0]).toMatchObject({ id: approvalId, supersededBy: ix.approved!.id, snapshot: true })
      // exactly one published snapshot, the one earlier names, and the record carries from it
      expect(snapshots(p2)).toEqual([snapshotName(approvalId, ix.approved!.id)])
      expect(record(p2)).toMatchObject({ approvalId: ix.approved!.id, mode: 'rerun', previous: { approvalId } })
      expect(record(p2).items.map((i) => i.id)).toEqual(['k-summary001'])
      expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(TEXT)
    })
  }

  it('an S3 reader (format 1 only) blocks a scene with an S4 intent instead of replaying it', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    expect((await reopen(p, approvalId)).ok).toBe(true)
    p.w.crash.at = 'afterApproving'
    await approve(p, v).catch(() => undefined)
    const ix = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    expect(ix.format).toBe(2)
    expect(ix.approving?.previous).toBe(approvalId)
    // S4's own parser reads it; an S3 build (GUIDED_SCENE_FORMAT 1) sees a newer format and blocks the scene.
    expect('index' in parseSceneIndex(rawIndex(p))).toBe(true)
    // S3's check (format > 1 is "saved by a newer RulZ LLM Suite") is what a 0.54.0 reader applies to this file.
    expect(ix.format > 1).toBe(true)
  })
})

describe('Update continuity', () => {
  it('turns the changed file into a version and approves it without writing the manuscript', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    writeFileSync(p.fileOf(p.A), EDITED)
    const hash = p.hashOf(p.A)
    const r = await update(p, approvalId, hash)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(EDITED)
    const ix = indexOf(p, p.A.id)
    const nid = ix.approved!.id
    expect(ix.versions).toHaveLength(2)
    expect(ix.versions[1]).toMatchObject({ from: 'file', textHash: guidedTextHash(EDITED) })
    expect(ix.approved).toMatchObject({ versionId: ix.versions[1].id, fileHash: hash })
    expect(ix.earlier).toMatchObject([{ id: approvalId, supersededBy: nid, snapshot: true }])
    expect(record(p)).toMatchObject({ approvalId: nid, mode: 'rerun', previous: { approvalId }, fileHash: hash })
  })

  it('refuses a stale hash, an unchanged file and an empty file', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    expect(await update(p, approvalId)).toMatchObject({ ok: false, reason: 'stale' })
    writeFileSync(p.fileOf(p.A), EDITED)
    expect(await update(p, approvalId, 'nope')).toMatchObject({ ok: false, reason: 'stale' })
    writeFileSync(p.fileOf(p.A), '')
    expect(await update(p, approvalId)).toMatchObject({ ok: false, reason: 'stale', message: GUIDED_UPDATE_EMPTY_MESSAGE })
    expect(indexOf(p, p.A.id).approved?.id).toBe(approvalId)
  })

  for (const at of ['partStaged', 'versionIndexed', 'afterApproving', 'afterSnapshot', 'afterRecord'] as ApprovePoint[]) {
    it(`a crash at ${at} is settled by the next call and never cancelled by S3's baseHash row`, async () => {
      const p = await project()
      const { approvalId } = await approvedScene(p)
      writeFileSync(p.fileOf(p.A), EDITED)
      const hash = p.hashOf(p.A)
      p.w.crash.at = at
      const res = await update(p, approvalId, hash).then(
        (x) => JSON.stringify(x),
        (e) => String(e)
      )
      expect(res).toContain(`crash at ${at}`)
      const w2 = wire(p.base)
      await w2.novel.openProject(p.folder)
      const p2 = { ...p, w: w2 }
      // any changing call settles first; the update call itself goes on or is a no-op
      const cur = indexOf(p2, p.A.id)
      const again = await update(p2, cur.approved?.id ?? approvalId, hash)
      const ix = indexOf(p2, p.A.id)
      expect(ix.approving).toBeNull()
      if (at === 'partStaged') {
        // nothing listed yet: the update ran again from the start
        expect(again.ok, JSON.stringify(again)).toBe(true)
      }
      expect(ix.approved?.id).not.toBe(approvalId)
      expect(ix.approved?.fileHash).toBe(hash)
      expect(ix.earlier).toMatchObject([{ id: approvalId, snapshot: true }])
      expect(snapshots(p2)).toEqual([snapshotName(approvalId, ix.approved!.id)])
      expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(EDITED)
    })
  }

  it('the file changed again before 3.2: the update is cleared, its version kept, its provisional snapshot removed', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    writeFileSync(p.fileOf(p.A), EDITED)
    p.w.crash.at = 'afterSnapshot'
    await update(p, approvalId).catch(() => undefined)
    expect(snapshots(p)).toHaveLength(1)
    writeFileSync(p.fileOf(p.A), 'A third text.\n')
    const w2 = wire(p.base)
    await w2.novel.openProject(p.folder)
    const p2 = { ...p, w: w2 }
    // a refused call settles too
    await update(p2, approvalId, 'nope')
    const ix = indexOf(p2, p.A.id)
    expect(ix).toMatchObject({ approving: null, step: 'approved', approved: { id: approvalId } })
    expect(ix.versions).toHaveLength(2)
    expect(snapshots(p2)).toEqual([])
    expect(record(p2).approvalId).toBe(approvalId)
    // a second Update copies the record as it is now, under its own name
    const r = await update(p2, approvalId)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix2 = indexOf(p2, p.A.id)
    expect(snapshots(p2)).toEqual([snapshotName(approvalId, ix2.approved!.id)])
  })

  it('two screens: the second Update is stale and nothing is lost', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    writeFileSync(p.fileOf(p.A), EDITED)
    const [a, b] = await Promise.all([update(p, approvalId), update(p, approvalId, p.hashOf(p.A), 'phone:p1')])
    expect([a.ok, b.ok].sort()).toEqual([false, true])
    const ix = indexOf(p, p.A.id)
    expect(ix.versions).toHaveLength(2)
    expect(ix.earlier).toHaveLength(1)
  })

  it('size refusal: live carried items over the limit refuse the approval and write nothing', async () => {
    const p = await project()
    const { approvalId } = await approvedScene(p)
    const many: GuidedContinuityItem[] = Array.from({ length: 601 }, (_, i) => ({ ...savedSummary(p, approvalId), id: `k-${String(i).padStart(10, '0')}` }))
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...rec, items: many })
    })
    const view = await p.w.call<{ continuity: GuidedContinuityRecord | null; damagedParts: string[] }>('guided:scene', p.folder, p.A.id)
    expect(view.damagedParts).toEqual([])
    expect(view.continuity?.items).toHaveLength(601)
    writeFileSync(p.fileOf(p.A), EDITED)
    const ixBefore = rawIndex(p)
    const recBefore = readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')
    const r = await update(p, approvalId)
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'size' })
    expect(rawIndex(p)).toBe(ixBefore)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')).toBe(recBefore)
    expect(snapshots(p)).toEqual([])
  })
})

describe('pruning and the size refusal of Approve after Reopen', () => {
  it('keeps at most 10 published snapshots: the oldest earlier entry loses its snapshot (index first, then the file)', async () => {
    const p = await project()
    await approvedScene(p)
    for (let i = 0; i < 11; i++) {
      writeFileSync(p.fileOf(p.A), `Take ${i}.\n`)
      const r = await update(p, indexOf(p, p.A.id).approved!.id)
      expect(r.ok, JSON.stringify(r)).toBe(true)
    }
    const ix = indexOf(p, p.A.id)
    expect(ix.earlier).toHaveLength(11)
    expect(ix.earlier!.map((e) => e.snapshot)).toEqual([false, ...Array(10).fill(true)])
    expect(snapshots(p)).toHaveLength(10)
    expect(snapshots(p)).not.toContain(snapshotName(ix.earlier![0].id, ix.earlier![0].supersededBy))
  })

  it('a crash after the pruning index write leaves an unnamed file, removed by the next call', async () => {
    const p = await project()
    await approvedScene(p)
    for (let i = 0; i < 10; i++) {
      writeFileSync(p.fileOf(p.A), `Take ${i}.\n`)
      expect((await update(p, indexOf(p, p.A.id).approved!.id)).ok).toBe(true)
    }
    writeFileSync(p.fileOf(p.A), 'Take 10.\n')
    p.w.crash.at = 'pruneIndexed'
    await update(p, indexOf(p, p.A.id).approved!.id).catch(() => undefined)
    p.w.crash.at = null
    expect(snapshots(p)).toHaveLength(11)
    const ix = indexOf(p, p.A.id)
    expect(ix.earlier![0].snapshot).toBe(false)
    // any changing call removes the file no index names
    await reopen(p, 'a-zzzzzzzzzz')
    expect(snapshots(p)).toHaveLength(10)
  })

  it('Approve after Reopen is refused past the size limit with nothing written; after items are undone it goes through', async () => {
    const p = await project()
    const { approvalId, v } = await approvedScene(p)
    const many: GuidedContinuityItem[] = Array.from({ length: 601 }, (_, i) => ({ ...savedSummary(p, approvalId), id: `k-${String(i).padStart(10, '0')}` }))
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...rec, items: many })
    })
    expect((await reopen(p, approvalId)).ok).toBe(true)
    const ixBefore = rawIndex(p)
    const r = await approve(p, v)
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'size' })
    expect(rawIndex(p)).toBe(ixBefore)
    expect(snapshots(p)).toEqual([])
    // two undone items: 599 live, under the limit
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...rec, items: rec.items.map((i, n) => (n < 2 ? { ...i, status: 'undone' as const } : i)) })
    })
    const ok = await approve(p, v)
    expect(ok.ok, JSON.stringify(ok)).toBe(true)
    expect(record(p).items).toHaveLength(599)
  })
})
