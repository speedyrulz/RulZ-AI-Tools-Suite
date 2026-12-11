// S4 engine phase 1: the continuity rerun (docs/guided-writing-design.md 12.5) against the real NovelStore: carried
// items, a new summary replacing the carried one, stateEdit in place (same fact id) with its Undo, the store's
// compare-and-set and repeat refusals, the request shown as if the earlier run had not happened, a published
// snapshot never rewritten, and a third approval.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_FACT_OUTSIDE_REASON, GUIDED_SUMMARY_OUTSIDE_REASON, type GuidedContinuityItem, type GuidedContinuityRecord, type GuidedSceneIndex } from '../src/shared/guidedScene'
import { findScene } from '../src/shared/novelOutline'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, seedVersion, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)

const recordOf = (p: JobsProject): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
const indexOf = (p: JobsProject): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')) as GuidedSceneIndex
const summary = (s: string): string => json({ summary: s })
const noEntities = json({ newEntities: [] })
const loc = (value: string): string => json({ changes: [{ op: 'add', entity: 'Mara', kind: 'location', value, about: null }] })
const item = (rec: GuidedContinuityRecord, pred: (i: GuidedContinuityItem) => boolean): GuidedContinuityItem => {
  const hit = rec.items.find(pred)
  if (!hit) throw new Error(`no such item in ${JSON.stringify(rec.items.map((i) => [i.kind, i.status]))}`)
  return hit
}
const undo = (p: JobsProject, rec: GuidedContinuityRecord, it: GuidedContinuityItem): Promise<GuidedSceneResult> =>
  p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: it.id, itemRev: it.rev })

/** Run 1: A approved; summary "First.", Mara at sea. */
async function firstRun(p: JobsProject): Promise<GuidedContinuityRecord> {
  const v = await seedVersion(p, p.A.id, 'Mara rowed out at dawn.\n')
  const j = jobOf(await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash }))
  expect((await jobEnd(p.w, j.id)).status).toBe('done')
  const rec = recordOf(p)
  expect(rec.status).toBe('saved')
  return rec
}

/** Update continuity after an Editor edit; waits for the rerun job. */
async function rerun(p: JobsProject, text: string): Promise<GuidedContinuityRecord> {
  writeFileSync(p.fileOf(p.A), text)
  const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: indexOf(p).approved!.id, fileHash: p.hashOf(p.A) })
  const end = await jobEnd(p.w, jobOf(r).id)
  expect(end.status, JSON.stringify(end)).toBe('done')
  return recordOf(p)
}

const facts = async (p: JobsProject) => (await p.w.novel.projectState(p.folder)).state?.facts ?? []
const sceneSummary = async (p: JobsProject) => findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary

describe('the continuity rerun (12.5)', () => {
  it('replaces the carried summary and edits the fact in place; Undo of each brings back the earlier value and revives the carried item', async () => {
    const p = await jobsProject([summary('First.'), noEntities, loc('at sea'), summary('Second.'), noEntities, loc('on the rocks')])
    const r1 = await firstRun(p)
    const factId = (await facts(p))[0].id
    const rec = await rerun(p, 'Mara reached the rocks.\n')
    expect(rec).toMatchObject({ mode: 'rerun', previous: { approvalId: r1.approvalId }, status: 'saved' })
    const oldSum = item(rec, (i) => i.kind === 'summary' && i.carriedFrom === r1.approvalId)
    const newSum = item(rec, (i) => i.kind === 'summary' && !i.carriedFrom)
    expect(oldSum).toMatchObject({ status: 'replaced', replacedFrom: 'saved' })
    expect(newSum).toMatchObject({ status: 'saved', replaces: oldSum.id })
    const oldFact = item(rec, (i) => i.kind === 'stateAdd')
    const edit = item(rec, (i) => i.kind === 'stateEdit')
    expect(oldFact).toMatchObject({ status: 'replaced', carriedFrom: r1.approvalId })
    expect(edit).toMatchObject({ status: 'saved', replaces: oldFact.id, target: { kind: 'fact', factId } })
    // the fact was edited in place: same id, new value; one fact only
    expect((await facts(p)).map((f) => [f.id, f.value])).toEqual([[factId, 'on the rocks']])
    expect(await sceneSummary(p)).toBe('Second.')
    // the state request listed the facts as if run 1 had not happened: no "at sea" line
    const stateReq = JSON.stringify(p.w.script.requests[5].messages)
    expect(stateReq).not.toContain('at sea')
    // Undo of the stateEdit: back to "at sea", the carried stateAdd saved again
    const u1 = await undo(p, rec, edit)
    expect(u1.ok, JSON.stringify(u1)).toBe(true)
    expect((await facts(p)).map((f) => [f.id, f.value])).toEqual([[factId, 'at sea']])
    let now = recordOf(p)
    expect(item(now, (i) => i.id === edit.id).status).toBe('undone')
    expect(item(now, (i) => i.id === oldFact.id)).toMatchObject({ status: 'saved' })
    // Undo of the new summary: "First." again, the carried summary saved again
    const u2 = await undo(p, now, item(now, (i) => i.id === newSum.id))
    expect(u2.ok, JSON.stringify(u2)).toBe(true)
    expect(await sceneSummary(p)).toBe('First.')
    now = recordOf(p)
    expect(item(now, (i) => i.id === oldSum.id).status).toBe('saved')
  })

  it('the same value again keeps the carried fact (no item); an unmentioned fact is kept', async () => {
    const p = await jobsProject([summary('First.'), noEntities, loc('at sea'), summary('Second.'), noEntities, json({ changes: [] })])
    await firstRun(p)
    const rec = await rerun(p, 'Mara rowed on.\n')
    expect(rec.items.filter((i) => i.kind === 'stateEdit')).toHaveLength(0)
    expect(item(rec, (i) => i.kind === 'stateAdd').status).toBe('saved')
    expect((await facts(p)).map((f) => f.value)).toEqual(['at sea'])
  })

  it('a fact changed outside guided writing is kept (skipped with the reason), never overwritten', async () => {
    const p = await jobsProject([summary('First.'), noEntities, loc('at sea'), summary('Second.'), noEntities, loc('on the rocks')])
    await firstRun(p)
    const f = (await facts(p))[0]
    await p.w.novel.statePatch(p.folder, [{ op: 'edit', factId: f.id, changes: { value: 'in the harbour' } }])
    const rec = await rerun(p, 'Mara reached the rocks.\n')
    const edit = item(rec, (i) => i.kind === 'stateEdit')
    expect(edit).toMatchObject({ status: 'skipped', reason: GUIDED_FACT_OUTSIDE_REASON })
    expect((await facts(p)).map((x) => x.value)).toEqual(['in the harbour'])
    expect(item(rec, (i) => i.kind === 'stateAdd').status).toBe('saved')
  })

  it('a summary changed outside guided writing is kept (skipped)', async () => {
    const p = await jobsProject([summary('First.'), noEntities, json({ changes: [] }), summary('Second.'), noEntities, json({ changes: [] })])
    await firstRun(p)
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'My own summary.' }])
    const rec = await rerun(p, 'Mara rowed on.\n')
    const s = item(rec, (i) => i.kind === 'summary' && !i.carriedFrom)
    expect(s).toMatchObject({ status: 'skipped', reason: GUIDED_SUMMARY_OUTSIDE_REASON })
    expect(await sceneSummary(p)).toBe('My own summary.')
  })

  it('a published snapshot is never rewritten, and a third approval chains by value', async () => {
    const p = await jobsProject([
      summary('First.'), noEntities, loc('at sea'),
      summary('Second.'), noEntities, loc('on the rocks'),
      summary('Third.'), noEntities, loc('ashore')
    ])
    const r1 = await firstRun(p)
    await rerun(p, 'Mara reached the rocks.\n')
    const dir = join(p.sceneDir(p.A.id), 'continuity-old')
    const [snap1] = readdirSync(dir)
    const bytes1 = readFileSync(join(dir, snap1), 'utf8')
    const rec3 = await rerun(p, 'Mara went ashore.\n')
    expect(readFileSync(join(dir, snap1), 'utf8')).toBe(bytes1)
    expect(readdirSync(dir)).toHaveLength(2)
    expect(indexOf(p).earlier).toHaveLength(2)
    expect((await facts(p)).map((f) => f.value)).toEqual(['ashore'])
    // run 1's stateAdd is still replaced (carried from run 1), the run 2 edit replaced by the run 3 edit
    expect(item(rec3, (i) => i.kind === 'stateAdd')).toMatchObject({ status: 'replaced', carriedFrom: r1.approvalId })
    const edits = rec3.items.filter((i) => i.kind === 'stateEdit')
    expect(edits.map((i) => i.status).sort()).toEqual(['replaced', 'saved'])
    const live = edits.find((i) => i.status === 'saved')!
    // Undo of run 3's edit goes back to run 2's value, not run 1's
    expect((await undo(p, rec3, live)).ok).toBe(true)
    expect((await facts(p)).map((f) => f.value)).toEqual(['on the rocks'])
    expect(item(recordOf(p), (i) => i.kind === 'stateAdd').status).toBe('replaced')
  })
})

describe('the old record settles before a supersede (12.4)', () => {
  it('an open Undo of a replacing item is settled first, and its close revives the item it replaced', async () => {
    const p = await jobsProject([summary('First.'), noEntities, loc('at sea'), summary('Second.'), noEntities, loc('on the rocks')])
    await firstRun(p)
    const rec = await rerun(p, 'Mara reached the rocks.\n')
    const edit = item(rec, (i) => i.kind === 'stateEdit')
    const oldFact = item(rec, (i) => i.kind === 'stateAdd')
    const factId = (edit.target as { factId: string }).factId
    // An Undo that wrote down its op and ran its store write, then the app stopped before closing it.
    await p.w.novel.statePatch(p.folder, [{ op: 'edit', factId, changes: { value: 'at sea' } }])
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      const pending = { op: 'undo' as const, rev: edit.rev, target: edit.target, expectBefore: edit.after, expectAfter: edit.before, requested: null, trashId: null, at: tx.now() }
      await tx.writeContinuity({ ...r, items: r.items.map((i) => (i.id === edit.id ? { ...i, pending } : i)) })
    })
    const re = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, fileHash: p.hashOf(p.A) })
    expect(re.ok, JSON.stringify(re)).toBe(true)
    const now = recordOf(p)
    expect(item(now, (i) => i.id === edit.id)).toMatchObject({ status: 'undone', pending: null })
    expect(item(now, (i) => i.id === oldFact.id).status).toBe('saved')
    expect(indexOf(p).reopened?.approval.id).toBe(rec.approvalId)
  })

  it('a record left running by a crash (no live job) is reconciled and ended (runId null, nothing applied) before the Reopen', async () => {
    const p = await jobsProject([summary('First.'), noEntities, loc('at sea')])
    const r1 = await firstRun(p)
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...r, status: 'running', runId: 'run-crashed' })
    })
    const re = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: r1.approvalId, fileHash: p.hashOf(p.A) })
    expect(re.ok, JSON.stringify(re)).toBe(true)
    expect(recordOf(p).status).not.toBe('running')
    expect(recordOf(p).runId).toBeNull()
    expect(indexOf(p).reopened?.approval.id).toBe(r1.approvalId)
  })
})
