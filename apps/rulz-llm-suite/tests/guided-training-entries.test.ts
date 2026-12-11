// S4 engine phase 1: the approval's recording decision (docs/guided-writing-design.md 12.4, 12.8) with a fake enabled
// GuidedRecorder: `record` in the intent, write 1b, the format rule, the not-recorded branch, the pending settle and
// the try before a supersede. The shipped recorder is not enabled: S3's path, byte for byte.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import type { GuidedSceneIndex } from '../src/shared/guidedScene'
import { GUIDED_RECORD_FAILED_WARNING, type GuidedRecorder, type GuidedRecordTry, type GuidedTrainingFile } from '../src/main/guided/trainingEntries'
import { cleanDirs, indexOf, project, seedReview, wire, type Project } from './helpers/guidedScene'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'

/** A fake enabled recorder answering from a list (last answer repeats); records every call. */
function fakeRecorder(answers: GuidedRecordTry[] = ['done']): GuidedRecorder & { calls: string[] } {
  const calls: string[] = []
  return {
    enabled: true,
    calls,
    writeApproval: async ({ approvalId }) => {
      calls.push(approvalId)
      return answers[Math.min(calls.length - 1, answers.length - 1)]
    }
  }
}

const trainingPath = (p: Project): string => join(p.sceneDir(p.A.id), 'training.json')
const training = (p: Project): GuidedTrainingFile => JSON.parse(readFileSync(trainingPath(p), 'utf8'))
const rawIndex = (p: Project): string => readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')
const approve = (p: Project, v: { versionId: string; textHash: string }): Promise<GuidedSceneResult> =>
  p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })

describe('the not-enabled recorder (phase 1 shipping state)', () => {
  it('writes no record and no entry; the intent is S3 format 1', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    p.w.crash.at = 'afterApproving'
    await approve(p, v).catch(() => undefined)
    const ix = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    expect(ix.format).toBe(1)
    expect(Object.keys(ix.approving!).sort()).toEqual(['approvalId', 'at', 'baseHash', 'textHash', 'versionId'])
    p.w.crash.at = null
    expect((await approve(p, v)).ok).toBe(true)
    expect(indexOf(p, p.A.id)).toMatchObject({ format: 1, step: 'approved', approving: null })
    expect(existsSync(trainingPath(p))).toBe(false)
  })
})

describe('Recording on, with an enabled recorder', () => {
  it('puts `record` in the intent (format 2), writes 1b, marks the approval (format 1 again) and hands the entry to the recorder', async () => {
    const rec = fakeRecorder(['done'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    p.w.crash.at = 'afterApproving'
    await approve(p, v).catch(() => undefined)
    const mid = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    expect(mid.format).toBe(2)
    expect(mid.approving?.record?.choiceId).toMatch(/^[0-9a-f]{16}$/)
    p.w.crash.at = null
    const r = await approve(p, v)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ format: 1, step: 'approved', approving: null })
    const t = training(p)
    // the crashed intent (before the manuscript) was cleared, so this approval has its own choiceId
    expect(Object.keys(t.approvals)).toEqual([ix.approved!.id])
    expect(t.approvals[ix.approved!.id]).toMatchObject({ versionId: v.versionId, state: 'done', tries: 0 })
    expect(rec.calls).toEqual([ix.approved!.id])
  })

  it('Recording off: no record, no entry, even with the recorder enabled', async () => {
    const rec = fakeRecorder()
    const p = await project({ recorder: rec })
    await p.w.novel.projectPatch(p.folder, { recording: false } as never)
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await approve(p, v)).ok).toBe(true)
    expect(indexOf(p, p.A.id).format).toBe(1)
    expect(existsSync(trainingPath(p))).toBe(false)
    expect(rec.calls).toEqual([])
  })

  for (const at of ['afterManuscript', 'afterRecord', 'after1b'] as const) {
    it(`a first approval crashing at ${at}: the replay does 1b before 3.2, and the entry is tried`, async () => {
      const rec = fakeRecorder(['done'])
      const p = await project({ recorder: rec })
      const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
      p.w.crash.at = at
      await approve(p, v).catch(() => undefined)
      expect((JSON.parse(rawIndex(p)) as GuidedSceneIndex).format).toBe(2)
      const w2 = wire(p.base, { recorder: rec })
      await w2.novel.openProject(p.folder)
      const p2 = { ...p, w: w2 }
      expect((await approve(p2, v)).ok).toBe(true)
      const ix = indexOf(p2, p.A.id)
      expect(ix).toMatchObject({ format: 1, step: 'approved', approving: null })
      expect(training(p2).approvals[ix.approved!.id]).toMatchObject({ state: 'done' })
    })
  }

  it('a crash after the index marked the approval: the pending entry goes to the recorder on the next call', async () => {
    const rec = fakeRecorder(['done'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    p.w.crash.at = 'afterApproved'
    await approve(p, v).catch(() => undefined)
    const id = indexOf(p, p.A.id).approved!.id
    expect(training(p).approvals[id].state).toBe('pending')
    expect(rec.calls).toEqual([])
    p.w.crash.at = null
    // any changing call: Approve again is a no-op, and the recordings settle before its step
    await approve(p, v)
    expect(rec.calls).toEqual([id])
    expect(training(p).approvals[id].state).toBe('done')
  })

  it('a retryable failure stays pending; Reopen tries it once more and marks it failed', async () => {
    const rec = fakeRecorder(['retry'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    const r = await approve(p, v)
    expect(r.ok).toBe(true)
    if (r.ok) expect(r.warnings).not.toContain(GUIDED_RECORD_FAILED_WARNING)
    const id = indexOf(p, p.A.id).approved!.id
    expect(training(p).approvals[id]).toMatchObject({ state: 'pending', tries: 1 })
    const re = await p.w.call('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(re.ok, JSON.stringify(re)).toBe(true)
    expect(training(p).approvals[id]).toMatchObject({ state: 'failed', tries: 2 })
    expect(rec.calls).toEqual([id, id])
  })

  it('1b cannot write (a damaged training.json): the approval completes without the entry, with the warning', async () => {
    const rec = fakeRecorder()
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    writeFileSync(trainingPath(p), '{ broken')
    const r = await approve(p, v)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (!r.ok) return
    expect(r.warnings, JSON.stringify(r.warnings)).toContain('This approval was not recorded for training: training.json is not valid JSON.')
    expect(indexOf(p, p.A.id)).toMatchObject({ format: 1, step: 'approved', approving: null })
    expect(readFileSync(trainingPath(p), 'utf8')).toBe('{ broken')
    expect(rec.calls).toEqual([])
  })

  it('an entry of a cleared intent is dropped', async () => {
    const rec = fakeRecorder(['done'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    p.w.crash.at = 'after1b'
    await approve(p, v).catch(() => undefined)
    const mid = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    const aid = mid.approving!.approvalId
    // Pretend the intent was cleared but its entry was left (a crash inside clearIntent): drop approving by hand.
    writeFileSync(join(p.sceneDir(p.A.id), 'index.json'), JSON.stringify({ ...mid, format: 1, approving: null, step: 'review', approved: null }, null, 2) + '\n')
    // the manuscript was written; put the old text back so nothing else settles
    expect(training(p).approvals[aid]).toBeDefined()
    p.w.crash.at = null
    await p.w.call('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId })
    expect(training(p).approvals[aid]).toBeUndefined()
    expect(rec.calls).toEqual([])
  })
})

describe('recording and a supersede', () => {
  it('Update continuity tries a pending entry once before its own step 1 and marks it failed', async () => {
    const rec = fakeRecorder(['retry', 'retry', 'done'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await approve(p, v)).ok).toBe(true)
    const id = indexOf(p, p.A.id).approved!.id
    expect(training(p).approvals[id]).toMatchObject({ state: 'pending', tries: 1 })
    writeFileSync(p.fileOf(p.A), 'Edited.\n')
    const r = await p.w.call('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const t = training(p)
    expect(t.approvals[id]).toMatchObject({ state: 'failed', tries: 2 })
    const nid = indexOf(p, p.A.id).approved!.id
    expect(t.approvals[nid]).toMatchObject({ state: 'done' })
    expect(rec.calls).toEqual([id, id, nid])
  })

  it('Approve after Reopen crashing after 1b: the replay keeps the entry and finishes the approval', async () => {
    const rec = fakeRecorder(['done'])
    const p = await project({ recorder: rec })
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await approve(p, v)).ok).toBe(true)
    const first = indexOf(p, p.A.id).approved!.id
    expect((await p.w.call('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: first, fileHash: p.hashOf(p.A) })).ok).toBe(true)
    p.w.crash.at = 'after1b'
    await approve(p, v).catch(() => undefined)
    const mid = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    const aid = mid.approving!.approvalId
    expect(training(p).approvals[aid]).toMatchObject({ state: 'pending' })
    const w2 = wire(p.base, { recorder: rec })
    await w2.novel.openProject(p.folder)
    const p2 = { ...p, w: w2 }
    expect((await approve(p2, v)).ok).toBe(true)
    const ix = indexOf(p2, p.A.id)
    expect(ix).toMatchObject({ format: 2, step: 'approved', approving: null, approved: { id: aid }, earlier: [{ id: first, supersededBy: aid, snapshot: true }] })
    expect(training(p2).approvals[aid]).toMatchObject({ state: 'done' })
  })
})
