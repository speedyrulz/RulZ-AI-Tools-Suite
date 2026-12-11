// S4 engine phase 1, more 12.11 cases (docs/guided-writing-design.md 12.4, 12.5, 12.8): the store's repeat rule on a
// stateEdit, the Undo and Edit op shapes of a stateEdit, a carried entry's Undo, the chapter summary of a middle scene
// in a finished chapter, a full record rerun under the size guard, Approve after Reopen's own supersede try, 1b with a
// failing write, and Recording switched on later.
import { readFileSync, statSync, writeFileSync, existsSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { guidedTextHash, newGuidedId, newSceneIndex, GUIDED_SCENE_LIMITS, type GuidedContinuityItem, type GuidedSceneIndex, type GuidedVersionMeta } from '../src/shared/guidedScene'
import type { StateOp } from '../src/shared/novel'
import { findScene } from '../src/shared/novelOutline'
import { wordCount } from '../src/shared/novelText'
import type { GuidedRecordTry, GuidedTrainingFile } from '../src/main/guided/trainingEntries'
import { cleanDirs } from './helpers/guidedScene'
import { ended, indexOf, recordOf, restart, s4Project, type Answers, type S4Project } from './helpers/s4Harness'

afterEach(cleanDirs)

const loc = (value: string, entity = 'Mara') => ({ op: 'add', entity, kind: 'location', value, about: null })
/** Fact i of a full record: 100 distinct keys over the 60 people of run 1 (location, then condition). */
const fact = (i: number, value: string) => ({ op: 'add', entity: `Person ${i % 60} One`, kind: i < 60 ? 'location' : 'condition', value, about: null })

async function seed(p: S4Project, sceneId: string, text: string): Promise<{ versionId: string; textHash: string }> {
  const versionId = newGuidedId('v')
  const textHash = guidedTextHash(text)
  const scene = (await p.w.novel.projectState(p.folder)).outline.chapters.flatMap((c) => c.scenes).find((s) => s.id === sceneId)!
  const fileBase = p.hashOf(scene)
  await p.w.store.scene(p.folder, sceneId, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, text)
    const meta: GuidedVersionMeta = { id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: wordCount(text), textHash, beats: null }
    await tx.writeIndex({ ...newSceneIndex(sceneId, 'review', now), versions: [meta], activeVersion: versionId, fileBase })
  })
  return { versionId, textHash }
}

async function approveScene(p: S4Project, sceneId: string, text: string, ms = 20_000): Promise<string> {
  const v = await seed(p, sceneId, text)
  const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId, versionId: v.versionId, textHash: v.textHash, force: false })
  if (!r.ok) throw new Error(JSON.stringify(r))
  if (r.job) expect((await ended(p.w, r.job.id, ms)).status).toBe('done')
  return indexOf(p, sceneId).approved!.id
}

async function update(p: S4Project, text: string, ms = 20_000): Promise<GuidedSceneResult> {
  writeFileSync(p.fileOf(p.A), text)
  const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: indexOf(p, p.A.id).approved!.id, fileHash: p.hashOf(p.A) })
  if (r.ok && r.job) await ended(p.w, r.job.id, ms)
  return r
}

const facts = async (p: S4Project) => (await p.w.novel.projectState(p.folder)).state?.facts ?? []
const statePatches = (p: S4Project, from: number): StateOp[][] => p.w.killer.log.slice(from).filter((c) => c.name === 'statePatch').map((c) => c.args[1] as StateOp[])
const item = (items: GuidedContinuityItem[], pred: (i: GuidedContinuityItem) => boolean): GuidedContinuityItem => {
  const hit = items.find(pred)
  if (!hit) throw new Error(`no such item: ${JSON.stringify(items.map((i) => [i.kind, i.status, i.reason]))}`)
  return hit
}

describe('stateEdit against the real Writing store', () => {
  it('the apply op is { op: edit, factId, changes: { value, about }, expect } with no id anywhere', async () => {
    const a: Answers = { summary: 'First.', entities: [], changes: [loc('at sea')] }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Mara rowed out.\n')
    const factId = (await facts(p))[0].id
    a.changes = [loc('on the rocks')]
    const n0 = p.w.killer.log.length
    expect((await update(p, 'Mara reached the rocks.\n')).ok).toBe(true)
    const edits = statePatches(p, n0).flat().filter((o) => o.op === 'edit')
    expect(edits).toHaveLength(1)
    const op = edits[0] as Extract<StateOp, { op: 'edit' }>
    expect(op.factId).toBe(factId)
    expect(Object.keys(op.changes).sort()).toEqual(['about', 'value'])
    expect(op.changes).toEqual({ value: 'on the rocks', about: null })
    expect(op.expect).toBeDefined()
    expect('id' in (op.expect as object)).toBe(false)
    expect((op.expect as { value: string }).value).toBe('at sea')
  })

  it('a stateEdit repeating another recorded fact of that key is refused by the store: skipped with its sentence, the carried item still live', async () => {
    const a: Answers = { summary: 'First.', entities: [], changes: [loc('at sea')] }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Mara rowed out.\n')
    // another fact of the same key, recorded outside guided writing
    const st = await p.w.novel.projectState(p.folder)
    // same `from` as the carried fact: the store's sameFact compares entity, kind, value, about and from
    const base = (await facts(p))[0]
    const added = await p.w.novel.statePatch(p.folder, [{ op: 'add', fact: { ...base, id: 'foutsid', value: 'on the rocks' } }])
    expect(JSON.stringify(added)).not.toContain('rejected":[{')
    expect((await facts(p)).map((f) => f.value).sort()).toEqual(['at sea', 'on the rocks'])
    void st
    a.changes = [loc('on the rocks')]
    expect((await update(p, 'Mara reached the rocks.\n')).ok).toBe(true)
    const rec = recordOf(p, p.A.id)
    const edit = item(rec.items, (i) => i.kind === 'stateEdit')
    expect(edit.status, JSON.stringify({ edit, facts: await facts(p) })).toBe('skipped')
    expect(edit.reason).toBe('That would repeat a fact that is already recorded.')
    expect(item(rec.items, (i) => i.kind === 'stateAdd').status).toBe('saved')
    expect((await facts(p)).map((f) => f.value).sort()).toEqual(['at sea', 'on the rocks'])
  })

  it('its Undo and Edit ops have the same shape, and both are refused when the fact no longer holds `after`', async () => {
    const a: Answers = { summary: 'First.', entities: [], changes: [loc('at sea')] }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Mara rowed out.\n')
    const factId = (await facts(p))[0].id
    a.changes = [loc('on the rocks')]
    await update(p, 'Mara reached the rocks.\n')
    let rec = recordOf(p, p.A.id)
    let edit = item(rec.items, (i) => i.kind === 'stateEdit')
    // Edit: the author's value
    let n0 = p.w.killer.log.length
    const e = await p.w.call<GuidedSceneResult>('guided:editItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: edit.id, itemRev: edit.rev, value: { kind: 'fact', value: 'on the beach' } })
    expect(e.ok, JSON.stringify(e)).toBe(true)
    const editOp = statePatches(p, n0).flat()[0] as Extract<StateOp, { op: 'edit' }>
    expect(editOp).toMatchObject({ op: 'edit', factId })
    expect('id' in (editOp.changes as object)).toBe(false)
    expect('id' in ((editOp.expect ?? {}) as object)).toBe(false)
    expect((await facts(p))[0].value).toBe('on the beach')
    // Undo: back to run 1's value, compare-and-set on the edited value
    rec = recordOf(p, p.A.id)
    edit = item(rec.items, (i) => i.id === edit.id)
    n0 = p.w.killer.log.length
    const u = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: edit.id, itemRev: edit.rev })
    expect(u.ok, JSON.stringify(u)).toBe(true)
    const undoOp = statePatches(p, n0).flat()[0] as Extract<StateOp, { op: 'edit' }>
    expect(undoOp).toMatchObject({ op: 'edit', factId, changes: { value: 'at sea', about: null } })
    expect('id' in ((undoOp.expect ?? {}) as object)).toBe(false)
    expect((undoOp.expect as { value: string }).value).toBe('on the beach')
    expect((await facts(p))[0].value).toBe('at sea')

    // A second project: the fact changed outside before the Undo / Edit: both refused, nothing written
    const b: Answers = { summary: 'First.', entities: [], changes: [loc('at sea')] }
    const q = await s4Project(b)
    await approveScene(q, q.A.id, 'Mara rowed out.\n')
    const qFact = (await facts(q))[0].id
    b.changes = [loc('on the rocks')]
    await update(q, 'Mara reached the rocks.\n')
    await q.w.novel.statePatch(q.folder, [{ op: 'edit', factId: qFact, changes: { value: 'in the harbour' } }])
    const qr = recordOf(q, q.A.id)
    const qe = item(qr.items, (i) => i.kind === 'stateEdit')
    const ru = await q.w.call<GuidedSceneResult>('guided:undoItem', { folder: q.folder, sceneId: q.A.id, approvalId: qr.approvalId, itemId: qe.id, itemRev: qe.rev })
    expect(ru.ok).toBe(false)
    const qr2 = recordOf(q, q.A.id)
    const qe2 = item(qr2.items, (i) => i.id === qe.id)
    const re = await q.w.call<GuidedSceneResult>('guided:editItem', { folder: q.folder, sceneId: q.A.id, approvalId: qr2.approvalId, itemId: qe2.id, itemRev: qe2.rev, value: { kind: 'fact', value: 'ashore' } })
    expect(re.ok).toBe(false)
    expect((await facts(q))[0].value).toBe('in the harbour')
  })
})

describe('carried entries and the chapter summary', () => {
  it('a carried entry stays (never removed by the rerun) and its Undo removes it by the entry proof', async () => {
    const a: Answers = { summary: 'First.', entities: [{ name: 'Oskar' }], changes: [] }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Mara rowed out. Oskar waited.\n')
    const entryId = (recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')!.target as { entryId: string }).entryId
    a.entities = []
    a.summary = 'Second.'
    await update(p, 'Mara rowed out alone.\n')
    const rec = recordOf(p, p.A.id)
    const carried = item(rec.items, (i) => i.kind === 'entry')
    expect(carried).toMatchObject({ status: 'saved', carriedFrom: expect.any(String) })
    expect(existsSync(join(p.folder, 'bible', `${entryId}.md`))).toBe(true)
    const u = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: carried.id, itemRev: carried.rev })
    expect(u.ok, JSON.stringify(u)).toBe(true)
    expect(existsSync(join(p.folder, 'bible', `${entryId}.md`))).toBe(false)
    expect(item(recordOf(p, p.A.id).items, (i) => i.id === carried.id).status).toBe('undone')
  })

  it('a middle scene of a finished chapter rewrites the chapter summary on its rerun, replacing the carried one', async () => {
    // A (middle) approved first, then B (the chapter's last) writes the chapter summary in its own record.
    const a: Answers = { summary: 'Chapter one, first.', entities: [], changes: [] }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Mara rowed out.\n')
    writeFileSync(p.fileOf(p.B), 'B.\n')
    await approveScene(p, p.B.id, 'Oskar waited at the light.\n')
    const chapterOf = async () => (await p.w.novel.projectState(p.folder)).outline.chapters[0].summary
    expect(recordOf(p, p.B.id).steps.chapter).toBe('done')
    expect(await chapterOf()).toBe('Chapter one, first.')
    expect(recordOf(p, p.A.id).steps.chapter).toBe('notNeeded')
    // A's rerun: every scene approved and unchanged, the chapter has a summary: it is written again.
    a.summary = 'Chapter one, second.'
    await update(p, 'Mara rowed out at noon.\n')
    const rec = recordOf(p, p.A.id)
    expect(rec.steps.chapter).toBe('done')
    expect(item(rec.items, (i) => i.kind === 'chapterSummary')).toMatchObject({ status: 'saved' })
    expect(await chapterOf()).toBe('Chapter one, second.')
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('Chapter one, second.')
  })

  it('a full record (the most entries and facts a run may save) reruns under the size guard', async () => {
    const desc = 'x'.repeat(GUIDED_SCENE_LIMITS.entryDescription - 10)
    const a: Answers = {
      summary: 'First.',
      entities: Array.from({ length: GUIDED_SCENE_LIMITS.newEntries }, (_, i) => ({ name: `Person ${i} One`, description: desc })),
      changes: Array.from({ length: GUIDED_SCENE_LIMITS.stateItems }, (_, i) => fact(i, `place ${i}`))
    }
    const p = await s4Project(a)
    await approveScene(p, p.A.id, 'Many people.\n', 160_000)
    const r1 = recordOf(p, p.A.id)
    expect(r1.status).toBe('saved')
    const count = (k: string, s: string) => r1.items.filter((i) => i.kind === k && i.status === s).length
    expect({ entry: count('entry', 'saved'), stateAdd: count('stateAdd', 'saved') }, JSON.stringify(r1.items.filter((i) => i.status !== 'saved').slice(0, 3))).toEqual({ entry: GUIDED_SCENE_LIMITS.newEntries, stateAdd: GUIDED_SCENE_LIMITS.stateItems })
    a.entities = Array.from({ length: GUIDED_SCENE_LIMITS.newEntries }, (_, i) => ({ name: `Person ${i} Two`, description: desc }))
    a.changes = Array.from({ length: GUIDED_SCENE_LIMITS.stateItems }, (_, i) => fact(i, `elsewhere ${i}`))
    a.summary = 'Second.'
    const r = await update(p, 'Many people, again.\n', 160_000)
    expect(r.ok, JSON.stringify(r).slice(0, 400)).toBe(true)
    const rec = recordOf(p, p.A.id)
    expect(rec.status, JSON.stringify(rec.failures).slice(0, 400)).toBe('saved')
    const size = statSync(join(p.sceneDir(p.A.id), 'continuity.json')).size
    expect(size).toBeLessThan(GUIDED_SCENE_LIMITS.continuityBytes)
    expect(rec.items.filter((i) => i.kind === 'stateEdit' && i.status === 'saved')).toHaveLength(GUIDED_SCENE_LIMITS.stateItems)
  }, 300_000)
})

describe('recording: the supersede try of Approve after Reopen, 1b failing, the switch turned on later', () => {
  const training = (p: S4Project): GuidedTrainingFile => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'training.json'), 'utf8'))
  const fake = (answers: GuidedRecordTry[]) => {
    const calls: string[] = []
    return { calls, enabled: true, writeApproval: async ({ approvalId }: { approvalId: string }) => (calls.push(approvalId), answers[Math.min(calls.length - 1, answers.length - 1)]) }
  }

  it('Approve after Reopen tries a pending entry of the reopened approval once before its step 1 and marks it failed', async () => {
    // 'retry' for the first approval always, 'done' for any later one
    let firstId = ''
    const calls: string[] = []
    const rec = { calls, enabled: true, writeApproval: async ({ approvalId }: { approvalId: string }): Promise<GuidedRecordTry> => (calls.push(approvalId), !firstId || approvalId === firstId ? 'retry' : 'done') }
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    const first = await approveScene(p, p.A.id, 'Mara rowed out.\n')
    firstId = first
    const afterApprove = calls.length
    expect((await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: first, fileHash: p.hashOf(p.A) })).ok).toBe(true)
    // each try of one pending entry happens once per settle: approve's step 6, then Reopen's supersede try
    expect({ afterApprove, afterReopen: calls.length }).toEqual({ afterApprove: 1, afterReopen: 2 })
    expect(training(p).approvals[first].state).toBe('failed')
    // a pending entry named by `reopened` (left by a stop after the Reopen's try was written down as pending again)
    const t = training(p)
    writeFileSync(join(p.sceneDir(p.A.id), 'training.json'), JSON.stringify({ ...t, approvals: { ...t.approvals, [first]: { ...t.approvals[first], state: 'pending', tries: 1 } } }, null, 2) + '\n')
    const calls0 = calls.length
    const v = indexOf(p, p.A.id).versions[0]
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.id, textHash: v.textHash, force: false })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (r.ok && r.job) await ended(p.w, r.job.id)
    expect(training(p).approvals[first], JSON.stringify({ calls, calls0, first, t: training(p).approvals })).toMatchObject({ state: 'failed', tries: 2 })
    expect(calls.slice(calls0).filter((id) => id === first)).toEqual([first])
  })

  it('1b with a failing write: the approval completes with the warning and no entry', async () => {
    const rec = fake(['done'])
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    p.w.killer.rule = (c) => (c.name === 'writeTraining' ? 'fail' : null)
    const v = await seed(p, p.A.id, 'Mara rowed out.\n')
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (!r.ok) return
    expect(r.warnings.some((w) => w.startsWith('This approval was not recorded for training: ') && w.endsWith('.'))).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ format: 1, approving: null })
    expect(existsSync(join(p.sceneDir(p.A.id), 'training.json'))).toBe(false)
    expect(rec.calls).toEqual([])
  })

  for (const at of ['afterRecord', 'after1b'] as const) {
    // Design 12.4 / 12.8 (line "A crash before 3.2 tries 1b once more"): the replay writes 1b again, so the entry
    // exists after the next start. (12.11's row "no entry exists" holds for a damaged training.json, tested in
    // guided-training-entries; for a write that failed only in the stopped app the two sentences disagree.)
    it(`1b with a failing write and a stop at ${at}: the next start tries 1b once more`, async () => {
      const rec = fake(['done'])
      const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
      p.w.killer.rule = (c) => (c.name === 'writeTraining' ? 'fail' : null)
      const v = await seed(p, p.A.id, 'Mara rowed out.\n')
      p.w.crash.at = at
      await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
      const p2 = await restart(p, { recorder: rec })
      const r = await p2.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
      expect(r.ok).toBe(true)
      const ix = indexOf(p2, p.A.id) as GuidedSceneIndex
      expect(ix).toMatchObject({ step: 'approved', approving: null })
      expect(ix.approving).toBeNull()
      expect(training(p2).approvals[ix.approved!.id]).toMatchObject({ state: 'done' })
      expect(rec.calls).toEqual([ix.approved!.id])
    })
  }

  it('Recording off at the approval, switched on later: that approval is never recorded; a later one is', async () => {
    const rec = fake(['done'])
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    await p.w.novel.projectPatch(p.folder, { recording: false } as never)
    const first = await approveScene(p, p.A.id, 'Mara rowed out.\n')
    await p.w.novel.projectPatch(p.folder, { recording: true } as never)
    // a changing call runs the settles; and a fresh start replays nothing for it
    await p.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    const p2 = await restart(p, { recorder: rec })
    await p2.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    expect(existsSync(join(p.sceneDir(p.A.id), 'training.json'))).toBe(false)
    // Update continuity now (Recording on): the new approval has an entry, the first one never
    writeFileSync(p.fileOf(p.A), 'Mara rowed out again.\n')
    const r = await p2.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: first, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (r.ok && r.job) await ended(p2.w, r.job.id)
    const t = training(p2)
    expect(t.approvals[first]).toBeUndefined()
    expect(t.approvals[indexOf(p2, p.A.id).approved!.id]).toMatchObject({ state: 'done' })
    expect(rec.calls).toEqual([indexOf(p2, p.A.id).approved!.id])
  })
})
