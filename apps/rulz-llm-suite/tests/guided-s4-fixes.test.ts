// S4 phase 1 review fixes (Codex, Sonnet): an unfinished old record refuses the supersede; Update continuity re-reads
// the file when it finishes; the pruning resumes after a stop; a scene gone answers `gone`; the supersede try's
// warning reaches the author; an Update stopped before its rename never finalizes a .part; one non-UTF-8 sentence;
// one recording try per action.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_SCENE_NOT_UTF8_MESSAGE, type GuidedContinuityRecord, type GuidedSceneIndex } from '../src/shared/guidedScene'
import { GUIDED_RECORD_FAILED_WARNING, type GuidedRecordTry } from '../src/main/guided/trainingEntries'
import { cleanDirs, indexOf, project, seedReview, wire, type Project } from './helpers/guidedScene'
import { sha256 } from '../src/main/novel/files'
import { ended, indexOf as s4IndexOf, recordOf, restart, s4Project, type S4Project } from './helpers/s4Harness'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'
const rawIndex = (p: { sceneDir: (id: string) => string; A: { id: string } }): string => readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')
const snapshots = (p: Project): string[] => {
  const d = join(p.sceneDir(p.A.id), 'continuity-old')
  return existsSync(d) ? readdirSync(d).filter((n) => n.endsWith('.json')) : []
}

async function approved(p: Project): Promise<string> {
  const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
  const r = await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
  expect(r.ok, JSON.stringify(r)).toBe(true)
  return indexOf(p, p.A.id).approved!.id
}

describe('1. a record left running by a crash (no live job) is reconciled and ends; the supersede goes on', () => {
  for (const action of ['reopen', 'updateContinuity'] as const) {
    it(`${action}: proceeds, and the old record is no longer running`, async () => {
      const p = await project()
      const id = await approved(p)
      await p.w.store.scene(p.folder, p.A.id, async (tx) => {
        const rec = (await tx.read()).continuity as GuidedContinuityRecord
        await tx.writeContinuity({ ...rec, status: 'running', runId: 'run-crashed' })
      })
      if (action === 'updateContinuity') writeFileSync(p.fileOf(p.A), 'Edited.\n')
      const r = await p.w.call<GuidedSceneResult>(`guided:${action}`, { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
      expect(r.ok, JSON.stringify(r)).toBe(true)
      if (action === 'reopen') {
        const rec = JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
        expect(rec).toMatchObject({ approvalId: id, runId: null })
        expect(rec.status).not.toBe('running')
      } else {
        expect(snapshots(p)).toHaveLength(1)
      }
    })
  }
})

describe('2. Update continuity re-reads the file in its finishing step', () => {
  it('the file changed after step 1: the update is cleared, its version kept, the call answers stale', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    // approve A (no continuity job needed for this case: the record just waits)
    const v = await (async () => {
      const versionId = 'v-0000000001'
      const { guidedTextHash, newSceneIndex } = await import('../src/shared/guidedScene')
      const textHash = guidedTextHash(TEXT)
      const fileBase = p.hashOf(p.A)
      await p.w.store.scene(p.folder, p.A.id, async (tx) => {
        const now = tx.now()
        await tx.writeVersion(versionId, TEXT)
        await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash, beats: null }], activeVersion: versionId, fileBase })
      })
      return { versionId, textHash }
    })()
    const r0 = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
    expect(r0.ok).toBe(true)
    if (r0.ok && r0.job) {
      const { ended } = await import('./helpers/s4Harness')
      await ended(p.w, r0.job.id)
    }
    const old = (JSON.parse(rawIndex(p)) as GuidedSceneIndex).approved!.id
    writeFileSync(p.fileOf(p.A), 'Edited once.\n')
    // the moment step 1's listing write lands, another program writes the file again
    p.w.killer.rule = (c) => {
      if (c.name === 'writeIndex' && (c.args[0] as GuidedSceneIndex).approving?.kind === 'update') writeFileSync(p.fileOf(p.A), 'Edited twice.\n')
      return null
    }
    const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: old, fileHash: p.hashOf(p.A) === '' ? '' : (await import('../src/main/novel/files')).sha256(Buffer.from('Edited once.\n')) })
    expect(r).toMatchObject({ ok: false, reason: 'stale' })
    const ix = JSON.parse(rawIndex(p)) as GuidedSceneIndex
    expect(ix).toMatchObject({ approving: null, step: 'approved', approved: { id: old } })
    expect(ix.versions).toHaveLength(2)
    const dir = join(p.sceneDir(p.A.id), 'continuity-old')
    expect(existsSync(dir) ? readdirSync(dir).filter((n) => n.endsWith('.json')) : []).toEqual([])
    expect((JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord).approvalId).toBe(old)
  })
})

describe('3. the pruning resumes after a stop between 3.2 and the pruning', () => {
  it('11 published snapshots left by the stop go back to 10 on the next changing call (index first, then the file)', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    const { guidedTextHash, newSceneIndex } = await import('../src/shared/guidedScene')
    const versionId = 'v-0000000001'
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const now = tx.now()
      await tx.writeVersion(versionId, TEXT)
      await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash: guidedTextHash(TEXT), beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
    })
    // no continuity jobs here: stop them from starting by holding nothing; the record waits
    const { ended } = await import('./helpers/s4Harness')
    const a0 = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId, textHash: guidedTextHash(TEXT), force: false })
    if (a0.ok && a0.job) await ended(p.w, a0.job.id)
    for (let i = 0; i < 11; i++) {
      writeFileSync(p.fileOf(p.A), `Take ${i}.\n`)
      const ix = JSON.parse(rawIndex(p)) as GuidedSceneIndex
      if (i === 10) {
        // stop right after the 3.2 write that lists the 11th published snapshot
        p.w.killer.rule = (c) => (c.name === 'writeIndex' && ((c.args[0] as GuidedSceneIndex).earlier ?? []).filter((e) => e.snapshot).length === 11 ? 'after' : null)
      }
      const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: ix.approved!.id, fileHash: (await import('../src/main/novel/files')).sha256(Buffer.from(`Take ${i}.\n`)) }).catch((e) => ({ ok: false, error: String(e) }) as never)
      if (i < 10 && r.ok && r.job) await ended(p.w, r.job.id)
    }
    const dir = join(p.sceneDir(p.A.id), 'continuity-old')
    expect(readdirSync(dir).filter((n) => n.endsWith('.json'))).toHaveLength(11)
    expect((JSON.parse(rawIndex(p)) as GuidedSceneIndex).earlier!.filter((e) => e.snapshot)).toHaveLength(11)
    const p2 = await restart(p)
    await p2.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    const ix = JSON.parse(rawIndex(p2)) as GuidedSceneIndex
    expect(ix.earlier!.map((e) => e.snapshot)).toEqual([false, ...Array(10).fill(true)])
    expect(readdirSync(dir).filter((n) => n.endsWith('.json'))).toHaveLength(10)
  }, 120_000)
})

describe('4-7', () => {
  it('4. a scene that is not in the outline answers gone for Reopen, Update continuity and Approve', async () => {
    const p = await project()
    for (const channel of ['guided:reopen', 'guided:updateContinuity'] as const) {
      const r = await p.w.call<GuidedSceneResult>(channel, { folder: p.folder, sceneId: 's-zzzzzzzzz', approvalId: 'a-0000000000', fileHash: '' })
      expect(r).toMatchObject({ ok: false, reason: 'gone' })
    }
    const a = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: 's-zzzzzzzzz', versionId: 'v-0000000000', textHash: 'x', force: false })
    expect(a).toMatchObject({ ok: false, reason: 'gone' })
  })

  it('5. a recording that became failed in the supersede try is a warning of that Reopen', async () => {
    const rec = { enabled: true, writeApproval: async (): Promise<GuidedRecordTry> => 'retry' }
    const p = await project({ recorder: rec })
    const id = await approved(p)
    const r = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (r.ok) expect(r.warnings).toContain(GUIDED_RECORD_FAILED_WARNING)
  })

  it('6. Update continuity stopped before its rename: a read-triggered settle renames the .part before it finalizes', async () => {
    const p = await project()
    const id = await approved(p)
    writeFileSync(p.fileOf(p.A), 'Edited.\n')
    p.w.crash.at = 'versionIndexed'
    await p.w.call('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) }).catch(() => undefined)
    const mid = indexOf(p, p.A.id)
    const vid = mid.approving!.versionId
    expect(existsSync(join(p.sceneDir(p.A.id), 'versions', `${vid}.part`))).toBe(true)
    const w2 = wire(p.base)
    await w2.novel.openProject(p.folder)
    const p2 = { ...p, w: w2 }
    await w2.call('guided:scene', p.folder, p.A.id)
    for (let i = 0; i < 300 && indexOf(p2, p.A.id).approving; i++) await new Promise((r) => setTimeout(r, 10))
    const ix = indexOf(p2, p.A.id)
    expect(ix).toMatchObject({ approving: null, approved: { versionId: vid } })
    expect(existsSync(join(p.sceneDir(p.A.id), 'versions', `${vid}.md`))).toBe(true)
    expect(existsSync(join(p.sceneDir(p.A.id), 'versions', `${vid}.part`))).toBe(false)
  })

  it('7. a scene file that is not valid UTF-8: one sentence for Import, Reopen and Update continuity', async () => {
    const p = await project()
    const id = await approved(p)
    writeFileSync(p.fileOf(p.A), Buffer.from([0x4d, 0x61, 0xff, 0xfe, 0x72, 0x61, 0x0a]))
    const r1 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(r1).toMatchObject({ ok: false, error: GUIDED_SCENE_NOT_UTF8_MESSAGE })
    const r2 = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(r2).toMatchObject({ ok: false, error: GUIDED_SCENE_NOT_UTF8_MESSAGE })
    const q = await project()
    writeFileSync(q.fileOf(q.A), Buffer.from([0x4d, 0x61, 0xff, 0xfe, 0x72, 0x61, 0x0a]))
    const r3 = await q.w.call<GuidedSceneResult>('guided:importFile', { folder: q.folder, sceneId: q.A.id, fileHash: q.hashOf(q.A) })
    expect(r3).toMatchObject({ ok: false, error: GUIDED_SCENE_NOT_UTF8_MESSAGE })
  })

  it('one try per action: a plain approval tries a failing recording once, not once per step', async () => {
    const calls: string[] = []
    const rec = { enabled: true, writeApproval: async ({ approvalId }: { approvalId: string }): Promise<GuidedRecordTry> => (calls.push(approvalId), 'retry') }
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    const { guidedTextHash, newSceneIndex } = await import('../src/shared/guidedScene')
    const versionId = 'v-0000000001'
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const now = tx.now()
      await tx.writeVersion(versionId, TEXT)
      await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash: guidedTextHash(TEXT), beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
    })
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId, textHash: guidedTextHash(TEXT), force: false })
    expect(r.ok).toBe(true)
    const { ended } = await import('./helpers/s4Harness')
    if (r.ok && r.job) await ended(p.w, r.job.id)
    expect(calls).toHaveLength(1)
    // a new action is a fresh set: the very next changing call tries again (no time gap)
    await p.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    expect(calls).toHaveLength(2)
  })

  it('one try per action: an Undo (two steps: write the op down, close it) tries a failing recording once', async () => {
    const calls: string[] = []
    const rec = { enabled: true, writeApproval: async ({ approvalId }: { approvalId: string }): Promise<GuidedRecordTry> => (calls.push(approvalId), 'retry') }
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    const { guidedTextHash, newSceneIndex } = await import('../src/shared/guidedScene')
    const versionId = 'v-0000000001'
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const now = tx.now()
      await tx.writeVersion(versionId, TEXT)
      await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash: guidedTextHash(TEXT), beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
    })
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId, textHash: guidedTextHash(TEXT), force: false })
    if (r.ok && r.job) await ended(p.w, r.job.id)
    expect(calls).toHaveLength(1)
    // the second action of the entry (of its three tries): both of the Undo's steps share one try
    const record = recordOf(p, p.A.id)
    const item = record.items.find((i) => i.kind === 'summary' && i.status === 'saved')!
    const u = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: record.approvalId, itemId: item.id, itemRev: item.rev })
    expect(u.ok, JSON.stringify(u)).toBe(true)
    expect(calls).toHaveLength(2)
  })
})

// Second review round (Codex): the replay error refuses, a run that failed while applying stays replayable, the
// in-app save is ordered against Update continuity's finishing step, refused results keep the settle's warnings.
describe('second round', () => {
  const seedA = async (p: S4Project): Promise<{ versionId: string; textHash: string }> => {
    const { guidedTextHash, newSceneIndex } = await import('../src/shared/guidedScene')
    const versionId = 'v-0000000001'
    const textHash = guidedTextHash(TEXT)
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const now = tx.now()
      await tx.writeVersion(versionId, TEXT)
      await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash, beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
    })
    return { versionId, textHash }
  }
  const summaryOfA = async (p: S4Project): Promise<string> => {
    const st = await p.w.novel.projectState(p.folder)
    return st.outline.chapters[0].scenes.find((s) => s.id === p.A.id)!.summary
  }

  it('1. an item applied but not marked (the record write failed): the reconcile marks it saved before the supersede; a failing reconcile write refuses', async () => {
    const p = await s4Project({ summary: 'Mara rows out.', entities: [], changes: [] })
    const v = await seedA(p)
    let once = false
    p.w.killer.rule = (c) => {
      if (once || c.name !== 'writeContinuity') return null
      const rec = c.args[0] as GuidedContinuityRecord
      if (!rec.items.some((i) => i.kind === 'summary' && i.status === 'saved')) return null
      once = true
      return 'fail'
    }
    const r0 = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
    expect(r0.ok, JSON.stringify(r0)).toBe(true)
    if (r0.ok && r0.job) expect((await ended(p.w, r0.job.id)).status).toBe('error')
    expect(once).toBe(true)
    // the summary is in the novel, its item still planned, and the run is over (runId null, as S3 leaves it)
    expect(await summaryOfA(p)).toBe('Mara rows out.')
    const mid = recordOf(p, p.A.id)
    expect(mid.items.find((i) => i.kind === 'summary')?.status).toBe('planned')
    expect(mid.runId).toBeNull()
    const approvalId = s4IndexOf(p, p.A.id).approved!.id
    // the reconcile's write fails: the Reopen is refused and nothing of the new approval is written (here no earlier
    // settle had anything to write either, so both files stay byte-identical)
    let failed = false
    p.w.killer.rule = (c) => (!failed && c.name === 'writeContinuity' ? ((failed = true), 'fail') : null)
    const before = rawIndex(p)
    const beforeRec = readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')
    const r1 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r1).toMatchObject({ ok: false, reason: 'busy' })
    if (!r1.ok && 'message' in r1) expect(r1.message).toBe('Continuity for this scene could not be finished: The write of writeContinuity failed. Try again.')
    expect(rawIndex(p)).toBe(before)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')).toBe(beforeRec)
    // the next try reconciles it: the novel holds its value, so it is saved (with its Undo), then Reopen
    p.w.killer.rule = null
    const r2 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r2.ok, JSON.stringify(r2)).toBe(true)
    const rec = recordOf(p, p.A.id)
    expect(rec.items.find((i) => i.kind === 'summary')?.status).toBe('saved')
    expect(rec.items.some((i) => i.status === 'planned')).toBe(false)
    expect(s4IndexOf(p, p.A.id).reopened?.approval.id).toBe(approvalId)
  }, 60_000)

  it('1. a stopped run\'s planned items (runId null) are not applied: the supersede goes on (12.5)', async () => {
    const p = await project()
    const id = await approved(p)
    const st0 = await p.w.novel.projectState(p.folder)
    const was = st0.outline.chapters[0].scenes.find((s) => s.id === p.A.id)!.summary
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      const item = { id: 'k-planned01', kind: 'summary' as const, label: 'Scene summary', status: 'planned' as const, rev: 0, reason: null, target: { kind: 'scene' as const, sceneId: p.A.id }, before: { summary: was, summaryOf: '' }, after: { summary: 'Never applied.', summaryOf: 'x' }, savedAt: null, pending: null }
      await tx.writeContinuity({ ...rec, status: 'partial', runId: null, steps: { ...rec.steps, summary: 'recorded' }, items: [...rec.items, item] as GuidedContinuityRecord['items'] })
    })
    const r = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const st = await p.w.novel.projectState(p.folder)
    expect(st.outline.chapters[0].scenes.find((s) => s.id === p.A.id)!.summary).toBe(was)
  })

  it('2. an in-app save during Update continuity\'s finishing step waits for it (the scene file lock)', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    const v = await seedA(p)
    const r0 = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
    if (r0.ok && r0.job) await ended(p.w, r0.job.id)
    const old = s4IndexOf(p, p.A.id).approved!.id
    writeFileSync(p.fileOf(p.A), 'Edited once.\n')
    const onceHash = sha256(Buffer.from('Edited once.\n'))
    const order: string[] = []
    let save: Promise<unknown> | null = null
    p.w.killer.rule = (c) => {
      // the moment the snapshot (3.0) is written, inside the finishing step, the Editor saves the file
      if (c.name === 'writeSnapshot' && !save) {
        save = p.w.novel.saveFile({ folder: p.folder, path: `manuscript/${p.A.file}`, text: 'Edited twice.\n', baseHash: onceHash }).then((s) => (order.push('saved'), s))
      }
      if (c.name === 'writeIndex') {
        const ix = c.args[0] as GuidedSceneIndex
        if (ix.approving === null && ix.approved && ix.approved.id !== old) order.push('approved')
      }
      return null
    }
    const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: old, fileHash: onceHash })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(save).not.toBeNull()
    expect(await save).toMatchObject({ ok: true })
    expect(order).toEqual(['approved', 'saved'])
    // the approval names the text it was given; the later save shows as Changed since approval
    expect(s4IndexOf(p, p.A.id).approved!.fileHash).toBe(onceHash)
    expect(p.hashOf(p.A)).not.toBe(onceHash)
    if (r.ok && r.job) await ended(p.w, r.job.id)
  }, 60_000)

  it('5. a refused Reopen or Update continuity keeps the warning of the recording the supersede try marked failed', async () => {
    const rec = { enabled: true, writeApproval: async (): Promise<GuidedRecordTry> => 'retry' }
    const p = await project({ recorder: rec })
    const id = await approved(p)
    const r1 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: id, fileHash: 'not-the-hash' })
    expect(r1).toMatchObject({ ok: false, reason: 'stale' })
    expect(r1.warnings).toContain(GUIDED_RECORD_FAILED_WARNING)
    // refused by the old record's settle itself (its reconcile write fails)
    const q = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    const v = await seedA(q)
    const a0 = await q.w.call<GuidedSceneResult>('guided:approve', { folder: q.folder, sceneId: q.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
    if (a0.ok && a0.job) await ended(q.w, a0.job.id)
    const qid = s4IndexOf(q, q.A.id).approved!.id
    await q.w.store.scene(q.folder, q.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...r, status: 'running', runId: 'run-crashed' })
    })
    writeFileSync(q.fileOf(q.A), 'Edited.\n')
    let failed = false
    q.w.killer.rule = (c) => (!failed && c.name === 'writeContinuity' ? ((failed = true), 'fail') : null)
    const r2 = await q.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: q.folder, sceneId: q.A.id, approvalId: qid, fileHash: q.hashOf(q.A) })
    expect(r2).toMatchObject({ ok: false, reason: 'busy' })
    expect(r2.warnings).toContain(GUIDED_RECORD_FAILED_WARNING)
    // nothing of the new approval was written: no intent, no snapshot, the old approval still the scene's approval
    const ix2 = s4IndexOf(q, q.A.id)
    expect(ix2.approving ?? null).toBeNull()
    expect(ix2.approved!.id).toBe(qid)
    expect((ix2.earlier ?? []).filter((e) => e.snapshot)).toHaveLength(0)
    expect(existsSync(join(q.sceneDir(q.A.id), 'continuity-old')) ? readdirSync(join(q.sceneDir(q.A.id), 'continuity-old')) : []).toEqual([])
    // ...but the earlier settle (the supersede's recording try, its own step) stays done: that warning above
  })
})
