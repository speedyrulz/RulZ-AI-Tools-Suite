// S3 engine phase 2: continuity (src/main/guided/continuity.ts, design 11.5): Approve starts the job; summary, new
// entries, tracked state and the chapter summary are saved; blocked, failed steps and Retry; the size ceilings; replay
// after a crash; Undo and Edit with the pending op, the no-op refusals and the settles.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_NOTHING_TO_CHANGE, GUIDED_NOTHING_TO_UNDO, GUIDED_SETTLE_DISPLAY_NOTE, GUIDED_SUMMARY_CHANGED_MESSAGE, type GuidedContinuityRecord, type GuidedSceneView } from '../src/shared/guidedScene'
import { findScene } from '../src/shared/novelOutline'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, seedVersion, until, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)

const recordOf = (p: JobsProject, id: string): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
const summary = (s: string): string => json({ summary: s })
const entities = (list: { name: string; kind?: string; description?: string }[]): string =>
  json({ newEntities: list.map((e) => ({ name: e.name, kind: e.kind ?? 'character', aliases: [], description: e.description ?? `${e.name} is here.` })) })
const changes = (list: unknown[]): string => json({ changes: list })

/** Approves scene A's seeded version; returns the result (its job is the continuity job). */
async function approve(p: JobsProject, text = 'Mara rowed out at dawn. Oskar waited at the light.'): Promise<GuidedSceneResult> {
  const v = await seedVersion(p, p.A.id, text)
  return p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
}

describe('Continuity after Approve (11.5)', () => {
  it('saves the summary, a new entry and a fact; the chapter summary is not needed for a middle scene', async () => {
    const p = await jobsProject([summary('Mara rows to the light.'), entities([{ name: 'Oskar' }, { name: 'Mara' }]), changes([{ op: 'add', entity: 'Mara', kind: 'location', value: 'at the lighthouse', about: null }])])
    const r = await approve(p)
    const j = jobOf(r)
    expect(j.kind).toBe('continuity')
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const rec = recordOf(p, p.A.id)
    expect(rec.status).toBe('saved')
    expect(rec.steps).toEqual({ summary: 'done', entries: 'done', state: 'done', chapter: 'notNeeded' })
    expect(rec.notes).toContain('Already in the story bible: Mara')
    expect(rec.items.map((i) => [i.kind, i.status])).toEqual([
      ['summary', 'saved'],
      ['entry', 'saved'],
      ['stateAdd', 'saved']
    ])
    // Labels name the thing only; the status is shown beside them.
    expect(rec.items[0].label).toBe('Summary of Scene 1')
    expect(rec.items[1].label).toBe('New character: Oskar')
    expect(rec.items.every((i) => !/\bsaved\b/i.test(i.label))).toBe(true)
    expect(Object.keys(rec.replies ?? {}).sort()).toEqual(['entries', 'state', 'summary'])
    const st = await p.w.novel.projectState(p.folder)
    expect(findScene(st.outline, p.A.id)?.scene.summary).toBe('Mara rows to the light.')
    expect(findScene(st.outline, p.A.id)?.scene.summaryOf).toBe(p.hashOf(p.A))
    expect(st.bible.map((e) => e.name).sort()).toEqual(['Mara', 'Oskar'])
    expect(st.state?.facts.map((f) => f.value)).toEqual(['at the lighthouse'])
    // The kept reply can be read in full.
    const reply = await p.w.call<{ text: string; cut: boolean }>('guided:replyText', p.folder, p.A.id, rec.replies!.summary)
    expect(reply).toEqual({ text: summary('Mara rows to the light.'), cut: false })
  })

  it('is blocked when the scene file changed after approval; nothing is saved', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([{ text: summary('x'), hold }])
    const r = await approve(p)
    const j = jobOf(r)
    // The job checks the file at its start: change it before the scripted model answers... and before that check.
    writeFileSync(p.fileOf(p.A), 'Changed in the Editor.\n')
    release()
    await jobEnd(p.w, j.id)
    const rec = recordOf(p, p.A.id)
    expect(rec.status).toBe('blocked')
    expect(rec.items.filter((i) => i.status === 'saved')).toHaveLength(0)
  })

  it('a failed step leaves the record partial; Retry continuity runs only that step', async () => {
    const p = await jobsProject([summary('Sum.'), 'not json at all', changes([])])
    const j = jobOf(await approve(p))
    await jobEnd(p.w, j.id)
    let rec = recordOf(p, p.A.id)
    expect(rec.steps.entries).toBe('failed')
    expect(rec.status).toBe('partial')
    expect(rec.failures[0].raw).toBe('not json at all')
    p.w.script.replies.push(entities([{ name: 'Oskar' }]))
    const before = p.w.script.requests.length
    const retry = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'continuity', approvalId: rec.approvalId }))
    expect((await jobEnd(p.w, retry.id)).status).toBe('done')
    expect(p.w.script.requests.length).toBe(before + 1)
    rec = recordOf(p, p.A.id)
    expect(rec.status).toBe('saved')
  })

  it('plans 60 of 70 new entities; the other 10 are listed as not saved with their name', async () => {
    const many = Array.from({ length: 70 }, (_, i) => ({ name: `Person ${i + 1}` }))
    const p = await jobsProject([summary('Sum.'), entities(many), changes([])])
    const j = jobOf(await approve(p))
    // 60 guarded writes, each fsynced: slow on Windows when the full suite shares the disk.
    await jobEnd(p.w, j.id, 200_000)
    const rec = recordOf(p, p.A.id)
    const entries = rec.items.filter((i) => i.kind === 'entry')
    expect(entries.filter((i) => i.status === 'saved')).toHaveLength(60)
    const notSaved = entries.filter((i) => i.status === 'notSaved')
    expect(notSaved).toHaveLength(10)
    expect((notSaved[0].after as { name: string; hash: null }).name).toBe('Person 61')
    expect((await p.w.novel.projectState(p.folder)).bible).toHaveLength(61)
  }, 240_000)

  it('names not in the bible are not saved as facts, with the reason', async () => {
    const p = await jobsProject([summary('Sum.'), entities([]), changes([{ op: 'add', entity: 'Nobody', kind: 'location', value: 'away', about: null }])])
    const j = jobOf(await approve(p))
    await jobEnd(p.w, j.id)
    const rec = recordOf(p, p.A.id)
    const left = rec.items.filter((i) => i.kind === 'stateAdd')
    expect(left).toHaveLength(1)
    expect(left[0].status).toBe('notSaved')
    expect((await p.w.novel.projectState(p.folder)).state?.facts ?? []).toHaveLength(0)
  })

  it('replays planned items of an interrupted run on the next read, without the model', async () => {
    const p = await jobsProject([summary('Sum.'), entities([]), changes([])])
    const j = jobOf(await approve(p))
    await jobEnd(p.w, j.id)
    // Make it look interrupted: the summary item back to planned, the outline summary back, status running.
    const rec = recordOf(p, p.A.id)
    await p.w.novel.outlinePatch(p.folder, [
      { op: 'setScene', sceneId: p.A.id, field: 'summary', value: '' },
      { op: 'setScene', sceneId: p.A.id, field: 'summaryOf', value: '' }
    ])
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      await tx.writeContinuity({ ...rec, status: 'running', runId: 'gone-job', steps: { ...rec.steps, summary: 'recorded' }, items: rec.items.map((i) => (i.kind === 'summary' ? { ...i, status: 'planned' as const } : i)) })
    })
    const asked = p.w.script.requests.length
    await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    await until(() => recordOf(p, p.A.id).status === 'saved')
    expect(p.w.script.requests.length).toBe(asked)
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('Sum.')
  })
})

describe('Undo and Edit (11.5)', () => {
  async function saved(p: JobsProject): Promise<GuidedContinuityRecord> {
    const j = jobOf(await approve(p))
    await jobEnd(p.w, j.id)
    return recordOf(p, p.A.id)
  }
  const ref = (p: JobsProject, rec: GuidedContinuityRecord, kind: string) => {
    const it = rec.items.find((i) => i.kind === kind)!
    return { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: it.id, itemRev: it.rev }
  }

  it('Undo of a summary puts the old one back; Undo is not offered again', async () => {
    const p = await jobsProject([summary('New sum.'), entities([]), changes([])])
    const rec = await saved(p)
    const r = await p.w.call<GuidedSceneResult>('guided:undoItem', ref(p, rec, 'summary'))
    expect(r.ok).toBe(true)
    const after = recordOf(p, p.A.id)
    const item = after.items.find((i) => i.kind === 'summary')!
    expect(item).toMatchObject({ status: 'undone', rev: 1, pending: null })
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('')
    const again = await p.w.call<GuidedSceneResult>('guided:undoItem', { ...ref(p, after, 'summary') })
    expect(again.ok).toBe(false)
  })

  it('Edit of a summary writes the new text; an Edit to the same text is refused as nothing to change', async () => {
    const p = await jobsProject([summary('New sum.'), entities([]), changes([])])
    const rec = await saved(p)
    const same = await p.w.call<GuidedSceneResult>('guided:editItem', { ...ref(p, rec, 'summary'), value: { kind: 'text', text: 'New sum.' } })
    expect(same).toMatchObject({ ok: false, error: GUIDED_NOTHING_TO_CHANGE })
    const r = await p.w.call<GuidedSceneResult>('guided:editItem', { ...ref(p, rec, 'summary'), value: { kind: 'text', text: 'Edited.' } })
    expect(r.ok).toBe(true)
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('Edited.')
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')).toMatchObject({ status: 'edited', rev: 1 })
  })

  it('a summary changed in the outline since gives conflict changed; nothing is overwritten', async () => {
    const p = await jobsProject([summary('New sum.'), entities([]), changes([])])
    const rec = await saved(p)
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'Mine.' }])
    const r = await p.w.call<GuidedSceneResult>('guided:undoItem', ref(p, rec, 'summary'))
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'changed', message: GUIDED_SUMMARY_CHANGED_MESSAGE })
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('Mine.')
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')?.pending).toBeNull()
  })

  it('an Undo of an item whose before equals its after is refused up front', async () => {
    const p = await jobsProject([summary('Same.'), entities([]), changes([])])
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'Same.' }])
    // Make the old summaryOf equal too, so before equals after.
    const rec = await saved(p)
    const item = rec.items.find((i) => i.kind === 'summary')!
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      await tx.writeContinuity({ ...rec, items: rec.items.map((i) => (i.id === item.id ? { ...i, before: i.after } : i)) })
    })
    const r = await p.w.call<GuidedSceneResult>('guided:undoItem', ref(p, recordOf(p, p.A.id), 'summary'))
    expect(r).toMatchObject({ ok: false, error: GUIDED_NOTHING_TO_UNDO })
  })

  it('Undo of a new entry moves it to the project trash; a fact Undo removes it', async () => {
    const p = await jobsProject([summary('S.'), entities([{ name: 'Oskar' }]), changes([{ op: 'add', entity: 'Mara', kind: 'location', value: 'at sea', about: null }])])
    const rec = await saved(p)
    const entryId = (rec.items.find((i) => i.kind === 'entry')!.target as { entryId: string }).entryId
    expect(existsSync(join(p.folder, 'bible', `${entryId}.md`))).toBe(true)
    expect((await p.w.call<GuidedSceneResult>('guided:undoItem', ref(p, rec, 'entry'))).ok).toBe(true)
    expect(existsSync(join(p.folder, 'bible', `${entryId}.md`))).toBe(false)
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('undone')
    expect((await p.w.call<GuidedSceneResult>('guided:undoItem', ref(p, recordOf(p, p.A.id), 'stateAdd'))).ok).toBe(true)
    expect((await p.w.novel.projectState(p.folder)).state?.facts ?? []).toHaveLength(0)
  })

  it('a pending op left by a crash settles on the next read: the target holds expectAfter, so it closes for display', async () => {
    const p = await jobsProject([summary('New sum.'), entities([]), changes([])])
    const rec = await saved(p)
    const item = rec.items.find((i) => i.kind === 'summary')!
    // Crash after the store write of an Undo, before step 3.
    await p.w.novel.outlinePatch(p.folder, [
      { op: 'setScene', sceneId: p.A.id, field: 'summary', value: (item.before as { summary: string }).summary },
      { op: 'setScene', sceneId: p.A.id, field: 'summaryOf', value: (item.before as { summaryOf: string }).summaryOf }
    ])
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const pending = { op: 'undo' as const, rev: 0, target: item.target, expectBefore: item.after, expectAfter: item.before, requested: null, trashId: null, at: tx.now() }
      await tx.writeContinuity({ ...rec, items: rec.items.map((i) => (i.id === item.id ? { ...i, pending } : i)) })
    })
    await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    await until(() => recordOf(p, p.A.id).items.find((i) => i.id === item.id)?.pending === null)
    expect(recordOf(p, p.A.id).items.find((i) => i.id === item.id)).toMatchObject({ status: 'undone', rev: 1, reason: GUIDED_SETTLE_DISPLAY_NOTE })
  })
})
