// S3 engine phase 2, the rest of the 11.9 list: a crash mid-draft, the Undo/Edit settles and every entry-proof row,
// delete and restore against Undo, Retry and Stop per continuity status, `then` after Stop or a refused start, earlier
// waiting continuity first (11.5 step 5), the next scene by nextScene, closing the project and catch-up mid-job, Q&A
// concurrency, the chapter summary, 120 state changes, the whole draft method, Write it again, change part, plan
// change, the continuity model, and a phone's abort and dismiss.
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_SCENE_VERSIONS_FULL_MESSAGE, GUIDED_SETTLE_CHANGED_REASON, GUIDED_SETTLE_DISPLAY_NOTE, guidedTextHash, type GuidedContinuityItem, type GuidedContinuityRecord, type GuidedEntryValue, type GuidedSceneIndex, type GuidedSceneView } from '../src/shared/guidedScene'
import { findScene } from '../src/shared/novelOutline'
import { sha256 } from '../src/main/novel/files'
import { SceneBusy } from '../src/main/guided/scenes'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, planReply, qaReply, seedVersion, until, wireJobs, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)

const indexOf = (p: JobsProject, id: string): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(id), 'index.json'), 'utf8')) as GuidedSceneIndex
const recordOf = (p: JobsProject, id: string): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
const view = (p: JobsProject, id: string): Promise<GuidedSceneView> => p.w.call<GuidedSceneView>('guided:scene', p.folder, id)
const sum = (s: string): string => json({ summary: s })
const ents = (names: string[]): string => json({ newEntities: names.map((n) => ({ name: n, kind: 'character', aliases: [], description: `${n} is here.` })) })
const chg = (list: unknown[] = []): string => json({ changes: list })
const SHOWN = { beats: '', pov: null, present: [], targetWords: null }
const setup = (over: Record<string, unknown> = {}) => ({ planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...over })

async function approveScene(p: JobsProject, sceneId: string, text = 'Mara rowed out at dawn.'): Promise<GuidedSceneResult> {
  const v = await seedVersion(p, sceneId, text)
  return p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId, versionId: v.versionId, textHash: v.textHash })
}
async function approvedA(p: JobsProject, ms?: number): Promise<GuidedContinuityRecord> {
  const r = await approveScene(p, p.A.id)
  await jobEnd(p.w, jobOf(r).id, ms)
  return recordOf(p, p.A.id)
}
async function toPlan(p: JobsProject, sceneId: string): Promise<string> {
  const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'questions', mode: 'first' }))
  const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
  const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'blank' }, { kind: 'blank' }], extra: '' } }))
  return ((await jobEnd(p.w, pl.id)).result as { planId: string }).planId
}
/** Writes an item's pending op straight to the record (a crash between Undo/Edit's steps). */
async function setPending(p: JobsProject, item: GuidedContinuityItem, op: 'undo' | 'edit', expectAfter: unknown, trashId: string | null = null): Promise<void> {
  const rec = recordOf(p, p.A.id)
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const pending = { op, rev: item.rev, target: item.target, expectBefore: item.after, expectAfter, requested: op === 'edit' ? { kind: 'text' as const, text: 'x' } : null, trashId, at: tx.now() }
    await tx.writeContinuity({ ...rec, items: rec.items.map((i) => (i.id === item.id ? { ...i, pending } : i)) })
  })
}
async function settled(p: JobsProject, itemId: string): Promise<GuidedContinuityItem> {
  await view(p, p.A.id)
  await until(() => recordOf(p, p.A.id).items.find((i) => i.id === itemId)?.pending === null)
  return recordOf(p, p.A.id).items.find((i) => i.id === itemId)!
}

describe('Crash mid-draft (11.2)', () => {
  it('a leftover .part on a fresh app run shows as a stopped version and is finished by the next changing call', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed into the grey.', { text: 'never', hold: new Promise<void>(() => undefined) }])
    const planId = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    const part = join(p.sceneDir(p.A.id), 'versions', `${j.versionId}.part`)
    await until(() => existsSync(part) && readFileSync(part, 'utf8').includes('grey'))
    // "Crash": a new app run on the same disk (the old job hangs for ever and writes nothing more).
    const w2 = wireJobs(p.base)
    await w2.novel.openProject(p.folder)
    const v = await w2.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(v.job).toBeNull()
    expect(v.index?.step).toBe('review')
    expect(v.index?.versions.find((x) => x.id === j.versionId)?.finish).toBe('stopped')
    const r = await w2.call<GuidedSceneResult>('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: j.versionId })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(existsSync(part)).toBe(false)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'versions', `${j.versionId}.md`), 'utf8')).toContain('Mara rowed into the grey.')
  })

  it("a crash after the draft's index write (before the rename) leaves a listed .part: not damaged, renamed by the next changing call", async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed into the grey.'])
    const planId = await toPlan(p, p.A.id)
    p.w.crash.draftAt = 'draftIndexed'
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    await jobEnd(p.w, j.id)
    const dir = join(p.sceneDir(p.A.id), 'versions')
    // Never a .md the index does not know: the index lists the version, its text is still in the .part.
    expect(existsSync(join(dir, `${j.versionId}.md`))).toBe(false)
    expect(readFileSync(join(dir, `${j.versionId}.part`), 'utf8')).toBe('Mara rowed into the grey.')
    expect(indexOf(p, p.A.id).versions.map((v) => v.id)).toEqual([j.versionId])
    const w2 = wireJobs(p.base)
    await w2.novel.openProject(p.folder)
    const v = await w2.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(v.damagedParts).toEqual([])
    expect(v.index?.step).toBe('review')
    expect(v.index?.activeVersion).toBe(j.versionId)
    const t = await w2.call<{ text: string }>('guided:versionText', p.folder, p.A.id, j.versionId)
    expect(t.text).toBe('Mara rowed into the grey.')
    const r = await w2.call<GuidedSceneResult>('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: j.versionId })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(existsSync(join(dir, `${j.versionId}.part`))).toBe(false)
    expect(readFileSync(join(dir, `${j.versionId}.md`), 'utf8')).toBe('Mara rowed into the grey.')
    expect(indexOf(p, p.A.id).versions.map((x) => x.id)).toEqual([j.versionId])
    expect(guidedTextHash('Mara rowed into the grey.')).toBe(indexOf(p, p.A.id).versions[0].textHash)
  })
})

describe('The 100-version limit', () => {
  /** Scene A with 100 versions (the first seeded, 99 more written in one step). */
  async function full(p: JobsProject): Promise<{ versionId: string; textHash: string }> {
    const first = await seedVersion(p, p.A.id, 'Version 0.')
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const ix = (await tx.read()).index as GuidedSceneIndex
      const more = []
      for (let i = 1; i < 100; i++) {
        const id = `v-${String(i).padStart(10, '0')}`
        await tx.writeVersion(id, `Version ${i}.`)
        more.push({ ...ix.versions[0], id, textHash: guidedTextHash(`Version ${i}.`) })
      }
      await tx.writeIndex({ ...ix, versions: [...ix.versions, ...more] })
    })
    expect(indexOf(p, p.A.id).versions).toHaveLength(100)
    return first
  }

  it('a change does not start when the list is full', async () => {
    const p = await jobsProject([])
    const v = await full(p)
    const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'whole', note: 'Shorter.' })
    expect(r).toMatchObject({ ok: false, reason: 'error', error: GUIDED_SCENE_VERSIONS_FULL_MESSAGE })
    expect(p.w.script.requests).toHaveLength(0)
  })

  it('a leftover .part with text is kept at the limit: it becomes version 101, never deleted', async () => {
    const p = await jobsProject([])
    const v = await full(p)
    const id = 'v-zzzzzzzzzz'
    const part = join(p.sceneDir(p.A.id), 'versions', `${id}.part`)
    writeFileSync(part, 'A draft cut by a crash.')
    const r = await p.w.call<GuidedSceneResult>('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(existsSync(part)).toBe(false)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'versions', `${id}.md`), 'utf8')).toBe('A draft cut by a crash.')
    const ix = indexOf(p, p.A.id)
    expect(ix.versions).toHaveLength(101)
    expect(ix.versions.find((x) => x.id === id)?.finish).toBe('stopped')
  })
})

describe('The busy mark (11.1)', () => {
  it("a second job's mark does not replace the first's, and its unmark leaves the first's", () => {
    const b = new SceneBusy()
    expect(b.mark('F', 's-aaaaaaaaa', 'job-a')).toBe(true)
    expect(b.mark('F', 's-aaaaaaaaa', 'job-b')).toBe(false)
    b.unmark('F', 's-aaaaaaaaa', 'job-b')
    expect(b.busy('F', 's-aaaaaaaaa')).toBe('job-a')
    expect(b.mark('F', 's-aaaaaaaaa', 'job-a')).toBe(true)
    b.unmark('F', 's-aaaaaaaaa', 'job-a')
    expect(b.busy('F', 's-aaaaaaaaa')).toBeNull()
  })

  it('a start on a scene another job has marked is refused, its mark stays, and the gate is given back', async () => {
    const p = await jobsProject([qaReply(1)])
    p.w.busy.mark(p.folder, p.A.id, 'other-job')
    const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' })
    expect(r).toMatchObject({ ok: false, reason: 'busy' })
    expect(p.w.busy.busy(p.folder, p.A.id)).toBe('other-job')
    p.w.busy.unmark(p.folder, p.A.id, 'other-job')
    const ok = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, ok.id)).status).toBe('done')
  })
})

describe('Undo and Edit crash points and settles (11.5)', () => {
  it('pending written, store write not done: the target holds expectBefore, so the op did not run', async () => {
    const p = await jobsProject([sum('New.'), ents([]), chg()])
    const rec = await approvedA(p)
    const it0 = rec.items.find((i) => i.kind === 'summary')!
    await setPending(p, it0, 'undo', it0.before)
    expect(await settled(p, it0.id)).toMatchObject({ status: 'saved', rev: 0 })
  })

  it('an Edit whose store write ran closes as edited, for display, with the new value', async () => {
    const p = await jobsProject([sum('New.'), ents([]), chg()])
    const rec = await approvedA(p)
    const it0 = rec.items.find((i) => i.kind === 'summary')!
    const after = { ...(it0.after as object), summary: 'Edited.' }
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'Edited.' }])
    await setPending(p, it0, 'edit', after)
    expect(await settled(p, it0.id)).toMatchObject({ status: 'edited', rev: 1, reason: GUIDED_SETTLE_DISPLAY_NOTE, after })
  })

  it('a third value means changed outside: pending cleared with the reason, nothing written', async () => {
    const p = await jobsProject([sum('New.'), ents([]), chg()])
    const rec = await approvedA(p)
    const it0 = rec.items.find((i) => i.kind === 'summary')!
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'Mine.' }])
    await setPending(p, it0, 'undo', it0.before)
    expect(await settled(p, it0.id)).toMatchObject({ status: 'saved', reason: GUIDED_SETTLE_CHANGED_REASON })
    expect(findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary).toBe('Mine.')
  })

  it('a fact Undo whose remove ran settles as undone; a stateEnd-free fact Edit not run settles unchanged', async () => {
    const p = await jobsProject([sum('S.'), ents([]), chg([{ op: 'add', entity: 'Mara', kind: 'location', value: 'at sea', about: null }])])
    const rec = await approvedA(p)
    const f = rec.items.find((i) => i.kind === 'stateAdd')!
    await setPending(p, f, 'edit', { ...(f.after as object), value: 'ashore' })
    expect(await settled(p, f.id)).toMatchObject({ status: 'saved', rev: 0 })
    await p.w.novel.statePatch(p.folder, [{ op: 'remove', factId: (f.target as { factId: string }).factId }])
    await setPending(p, recordOf(p, p.A.id).items.find((i) => i.id === f.id)!, 'undo', null)
    expect(await settled(p, f.id)).toMatchObject({ status: 'undone', rev: 1 })
  })
})

describe('Entry Undo proof: every row (11.5)', () => {
  async function entrySetup(): Promise<{ p: JobsProject; item: GuidedContinuityItem; entryId: string; path: string; hash: string }> {
    const p = await jobsProject([sum('S.'), ents(['Oskar']), chg()])
    const rec = await approvedA(p)
    const item = rec.items.find((i) => i.kind === 'entry')!
    const entryId = (item.target as { entryId: string }).entryId
    const path = join(p.folder, 'bible', `${entryId}.md`)
    return { p, item, entryId, path, hash: (item.after as GuidedEntryValue).hash as string }
  }
  /** The trash folder holding a manifest with this opId. */
  const trashDirOf = (p: JobsProject, opId: string): string => {
    const root = join(p.folder, '.rulz', 'trash')
    for (const d of readdirSync(root)) {
      const m = join(root, d, 'manifest.json')
      if (existsSync(m) && JSON.parse(readFileSync(m, 'utf8')).opId === opId) return join(root, d)
    }
    throw new Error('no manifest')
  }

  it('no manifest, entry in place: the op did not run', async () => {
    const { p, item } = await entrySetup()
    await setPending(p, item, 'undo', null, 'op-notrun')
    expect(await settled(p, item.id)).toMatchObject({ status: 'saved', reason: null })
  })

  it('the delete ran (final manifest, trash copy, no entry): undone', async () => {
    const { p, item, entryId, hash } = await entrySetup()
    await p.w.novel.deleteEntry(p.folder, entryId, { hash, trashId: 'op-ran' })
    await setPending(p, item, 'undo', null, 'op-ran')
    expect(await settled(p, item.id)).toMatchObject({ status: 'undone', rev: 1 })
  })

  it("manifest left 'moving' after the move: finalized, then undone", async () => {
    const { p, item, entryId, hash } = await entrySetup()
    await p.w.novel.deleteEntry(p.folder, entryId, { hash, trashId: 'op-fin' })
    const m = join(trashDirOf(p, 'op-fin'), 'manifest.json')
    writeFileSync(m, JSON.stringify({ ...JSON.parse(readFileSync(m, 'utf8')), status: 'moving' }))
    await setPending(p, item, 'undo', null, 'op-fin')
    expect(await settled(p, item.id)).toMatchObject({ status: 'undone' })
    expect(JSON.parse(readFileSync(m, 'utf8')).status).toBeUndefined()
  })

  it("manifest 'moving' before the move (entry in place, no copy): the manifest is removed, the op did not run", async () => {
    const { p, item, entryId, path, hash } = await entrySetup()
    await p.w.novel.deleteEntry(p.folder, entryId, { hash, trashId: 'op-rm' })
    const dir = trashDirOf(p, 'op-rm')
    const m = join(dir, 'manifest.json')
    renameSync(join(dir, 'bible', `${entryId}.md`), path)
    writeFileSync(m, JSON.stringify({ ...JSON.parse(readFileSync(m, 'utf8')), status: 'moving' }))
    await setPending(p, item, 'undo', null, 'op-rm')
    expect(await settled(p, item.id)).toMatchObject({ status: 'saved' })
    expect(existsSync(m)).toBe(false)
    expect(sha256(readFileSync(path))).toBe(hash)
  })

  it('restored from the trash outside guided writing: pending cleared, the entry can be undone again', async () => {
    const { p, item, entryId, path, hash } = await entrySetup()
    await p.w.novel.deleteEntry(p.folder, entryId, { hash, trashId: 'op-back' })
    renameSync(join(trashDirOf(p, 'op-back'), 'bible', `${entryId}.md`), path)
    await setPending(p, item, 'undo', null, 'op-back')
    expect(await settled(p, item.id)).toMatchObject({ status: 'saved', reason: null })
    const again = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: recordOf(p, p.A.id).approvalId, itemId: item.id, itemRev: 0 })
    expect(again.ok, JSON.stringify(again)).toBe(true)
    expect(existsSync(path)).toBe(false)
  })

  it('changed outside (entry edited): pending cleared with the reason; the entry stays', async () => {
    const { p, item, path } = await entrySetup()
    writeFileSync(path, `${readFileSync(path, 'utf8')}\nEdited by hand.\n`)
    await setPending(p, item, 'undo', null, 'op-x')
    const s = await settled(p, item.id)
    expect(s.status).toBe('saved')
    expect(s.reason).toContain('Oskar')
    expect(existsSync(path)).toBe(true)
  })

  it('delete and restore against Undo: an entry deleted outside gives conflict; restored, Undo works again', async () => {
    const { p, item, entryId, path } = await entrySetup()
    const saved = readFileSync(path)
    await p.w.novel.deleteEntry(p.folder, entryId)
    const ref = { folder: p.folder, sceneId: p.A.id, approvalId: recordOf(p, p.A.id).approvalId, itemId: item.id, itemRev: 0 }
    const r = await p.w.call<GuidedSceneResult>('guided:undoItem', ref)
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'changed' })
    expect(recordOf(p, p.A.id).items.find((i) => i.id === item.id)?.pending).toBeNull()
    mkdirSync(join(p.folder, 'bible'), { recursive: true })
    writeFileSync(path, saved)
    expect((await p.w.call<GuidedSceneResult>('guided:undoItem', ref)).ok).toBe(true)
  })
})

describe('Retry and Stop for each continuity status (11.5)', () => {
  async function withStatus(status: GuidedContinuityRecord['status']): Promise<{ p: JobsProject; rec: GuidedContinuityRecord }> {
    const p = await jobsProject([sum('S.'), ents([]), chg()])
    const rec = await approvedA(p)
    const steps = status === 'saved' ? rec.steps : { summary: 'todo' as const, entries: 'todo' as const, state: 'todo' as const, chapter: 'todo' as const }
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      await tx.writeContinuity({ ...rec, status, steps, items: [] })
    })
    return { p, rec: recordOf(p, p.A.id) }
  }
  const retry = (p: JobsProject, rec: GuidedContinuityRecord) => p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'continuity', approvalId: rec.approvalId })
  const stop = (p: JobsProject, rec: GuidedContinuityRecord) => p.w.call<GuidedSceneResult>('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId })

  for (const status of ['waiting', 'failed', 'partial'] as const) {
    it(`${status}: Retry runs continuity`, async () => {
      const { p, rec } = await withStatus(status)
      p.w.script.replies.push(sum('Again.'), ents([]), chg())
      const r = await retry(p, rec)
      expect((await jobEnd(p.w, jobOf(r).id)).status).toBe('done')
      expect(recordOf(p, p.A.id).status).toBe('saved')
    })
  }
  it('saved and ended: Retry starts nothing; blocked: Retry is a conflict; Stop only for blocked, failed, partial', async () => {
    for (const status of ['saved', 'ended'] as const) {
      const { p, rec } = await withStatus(status)
      const r = await retry(p, rec)
      expect(r.ok).toBe(true)
      expect(r.ok && r.job).toBeNull()
      expect((await stop(p, rec)).ok).toBe(false)
    }
    const b = await withStatus('blocked')
    expect(await retry(b.p, b.rec)).toMatchObject({ ok: false, reason: 'conflict', cause: 'blocked' })
    expect((await stop(b.p, b.rec)).ok).toBe(true)
    expect(recordOf(b.p, b.p.A.id).status).toBe('ended')
    const w = await withStatus('waiting')
    expect((await stop(w.p, w.rec)).ok).toBe(false)
    for (const status of ['failed', 'partial'] as const) {
      const f = await withStatus(status)
      expect((await stop(f.p, f.rec)).ok).toBe(true)
    }
  })
})

describe('then, earlier continuity first and the next scene (11.4, 11.5)', () => {
  it('Stop during continuity: `then` is not started and the gate is free', async () => {
    let release: () => void = () => undefined
    const p = await jobsProject([{ text: sum('S.'), hold: new Promise<void>((r) => (release = r)) }, qaReply(1)])
    await p.w.call('guided:start', p.folder, setup())
    const j = jobOf(await approveScene(p, p.A.id))
    expect(j.then).toEqual({ kind: 'questions', sceneId: p.B.id })
    await p.w.call('guided:abort', j.id)
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('stopped')
    await new Promise((r) => setTimeout(r, 100))
    expect(p.w.jobEvents.some((e) => e.sceneId === p.B.id)).toBe(false)
    expect(p.w.gate.busyReason()).toBeNull()
  })

  it('a `then` start that is refused gives the gate back', async () => {
    let release: () => void = () => undefined
    const p = await jobsProject([{ text: sum('S.'), hold: new Promise<void>((r) => (release = r)) }, ents([]), chg(), qaReply(1)])
    await p.w.call('guided:start', p.folder, setup())
    const j = jobOf(await approveScene(p, p.A.id))
    // Scene B becomes damaged before continuity ends: its questions cannot start.
    mkdirSync(p.sceneDir(p.B.id), { recursive: true })
    writeFileSync(join(p.sceneDir(p.B.id), 'index.json'), '{ not json')
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    await until(() => p.w.gate.busyReason() === null)
    expect(p.w.jobEvents.some((e) => e.sceneId === p.B.id)).toBe(false)
  })

  it('autoQuestions off: no `then`', async () => {
    const p = await jobsProject([sum('S.'), ents([]), chg()])
    await p.w.call('guided:start', p.folder, setup({ autoQuestions: false }))
    expect(jobOf(await approveScene(p, p.A.id)).then).toBeNull()
  })

  it('`then` goes to nextScene: an approved later scene is skipped', async () => {
    const p = await jobsProject([sum('B.'), ents([]), chg(), sum('A.'), ents([]), chg(), qaReply(1)])
    await p.w.call('guided:start', p.folder, setup({ autoQuestions: false }))
    await jobEnd(p.w, jobOf(await approveScene(p, p.B.id, 'Oskar waited.')).id)
    const story = (await p.w.store.read(p.folder)).story!
    await p.w.call('guided:setSetup', p.folder, story.rev, { autoQuestions: true })
    const j = jobOf(await approveScene(p, p.A.id))
    // B is approved, so the next scene is C (chapter 2), as the scene list says.
    expect(j.then).toEqual({ kind: 'questions', sceneId: p.C.id })
    const list = await p.w.call<{ next: { sceneId: string } | null }>('guided:scenes', p.folder)
    expect(list.next?.sceneId).toBe(p.C.id)
  })

  it('`then` after a damaged scene: nextScene stops there, so no `then`', async () => {
    const p = await jobsProject([sum('S.'), ents([]), chg()])
    await p.w.call('guided:start', p.folder, setup())
    mkdirSync(p.sceneDir(p.B.id), { recursive: true })
    writeFileSync(join(p.sceneDir(p.B.id), 'index.json'), '{ not json')
    expect(jobOf(await approveScene(p, p.A.id)).then).toBeNull()
  })

  it('a later scene\'s questions first run an earlier scene\'s waiting continuity, as its own job', async () => {
    const p = await jobsProject([sum('S.'), ents([]), chg(), qaReply(1)])
    // Approve A while the gate is held: its continuity cannot start and stays waiting.
    const release = p.w.gate.take('chat:1') as () => void
    const r = await approveScene(p, p.A.id)
    expect(r.ok && r.job).toBeNull()
    expect(recordOf(p, p.A.id).status).toBe('waiting')
    release()
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.C.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('done')
    expect(recordOf(p, p.A.id).status).toBe('saved')
    const order = p.w.jobEvents.filter((e) => e.status === 'done').map((e) => e.sceneId)
    expect(order).toEqual([p.A.id, p.C.id])
    expect(p.w.gate.busyReason()).toBeNull()
  })

  it('a failed earlier continuity does not hold a later scene back', async () => {
    const p = await jobsProject([sum('S.'), 'bad', chg(), qaReply(1)])
    await jobEnd(p.w, jobOf(await approveScene(p, p.A.id)).id)
    expect(recordOf(p, p.A.id).status).toBe('partial')
    const asked = p.w.script.requests.length
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.C.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('done')
    expect(p.w.script.requests.length).toBe(asked + 1)
  })
})

describe('Mid-job events (11.3)', () => {
  it('closing the project in the window mid-job: the job holds its own owner and still stores; catch-up from an offset', async () => {
    let release: () => void = () => undefined
    const p = await jobsProject([qaReply(2), planReply(), { text: 'Mara rowed into the grey.', chunks: 5 }, { text: 'The lamp was dark.', hold: new Promise<void>((r) => (release = r)) }, 'Oskar.'])
    const planId = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    await until(() => p.w.script.requests.length === 4)
    const part = await p.w.call<{ text: string; from: number; length: number; live: boolean }>('guided:versionText', p.folder, p.A.id, j.versionId, 5)
    expect(part).toMatchObject({ from: 5, live: true })
    expect(part.text).toBe('Mara rowed into the grey.'.slice(5))
    await p.w.novel.closeProject(p.folder)
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    expect(indexOf(p, p.A.id).versions).toHaveLength(1)
  })

  it('a phone may stop or dismiss a scene job only while it holds the project', async () => {
    let release: () => void = () => undefined
    const p = await jobsProject([{ text: qaReply(1), hold: new Promise<void>((r) => (release = r)) }])
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    await expect(p.w.callAs('phone-1', 'guided:abort', j.id)).rejects.toThrow('not open on this phone')
    await expect(p.w.callAs('phone-1', 'guided:dismiss', j.id)).rejects.toThrow('not open on this phone')
    await p.w.novel.openProject(p.folder, 'phone-1')
    await p.w.callAs('phone-1', 'guided:abort', j.id)
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('stopped')
    await p.w.callAs('phone-1', 'guided:dismiss', j.id)
    expect(await p.w.call<unknown[]>('guided:sceneJobs', p.folder)).toHaveLength(0)
  })
})

describe('Q&A concurrency (11.3)', () => {
  it('a second submit of the same round is stale; Use my answers stores a copy', async () => {
    const p = await jobsProject([qaReply(2), planReply(), planReply()])
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
    const submit = { roundId, answers: [{ kind: 'text', text: 'One' }, { kind: 'blank' }], extra: '' }
    const first = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit }))
    // While it runs, the other screen's submit is refused (busy); after it, stale.
    const during = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit })
    expect(during.ok).toBe(false)
    await jobEnd(p.w, first.id)
    expect(indexOf(p, p.A.id).step).toBe('plan')
    const later = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit: { ...submit, answers: [{ kind: 'text', text: 'Two' }, { kind: 'blank' }] } })
    expect(later).toMatchObject({ ok: false, reason: 'stale' })
  })
})

describe('More continuity (11.5)', () => {
  it("the chapter summary is saved on the chapter's last scene when every scene of it is approved", async () => {
    const p = await jobsProject([sum('A.'), ents([]), chg(), sum('B.'), ents([]), chg(), sum('Chapter one.')])
    await jobEnd(p.w, jobOf(await approveScene(p, p.A.id)).id)
    await jobEnd(p.w, jobOf(await approveScene(p, p.B.id, 'Oskar waited.')).id)
    const rec = recordOf(p, p.B.id)
    expect(rec.steps.chapter).toBe('done')
    const ch = (await p.w.novel.projectState(p.folder)).outline.chapters[0]
    expect(ch.summary).toBe('Chapter one.')
    expect(ch.summaryOf).not.toBe('')
  })

  it("an author edit of the chapter summary while the model writes one is kept; the item is skipped", async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([sum('A.'), ents([]), chg(), sum('B.'), ents([]), chg(), { text: sum('Chapter one.'), hold }])
    await jobEnd(p.w, jobOf(await approveScene(p, p.A.id)).id)
    const job = jobOf(await approveScene(p, p.B.id, 'Oskar waited.'))
    // The chapter request is out (the held reply): the author writes the chapter summary meanwhile.
    await until(() => p.w.script.requests.length === 7)
    const ch0 = (await p.w.novel.projectState(p.folder)).outline.chapters[0]
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setChapter', chapterId: ch0.id, field: 'summary', value: 'Mine.' }])
    release()
    await jobEnd(p.w, job.id)
    const it = recordOf(p, p.B.id).items.find((i) => i.kind === 'chapterSummary')
    expect(it?.status).toBe('skipped')
    expect(it?.label).toBe('Summary of Chapter 1')
    expect(it?.before).toEqual({ summary: ch0.summary, summaryOf: ch0.summaryOf })
    const ch = (await p.w.novel.projectState(p.folder)).outline.chapters[0]
    expect(ch.summary).toBe('Mine.')
  })

  it('plans 100 of 120 state changes; 20 are listed as not saved', async () => {
    const many = Array.from({ length: 120 }, (_, i) => ({ op: 'add', entity: 'Mara', kind: 'knows', value: `secret ${i + 1}`, about: null }))
    const p = await jobsProject([sum('S.'), ents([]), chg(many)])
    // 100 guarded writes, each fsynced: slow on Windows when the full suite shares the disk.
    await approvedA(p, 200_000)
    const items = recordOf(p, p.A.id).items.filter((i) => i.kind === 'stateAdd')
    expect(items.filter((i) => i.status === 'saved')).toHaveLength(100)
    expect(items.filter((i) => i.status === 'notSaved')).toHaveLength(20)
    expect((await p.w.novel.projectState(p.folder)).state?.facts).toHaveLength(100)
  }, 240_000)

  it('continuity runs on the setup\'s continuity model; the scene jobs on the project\'s', async () => {
    const p = await jobsProject([qaReply(1), sum('S.'), ents([]), chg()])
    await p.w.call('guided:start', p.folder, setup({ continuityModelId: 'm2', autoQuestions: false }))
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.B.id, kind: 'questions', mode: 'first' }))
    await jobEnd(p.w, q.id)
    await approvedA(p)
    expect(p.w.script.requests.map((r) => r.modelId)).toEqual(['m1', 'm2', 'm2', 'm2'])
  })
})

describe('Draft variants and changes (11.4)', () => {
  it('the whole draft method writes the scene in one request', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'The whole scene.'])
    await p.w.call('guided:start', p.folder, setup({ draftMethod: 'whole' }))
    const planId = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    expect(p.w.script.requests).toHaveLength(3)
    expect(indexOf(p, p.A.id).versions[0].beats).toBeNull()
  })

  it('Write it again makes a second version from "again", with the note', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'One.', 'Two.', 'Three.', 'Uno.', 'Dos.', 'Tres.'])
    const planId = await toPlan(p, p.A.id)
    await jobEnd(p.w, jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN })).id)
    const again = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'draft', planId, again: { note: 'In Spanish' } }))
    expect((await jobEnd(p.w, again.id)).status).toBe('done')
    const ix = indexOf(p, p.A.id)
    expect(ix.versions.map((v) => v.from)).toEqual(['draft', 'again'])
    expect(ix.versions[1].note).toBe('In Spanish')
    expect(ix.activeVersion).toBe(ix.versions[1].id)
  })

  it('a change of a part rewrites the selection widened to whole paragraphs', async () => {
    const text = 'One one.\n\nTwo two.\n\nThree.'
    const p = await jobsProject(['Deux deux.'])
    const v = await seedVersion(p, p.A.id, text)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'part', note: 'French', range: { from: 12, to: 15 } }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    expect((await view(p, p.A.id)).change?.edits).toEqual([{ paragraph: 1, from: 10, to: 18, newText: 'Deux deux.' }])
  })

  it('Change something makes a new plan from the note', async () => {
    const p = await jobsProject([qaReply(2), planReply(), planReply({ mood: 'calm' })])
    const planId = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'change', basePlanId: planId, note: 'Make it calm' }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const v = await view(p, p.A.id)
    expect(v.plan?.from).toBe('change')
    expect(v.plan?.note).toBe('Make it calm')
    expect(JSON.stringify(p.w.script.requests[2].messages)).toContain('Change only what this note asks: Make it calm')
  })
})
