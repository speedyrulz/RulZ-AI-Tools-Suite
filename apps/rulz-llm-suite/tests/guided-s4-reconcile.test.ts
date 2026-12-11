// S4 (12.4) Reconcile: the verdict for every item kind (the novel holds the new value, the earlier one, or neither),
// an applied-but-unmarked entry found by its guided_item marker (a working Undo), and the other places planned items
// are dropped: Stop continuity (abandons them) and Retry's Record (replaces a step's planned items).
import { existsSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { guidedTextHash, newSceneIndex, type GuidedContinuityItem, type GuidedContinuityRecord, type GuidedSceneJob } from '../src/shared/guidedScene'
import type { NovelProjectState, StateFact } from '../src/shared/novel'
import { plannedVerdict } from '../src/main/guided/continuity'
import type { GuidedRecordTry } from '../src/main/guided/trainingEntries'
import { cleanDirs } from './helpers/guidedScene'
import { ended, indexOf, recordOf, restart, s4Project, waitFor, type S4Project } from './helpers/s4Harness'
import { serialized } from '../src/main/novel/files'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'

async function seedA(p: S4Project): Promise<{ versionId: string; textHash: string }> {
  const versionId = 'v-0000000001'
  const textHash = guidedTextHash(TEXT)
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, TEXT)
    await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash, beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
  })
  return { versionId, textHash }
}

/** Approves A; `failMark` fails (once) the record write that marks the first item of that kind saved. */
async function approveA(p: S4Project, failMark: GuidedContinuityItem['kind'] | null): Promise<GuidedSceneJob | null> {
  const v = await seedA(p)
  let once = false
  p.w.killer.rule = (c) => {
    if (!failMark || once || c.name !== 'writeContinuity') return null
    if (!(c.args[0] as GuidedContinuityRecord).items.some((i) => i.kind === failMark && i.status === 'saved')) return null
    once = true
    return 'fail'
  }
  const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
  expect(r.ok, JSON.stringify(r)).toBe(true)
  const job = r.ok && r.job ? await ended(p.w, r.job.id) : null
  p.w.killer.rule = null
  if (failMark) expect(once).toBe(true)
  return job
}

describe('the verdict of every item kind', () => {
  const fact = (over: Partial<StateFact> = {}): StateFact => ({ id: 'faaaaaa', entity: 'mara', kind: 'location', value: 'the boat', about: '', from: 's-aaaaaaaaa', until: null, ...over })
  const st = (o: { summary?: string; summaryOf?: string; chapter?: string; facts?: StateFact[] }): NovelProjectState =>
    ({
      folder: 'x',
      outline: { chapters: [{ id: 'c-aaaaaaaaa', title: 'One', summary: o.chapter ?? '', summaryOf: o.chapter ? 'h' : '', scenes: [{ id: 's-aaaaaaaaa', title: 'A', file: 'a.md', summary: o.summary ?? '', summaryOf: o.summaryOf ?? '' }] }] },
      state: { facts: o.facts ?? [] }
    }) as unknown as NovelProjectState
  const it0 = (kind: GuidedContinuityItem['kind'], target: unknown, before: unknown, after: unknown, extra: Partial<GuidedContinuityItem> = {}): GuidedContinuityItem =>
    ({ id: 'k-aaaaaaaaaa', kind, label: 'x', status: 'planned', rev: 0, reason: null, target, before, after, savedAt: null, pending: null, ...extra }) as GuidedContinuityItem
  const none = new Map<string, string>()

  it('summary', () => {
    const i = it0('summary', { kind: 'scene', sceneId: 's-aaaaaaaaa' }, { summary: '', summaryOf: '' }, { summary: 'New.', summaryOf: 'h1' })
    expect(plannedVerdict(st({ summary: 'New.', summaryOf: 'h1' }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({}), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
    expect(plannedVerdict(st({ summary: 'Author.' }), 's-aaaaaaaaa', i, none).kind).toBe('changed')
  })
  it('chapter summary', () => {
    const i = it0('chapterSummary', { kind: 'chapter', chapterId: 'c-aaaaaaaaa' }, { summary: '', summaryOf: '' }, { summary: 'Recap.', summaryOf: 'h' })
    expect(plannedVerdict(st({ chapter: 'Recap.' }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({}), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
    expect(plannedVerdict(st({ chapter: 'Other.' }), 's-aaaaaaaaa', i, none).kind).toBe('changed')
  })
  it('entry: found by its marker (entry id and the hash of what the try wrote), else not applied', () => {
    const i = it0('entry', { kind: 'entry', entryId: null }, null, { name: 'Oskar', kind: 'character', aliases: [], description: 'd', text: 'body', hash: null })
    const v = plannedVerdict(st({}), 's-aaaaaaaaa', i, new Map([['k-aaaaaaaaaa', 'oskar']]))
    expect(v).toMatchObject({ kind: 'saved', patch: { target: { kind: 'entry', entryId: 'oskar' } } })
    expect(((v as { patch: { after: { hash: string } } }).patch.after.hash)).toMatch(/^[0-9a-f]{64}$/)
    expect(plannedVerdict(st({}), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
  })
  it('stateAdd (the fact id was chosen at record time)', () => {
    const f = fact()
    const i = it0('stateAdd', { kind: 'fact', factId: f.id }, null, f)
    expect(plannedVerdict(st({ facts: [f] }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({}), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
    expect(plannedVerdict(st({ facts: [fact({ value: 'ashore' })] }), 's-aaaaaaaaa', i, none).kind).toBe('changed')
  })
  it('stateEdit', () => {
    const i = it0('stateEdit', { kind: 'fact', factId: 'faaaaaa' }, fact(), fact({ value: 'ashore' }))
    expect(plannedVerdict(st({ facts: [fact({ value: 'ashore' })] }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({ facts: [fact()] }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
    expect(plannedVerdict(st({ facts: [fact({ value: 'home' })] }), 's-aaaaaaaaa', i, none).kind).toBe('changed')
  })
  it('a fact item compares only the fields it set: a later end or other change elsewhere does not make it read as changed', () => {
    const add = it0('stateAdd', { kind: 'fact', factId: 'faaaaaa' }, null, fact())
    expect(plannedVerdict(st({ facts: [fact({ until: 's-bbbbbbbbb' })] }), 's-aaaaaaaaa', add, none)).toEqual({ kind: 'saved' })
    const edit = it0('stateEdit', { kind: 'fact', factId: 'faaaaaa' }, fact(), fact({ value: 'ashore' }))
    expect(plannedVerdict(st({ facts: [fact({ value: 'ashore', until: 's-bbbbbbbbb' })] }), 's-aaaaaaaaa', edit, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({ facts: [fact({ until: 's-bbbbbbbbb' })] }), 's-aaaaaaaaa', edit, none)).toEqual({ kind: 'unapplied' })
  })
  it('stateEnd', () => {
    const i = it0('stateEnd', { kind: 'fact', factId: 'faaaaaa' }, { until: null }, { until: 's-aaaaaaaaa' })
    expect(plannedVerdict(st({ facts: [fact({ until: 's-aaaaaaaaa' })] }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'saved' })
    expect(plannedVerdict(st({ facts: [fact()] }), 's-aaaaaaaaa', i, none)).toEqual({ kind: 'unapplied' })
    expect(plannedVerdict(st({ facts: [fact({ until: 's-bbbbbbbbb' })] }), 's-aaaaaaaaa', i, none).kind).toBe('changed')
    expect(plannedVerdict(st({}), 's-aaaaaaaaa', i, none).kind).toBe('changed')
  })
})

describe('fourth review round', () => {
  it('1. a bible folder that cannot be read refuses the supersede (an entry is never counted absent); nothing of the new approval is written', async () => {
    const p = await s4Project({ summary: 'S.', entities: [{ name: 'Oskar Lind' }], changes: [] })
    await approveA(p, 'entry')
    const bible = join(p.folder, 'bible')
    const aside = join(p.folder, 'bible-aside')
    renameSync(bible, aside)
    writeFileSync(bible, 'not a folder') // readdir now fails with ENOTDIR, not ENOENT
    const approvalId = indexOf(p, p.A.id).approved!.id
    const before = readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')
    const r1 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r1).toMatchObject({ ok: false, reason: 'busy' })
    if (!r1.ok && 'message' in r1) expect(r1.message).toMatch(/^Continuity for this scene could not be finished: The story bible could not be read/)
    expect(readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')).toBe(before)
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('planned')
    rmSync(bible)
    renameSync(aside, bible)
    const r2 = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r2.ok, JSON.stringify(r2)).toBe(true)
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('saved')
  }, 60_000)

  it('1b. the bible scan waits for an in-app entry save that holds the entry\'s file lock (it never reads it half-way)', async () => {
    const p = await s4Project({ summary: 'S.', entities: [{ name: 'Oskar Lind' }], changes: [] })
    await approveA(p, 'entry')
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('planned')
    const bible = join(p.folder, 'bible')
    const file = readdirSync(bible).find((n) => readFileSync(join(bible, n), 'utf8').includes('guided_item'))!
    const path = join(bible, file)
    const marked = readFileSync(path, 'utf8')
    // a save in progress (as saveFile holds the file's lock): the file is without its marker until the save ends
    let release: () => void = () => undefined
    let held = false
    const saving = serialized(path, async () => {
      writeFileSync(path, marked.replace(/^guided_item:.*\n/m, ''))
      held = true
      await new Promise<void>((r) => (release = r))
      writeFileSync(path, marked)
    })
    await waitFor(() => held)
    const approvalId = indexOf(p, p.A.id).approved!.id
    const reopening = p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    await new Promise((r) => setTimeout(r, 300))
    release()
    await saving
    const r = await reopening
    expect(r.ok, JSON.stringify(r)).toBe(true)
    // the scan read the file after the save: the marker was found, the item is saved with its Undo
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('saved')
  }, 60_000)

  it('2. a replay queued by a view read before a Reopen runs after it and does nothing (the record was reconciled)', async () => {
    let release: (() => void) | null = null
    let calls = 0
    const rec = {
      enabled: true,
      writeApproval: async (): Promise<GuidedRecordTry> => {
        calls++
        if (calls === 2) await new Promise<void>((r) => (release = r))
        return 'retry'
      }
    }
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] }, { recorder: rec })
    await approveA(p, null)
    expect(calls).toBe(1)
    const fact: StateFact = { id: 'fzzzzzz', entity: 'mara', kind: 'location', value: 'the lighthouse', about: '', from: p.A.id, until: null }
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      const planned = { id: 'k-unappl0001', kind: 'stateAdd', label: 'Adds: lighthouse', status: 'planned', rev: 0, reason: null, target: { kind: 'fact', factId: fact.id }, before: null, after: fact, savedAt: null, pending: null } as GuidedContinuityItem
      await tx.writeContinuity({ ...r, status: 'running', runId: 'run-crashed01', steps: { ...r.steps, state: 'recorded' }, items: [...r.items, planned] })
    })
    const approvalId = indexOf(p, p.A.id).approved!.id
    // the Reopen starts and waits in its supersede recording try (on the queue)
    const reopening = p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    await waitFor(() => release !== null)
    // a view read now sees the crashed record and queues its replay, behind the Reopen
    await p.w.call('guided:scene', p.folder, p.A.id)
    ;(release as unknown as () => void)()
    const r = await reopening
    expect(r.ok, JSON.stringify(r)).toBe(true)
    await new Promise((res) => setTimeout(res, 300))
    const facts = ((await p.w.novel.projectState(p.folder)).state?.facts ?? []).map((f) => f.id)
    expect(facts).not.toContain(fact.id)
    expect(recordOf(p, p.A.id).items.find((i) => i.id === 'k-unappl0001')?.status).toBe('planned')
  }, 60_000)

  /**
   * Lands `change` just before the reconcile's scene step takes the project chain: the moment between a separate novel
   * read and the step (where 0.55.0's first reconcile read the outline and state). The verdict must be the one the
   * novel holds when the step writes it.
   */
  const beforeReconcileStep = (p: S4Project, change: () => Promise<unknown>): void => {
    const real = p.w.novel.withScene.bind(p.w.novel)
    let n = 0
    // The supersede's settle takes the scene step twice before its own step 1: the leftover intent (1), the reconcile (2).
    p.w.novel.withScene = (async (f: string, id: string, fn: never) => {
      if (++n === 2) await change()
      return real(f, id, fn)
    }) as typeof p.w.novel.withScene
  }

  it('3. an outline change landing just before the reconcile step: the verdict follows the outline at write time', async () => {
    const p = await s4Project({ summary: 'Mara rows out.', entities: [], changes: [] })
    await approveA(p, 'summary')
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')?.status).toBe('planned')
    const approvalId = indexOf(p, p.A.id).approved!.id
    beforeReconcileStep(p, () => p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.A.id, field: 'summary', value: 'Author.' }]))
    const r = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    // the author's summary is there now: the item is closed as changed outside (a read from before would say saved)
    const st = await p.w.novel.projectState(p.folder)
    expect(st.outline.chapters[0].scenes[0].summary).toBe('Author.')
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')?.status).toBe('skipped')
  }, 60_000)

  it('3. a state change landing just before the reconcile step: the verdict follows state.json at write time', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await approveA(p, null)
    const fact = { id: 'fzzzzzz', entity: 'mara', kind: 'location', value: 'the lighthouse', about: null, from: p.A.id, until: null } as unknown as StateFact
    const added = await p.w.novel.statePatch(p.folder, [{ op: 'add', fact }])
    expect(added.rejected).toEqual([])
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      const planned = { id: 'k-applied001', kind: 'stateAdd', label: 'Adds: lighthouse', status: 'planned', rev: 0, reason: null, target: { kind: 'fact', factId: fact.id }, before: null, after: fact, savedAt: null, pending: null } as GuidedContinuityItem
      await tx.writeContinuity({ ...r, status: 'partial', runId: null, steps: { ...r.steps, state: 'recorded' }, items: [...r.items, planned] })
    })
    const approvalId = indexOf(p, p.A.id).approved!.id
    beforeReconcileStep(p, () => p.w.novel.statePatch(p.folder, [{ op: 'edit', factId: fact.id, changes: { value: 'the harbour' } }]))
    const r = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(recordOf(p, p.A.id).items.find((i) => i.id === 'k-applied001')?.status).toBe('skipped')
  }, 60_000)
})

describe('the read-triggered replay of a crashed record', () => {
  it('starts once per app run for a scene and runId, however many reads; an author changing call allows one more', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await approveA(p, null)
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...r, status: 'running', runId: 'run-crashed01' })
    })
    // every replay write fails, as on a disk that refuses it: the record stays running
    let tries = 0
    p.w.killer.rule = (c) => (c.name === 'writeContinuity' ? (tries++, 'fail') : null)
    const pause = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
    for (let i = 0; i < 3; i++) await p.w.call('guided:scene', p.folder, p.A.id)
    await waitFor(() => tries >= 1)
    await pause(200)
    for (let i = 0; i < 3; i++) await p.w.call('guided:scene', p.folder, p.A.id)
    await pause(200)
    expect(tries).toBe(1)
    expect(recordOf(p, p.A.id).status).toBe('running')
    await p.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    await p.w.call('guided:scene', p.folder, p.A.id)
    await waitFor(() => tries >= 2)
    await pause(200)
    await p.w.call('guided:scene', p.folder, p.A.id)
    await pause(200)
    expect(tries).toBe(2)
  }, 60_000)

  it('a record left running with no runId (an older replay that crashed) is ended on read, never replayed; Retry works again', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await approveA(p, null)
    const fact = { id: 'fzzzzzz', entity: 'mara', kind: 'location', value: 'the lighthouse', about: null, from: p.A.id, until: null } as unknown as StateFact
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      const planned = { id: 'k-unappl0001', kind: 'stateAdd', label: 'Adds: lighthouse', status: 'planned', rev: 0, reason: null, target: { kind: 'fact', factId: fact.id }, before: null, after: fact, savedAt: null, pending: null } as GuidedContinuityItem
      await tx.writeContinuity({ ...r, status: 'running', runId: null, steps: { ...r.steps, state: 'recorded' }, items: [...r.items, planned] })
    })
    await p.w.call('guided:scene', p.folder, p.A.id)
    await waitFor(() => recordOf(p, p.A.id).status !== 'running')
    const rec = recordOf(p, p.A.id)
    expect(rec.runId).toBeNull()
    // nothing applied: the unapplied item stays planned, for Retry
    expect(rec.items.find((i) => i.id === 'k-unappl0001')?.status).toBe('planned')
    expect(((await p.w.novel.projectState(p.folder)).state?.facts ?? []).map((f) => f.id)).not.toContain(fact.id)
    const { checkSceneAction, sceneActionFacts } = await import('../src/shared/guidedScene')
    const view = (await p.w.call('guided:scene', p.folder, p.A.id)) as never
    expect(checkSceneAction(sceneActionFacts(view), 'retryContinuity', false).ok).toBe(true)
  }, 60_000)

  it('a crash during a replay keeps the run\'s runId, so the next app run replays it again', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await approveA(p, null)
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const r = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...r, status: 'running', runId: 'run-crashed01' })
    })
    // the app dies right after the replay's start write
    p.w.killer.rule = (c) => (c.name === 'writeContinuity' ? 'after' : null)
    await p.w.call('guided:scene', p.folder, p.A.id)
    await waitFor(() => p.w.killer.dead)
    await new Promise((r) => setTimeout(r, 100))
    expect(recordOf(p, p.A.id)).toMatchObject({ status: 'running', runId: 'run-crashed01' })
    const q = await restart(p)
    await q.w.call('guided:scene', q.folder, q.A.id)
    await waitFor(() => recordOf(q, q.A.id).status !== 'running')
    expect(recordOf(q, q.A.id).runId).toBeNull()
  }, 60_000)
})

describe('reconcile where planned items are dropped or superseded', () => {
  for (const action of ['reopen', 'updateContinuity'] as const) {
    it(`${action}: a stopped record with a stale pending op on another item never applies its planned item`, async () => {
      const p = await s4Project({ summary: 'Mara rows out.', entities: [], changes: [] })
      await approveA(p, null)
      const { pendingOpFor } = await import('../src/shared/guidedScene')
      await p.w.store.scene(p.folder, p.A.id, async (tx) => {
        const rec = (await tx.read()).continuity as GuidedContinuityRecord
        const fact: StateFact = { id: 'fzzzzzz', entity: 'mara', kind: 'location', value: 'the lighthouse', about: '', from: p.A.id, until: null }
        const planned = { id: 'k-unappl0001', kind: 'stateAdd', label: 'Adds: lighthouse', status: 'planned', rev: 0, reason: null, target: { kind: 'fact', factId: fact.id }, before: null, after: fact, savedAt: null, pending: null } as GuidedContinuityItem
        const items = rec.items.map((i) => (i.kind === 'summary' ? { ...i, pending: pendingOpFor(i, 'undo', tx.now(), {}) } : i))
        await tx.writeContinuity({ ...rec, status: 'partial', runId: null, steps: { ...rec.steps, state: 'recorded' }, items: [...items, planned] })
      })
      expect((await p.w.store.readScene(p.folder, p.A.id)).continuityDamaged).toBeFalsy()
      if (action === 'updateContinuity') writeFileSync(p.fileOf(p.A), 'Mara rowed out, alone.\n')
      const r = await p.w.call<GuidedSceneResult>(`guided:${action}`, { folder: p.folder, sceneId: p.A.id, approvalId: indexOf(p, p.A.id).approved!.id, fileHash: p.hashOf(p.A) })
      expect(r.ok, JSON.stringify(r)).toBe(true)
      if (r.ok && r.job) await ended(p.w, r.job.id)
      const facts = ((await p.w.novel.projectState(p.folder)).state?.facts ?? []).map((f) => f.id)
      expect(facts).not.toContain('fzzzzzz')
    }, 60_000)
  }

  it('an entry applied but not marked: Reopen marks it saved with its entry id, and its Undo removes the entry', async () => {
    const p = await s4Project({ summary: 'S.', entities: [{ name: 'Oskar Lind' }], changes: [] })
    await approveA(p, 'entry')
    const bible = join(p.folder, 'bible')
    const made = readdirSync(bible).filter((n) => /oskar/i.test(n))
    expect(made).toHaveLength(1)
    expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')?.status).toBe('planned')
    const approvalId = indexOf(p, p.A.id).approved!.id
    const r = await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId, fileHash: p.hashOf(p.A) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const item = recordOf(p, p.A.id).items.find((i) => i.kind === 'entry')!
    expect(item).toMatchObject({ status: 'saved', target: { kind: 'entry', entryId: made[0].replace(/\.md$/, '') } })
    const u = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId, itemId: item.id, itemRev: item.rev })
    expect(u.ok, JSON.stringify(u)).toBe(true)
    expect(existsSync(join(bible, made[0]))).toBe(false)
  }, 60_000)

  it('Stop continuity: an applied-but-unmarked item is marked saved (keeps its Undo), not abandoned', async () => {
    const p = await s4Project({ summary: 'Mara rows out.', entities: [], changes: [] })
    await approveA(p, 'summary')
    const rec0 = recordOf(p, p.A.id)
    expect(rec0.items.find((i) => i.kind === 'summary')?.status).toBe('planned')
    const r = await p.w.call<GuidedSceneResult>('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: rec0.approvalId })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    const rec = recordOf(p, p.A.id)
    expect(rec.status).toBe('ended')
    expect(rec.items.find((i) => i.kind === 'summary')?.status).toBe('saved')
  }, 60_000)

  it("Retry's Record of a step: its applied-but-unmarked planned item is marked saved first, not wiped", async () => {
    const p = await s4Project({ summary: 'Mara rows out.', entities: [], changes: [] })
    await approveA(p, 'summary')
    // the step as a failed one, its item still planned (as a step left failed with items would be)
    const id0 = recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')!.id
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      const rec = (await tx.read()).continuity as GuidedContinuityRecord
      await tx.writeContinuity({ ...rec, status: 'failed', runId: null, steps: { ...rec.steps, summary: 'failed' } })
    })
    const j = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'continuity', approvalId: indexOf(p, p.A.id).approved!.id })
    expect(j.ok, JSON.stringify(j)).toBe(true)
    if (j.ok && j.job) await ended(p.w, j.job.id)
    const rec = recordOf(p, p.A.id)
    expect(rec.items.find((i) => i.id === id0)?.status).toBe('saved')
  }, 60_000)
})
