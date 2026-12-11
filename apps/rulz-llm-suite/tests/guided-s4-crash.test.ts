// S4 engine phase 1, crash cases of 12.11 (docs/guided-writing-design.md 12.4, 12.5): the app stopped at every write
// of a continuity rerun (including the apply write that sets `replaced`) and of an Undo of a replacing item, then a
// fresh app on the same disk; the stale-snapshot cases; and an S3 (0.54.0) reader run over the files at each S4 crash
// point. Every write after the stop fails, as in a process that died (helpers/s4Harness).
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { guidedTextHash, newGuidedId, newSceneIndex, snapshotName, type GuidedContinuityItem, type GuidedContinuityRecord, type GuidedSceneIndex, type GuidedVersionMeta } from '../src/shared/guidedScene'
import { findScene } from '../src/shared/novelOutline'
import { wordCount } from '../src/shared/novelText'
import type { ApprovePoint } from '../src/main/guided/scenes'
import * as S3 from './helpers/s3GuidedScene'
import { cleanDirs } from './helpers/guidedScene'
import { recorderOn } from './helpers/recorderModes'
import { ended, indexOf, recordOf, restart, s4Project, waitFor, type Answers, type S4Project } from './helpers/s4Harness'

afterEach(cleanDirs)

const run1 = (): Answers => ({ summary: 'First.', entities: [], changes: [{ op: 'add', entity: 'Mara', kind: 'location', value: 'at sea', about: null }] })
const toRun2 = (a: Answers): void => {
  a.summary = 'Second.'
  a.changes = [{ op: 'add', entity: 'Mara', kind: 'location', value: 'on the rocks', about: null }]
}

async function seed(p: S4Project, text: string): Promise<{ versionId: string; textHash: string }> {
  const versionId = newGuidedId('v')
  const textHash = guidedTextHash(text)
  const fileBase = p.hashOf(p.A)
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, text)
    const meta: GuidedVersionMeta = { id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: wordCount(text), textHash, beats: null }
    await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [meta], activeVersion: versionId, fileBase })
  })
  return { versionId, textHash }
}

/** Run 1 approved and saved; returns its approval id. */
async function firstRun(p: S4Project): Promise<string> {
  const v = await seed(p, 'Mara rowed out at dawn.\n')
  const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
  if (!r.ok || !r.job) throw new Error(JSON.stringify(r))
  expect((await ended(p.w, r.job.id)).status).toBe('done')
  expect(recordOf(p, p.A.id).status).toBe('saved')
  return indexOf(p, p.A.id).approved!.id
}

const facts = async (p: S4Project) => (await p.w.novel.projectState(p.folder)).state?.facts ?? []
const sceneSummary = async (p: S4Project) => findScene((await p.w.novel.projectState(p.folder)).outline, p.A.id)?.scene.summary

/** Starts Update continuity on the edited file; waits for its job when one started (a dead app's job ends in error). */
async function update(p: S4Project): Promise<void> {
  const ix = indexOf(p, p.A.id)
  const r = await p.w
    .call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: ix.approved!.id, fileHash: p.hashOf(p.A) })
    .catch((e) => ({ ok: false, reason: 'error', error: String(e) }) as GuidedSceneResult)
  if (r.ok && r.job) await ended(p.w, r.job.id).catch(() => undefined)
  else await new Promise((res) => setTimeout(res, 50))
  // a job started by the step that died may still be running: let it end
  for (const j of p.w.jobEvents) await ended(p.w, j.id, 5000).catch(() => undefined)
}

/** After a restart: the settles a reader and a changing call run, then Retry or a new Update until saved. */
async function settleAndFinish(p: S4Project, oldApproval: string): Promise<string[]> {
  const notes: string[] = []
  await p.w.call('guided:scene', p.folder, p.A.id)
  await p.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' }).catch(() => undefined)
  await waitFor(() => (existsSync(join(p.sceneDir(p.A.id), 'continuity.json')) ? recordOf(p, p.A.id).status !== 'running' : true), 8000).catch(() => notes.push('record stayed running'))
  for (const j of p.w.jobEvents) await ended(p.w, j.id, 8000).catch(() => undefined)
  let ix = indexOf(p, p.A.id)
  if (ix.approving) notes.push('approving left set')
  if (ix.approved?.id === oldApproval) {
    notes.push('update cleared; ran again')
    await update(p)
    ix = indexOf(p, p.A.id)
  }
  const rec = recordOf(p, p.A.id)
  if (rec.status !== 'saved') {
    notes.push(`record ${rec.status}; Retry`)
    const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'continuity', approvalId: ix.approved!.id })
    if (r.ok && r.job) await ended(p.w, r.job.id)
    else notes.push(`retry refused: ${JSON.stringify(r)}`)
  }
  return notes
}

/** Invariants of a record: nothing pending; every replaced item has a live item that replaces it. */
function invariants(rec: GuidedContinuityRecord): string[] {
  const bad: string[] = []
  for (const i of rec.items) {
    if (i.pending) bad.push(`${i.id} pending`)
    if (i.status === 'replaced' && !rec.items.some((j) => j.replaces === i.id && (j.status === 'saved' || j.status === 'edited'))) bad.push(`${i.id} replaced with no live replacing item`)
  }
  return bad
}

describe('a crash at every write of a continuity rerun (12.5)', () => {
  it(
    'each stop, before or after the write, ends in the clean run\'s state after the next start (and Retry where needed)',
    async () => {
      // The clean run: which writes a rerun makes.
      const clean = await s4Project(run1())
      await firstRun(clean)
      toRun2(clean.answers)
      writeFileSync(clean.fileOf(clean.A), 'Mara reached the rocks.\n')
      const n0 = clean.w.killer.log.length
      await update(clean)
      const ops = clean.w.killer.log.slice(n0).map((c) => `${c.where}.${c.name}`)
      expect(ops.length).toBeGreaterThan(5)
      // The apply write that sets `replaced` is one of them.
      const replacedAt = clean.w.killer.log.slice(n0).findIndex((c) => c.name === 'writeContinuity' && (c.args[0] as GuidedContinuityRecord).items?.some((i) => i.status === 'replaced'))
      expect(replacedAt).toBeGreaterThanOrEqual(0)
      const cleanFact = (await facts(clean)).map((f) => [f.id, f.value])
      expect(cleanFact.map((f) => f[1])).toEqual(['on the rocks'])

      const failures: string[] = []
      for (let i = 0; i < ops.length; i++) {
        for (const mode of ['before', 'after'] as const) {
          const label = `#${i} ${ops[i]} ${mode}${i === replacedAt ? ' (sets replaced)' : ''}`
          try {
            const p = await s4Project(run1())
            const old = await firstRun(p)
            const factId = (await facts(p))[0].id
            toRun2(p.answers)
            writeFileSync(p.fileOf(p.A), 'Mara reached the rocks.\n')
            const m0 = p.w.killer.log.length
            p.w.killer.rule = (_c, n) => (n === m0 + i ? mode : null)
            await update(p)
            if (!p.w.killer.dead) {
              failures.push(`${label}: never reached`)
              continue
            }
            const p2 = await restart(p)
            const notes = await settleAndFinish(p2, old)
            const rec = recordOf(p2, p.A.id)
            const f = (await facts(p2)).map((x) => [x.id, x.value])
            const problems = [
              ...invariants(rec),
              ...(rec.status === 'saved' ? [] : [`status ${rec.status}`]),
              ...(JSON.stringify(f) === JSON.stringify([[factId, 'on the rocks']]) ? [] : [`facts ${JSON.stringify(f)}`]),
              ...((await sceneSummary(p2)) === 'Second.' ? [] : [`summary ${await sceneSummary(p2)}`]),
              ...(indexOf(p2, p.A.id).approved?.id !== old ? [] : ['not approved again'])
            ]
            if (problems.length) failures.push(`${label}: ${problems.join('; ')} [${notes.join('; ')}]`)
          } catch (e) {
            failures.push(`${label}: threw ${String(e)}`)
          }
        }
      }
      expect(failures, failures.join('\n')).toEqual([])
    },
    900_000
  )
})

describe('Undo of a replacing item, stopped at each of its three writes (12.5)', () => {
  for (const kind of ['stateEdit', 'summary'] as const) {
    it(
      `${kind}: the Undo either happened (earlier value back, the replaced item live again) or did not, never half`,
      async () => {
        const failures: string[] = []
        let count = -1
        for (let i = 0; count < 0 || i < count; i++) {
          for (const mode of ['before', 'after'] as const) {
            const p = await s4Project(run1())
            await firstRun(p)
            toRun2(p.answers)
            writeFileSync(p.fileOf(p.A), 'Mara reached the rocks.\n')
            await update(p)
            const rec = recordOf(p, p.A.id)
            const target = rec.items.find((x) => x.kind === kind && !x.carriedFrom && x.replaces)!
            const replaced = rec.items.find((x) => x.id === target.replaces)!
            const m0 = p.w.killer.log.length
            if (count < 0) {
              // first pass: count the Undo's writes without stopping
              const r = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: target.id, itemRev: target.rev })
              expect(r.ok, JSON.stringify(r)).toBe(true)
              // The Undo's own three writes. 0.56.0: under a recorder that leaves the approval's entry pending, the
              // call also writes training.json first (a recording try); those writes are stopped at too.
              expect(p.w.killer.log.slice(m0).filter((c) => c.name !== 'writeTraining').length).toBe(3)
              count = p.w.killer.log.length - m0
              if (!recorderOn()) expect(count).toBe(3)
              i = -1
              break
            }
            p.w.killer.rule = (_c, n) => (n === m0 + i ? mode : null)
            await p.w.call('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId, itemId: target.id, itemRev: target.rev }).catch(() => undefined)
            const p2 = await restart(p)
            await p2.w.call('guided:scene', p.folder, p.A.id)
            await waitFor(() => !recordOf(p2, p.A.id).items.some((x) => x.pending), 8000).catch(() => undefined)
            const now = recordOf(p2, p.A.id)
            const t = now.items.find((x) => x.id === target.id)!
            const r = now.items.find((x) => x.id === replaced.id)!
            const value = kind === 'summary' ? await sceneSummary(p2) : (await facts(p2))[0]?.value
            const undone = kind === 'summary' ? 'First.' : 'at sea'
            const kept = kind === 'summary' ? 'Second.' : 'on the rocks'
            const okUndone = t.status === 'undone' && r.status === 'saved' && value === undone
            const okKept = t.status === 'saved' && r.status === 'replaced' && value === kept
            const label = `write #${i} ${p.w.killer.log[m0 + i]?.name ?? '?'} ${mode}`
            if (!(okUndone || okKept) || invariants(now).length) failures.push(`${label}: item ${t.status}, replaced ${r.status}, value ${value}; ${invariants(now).join('; ')}`)
          }
        }
        expect(failures, failures.join('\n')).toEqual([])
      },
      300_000
    )
  }
})

describe('stale snapshots (12.4)', () => {
  it('a cleared Update\'s snapshot is never read: the second Update copies the record as it is now, under its own name', async () => {
    const p = await s4Project(run1())
    const old = await firstRun(p)
    toRun2(p.answers)
    writeFileSync(p.fileOf(p.A), 'Mara reached the rocks.\n')
    p.w.crash.at = 'afterSnapshot'
    await update(p)
    const dir = join(p.sceneDir(p.A.id), 'continuity-old')
    const firstIntent = indexOf(p, p.A.id).approving!.approvalId
    expect(readdirSync(dir)).toEqual([snapshotName(old, firstIntent)])
    // the file changes again: the replay clears the intent and removes its provisional snapshot
    writeFileSync(p.fileOf(p.A), 'A third text.\n')
    const p2 = await restart(p)
    await p2.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    expect(indexOf(p2, p.A.id)).toMatchObject({ approving: null, approved: { id: old } })
    expect(readdirSync(dir)).toEqual([])
    // the author undoes and edits items of the old record
    let rec = recordOf(p2, p.A.id)
    const sum = rec.items.find((x) => x.kind === 'summary')!
    expect((await p2.w.call<GuidedSceneResult>('guided:editItem', { folder: p.folder, sceneId: p.A.id, approvalId: old, itemId: sum.id, itemRev: sum.rev, value: { kind: 'text', text: 'Edited by me.' } })).ok).toBe(true)
    rec = recordOf(p2, p.A.id)
    const fact = rec.items.find((x) => x.kind === 'stateAdd')!
    expect((await p2.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: old, itemId: fact.id, itemRev: fact.rev })).ok).toBe(true)
    const now = recordOf(p2, p.A.id)
    // a second Update
    await update(p2)
    const ix = indexOf(p2, p.A.id)
    const second = ix.approved!.id
    expect(second).not.toBe(firstIntent)
    expect(readdirSync(dir)).toEqual([snapshotName(old, second)])
    const snap = JSON.parse(readFileSync(join(dir, snapshotName(old, second)), 'utf8'))
    expect(snap.supersededBy).toBe(second)
    expect(snap.items.map((x: GuidedContinuityItem) => [x.id, x.status, x.rev])).toEqual(now.items.map((x) => [x.id, x.status, x.rev]))
    // carried: the edited summary (live) is carried, the undone stateAdd is not
    const rerun = recordOf(p2, p.A.id)
    expect(rerun.previous).toEqual({ approvalId: old })
    const carried = rerun.items.filter((x) => x.carriedFrom === old)
    expect(carried.map((x) => x.id)).toContain(sum.id)
    expect(carried.map((x) => x.id)).not.toContain(fact.id)
  })

  it('a provisional snapshot left by a stop between its removal and the index write is removed by the next call, never read', async () => {
    const p = await s4Project(run1())
    const old = await firstRun(p)
    toRun2(p.answers)
    writeFileSync(p.fileOf(p.A), 'Mara reached the rocks.\n')
    p.w.crash.at = 'afterSnapshot'
    await update(p)
    const dir = join(p.sceneDir(p.A.id), 'continuity-old')
    const firstIntent = indexOf(p, p.A.id).approving!.approvalId
    writeFileSync(p.fileOf(p.A), 'A third text.\n')
    // the clearing call stops at the snapshot removal (so the snapshot is still there, and approving too)
    const p2 = await restart(p)
    p2.w.killer.rule = (c) => (c.name === 'removeSnapshot' ? 'before' : null)
    await p2.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' }).catch(() => undefined)
    expect(readdirSync(dir)).toEqual([snapshotName(old, firstIntent)])
    const p3 = await restart(p)
    // edit an item of the old record after the next call has cleared everything
    await p3.w.call('guided:cancelReopen', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-zzzzzzzzzz' })
    expect(readdirSync(dir)).toEqual([])
    const rec = recordOf(p3, p.A.id)
    const sum = rec.items.find((x) => x.kind === 'summary')!
    expect((await p3.w.call<GuidedSceneResult>('guided:editItem', { folder: p.folder, sceneId: p.A.id, approvalId: old, itemId: sum.id, itemRev: sum.rev, value: { kind: 'text', text: 'Mine.' } })).ok).toBe(true)
    await update(p3)
    const second = indexOf(p3, p.A.id).approved!.id
    const snap = JSON.parse(readFileSync(join(dir, snapshotName(old, second)), 'utf8'))
    expect(snap.items.find((x: GuidedContinuityItem) => x.id === sum.id).status).toBe('edited')
    expect(recordOf(p3, p.A.id).items.find((x) => x.id === sum.id)).toMatchObject({ carriedFrom: old })
  })
})

describe('an S3 (0.54.0) reader over the files at each S4 crash point (12.10)', () => {
  /** What S3's parsers say of the scene's index and record. */
  function s3Reads(p: S4Project): { index: 'ok' | string; record: 'ok' | string | null } {
    const ix = S3.parseSceneIndex(readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8'), p.A.id) as { index?: unknown; damaged?: string }
    const recPath = join(p.sceneDir(p.A.id), 'continuity.json')
    const rec = existsSync(recPath) ? (S3.parseContinuity(readFileSync(recPath, 'utf8')) as { record?: unknown; damaged?: string }) : null
    return { index: ix.index ? 'ok' : (ix.damaged as string), record: rec === null ? null : rec.record ? 'ok' : (rec.damaged as string) }
  }

  it('S3 reads every S4 file written at format 1: a first approval with Recording off, and a finished run', async () => {
    const p = await s4Project(run1())
    await firstRun(p)
    expect(s3Reads(p)).toEqual({ index: 'ok', record: 'ok' })
    expect(S3.GUIDED_SCENE_FORMAT).toBe(1)
  })

  const points: ApprovePoint[] = ['afterApproving', 'afterSnapshot', 'afterRecord', 'after1b']
  for (const flow of ['update', 'reopen'] as const) {
    for (const at of points) {
      it(`${flow === 'update' ? 'Update continuity' : 'Approve after Reopen'} stopped at ${at}: S3 refuses the format 2 index (the scene blocked, no S3 replay)`, async () => {
        const rec = { enabled: true, writeApproval: async () => 'done' as const }
        const p = await s4Project(run1(), { recorder: rec })
        const old = await firstRun(p)
        if (flow === 'update') {
          writeFileSync(p.fileOf(p.A), 'Mara reached the rocks.\n')
          p.w.crash.at = at
          await update(p)
        } else {
          expect((await p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: old, fileHash: p.hashOf(p.A) })).ok).toBe(true)
          const ix = indexOf(p, p.A.id)
          const v = ix.versions[0]
          p.w.crash.at = at
          await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.id, textHash: v.textHash, force: false }).catch(() => undefined)
        }
        const ix = JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8')) as GuidedSceneIndex
        expect(ix.approving).not.toBeNull()
        const r = s3Reads(p)
        expect(r.index).toMatch(/newer RulZ LLM Suite/)
        if (at === 'afterRecord' || at === 'after1b') expect(r.record).toMatch(/newer RulZ LLM Suite/)
      })
    }
  }

  for (const at of ['afterApproving', 'afterManuscript'] as ApprovePoint[]) {
    it(`a first approval with Recording on, stopped at ${at}: S3 refuses the index (format 2 while the intent is set)`, async () => {
      const p = await s4Project(run1(), { recorder: { enabled: true, writeApproval: async () => 'done' } })
      const v = await seed(p, 'Mara rowed out at dawn.\n')
      p.w.crash.at = at
      await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
      expect(s3Reads(p).index).toMatch(/newer RulZ LLM Suite/)
      // after the replay finished it, S3 reads it again
      const p2 = await restart(p, { recorder: { enabled: true, writeApproval: async () => 'done' } })
      await p2.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })
      expect(s3Reads(p2).index).toBe('ok')
    })
  }

  it('a first approval with Recording off, stopped at afterApproving: S3 reads the index and its replay rows apply', async () => {
    const p = await s4Project(run1())
    // 0.56.0: Recording off for real (under an enabled recorder an "on" first approval writes format 2, 12.8).
    await p.w.novel.projectPatch(p.folder, { recording: false } as never)
    const v = await seed(p, 'Mara rowed out at dawn.\n')
    p.w.crash.at = 'afterApproving'
    await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
    const r = S3.parseSceneIndex(readFileSync(join(p.sceneDir(p.A.id), 'index.json'), 'utf8'), p.A.id) as { index?: GuidedSceneIndex }
    expect(r.index?.approving?.approvalId).toBeTruthy()
  })
})
