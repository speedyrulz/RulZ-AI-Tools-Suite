// S4 (12.4) the old record's reconcile, as a table: every old-record state (running, partial, failed, blocked,
// stopped, saved) x with / without an item applied but not marked, for Reopen, Update continuity and Approve after
// Reopen, each on a first attempt (the first scene write fails: refused, nothing of the new approval written) and a
// second (it proceeds). Asserts: no live Undo is lost, an unapplied planned item is never applied, a refusal at the
// first scene write leaves index, record and snapshots byte-identical (no earlier settle wrote anything here; in
// general a refusal may follow settles that did write), and every state (blocked included) proceeds.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { guidedTextHash, newSceneIndex, type GuidedContinuityItem, type GuidedContinuityRecord } from '../src/shared/guidedScene'
import { sha256 } from '../src/main/novel/files'
import { cleanDirs } from './helpers/guidedScene'
import { ended, indexOf, recordOf, s4Project, type S4Project } from './helpers/s4Harness'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'
const SUMMARY = 'Mara rows out.'
const FACT_ID = 'fzzzzzz'

type State = 'running' | 'partial' | 'failed' | 'blocked' | 'stopped' | 'saved'
type Action = 'reopen' | 'updateContinuity' | 'approveAfterReopen'
const STATES: State[] = ['running', 'partial', 'failed', 'blocked', 'stopped', 'saved']
const ACTIONS: Action[] = ['reopen', 'updateContinuity', 'approveAfterReopen']

const facts = async (p: S4Project): Promise<string[]> => ((await p.w.novel.projectState(p.folder)).state?.facts ?? []).map((f) => f.id)
const summaryOfA = async (p: S4Project): Promise<string> => (await p.w.novel.projectState(p.folder)).outline.chapters[0].scenes.find((s) => s.id === p.A.id)!.summary

/** index.json, continuity.json and every snapshot file, byte for byte. */
function files(p: S4Project): Record<string, string> {
  const dir = p.sceneDir(p.A.id)
  const out: Record<string, string> = {
    index: readFileSync(join(dir, 'index.json'), 'utf8'),
    record: readFileSync(join(dir, 'continuity.json'), 'utf8')
  }
  const old = join(dir, 'continuity-old')
  if (existsSync(old)) for (const n of readdirSync(old)) out[`old/${n}`] = readFileSync(join(old, n), 'utf8')
  return out
}

/** A approved, its continuity run done (the summary item saved). */
async function approvedA(): Promise<S4Project> {
  const p = await s4Project({ summary: SUMMARY, entities: [], changes: [] })
  const versionId = 'v-0000000001'
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, TEXT)
    await tx.writeIndex({ ...newSceneIndex(p.A.id, 'review', now), versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 9, textHash: guidedTextHash(TEXT), beats: null }], activeVersion: versionId, fileBase: p.hashOf(p.A) })
  })
  const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId, textHash: guidedTextHash(TEXT), force: false })
  expect(r.ok, JSON.stringify(r)).toBe(true)
  if (r.ok && r.job) await ended(p.w, r.job.id)
  expect(recordOf(p, p.A.id).items.find((i) => i.kind === 'summary')?.status).toBe('saved')
  expect(await summaryOfA(p)).toBe(SUMMARY)
  return p
}

/**
 * Puts the current record into `state`: always one planned item proven not applied (a fact not in the novel), and
 * with `applied` the summary item back to planned while the novel holds its value (its mark lost).
 */
async function setState(p: S4Project, state: State, applied: boolean): Promise<string> {
  let summaryId = ''
  await p.w.store.scene(p.folder, p.A.id, async (tx) => {
    const rec = (await tx.read()).continuity as GuidedContinuityRecord
    const unapplied: GuidedContinuityItem = {
      id: 'k-unappl0001',
      kind: 'stateAdd',
      label: 'Adds: Mara is at the lighthouse',
      status: 'planned',
      rev: 0,
      reason: null,
      target: { kind: 'fact', factId: FACT_ID },
      before: null,
      after: { id: FACT_ID, entity: 'mara', kind: 'location', value: 'the lighthouse', about: '', from: p.A.id, until: null },
      savedAt: null,
      pending: null
    } as GuidedContinuityItem
    const items = rec.items.map((i) => {
      if (i.kind !== 'summary') return i
      summaryId = i.id
      return applied ? { ...i, status: 'planned' as const, savedAt: null } : i
    })
    // stopped: what a Stop before anything was saved leaves (waiting, runId null); partial is a Stop after some were
    const status: GuidedContinuityRecord['status'] = state === 'stopped' ? 'waiting' : state
    const runId = state === 'running' ? 'run-crashed01' : null
    const steps = { ...rec.steps, state: 'recorded' as const, ...(applied ? { summary: 'recorded' as const } : {}) }
    await tx.writeContinuity({ ...rec, status, runId, steps, items: [...items, unapplied] })
  })
  return summaryId
}

async function act(p: S4Project, action: Action): Promise<GuidedSceneResult> {
  const ix = indexOf(p, p.A.id)
  if (action === 'reopen') return p.w.call<GuidedSceneResult>('guided:reopen', { folder: p.folder, sceneId: p.A.id, approvalId: ix.approved!.id, fileHash: p.hashOf(p.A) })
  if (action === 'updateContinuity') return p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: ix.approved!.id, fileHash: p.hashOf(p.A) })
  return p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: ix.activeVersion, textHash: ix.versions.find((v) => v.id === ix.activeVersion)!.textHash, force: false })
}

describe('the old record is reconciled, never replayed, before it is superseded (12.4)', () => {
  for (const action of ACTIONS) {
    for (const state of STATES) {
      for (const applied of [true, false]) {
        it(`${action} | ${state} | ${applied ? 'with' : 'without'} an applied-but-unmarked item`, async () => {
          const p = await approvedA()
          if (action === 'approveAfterReopen') {
            const r = await act(p, 'reopen')
            expect(r.ok, JSON.stringify(r)).toBe(true)
          }
          if (action === 'updateContinuity') writeFileSync(p.fileOf(p.A), 'Mara rowed out at dawn, alone.\n')
          const summaryId = await setState(p, state, applied)
          expect((await p.w.store.readScene(p.folder, p.A.id)).continuityDamaged).toBeFalsy()
          expect(await facts(p)).not.toContain(FACT_ID)

          // ---- attempt 1: the first scene write fails (whichever step makes it): refused, nothing of the new approval
          // written; being the first write, nothing at all
          const before = files(p)
          let failed = false
          // (0.56.0: a pending recording's try, writeTraining before the action's own step, is not the action's write:
          // its failure is caught and the action goes on, 12.8.)
          p.w.killer.rule = (c) => (!failed && c.where === 'scene' && c.name !== 'writeTraining' ? ((failed = true), 'fail') : null)
          const r1 = await act(p, action)
          p.w.killer.rule = null
          expect(failed).toBe(true)
          expect(r1.ok, JSON.stringify(r1)).toBe(false)
          expect(files(p)).toEqual(before)
          expect(await facts(p)).not.toContain(FACT_ID)

          // ---- attempt 2: it proceeds, whatever the state
          const r2 = await act(p, action)
          expect(r2.ok, JSON.stringify(r2)).toBe(true)
          if (r2.ok && r2.job) await ended(p.w, r2.job.id)
          // the unapplied item was never applied
          expect(await facts(p)).not.toContain(FACT_ID)
          // the summary item is live (with its Undo) in the current record: saved, or replaced by the rerun's item
          const cur = recordOf(p, p.A.id)
          const kept = cur.items.find((i) => i.id === summaryId)
          expect(kept, JSON.stringify(cur.items)).toBeDefined()
          expect(['saved', 'edited', 'replaced']).toContain(kept!.status)
          if (action !== 'reopen') {
            // superseded: the snapshot holds it as saved, the new record carries it
            const ix = indexOf(p, p.A.id)
            const e = ix.earlier!.at(-1)!
            expect(e.snapshot).toBe(true)
            const snap = JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity-old', `${e.id}--${e.supersededBy}.json`), 'utf8')) as GuidedContinuityRecord
            expect(snap.items.find((i) => i.id === summaryId)?.status).toBe('saved')
            expect(kept!.carriedFrom).toBe(e.id)
          } else {
            // reopened: the record is still current, and the reconciled item's Undo works
            expect(indexOf(p, p.A.id).reopened).not.toBeNull()
            const u = await p.w.call<GuidedSceneResult>('guided:undoItem', { folder: p.folder, sceneId: p.A.id, approvalId: cur.approvalId, itemId: summaryId, itemRev: kept!.rev })
            expect(u.ok, JSON.stringify(u)).toBe(true)
            expect(await summaryOfA(p)).toBe('')
          }
          // a supersede never leaves the scene file's hash unchecked: the approval names the file as it is
          if (action !== 'reopen') expect(indexOf(p, p.A.id).approved!.fileHash).toBe(sha256(readFileSync(p.fileOf(p.A))))
        }, 60_000)
      }
    }
  }
})
