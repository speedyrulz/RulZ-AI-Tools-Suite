// 0.56.0: recording of guided writing for training data (docs/guided-writing-design.md 12.8, 12.13), end to end on
// the real stores and handlers with the enabled recorder (src/main/guided/training.ts): request lines at a window
// job's end, outcomes at decideChange, the lines of an approval, the export's guided pairs, and decisions A to E.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { guidedTextHash, newGuidedId, newSceneIndex, type GuidedSceneIndex, type GuidedVersionMeta } from '../src/shared/guidedScene'
import { wordCount } from '../src/shared/novelText'
import type { RecordChoiceLine, RecordLine } from '../src/shared/novel'
import { approvalLines, approvedLine, GuidedTraining, locateFinal, placeParts, requestsOf, type TrainingRequest } from '../src/main/guided/training'
import { applyRecordTry, DISABLED_RECORDER } from '../src/main/guided/trainingEntries'

const AT0 = '2026-12-11T00:00:00.000Z'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, planReply, qaReply, seedVersion, until, wireJobs, type JobsProject, type Reply } from './helpers/guidedJobs'
import { indexOf as s4Index, restart, s4Project, type S4Project } from './helpers/s4Harness'

afterEach(cleanDirs)

interface Manifest {
  dropped: Record<string, number>
  options: Record<string, unknown>
  guided: { choices: number; pairs: Record<string, number> }
}
const SHOWN = { beats: '', pov: null, present: [], targetWords: null }
const setup = (over: Record<string, unknown> = {}) => ({ planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...over })
/** The three continuity replies an approval's job asks for. */
const CONT: Reply[] = [json({ summary: 'Mara rowed.' }), json({ newEntities: [] }), json({ changes: [] })]
const B1 = 'Mara rowed into the grey water of the bay.'
const B2 = 'The lamp on the point was dark and cold.'
const B3 = 'Oskar was waiting on the steps below it.'

const enabled = (replies: Reply[]): Promise<JobsProject> => jobsProject(replies, { mode: 'enabled' })
const indexOf = (p: JobsProject, id: string): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(id), 'index.json'), 'utf8')) as GuidedSceneIndex
const trainingOf = (p: JobsProject, id: string): Record<string, unknown> | null => {
  const f = join(p.sceneDir(id), 'training.json')
  return existsSync(f) ? (JSON.parse(readFileSync(f, 'utf8')) as Record<string, unknown>) : null
}
const requestsIn = (p: JobsProject, id: string): Record<string, TrainingRequest> => requestsOf(trainingOf(p, id) as never)
const approvalsIn = (p: JobsProject, id: string): Record<string, { state: string; tries: number; choiceId: string }> =>
  ((trainingOf(p, id)?.approvals ?? {}) as Record<string, { state: string; tries: number; choiceId: string }>)
function lines(p: JobsProject): RecordLine[] {
  const dir = join(p.folder, '.rulz', 'records')
  if (!existsSync(dir)) return []
  return readdirSync(dir)
    .filter((f) => f.endsWith('.jsonl'))
    .sort()
    .flatMap((f) => readFileSync(join(dir, f), 'utf8').split('\n').filter((l) => l.trim()))
    .map((l) => JSON.parse(l) as RecordLine)
}
const ofType = <T extends RecordLine['type']>(p: JobsProject, t: T): Extract<RecordLine, { type: T }>[] => lines(p).filter((l) => l.type === t) as Extract<RecordLine, { type: T }>[]

/** A scene A in review with one draft version, on the S4 harness (as guided-s4-crash.test.ts seeds it). */
async function s4Seed(p: S4Project, text: string): Promise<{ versionId: string; textHash: string }> {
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

async function toPlan(p: JobsProject, sceneId: string): Promise<string> {
  const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'questions', mode: 'first' }))
  const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
  const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'blank' }, { kind: 'blank' }], extra: '' } }))
  return ((await jobEnd(p.w, pl.id)).result as { planId: string }).planId
}
async function draft(p: JobsProject, planId: string, owner = 'window'): Promise<void> {
  const j = jobOf(await p.w.callAs(owner, 'guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
  expect((await jobEnd(p.w, j.id)).status).toBe('done')
}
async function again(p: JobsProject, planId: string, note: string): Promise<void> {
  const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'draft', planId, again: { note } }))
  expect((await jobEnd(p.w, j.id)).status).toBe('done')
}
async function approve(p: JobsProject, versionId: string, owner = 'window'): Promise<GuidedSceneResult> {
  const meta = indexOf(p, p.A.id).versions.find((v) => v.id === versionId)!
  const r = await p.w.callAs<GuidedSceneResult>(owner, 'guided:approve', { folder: p.folder, sceneId: p.A.id, versionId, textHash: meta.textHash, force: false })
  expect(r.ok, JSON.stringify(r)).toBe(true)
  if (r.ok && r.job) await jobEnd(p.w, r.job.id)
  return r
}
const versionText = async (p: JobsProject, id: string): Promise<string> => (await p.w.call<{ text: string }>('guided:versionText', p.folder, p.A.id, id)).text
async function exportOf(p: JobsProject, guidedPairs: 'strict' | 'samePlan' = 'strict'): Promise<{ manifest: Manifest; pairs: { chosen: string; rejected: string; meta: { source: string; id: string; rejectedId?: string } }[] }> {
  const out = join(p.base, `out-${Math.random().toString(36).slice(2)}`)
  mkdirSync(out)
  const r = await p.w.novel.exportRecords(p.folder, out, { editPairs: false, guidedPairs })
  const manifest = JSON.parse(readFileSync(join(r.outDir, 'manifest.json'), 'utf8')) as Manifest
  const pairs = readFileSync(join(r.outDir, 'pairs.jsonl'), 'utf8')
    .split('\n')
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l))
  return { manifest, pairs }
}

describe('request lines at a job end (12.8)', () => {
  it('beat by beat: one request line per beat (draftScene, then continue), regions in the version, ids written', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3])
    const planId = await toPlan(p, p.A.id)
    await draft(p, planId)
    const v = indexOf(p, p.A.id).versions[0]
    const reqs = ofType(p, 'request')
    expect(reqs.map((r) => r.action)).toEqual(['draftScene', 'continue', 'continue'])
    expect(reqs.map((r) => r.guided)).toEqual([0, 1, 2].map((beat) => ({ sceneId: p.A.id, versionId: v.id, planId, beat, changeId: null })))
    expect(reqs.map((r) => r.variant)).toEqual(['guided', 'guided', 'guided'])
    expect(reqs.map((r) => r.alts[0].generated)).toEqual([B1, B2, B3])
    expect(reqs[0].chapterId).toBe(p.c1)
    // Only the questions and plan requests were not recorded: the prose requests are the last three sent.
    expect(reqs[2].messages.length).toBeGreaterThan(0)
    const text = await versionText(p, v.id)
    const t = requestsIn(p, p.A.id)
    expect(Object.keys(t).sort()).toEqual(reqs.map((r) => r.id).sort())
    for (const r of reqs) {
      const e = t[r.id]
      expect(e.state).toBe('written')
      expect(text.slice(e.region!.start, e.region!.end)).toBe(r.alts[0].generated)
    }
  })

  it('a cut draft: its request carries finish length; approving it records an accepted outcome and ends done', async () => {
    const p = await enabled([qaReply(2), planReply(), { text: 'Mara rowed into the grey water and on, and on', stopReason: 'length' }, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const v = indexOf(p, p.A.id).versions[0]
    expect(v.finish).toBe('stopped')
    const [req] = ofType(p, 'request')
    expect(req.alts[0].finish).toBe('length')
    await approve(p, v.id)
    expect(ofType(p, 'outcome')).toMatchObject([{ id: req.id, kind: 'accepted' }])
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('done')
  })

  it('Stop mid-draft: the beat that returned is recorded as stopped (region null when not found), approval done', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await enabled([qaReply(2), planReply(), { text: B1, chunks: 2 }, { text: 'Never sent.', hold }, ...CONT])
    const planId = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    await until(() => p.w.script.requests.length === 4)
    await p.w.call('guided:abort', j.id)
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('stopped')
    const v = indexOf(p, p.A.id).versions[0]
    expect(v.finish).toBe('stopped')
    const reqs = ofType(p, 'request')
    // The first beat returned in full; the second was stopped with no text (not recorded).
    expect(reqs.map((r) => r.alts[0].generated)).toEqual([B1])
    await approve(p, v.id)
    const outs = ofType(p, 'outcome')
    expect(outs).toHaveLength(1)
    expect(outs[0].kind).toBe('accepted')
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('done')
    // A request whose region could not be placed still records (region null is a valid accepted outcome).
    const t = JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'training.json'), 'utf8')) as { requests: Record<string, { region: unknown }> }
    expect(Object.keys(t.requests)).toHaveLength(1)
  })

  it('the whole draft method: one draftScene line with beat null', async () => {
    const p = await enabled([qaReply(2), planReply(), 'The whole scene in one go, written at once.'])
    await p.w.call('guided:start', p.folder, setup({ draftMethod: 'whole' }))
    await draft(p, await toPlan(p, p.A.id))
    const reqs = ofType(p, 'request')
    expect(reqs).toHaveLength(1)
    expect(reqs[0]).toMatchObject({ action: 'draftScene', guided: { beat: null, changeId: null } })
  })

  it('a phone job records nothing (12.13 E); Recording off records nothing; a disabled recorder writes no training.json', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3])
    const planId = await toPlan(p, p.A.id)
    await p.w.novel.openProject(p.folder, 'phone-1')
    await draft(p, planId, 'phone-1')
    expect(ofType(p, 'request')).toHaveLength(0)
    expect(Object.keys(requestsIn(p, p.A.id))).toHaveLength(0)

    const q = await enabled([qaReply(2), planReply(), B1, B2, B3])
    await q.w.novel.projectPatch(q.folder, { recording: false } as never)
    await draft(q, await toPlan(q, q.A.id))
    expect(lines(q)).toHaveLength(0)
    expect(trainingOf(q, q.A.id)).toBeNull()

    const d = await jobsProject([qaReply(2), planReply(), B1, B2, B3], { mode: 'disabled' })
    await draft(d, await toPlan(d, d.A.id))
    expect(lines(d)).toHaveLength(0)
    expect(trainingOf(d, d.A.id)).toBeNull()
  })

  it('a selected-part change: a rewrite line with changeId; accept → outcome accepted with its region; reject → rejected', async () => {
    const text = 'One one.\n\nTwo two.\n\nThree.'
    const p = await enabled(['Deux deux, en français.', 'Zwei zwei, auf Deutsch.'])
    const v = await seedVersion(p, p.A.id, text)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'part', note: 'French', range: { from: 12, to: 15 } }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const ch = (await p.w.call<{ change: { id: string } }>('guided:scene', p.folder, p.A.id)).change
    const [req] = ofType(p, 'request')
    expect(req).toMatchObject({ action: 'rewrite', guided: { sceneId: p.A.id, versionId: null, planId: null, beat: null, changeId: ch.id } })
    expect(await p.w.call('guided:decideChange', { folder: p.folder, sceneId: p.A.id, changeId: ch.id, accepted: [0] })).toMatchObject({ ok: true })
    const ix = indexOf(p, p.A.id)
    const nv = ix.versions[ix.versions.length - 1]
    const [out] = ofType(p, 'outcome')
    expect(out).toMatchObject({ id: req.id, kind: 'accepted', alt: 0, replaced: 'Two two.' })
    const nt = await versionText(p, nv.id)
    expect(nt.slice(out.region!.start, out.region!.end)).toBe('Deux deux, en français.')
    expect(requestsIn(p, p.A.id)[req.id]).toMatchObject({ versionId: nv.id, outcomeState: 'written' })

    // A second change, rejected.
    const nh = nv.textHash
    const j2 = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: nv.id, textHash: nh, scope: 'part', note: 'German', range: { from: 0, to: 3 } }))
    expect((await jobEnd(p.w, j2.id)).status).toBe('done')
    const ch2 = (await p.w.call<{ change: { id: string } }>('guided:scene', p.folder, p.A.id)).change
    await p.w.call('guided:decideChange', { folder: p.folder, sceneId: p.A.id, changeId: ch2.id, accepted: [] })
    const outs = ofType(p, 'outcome')
    expect(outs[1]).toMatchObject({ kind: 'rejected', alt: null, region: null })
  })
})

describe('the lines of an approval (12.8)', () => {
  it('approving the draft: an accepted outcome per beat, finals with reason action, and one choice line', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    const planId = await toPlan(p, p.A.id)
    await draft(p, planId)
    const v = indexOf(p, p.A.id).versions[0]
    const r = await approve(p, v.id)
    const reqs = ofType(p, 'request')
    const outs = ofType(p, 'outcome')
    expect(outs.map((o) => o.id).sort()).toEqual(reqs.map((q) => q.id).sort())
    expect(outs.every((o) => o.kind === 'accepted' && o.alt === 0)).toBe(true)
    const finals = ofType(p, 'final')
    expect(finals.map((f) => [f.text, f.reason])).toEqual([B1, B2, B3].map((b) => [b, 'action']))
    const [choice] = ofType(p, 'choice')
    expect(choice).toMatchObject({ sceneId: p.A.id, chosenVersionId: v.id, rejectedVersionIds: [] })
    expect(choice.approvalId).toBe(indexOf(p, p.A.id).approved!.id)
    expect(Object.values(approvalsIn(p, p.A.id)).map((e) => e.state)).toEqual(['done'])
    expect(r.ok).toBe(true)
  })

  it('a part change on the line: its final is the region in the approved text; the choice names the root', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, 'The lamp on the point burned bright and warm.', ...CONT])
    const planId = await toPlan(p, p.A.id)
    await draft(p, planId)
    const root = indexOf(p, p.A.id).versions[0]
    const text = await versionText(p, root.id)
    const from = text.indexOf(B2)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: root.id, textHash: root.textHash, scope: 'part', note: 'Light it', range: { from, to: from + B2.length } }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const ch = (await p.w.call<{ change: { id: string } }>('guided:scene', p.folder, p.A.id)).change
    await p.w.call('guided:decideChange', { folder: p.folder, sceneId: p.A.id, changeId: ch.id, accepted: [0] })
    const ix = indexOf(p, p.A.id)
    const top = ix.versions[ix.versions.length - 1]
    await approve(p, top.id)
    const finals = ofType(p, 'final')
    // Stage 4's final rule needs the text before and after a region unchanged (12.13): beats 1 and 3 have the old
    // beat 2 in their tail or head, so they are outside; beat 2's final is the new part; the change is found.
    const byId = new Map(ofType(p, 'request').map((q) => [q.id, q]))
    expect(finals.map((f) => [byId.get(f.id)?.guided?.beat ?? 'change', f.reason])).toEqual([
      [0, 'outside'],
      [1, 'action'],
      [2, 'outside'],
      ['change', 'action']
    ])
    expect(finals.map((f) => f.text)).toContain('The lamp on the point burned bright and warm.')
    expect(ofType(p, 'choice')[0]).toMatchObject({ chosenVersionId: root.id, rejectedVersionIds: [] })
  })

  it('Write it again then approve: the choice names the chosen root and the rejected draft; the export pairs by plan', async () => {
    const S1 = 'Mara rowed into the dark water of the bay at once.'
    const S2 = 'The lamp on the point flickered and went out again.'
    const S3 = 'Oskar was not on the steps, and the dock was empty.'
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, S1, S2, S3, ...CONT])
    const planId = await toPlan(p, p.A.id)
    await draft(p, planId)
    await again(p, planId, 'Darker')
    const [d1, d2] = indexOf(p, p.A.id).versions
    await approve(p, d2.id)
    const [choice] = ofType(p, 'choice')
    expect(choice).toMatchObject({ chosenVersionId: d2.id, rejectedVersionIds: [d1.id] })
    // Strict: the note changed the prompt, so no pair (guidedNoMatch per beat).
    const strict = await exportOf(p, 'strict')
    expect(strict.pairs).toHaveLength(0)
    expect(strict.manifest.dropped.guidedNoMatch).toBe(3)
    expect(strict.manifest.options).toEqual({ editPairs: false, guidedPairs: 'strict' })
    // Same plan: one pair per beat, chosen = the again version's beat, rejected = the draft's.
    const same = await exportOf(p, 'samePlan')
    expect(same.pairs.map((x) => [x.chosen, x.rejected])).toEqual([
      [S1, B1],
      [S2, B2],
      [S3, B3]
    ])
    expect(same.pairs.every((x) => x.meta.source === 'guided' && x.meta.rejectedId)).toBe(true)
    expect(same.manifest.guided).toMatchObject({ choices: 1, pairs: { draftScene: 1, continue: 2 } })
  })

  it('Write it again with no note: the prompts are the same, so the strict rule pairs them', async () => {
    const W1 = 'The whole scene, the first time it was written down.'
    const W2 = 'The whole scene, the second time, in other words now.'
    const p = await enabled([qaReply(2), planReply(), W1, W2, ...CONT])
    await p.w.call('guided:start', p.folder, setup({ draftMethod: 'whole' }))
    const planId = await toPlan(p, p.A.id)
    await draft(p, planId)
    await again(p, planId, '')
    const [d1, d2] = indexOf(p, p.A.id).versions
    await approve(p, d1.id)
    const strict = await exportOf(p, 'strict')
    expect(strict.pairs.map((x) => [x.chosen, x.rejected])).toEqual([[W1, W2]])
    expect(ofType(p, 'choice')[0]).toMatchObject({ chosenVersionId: d1.id, rejectedVersionIds: [d2.id] })
  })

  it('decision D: Update continuity after an Editor edit approves a file version; its line continues on the draft', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const root = indexOf(p, p.A.id).versions[0]
    await approve(p, root.id)
    const first = indexOf(p, p.A.id).approved!.id
    // An Editor edit of beat 3 only, then Update continuity (a version `file` with no parent, a new approval).
    const scene = (await p.w.novel.projectState(p.folder)).outline.chapters[0].scenes[0]
    const now = readFileSync(p.fileOf(scene), 'utf8')
    writeFileSync(p.fileOf(scene), now.replace(B3, 'Oskar was gone.'))
    const r = await p.w.call<GuidedSceneResult>('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: first, fileHash: p.hashOf(scene) })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (r.ok && r.job) await jobEnd(p.w, r.job.id)
    const ix = indexOf(p, p.A.id)
    const file = ix.versions.find((v) => v.from === 'file')!
    expect(file.parent).toBeNull()
    expect(ix.approved!.id).not.toBe(first)
    const choices = ofType(p, 'choice')
    expect(choices).toHaveLength(2)
    // The second approval's choice names the draft (the walked root), not the file version.
    expect(choices[1]).toMatchObject({ approvalId: ix.approved!.id, chosenVersionId: root.id })
    // Its finals, measured against the file text by Stage 4's rule: beat 3 is the author's edit (action, the new
    // text); beats 1 and 2 have the edited beat 3 in their tail, so they are outside (12.13).
    const finals = ofType(p, 'final').slice(3)
    expect(finals.map((f) => [f.text, f.reason])).toEqual([
      [null, 'outside'],
      [null, 'outside'],
      ['Oskar was gone.', 'action']
    ])
  })

  it('an approval from the phone of a window draft is recorded (12.13 E: outcomes whichever screen approves)', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    await p.w.novel.openProject(p.folder, 'phone-1')
    await approve(p, indexOf(p, p.A.id).versions[0].id, 'phone-1')
    expect(ofType(p, 'outcome')).toHaveLength(3)
    expect(ofType(p, 'choice')).toHaveLength(1)
  })
})

describe('decision A: no incomplete line sets (12.13 A)', () => {
  it('ids left pending by a crash between the append and its confirm: after a restart they are swept to lost; Approve ends done', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const f = join(p.sceneDir(p.A.id), 'training.json')
    const t = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, { state: string }> }
    for (const r of Object.values(t.requests)) r.state = 'pending'
    writeFileSync(f, JSON.stringify(t))
    const ids = Object.keys(t.requests)
    const w2 = wireJobs(p.base, p.w.script, { mode: 'enabled' })
    await w2.novel.openProject(p.folder)
    const q: JobsProject = { ...p, w: w2 }
    await approve(q, indexOf(q, q.A.id).versions[0].id)
    expect(Object.values(approvalsIn(q, q.A.id))[0]).toMatchObject({ state: 'done', tries: 0 })
    expect(ids.map((id) => requestsIn(q, q.A.id)[id].state)).toEqual(ids.map(() => 'lost'))
    // The swept requests count as never recorded: no outcome, no final; the choice is written.
    const outs = ofType(q, 'outcome').map((o) => o.id)
    expect(ids.some((id) => outs.includes(id))).toBe(false)
    expect(ofType(q, 'final')).toHaveLength(0)
    expect(ofType(q, 'choice')).toHaveLength(1)
  })

  it('a live job’s pending ids are never swept: the recorder answers wait while the job is live, sweeps once it is not', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3])
    await draft(p, await toPlan(p, p.A.id))
    const f = join(p.sceneDir(p.A.id), 'training.json')
    const t = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, { state: string }> }
    for (const r of Object.values(t.requests)) r.state = 'pending'
    writeFileSync(f, JSON.stringify(t))
    const v = indexOf(p, p.A.id).versions[0]
    let live = true
    const rec = new GuidedTraining({ store: p.w.store, record: (fo, l) => p.w.novel.record(fo, l), recordingState: (fo) => p.w.novel.recordingState(fo), appVersion: () => 'x', live: () => live })
    const req = { folder: p.folder, sceneId: p.A.id, approvalId: 'a-0000000001', entry: { choiceId: 'c'.repeat(16), at: new Date().toISOString(), versionId: v.id, state: 'pending', tries: 0 } as never }
    expect(await rec.writeApproval(req)).toBe('wait')
    expect(Object.values(requestsIn(p, p.A.id)).every((r) => r.state === 'pending')).toBe(true)
    live = false
    expect(await rec.writeApproval(req)).toBe('done')
    expect(Object.values(requestsIn(p, p.A.id)).every((r) => r.state === 'lost')).toBe(true)
  })

  it('ids allocated but not confirmed while a job of the scene is live: the entry waits, never done and spending no try (review item 4)', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    // The crash between the request append and its confirm: put the requests back to pending.
    const f = join(p.sceneDir(p.A.id), 'training.json')
    const t = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, { state: string }> }
    for (const r of Object.values(t.requests)) r.state = 'pending'
    writeFileSync(f, JSON.stringify(t))
    // A fresh app on the same disk whose job registry says a job of the scene is live (it could still confirm them).
    let real: GuidedTraining | null = null
    const w2 = wireJobs(p.base, p.w.script, { recorder: { enabled: true, writeApproval: (r) => real!.writeApproval(r) } })
    real = new GuidedTraining({ store: w2.store, record: (fo, l) => w2.novel.record(fo, l), recordingState: (fo) => w2.novel.recordingState(fo), appVersion: () => 'x', live: () => true })
    await w2.novel.openProject(p.folder)
    const q: JobsProject = { ...p, w: w2 }
    await approve(q, indexOf(q, q.A.id).versions[0].id)
    const entry = () => Object.values(approvalsIn(q, q.A.id))[0]
    expect(entry()).toMatchObject({ state: 'pending', tries: 0 })
    // Five more actions (each tries once): a stale decideChange is a changing call of its own. 'wait' spends no try.
    for (let k = 0; k < 5; k++) await q.w.call('guided:decideChange', { folder: q.folder, sceneId: q.A.id, changeId: 'x-0000000000', accepted: [] })
    expect(entry()).toMatchObject({ state: 'pending', tries: 0 })
    expect(ofType(q, 'outcome')).toHaveLength(0)
    expect(ofType(q, 'choice')).toHaveLength(0)
  })

  it('Recording turned off during the approval lines: the entry ends off, never retried', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const real = p.w.novel.record.bind(p.w.novel)
    let switched = false
    p.w.novel.record = (async (folder: string, line: RecordLine) => {
      if (line.type === 'final' && !switched) {
        switched = true
        await p.w.novel.projectPatch(folder, { recording: false } as never)
      }
      return real(folder, line)
    }) as typeof p.w.novel.record
    await approve(p, indexOf(p, p.A.id).versions[0].id)
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('off')
    expect(ofType(p, 'outcome')).toHaveLength(3)
    expect(ofType(p, 'final')).toHaveLength(0)
    expect(ofType(p, 'choice')).toHaveLength(0)
  })

  it('Recording off at Approve: no entry, nothing recorded for it', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    await p.w.novel.projectPatch(p.folder, { recording: false } as never)
    await approve(p, indexOf(p, p.A.id).versions[0].id)
    expect(approvalsIn(p, p.A.id)).toEqual({})
    expect(ofType(p, 'outcome')).toHaveLength(0)
  })

  it('the request append refused (Recording turned off meanwhile): the ids are lost, the approval records the rest', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const t = requestsIn(p, p.A.id)
    // Mark them lost as appendAllocated does after a false: the approval is then never waiting on them.
    const f = join(p.sceneDir(p.A.id), 'training.json')
    const raw = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, { state: string }> }
    for (const id of Object.keys(t)) raw.requests[id].state = 'lost'
    writeFileSync(f, JSON.stringify(raw))
    await approve(p, indexOf(p, p.A.id).versions[0].id)
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('done')
    expect(ofType(p, 'outcome')).toHaveLength(0)
    expect(ofType(p, 'choice')).toHaveLength(1)
  })

  it('Approve between the version listing and the request append is refused busy; once the job ends all is recorded', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, ...CONT])
    const planId = await toPlan(p, p.A.id)
    // Hold the append: NovelStore.record waits until released (the version is listed by then).
    const real = p.w.novel.record.bind(p.w.novel)
    let held = false
    p.w.novel.record = (async (folder: string, line: RecordLine) => {
      if (line.type === 'request') {
        held = true
        await hold
      }
      return real(folder, line)
    }) as typeof p.w.novel.record
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: SHOWN }))
    await until(() => held)
    const v = indexOf(p, p.A.id).versions[0]
    expect(v).toBeTruthy()
    expect(Object.values(requestsIn(p, p.A.id)).every((r) => r.state === 'pending')).toBe(true)
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.id, textHash: v.textHash, force: false })
    expect(r).toMatchObject({ ok: false, reason: 'busy' })
    release()
    await jobEnd(p.w, j.id)
    await approve(p, v.id)
    expect(ofType(p, 'outcome')).toHaveLength(3)
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('done')
  })

  it('mixed versions: a record intent from the enabled app, driven by a disabled one, then enabled again: never stuck', async () => {
    const p = await s4Project({ summary: 'Mara rowed.', entities: [], changes: [] }, { mode: 'enabled' })
    const v = await s4Seed(p, 'Mara rowed out at dawn.\n')
    // The enabled app approves and dies right after its intent write (the intent carries record: on).
    p.w.crash.at = 'afterApproving'
    await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
    expect(s4Index(p, p.A.id).approving?.record).toBeTruthy()
    // An app whose recorder is not enabled opens the project; its first changing call settles the intent.
    const q = await restart(p, { recorder: DISABLED_RECORDER })
    await expect(q.w.call('guided:decideChange', { folder: q.folder, sceneId: q.A.id, changeId: 'x-0000000000', accepted: [] })).resolves.toBeTruthy()
    // Enabled again: every entry ends done, off or failed within three actions; nothing throws.
    const z = await restart(p, { mode: 'enabled' })
    for (let k = 0; k < 3; k++) await z.w.call('guided:decideChange', { folder: z.folder, sceneId: z.A.id, changeId: 'x-0000000000', accepted: [] })
    const t = JSON.parse(readFileSync(join(z.sceneDir(z.A.id), 'training.json'), 'utf8')) as { approvals: Record<string, { state: string }> }
    for (const e of Object.values(t.approvals)) expect(['done', 'off', 'failed']).toContain(e.state)
    expect(s4Index(z, z.A.id).approving).toBeFalsy()
  })
})

describe('review fixes (0.56.0)', () => {
  /** A part change of beat 2 of a drafted version; returns the change id. */
  async function partChange(p: JobsProject): Promise<string> {
    const root = indexOf(p, p.A.id).versions[0]
    const text = await versionText(p, root.id)
    const from = text.indexOf(B2)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: root.id, textHash: root.textHash, scope: 'part', note: 'Light it', range: { from, to: from + B2.length } }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    return (await p.w.call<{ change: { id: string } }>('guided:scene', p.folder, p.A.id)).change.id
  }
  const NEW = 'The lamp on the point burned bright and warm.'

  it('1: an outcome append that fails while Recording stays on is left unconfirmed; the approval writes it', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, NEW, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const changeId = await partChange(p)
    const real = p.w.novel.record.bind(p.w.novel)
    let failed = false
    p.w.novel.record = (async (folder: string, line: RecordLine) => {
      if (line.type === 'outcome' && !failed) {
        failed = true
        return false
      }
      return real(folder, line)
    }) as typeof p.w.novel.record
    await p.w.call('guided:decideChange', { folder: p.folder, sceneId: p.A.id, changeId, accepted: [0] })
    const id = Object.entries(requestsIn(p, p.A.id)).find(([, r]) => r.changeId === changeId)![0]
    expect(requestsIn(p, p.A.id)[id]).toMatchObject({ outcomeState: 'pending' })
    expect(ofType(p, 'outcome')).toHaveLength(0)
    const ix = indexOf(p, p.A.id)
    await approve(p, ix.versions[ix.versions.length - 1].id)
    expect(ofType(p, 'outcome').filter((o) => o.id === id)).toMatchObject([{ kind: 'accepted' }])
    expect(Object.values(approvalsIn(p, p.A.id))[0].state).toBe('done')
  })

  it('2: decided with Recording off still links the request to its version; the outcome is lost, the final is written later', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, NEW, ...CONT])
    await draft(p, await toPlan(p, p.A.id))
    const changeId = await partChange(p)
    await p.w.novel.projectPatch(p.folder, { recording: false } as never)
    await p.w.call('guided:decideChange', { folder: p.folder, sceneId: p.A.id, changeId, accepted: [0] })
    await p.w.novel.projectPatch(p.folder, { recording: true } as never)
    const ix = indexOf(p, p.A.id)
    const top = ix.versions[ix.versions.length - 1]
    const [id, r] = Object.entries(requestsIn(p, p.A.id)).find(([, x]) => x.changeId === changeId)!
    expect(r).toMatchObject({ versionId: top.id, outcomeState: 'lost' })
    await approve(p, top.id)
    expect(ofType(p, 'outcome').some((o) => o.id === id)).toBe(false)
    expect(ofType(p, 'final').find((f) => f.id === id)).toMatchObject({ text: NEW, reason: 'action' })
  })

  it('3: a mark step that fails once is tried again, so an appended line is marked written', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3])
    await draft(p, await toPlan(p, p.A.id))
    const [line] = ofType(p, 'request')
    const f = join(p.sceneDir(p.A.id), 'training.json')
    const t = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, { state: string }> }
    t.requests[line.id].state = 'pending'
    writeFileSync(f, JSON.stringify(t))
    let fails = 1
    const store = new Proxy(p.w.store, {
      get(target, key) {
        const v = Reflect.get(target, key, target) as unknown
        if (key !== 'scene' || typeof v !== 'function') return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(target) : v
        return async (...args: unknown[]) => {
          if (fails-- > 0) throw new Error('EBUSY')
          return (v as (...a: unknown[]) => unknown).apply(target, args)
        }
      }
    })
    const rec = new GuidedTraining({ store, record: async () => true, recordingState: () => 'on', appVersion: () => 'x', live: () => false })
    await rec.appendAllocated({ folder: p.folder, sceneId: p.A.id, lines: [{ id: line.id, line }] })
    expect(requestsIn(p, p.A.id)[line.id].state).toBe('written')
  })

  it('5: a call that only settles a leftover intent still sends guided:sceneChanged', async () => {
    const p = await s4Project({ summary: 'Mara rowed.', entities: [], changes: [] }, { mode: 'enabled' })
    const v = await s4Seed(p, 'Mara rowed out at dawn.\n')
    p.w.crash.at = 'afterApproving'
    await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
    const q = await restart(p, { mode: 'enabled' })
    expect(s4Index(q, q.A.id).approving).toBeTruthy()
    const before = q.w.sceneEvents.length
    const r = await q.w.call('guided:decideChange', { folder: q.folder, sceneId: q.A.id, changeId: 'x-0000000000', accepted: [] })
    expect(r).toMatchObject({ ok: false })
    expect(s4Index(q, q.A.id).approving).toBeFalsy()
    expect(q.w.sceneEvents.slice(before).some((e) => (e as { sceneId?: string }).sceneId === q.A.id)).toBe(true)
  })

  it('4: applyRecordTry: wait spends no try; on a supersede try it fails like retry', () => {
    const e = { choiceId: 'c'.repeat(16), at: AT0, versionId: 'v-0000000001', state: 'pending' as const, tries: 2 }
    expect(applyRecordTry(e, 'wait', false)).toEqual({ entry: e, warn: false })
    expect(applyRecordTry(e, 'wait', true)).toMatchObject({ entry: { state: 'failed', tries: 3 }, warn: true })
  })

  it('1b: an outcome is lost only on an explicit off; unavailable (or a throw) leaves it for the approval', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3, NEW])
    await draft(p, await toPlan(p, p.A.id))
    const changeId = await partChange(p)
    const versionId = indexOf(p, p.A.id).versions[0].id
    const [id] = Object.entries(requestsIn(p, p.A.id)).find(([, r]) => r.changeId === changeId)!
    const run = async (state: () => 'on' | 'off' | 'unavailable'): Promise<string | undefined> => {
      // Back to undecided, then decide through a recorder with this Recording state.
      const f = join(p.sceneDir(p.A.id), 'training.json')
      const t = JSON.parse(readFileSync(f, 'utf8')) as { requests: Record<string, Record<string, unknown>> }
      delete t.requests[id].outcome
      delete t.requests[id].outcomeState
      t.requests[id].versionId = null
      writeFileSync(f, JSON.stringify(t))
      const rec = new GuidedTraining({ store: p.w.store, record: async () => true, recordingState: state, appVersion: () => 'x', live: () => false })
      const d = await p.w.store.scene(p.folder, p.A.id, (tx) => rec.decided(tx, { changeId, kind: 'part', versionId, region: { start: 0, end: 3 }, replaced: 'x' }))
      expect(d).not.toBeNull()
      await rec.afterDecided(d)
      return requestsIn(p, p.A.id)[id].outcomeState
    }
    expect(await run(() => 'unavailable')).toBe('pending')
    expect(
      await run(() => {
        throw new Error('closing')
      })
    ).toBe('pending')
    expect(await run(() => 'off')).toBe('lost')
    expect(await run(() => 'on')).toBe('written')
  })

  it('5b: Reopen that settles a leftover intent and is then refused still sends guided:sceneChanged', async () => {
    const p = await s4Project({ summary: 'Mara rowed.', entities: [], changes: [] }, { mode: 'enabled' })
    const v = await s4Seed(p, 'Mara rowed out at dawn.\n')
    p.w.crash.at = 'afterApproving'
    await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false }).catch(() => undefined)
    const q = await restart(p, { mode: 'enabled' })
    expect(s4Index(q, q.A.id).approving).toBeTruthy()
    const before = q.w.sceneEvents.length
    // A stale approval id: the intent is settled by the old-record settle, then the call itself is refused.
    const r = await q.w.call('guided:reopen', { folder: q.folder, sceneId: q.A.id, approvalId: 'a-0000000000', fileHash: q.hashOf(q.A) })
    expect(r).toMatchObject({ ok: false })
    expect(s4Index(q, q.A.id).approving).toBeFalsy()
    expect(q.w.sceneEvents.slice(before).some((e) => (e as { sceneId?: string }).sceneId === q.A.id)).toBe(true)
  })

  it('8: NovelStore keys a project by its resolved, case-folded folder, so the recorder may pass any spelling of it', async () => {
    const p = await enabled([qaReply(2), planReply(), B1, B2, B3])
    await draft(p, await toPlan(p, p.A.id))
    const [line] = ofType(p, 'request')
    const other = process.platform === 'win32' ? `${p.folder.toUpperCase()}\\` : `${p.folder}/`
    expect(p.w.novel.recordingState(other)).toBe('on')
    expect(await p.w.novel.record(other, { ...line, id: 'f'.repeat(16) })).toBe(true)
    expect(ofType(p, 'request').some((l) => l.id === 'f'.repeat(16))).toBe(true)
  })
})

describe('the pure parts', () => {
  it('locateFinal: the region between the kept head and tail, null when they moved', () => {
    expect(locateFinal('aa BB cc', { start: 3, end: 5 }, 'aa XYZ cc')).toBe('XYZ')
    expect(locateFinal('aa BB cc', { start: 3, end: 5 }, 'zz XYZ cc')).toBeNull()
    expect(locateFinal('aa BB cc', { start: 3, end: 5 }, 'aa')).toBeNull()
  })

  it('placeParts: in order; a part not found exactly is null', () => {
    expect(placeParts('one\n\ntwo\n\none', ['one', 'two', 'one'])).toEqual([
      { start: 0, end: 3 },
      { start: 5, end: 8 },
      { start: 10, end: 13 }
    ])
    expect(placeParts('one two', ['one', 'three'])).toEqual([{ start: 0, end: 3 }, null])
  })

  it('decision D: a file version with no parent continues on the line of the approval it replaced', () => {
    const v = (id: string, from: string, parent: string | null, at: string) => ({ id, from, parent, at }) as never
    const index = {
      versions: [v('v-draft00001', 'draft', null, '2026-12-01T00:00:00Z'), v('v-part000001', 'part', 'v-draft00001', '2026-12-01T00:01:00Z'), v('v-file000001', 'file', null, '2026-12-02T00:00:00Z')],
      earlier: [{ id: 'a-old0000001', versionId: 'v-part000001', at: '2026-12-01T00:02:00Z', supersededBy: 'a-new0000001' }] as never
    }
    expect(approvedLine(index, 'v-file000001', 'a-new0000001')).toEqual(['v-file000001', 'v-part000001', 'v-draft00001'])
    // Another approval id: no hop (the file version is its own root).
    expect(approvedLine(index, 'v-file000001', 'a-other00001')).toEqual(['v-file000001'])
    // A file version older than the earlier approval: no hop.
    const old = { ...index, versions: [...index.versions.slice(0, 2), v('v-file000001', 'file', null, '2026-11-30T00:00:00Z')] }
    expect(approvedLine(old, 'v-file000001', 'a-new0000001')).toEqual(['v-file000001'])
  })

  it('decision A in the pure builder: a pending request on the line → retry; a pending rejected version is left out', () => {
    const index = {
      versions: [{ id: 'v-a00000001', from: 'draft', parent: null, at: '2026-12-01T00:00:00Z' } as never, { id: 'v-b00000001', from: 'again', parent: null, at: '2026-12-01T00:01:00Z' } as never],
      earlier: []
    }
    const req = (versionId: string, state: TrainingRequest['state']): TrainingRequest => ({ versionId, changeId: null, beat: null, region: { start: 0, end: 3 }, state })
    const base = { sceneId: 's-aaaaaaaaa', approvalId: 'a-000000001', entry: { choiceId: 'c'.repeat(16), at: '2026-12-01T00:05:00Z', versionId: 'v-a00000001' }, index, text: () => 'abc' }
    expect(approvalLines({ ...base, requests: { ['1'.repeat(16)]: req('v-a00000001', 'pending') } })).toBe('retry')
    const out = approvalLines({ ...base, requests: { ['1'.repeat(16)]: req('v-a00000001', 'written'), ['2'.repeat(16)]: req('v-b00000001', 'pending') } })
    expect(out).not.toBe('retry')
    const choice = (out as RecordLine[]).find((l) => l.type === 'choice') as RecordChoiceLine
    expect(choice.rejectedVersionIds).toEqual([])
    const out2 = approvalLines({ ...base, requests: { ['1'.repeat(16)]: req('v-a00000001', 'written'), ['2'.repeat(16)]: req('v-b00000001', 'written') } }) as RecordLine[]
    expect((out2.find((l) => l.type === 'choice') as RecordChoiceLine).rejectedVersionIds).toEqual(['v-b00000001'])
    // A root with no request at all: the choice is still written (C: the export counts it).
    const out3 = approvalLines({ ...base, requests: {} }) as RecordLine[]
    expect(out3.map((l) => l.type)).toEqual(['choice'])
  })
})
