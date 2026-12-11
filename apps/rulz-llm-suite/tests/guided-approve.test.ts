// S3 engine phase 1: Approve (docs/guided-writing-design.md 11.5): conflicts, the journal refusal, force with a
// snapshot, import and fileBase, a crash on both sides of every write and its replay, a damaged continuity record and
// Stop continuity, and two screens on one scene.
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import {
  GUIDED_APPROVE_FILE_MESSAGE,
  GUIDED_APPROVE_JOURNAL_MESSAGE,
  GUIDED_CONTINUITY_DAMAGED_MESSAGE,
  GUIDED_CONTINUITY_STOPPED_NOTE,
  guidedTextHash,
  newContinuityRecord,
  type GuidedContinuityRecord,
  type GuidedSceneList,
  type GuidedSceneView
} from '../src/shared/guidedScene'
import type { ApprovePoint } from '../src/main/guided/scenes'
import { cleanDirs, indexOf, project, seedReview, wire, type Project } from './helpers/guidedScene'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted over the strait.\n'

const approve = (p: Project, v: { versionId: string; textHash: string }, force = false, owner = 'window'): Promise<GuidedSceneResult> =>
  p.w.callAs(owner, 'guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force })

/** Approve with a crash point set; fails the test unless that point fired. */
async function crashed(p: Project, v: { versionId: string; textHash: string }, at: ApprovePoint): Promise<void> {
  p.w.crash.at = at
  const r = await approve(p, v).then(
    (x) => JSON.stringify(x),
    (e) => String(e)
  )
  expect(r).toContain(`crash at ${at}`)
}

const record = (p: Project): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8'))

describe('Approve', () => {
  it('writes the manuscript, the waiting record and the approval, and sets the status to draft', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    const r = await approve(p, v)
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(r.job).toBeNull()
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(TEXT)
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ step: 'approved', approving: null, approved: { versionId: v.versionId, textHash: v.textHash, fileHash: p.hashOf(p.A) } })
    expect(record(p)).toMatchObject({ approvalId: ix.approved!.id, status: 'waiting', items: [], fileHash: p.hashOf(p.A), steps: { summary: 'todo', entries: 'todo', state: 'todo', chapter: 'todo' } })
    expect(r.view.continuity?.status).toBe('waiting')
    expect((await p.w.novel.projectState(p.folder)).outline.chapters[0].scenes[0].status).toBe('draft')
    // the same approval again: ok, nothing written
    const rev = ix.rev
    expect((await approve(p, v)).ok).toBe(true)
    expect(indexOf(p, p.A.id).rev).toBe(rev)
    expect(p.w.events.at(-1)).toMatchObject({ folder: p.folder, sceneId: p.A.id, summary: { step: 'approved', continuity: 'waiting' } })
  })

  it('a scene file changed elsewhere is a conflict, not an overwrite; force snapshots the disk text first', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    writeFileSync(p.fileOf(p.A), 'Edited in the Editor.\n')
    const r = await approve(p, v)
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'file', message: GUIDED_APPROVE_FILE_MESSAGE, canForce: true, disk: { text: 'Edited in the Editor.\n', words: 4 } })
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe('Edited in the Editor.\n')
    expect(indexOf(p, p.A.id)).toMatchObject({ step: 'review', approving: null, approved: null })
    const forced = await approve(p, v, true)
    expect(forced.ok).toBe(true)
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(TEXT)
    const history = await p.w.novel.history(p.folder, `manuscript/${p.A.file}`)
    const texts = await Promise.all(history.map((h) => p.w.novel.readSnapshot(p.folder, h.snapshot)))
    expect(texts).toContain('Edited in the Editor.\n')
  })

  it('unsaved edits in the Editor refuse it, with or without force', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    await p.w.novel.journal(p.folder, `manuscript/${p.A.file}`, 'Typing...\n', p.hashOf(p.A))
    for (const force of [false, true]) {
      const r = await approve(p, v, force)
      expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE, canForce: false })
    }
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe('Mara rowed out at dawn.\n')
    expect(indexOf(p, p.A.id).approving).toBeNull()
  })

  it('import sets fileBase, and a version edited from it approves without a conflict', async () => {
    const p = await project()
    const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(view.index).toBeNull()
    const wrong = await p.w.call('guided:importFile', { folder: p.folder, sceneId: p.A.id, fileHash: 'nope' })
    expect(wrong).toMatchObject({ ok: false, reason: 'conflict', cause: 'file' })
    const imp = await p.w.call('guided:importFile', { folder: p.folder, sceneId: p.A.id, fileHash: view.file.hash })
    expect(imp.ok).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ step: 'review', fileBase: view.file.hash })
    expect(ix.versions[0]).toMatchObject({ from: 'file', textHash: guidedTextHash('Mara rowed out at dawn.\n') })
    const saved = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: ix.activeVersion, text: TEXT })
    expect(saved.ok).toBe(true)
    const ix2 = indexOf(p, p.A.id)
    const r = await approve(p, { versionId: ix2.activeVersion!, textHash: guidedTextHash(TEXT) })
    expect(r.ok).toBe(true)
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(TEXT)
  })

  it('two screens approving different versions of one scene: the second is stale and nothing is lost', async () => {
    const p = await project()
    const v1 = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    const saved = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v1.versionId, text: 'Another take.\n' })
    expect(saved.ok).toBe(true)
    const v2 = { versionId: indexOf(p, p.A.id).activeVersion!, textHash: guidedTextHash('Another take.\n') }
    const [a, b] = await Promise.all([approve(p, v1), approve(p, v2, false, 'phone:p1')])
    expect(a.ok).toBe(true)
    expect(b).toMatchObject({ ok: false, reason: 'stale' })
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(TEXT)
    expect(indexOf(p, p.A.id).versions).toHaveLength(2)
  })
})

describe('a crash after a new version is listed, before its .part is renamed (11.2)', () => {
  /** Runs `call` with the crash point set; then a fresh app: listed, readable, not damaged; renamed by a changing call. */
  async function crashCase(p: Project, call: () => Promise<GuidedSceneResult>, from: string, text: string): Promise<void> {
    const before = existsSync(join(p.sceneDir(p.A.id), 'index.json')) ? indexOf(p, p.A.id).versions.map((x) => x.id) : []
    p.w.crash.at = 'versionIndexed'
    const r = await call()
    p.w.crash.at = null
    expect(JSON.stringify(r)).toContain('crash at versionIndexed')
    const ix = indexOf(p, p.A.id)
    const added = ix.versions.filter((x) => !before.includes(x.id))
    expect(added).toHaveLength(1)
    const id = added[0].id
    expect(added[0].from).toBe(from)
    expect(ix.activeVersion).toBe(id)
    const dir = join(p.sceneDir(p.A.id), 'versions')
    expect(existsSync(join(dir, `${id}.md`))).toBe(false)
    expect(readFileSync(join(dir, `${id}.part`), 'utf8')).toBe(text)
    const w2 = wire(p.base)
    await w2.novel.openProject(p.folder)
    const view = await w2.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
    expect(view.damagedParts).toEqual([])
    expect(view.index?.versions.find((x) => x.id === id)?.from).toBe(from)
    expect((await w2.call<{ text: string }>('guided:versionText', p.folder, p.A.id, id)).text).toBe(text)
    const sel = await w2.call<GuidedSceneResult>('guided:selectVersion', { folder: p.folder, sceneId: p.A.id, versionId: id })
    expect(sel.ok, JSON.stringify(sel)).toBe(true)
    expect(existsSync(join(dir, `${id}.part`))).toBe(false)
    expect(readFileSync(join(dir, `${id}.md`), 'utf8')).toBe(text)
    const after = indexOf({ ...p, w: w2 }, p.A.id)
    expect(after.versions.filter((x) => x.id === id)).toHaveLength(1)
    expect(after.versions.find((x) => x.id === id)?.from).toBe(from)
  }

  it('saveVersion (an edit)', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    await crashCase(p, () => p.w.call<GuidedSceneResult>('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: 'Edited by the author.' }), 'edit', 'Edited by the author.')
  })

  it("importFile (the scene file's text)", async () => {
    const p = await project()
    const text = readFileSync(p.fileOf(p.A), 'utf8').replace(/\r\n?/g, '\n')
    await crashCase(p, () => p.w.call<GuidedSceneResult>('guided:importFile', { folder: p.folder, sceneId: p.A.id, fileHash: p.hashOf(p.A) }), 'file', text)
  })
})

describe('a crash on both sides of every Approve write, settled on the next load', () => {
  const cases: { at: ApprovePoint; expect: 'review' | 'approved'; file: 'old' | 'new' }[] = [
    { at: 'beforeApproving', expect: 'review', file: 'old' },
    { at: 'afterApproving', expect: 'review', file: 'old' },
    { at: 'afterManuscript', expect: 'approved', file: 'new' },
    { at: 'afterRecord', expect: 'approved', file: 'new' },
    { at: 'afterApproved', expect: 'approved', file: 'new' }
  ]
  for (const c of cases) {
    it(`${c.at}: ${c.expect}`, async () => {
      const p = await project()
      const old = readFileSync(p.fileOf(p.A), 'utf8')
      const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
      await crashed(p, v, c.at)
      expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(c.file === 'new' ? TEXT : old)
      // a fresh app on the same disk
      const w2 = wire(p.base)
      await w2.novel.openProject(p.folder)
      const p2 = { ...p, w: w2 }
      await w2.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
      for (let i = 0; i < 200 && indexOf(p2, p.A.id).approving; i++) await new Promise((r) => setTimeout(r, 10))
      const ix = indexOf(p2, p.A.id)
      expect(ix.approving).toBeNull()
      expect(ix.step).toBe(c.expect)
      if (c.expect === 'approved') {
        expect(ix.approved).toMatchObject({ versionId: v.versionId, fileHash: p.hashOf(p.A) })
        expect(record(p2)).toMatchObject({ approvalId: ix.approved!.id, status: 'waiting', fileHash: p.hashOf(p.A) })
        const view = await w2.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
        expect(view.continuity?.status).toBe('waiting')
      } else {
        expect(existsSync(join(p.sceneDir(p.A.id), 'continuity.json'))).toBe(false)
        // and Approve works again
        expect((await w2.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })).ok).toBe(true)
      }
    })
  }

  for (const at of ['afterManuscript', 'afterRecord'] as const) {
    it(`${at}, then a changing call with no read first: the call settles it in its own step`, async () => {
      const p = await project()
      const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
      await crashed(p, v, at)
      expect(indexOf(p, p.A.id).approving).not.toBeNull()
      const w2 = wire(p.base)
      await w2.novel.openProject(p.folder)
      const r = await w2.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
      expect(r.ok).toBe(true)
      const ix = indexOf({ ...p, w: w2 }, p.A.id)
      expect(ix).toMatchObject({ step: 'approved', approving: null, approved: { versionId: v.versionId, fileHash: p.hashOf(p.A) } })
      expect(record({ ...p, w: w2 })).toMatchObject({ approvalId: ix.approved!.id, status: 'waiting' })
      // a refused call settles too: selectVersion on the approved scene is stale, the settle stays
      const p3 = await project()
      const v3 = await seedReview(p3, p3.A.id, TEXT, { fileBase: p3.hashOf(p3.A) })
      await crashed(p3, v3, at)
      const w3 = wire(p3.base)
      await w3.novel.openProject(p3.folder)
      expect(await w3.call('guided:selectVersion', { folder: p3.folder, sceneId: p3.A.id, versionId: v3.versionId })).toMatchObject({ ok: false, reason: 'stale' })
      expect(indexOf({ ...p3, w: w3 }, p3.A.id)).toMatchObject({ step: 'approved', approving: null })
    })
  }

  it('after the manuscript write, the file changed elsewhere: approving is cleared and the next Approve reports it', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    await crashed(p, v, 'afterManuscript')
    writeFileSync(p.fileOf(p.A), 'Someone else.\n')
    const w2 = wire(p.base)
    await w2.novel.openProject(p.folder)
    // the next changing call settles it first (same step), then checks
    const r = await w2.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'file' })
    expect(indexOf({ ...p, w: w2 }, p.A.id)).toMatchObject({ approving: null, approved: null, step: 'review' })
  })
})

describe('an approved scene whose record is gone, damaged or for another approval', () => {
  for (const how of ['deleted', 'damaged', 'replaced'] as const) {
    it(`${how}: reads as damaged, nothing is reconstructed, and Stop continuity ends it`, async () => {
      const p = await project()
      const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
      expect((await approve(p, v)).ok).toBe(true)
      const file = join(p.sceneDir(p.A.id), 'continuity.json')
      if (how === 'deleted') rmSync(file)
      if (how === 'damaged') writeFileSync(file, '{ not json')
      if (how === 'replaced') writeFileSync(file, JSON.stringify(newContinuityRecord('a-zzzzzzzzzz', v.versionId, 'x')) + '\n')
      const before = existsSync(file) ? readFileSync(file) : null
      const view = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
      const list = await p.w.call<GuidedSceneList>('guided:scenes', p.folder)
      expect(list.scenes[p.A.id].continuity).toBe('damaged')
      await new Promise((r) => setTimeout(r, 30))
      // nothing written by the reads
      expect(existsSync(file) ? readFileSync(file).equals(before!) : before === null).toBe(true)
      const approvalId = view.index!.approved!.id
      const wrong = await p.w.call('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: 'a-0000000000' })
      expect(wrong).toMatchObject({ ok: false, reason: 'stale' })
      const r = await p.w.call('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId })
      expect(r.ok).toBe(true)
      expect(record(p)).toMatchObject({ approvalId, status: 'ended', items: [], notes: [GUIDED_CONTINUITY_DAMAGED_MESSAGE] })
      const kept = readdirSync(p.sceneDir(p.A.id)).filter((n) => n.startsWith('continuity.damaged-'))
      expect(kept).toHaveLength(how === 'deleted' ? 0 : 1)
      if (before) expect(readFileSync(join(p.sceneDir(p.A.id), kept[0])).equals(before)).toBe(true)
      const after = await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id)
      expect(after.continuity?.status).toBe('ended')
      expect(after.index?.step).toBe('approved')
    })
  }

  it('keeps at most five set-aside records', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await approve(p, v)).ok).toBe(true)
    const dir = p.sceneDir(p.A.id)
    for (let i = 0; i < 6; i++) writeFileSync(join(dir, `continuity.damaged-2026120${i}T000000000.json`), '{}')
    writeFileSync(join(dir, 'continuity.json'), 'broken')
    const approvalId = indexOf(p, p.A.id).approved!.id
    expect((await p.w.call('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId })).ok).toBe(true)
    const kept = readdirSync(dir).filter((n) => n.startsWith('continuity.damaged-')).sort()
    expect(kept).toHaveLength(5)
    expect(kept[0]).toBe('continuity.damaged-20261202T000000000.json')
  })

  it('a failed or partial record: planned items abandoned, open steps notSaved, status ended, one write', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await approve(p, v)).ok).toBe(true)
    const rec = record(p)
    const item = (id: string, status: 'planned' | 'saved') => ({ id, kind: 'summary', label: 'x', status, rev: 0, reason: null, target: { kind: 'scene', sceneId: p.A.id }, before: null, after: null, savedAt: null, pending: null })
    writeFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), JSON.stringify({ ...rec, status: 'partial', steps: { summary: 'done', entries: 'recorded', state: 'todo', chapter: 'failed' }, items: [item('k-aaaaaaaaaa', 'saved'), item('k-bbbbbbbbbb', 'planned')] }) + '\n')
    const r = await p.w.call('guided:stopContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: rec.approvalId })
    expect(r.ok).toBe(true)
    const after = record(p)
    expect(after).toMatchObject({ status: 'ended', steps: { summary: 'done', entries: 'notSaved', state: 'notSaved', chapter: 'notSaved' }, rev: rec.rev + 1 })
    expect(after.items.map((i) => i.status)).toEqual(['saved', 'abandoned'])
    expect(after.notes).toContain(GUIDED_CONTINUITY_STOPPED_NOTE)
  })
})
