// The S2 guided channels (src/main/guided/ipc.ts, docs/guided-writing-design.md 10.2) on a real Writing store and guided
// store on a temp folder: Accept (all three kinds, idempotent after a crash between the outline write and the proposal
// removal, conflicts and Replace anyway, names resolved again, the story size read at Accept time, the placeholder
// retry), Reject and Clear, a damaged plan.json, guided:get's pruned plan, the story-size keys in saveDoc, and the
// phone's folder checks on every new channel.
import { existsSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  PHONE_GUIDED_CHANNELS,
  type GuidedApplyResult,
  type GuidedChaptersProposal,
  type GuidedGetResult,
  type GuidedPlanFile,
  type GuidedRedoProposal,
  type GuidedSaveDocResult,
  type GuidedScenesProposal
} from '../src/shared/guided'
import { chapterKey, planApplyOps, replaceBasisOf } from '../src/shared/guidedPlan'
import type { StreamEvent } from '../src/shared/types'
import { guidedHandlers } from '../src/main/guided/ipc'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore } from '../src/main/novel/store'
import { novelPhoneHandlers } from '../src/main/phone/novelHandlers'
import { PhoneHandlers } from '../src/main/phone/registry'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'

// Real files and many store steps per test: under the full suite's load these take longer than the 5 s default.
vi.setConfig({ testTimeout: 30_000 })

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

function silentChat(): WritingChat {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  return {
    countText: async (_m, t) => Math.ceil(t.length / 4),
    countTokens: async () => 100,
    start: async () => undefined,
    abort: (id) => handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
}

const BASE = { jobId: 'j1', at: '2026-12-10T10:00:00.000Z', modelId: 'm1', note: '', warnings: [] }

async function setup() {
  const base = mkdtempSync(join(tmpdir(), 'guided-plan-ipc-'))
  dirs.push(base)
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Date.now()}`)),
    emit: () => undefined,
    watch: false
  })
  const st = await novel.createProject('Lantern')
  const folder = st.folder
  writeFileSync(join(folder, 'bible', 'mara.md'), '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n')
  const store = new GuidedStore()
  await store.start(folder, { planning: 'full', length: 'short' })
  const gate = new ModelGate()
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: silentChat(),
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }) },
    gate,
    guided: store,
    holds: (owner, f) => novel.ownersOf(f).includes(owner),
    emit: () => undefined
  })
  const h = guidedHandlers({ novel, store, runs })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  const put = (change: (p: GuidedPlanFile) => void) =>
    store.updatePlan(folder, null, (p) => {
      change(p)
      return { plan: p, result: undefined }
    })
  const plan = async () => (await store.readPlan(folder)).plan as GuidedPlanFile
  const state = () => novel.projectState(folder)
  return { novel, folder, store, runs, gate, h, call, put, plan, state, placeholder: st.outline.chapters[0] }
}

type T = Awaited<ReturnType<typeof setup>>

function chaptersProposal(): GuidedChaptersProposal {
  return {
    ...BASE,
    id: 'g-aaaaaaaaaaaa',
    kind: 'chapters',
    basisChapterIds: [],
    chapters: [
      { key: 'c-k000001', sceneKey: 's-k000001', title: 'The ferry', act: 'Act I', summary: 'She crosses.' },
      { key: 'c-k000002', sceneKey: 's-k000002', title: 'The storm', act: 'Act I', summary: 'It breaks.' }
    ]
  }
}

/** Accepts the chapters plan, so the outline has two planned chapters with one blank scene each. */
async function withChapters(t: T): Promise<void> {
  await t.put((p) => void (p.chapters = chaptersProposal()))
  const r = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: chaptersProposal().chapters })
  expect(r).toEqual({ ok: true, warnings: [] })
}

async function scenesProposal(t: T, over: Partial<GuidedScenesProposal> = {}): Promise<GuidedScenesProposal> {
  const st = await t.state()
  const c = st.outline.chapters[0]
  return {
    ...BASE,
    id: 'g-bbbbbbbbbbbb',
    kind: 'scenes',
    chapterId: c.id,
    basis: { sceneIds: c.scenes.map((s) => s.id), chapterKey: chapterKey(c) },
    replace: [],
    replaceBasis: [],
    scenes: [
      { key: 's-n000001', title: 'Boarding', beats: 'Mara boards.', pov: 'mara', present: ['mara'], missingPov: null, missingPresent: ['Oskar', 'Zed'], targetWords: 1800 },
      { key: 's-n000002', title: 'Squall', beats: 'Waves.', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 1800 }
    ],
    usedPending: [],
    staleBasis: null,
    ...over
  }
}

const acceptScenes = (t: T, p: GuidedScenesProposal, force = false) =>
  t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'scenes', scenes: p.scenes, ...(force ? { force } : {}) })

describe('Accept a chapters plan', () => {
  it('adds the chapters under their keys, removes the blank placeholder and its empty file, and drops the proposal', async () => {
    const t = await setup()
    const file = join(t.folder, 'manuscript', t.placeholder.scenes[0].file)
    expect(existsSync(file)).toBe(true)
    await withChapters(t)
    const st = await t.state()
    expect(st.outline.chapters.map((c) => [c.id, c.title, c.act, c.summary])).toEqual([
      ['c-k000001', 'The ferry', 'Act I', 'She crosses.'],
      ['c-k000002', 'The storm', 'Act I', 'It breaks.']
    ])
    expect(st.outline.chapters[0].scenes[0].id).toBe('s-k000001')
    expect(existsSync(file)).toBe(false)
    expect((await t.plan()).chapters).toBeNull()
    // Again: the proposal is gone.
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: chaptersProposal().chapters })).toEqual({ ok: false, reason: 'gone' })
  })

  it('is idempotent after a crash between the outline write and the proposal removal', async () => {
    const t = await setup()
    await t.put((p) => void (p.chapters = chaptersProposal()))
    const st = await t.state()
    const req = { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters' as const, chapters: chaptersProposal().chapters.slice(0, 1) }
    const built = planApplyOps({ outline: st.outline, words: st.words, proposal: chaptersProposal(), request: req, wordsPerScene: 1800 })
    await t.novel.outlinePatch(t.folder, built.ops, built.expect)
    // The crash: plan.json still has the proposal. guided:get hides it (pruned in memory) without writing.
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.plan?.chapters).toBeNull()
    expect((await t.plan()).chapters?.id).toBe('g-aaaaaaaaaaaa')
    const r = await t.call<GuidedApplyResult>('guided:applyProposal', req)
    expect(r).toEqual({ ok: true, warnings: [] })
    expect((await t.state()).outline.chapters.map((c) => c.id)).toEqual(['c-k000001'])
    expect((await t.plan()).chapters).toBeNull()
  })

  it('keeps a placeholder that has unsaved text: retried once without the removal, with a warning', async () => {
    const t = await setup()
    await t.put((p) => void (p.chapters = chaptersProposal()))
    await t.novel.journal(t.folder, `manuscript/${t.placeholder.scenes[0].file}`, 'Typed, not saved.', '')
    const r = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: chaptersProposal().chapters })
    expect(r).toEqual({ ok: true, warnings: ['An empty placeholder was kept because it has text now.'] })
    expect((await t.state()).outline.chapters.map((c) => c.id)).toEqual([t.placeholder.id, 'c-k000001', 'c-k000002'])
  })

  it('refuses keys that are not the proposal own and bad shapes, writing nothing', async () => {
    const t = await setup()
    await t.put((p) => void (p.chapters = chaptersProposal()))
    const before = readFileSync(join(t.folder, 'outline.json'), 'utf8')
    const bad = [
      { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [{ ...chaptersProposal().chapters[0], key: 'c-other00' }] },
      { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [chaptersProposal().chapters[0], chaptersProposal().chapters[0]] },
      { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [{ ...chaptersProposal().chapters[0], title: 5 }] },
      { folder: t.folder, proposalId: 'nope', kind: 'chapters', chapters: [] },
      { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'redo', chapter: { title: 'x', act: '', summary: '' } }
    ]
    for (const req of bad) expect(await t.call<GuidedApplyResult>('guided:applyProposal', req)).toMatchObject({ ok: false, reason: 'error' })
    expect(readFileSync(join(t.folder, 'outline.json'), 'utf8')).toBe(before)
    expect((await t.plan()).chapters?.id).toBe('g-aaaaaaaaaaaa')
  })
})

describe('Accept a redo', () => {
  it('changes that one chapter only; an Editor edit since the plan is a conflict that cannot be forced', async () => {
    const t = await setup()
    await withChapters(t)
    const redo: GuidedRedoProposal = { ...BASE, id: 'g-cccccccccccc', kind: 'redo', chapterId: 'c-k000002', basis: { title: 'The storm', act: 'Act I', summary: 'It breaks.' }, chapter: { title: 'The squall', act: 'Act II', summary: 'Worse.' } }
    await t.put((p) => void p.redo.push(redo))
    const before = await t.state()
    const r = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: redo.id, kind: 'redo', chapter: { ...redo.chapter, summary: 'Edited on the card.' } })
    expect(r).toEqual({ ok: true, warnings: [] })
    const after = await t.state()
    expect(after.outline.chapters[0]).toEqual(before.outline.chapters[0])
    expect(after.outline.chapters[1]).toEqual({ ...before.outline.chapters[1], title: 'The squall', act: 'Act II', summary: 'Edited on the card.' })
    expect((await t.plan()).redo).toEqual([])

    await t.put((p) => void p.redo.push({ ...redo, id: 'g-dddddddddddd', basis: { title: 'The squall', act: 'Act II', summary: 'Edited on the card.' } }))
    await t.novel.outlinePatch(t.folder, [{ op: 'setChapter', chapterId: 'c-k000002', field: 'summary', value: 'Typed in the Editor.' }])
    const c = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: 'g-dddddddddddd', kind: 'redo', chapter: redo.chapter })
    expect(c).toMatchObject({ ok: false, reason: 'conflict', canForce: false })
    expect((await t.state()).outline.chapters[1].summary).toBe('Typed in the Editor.')
  })
})

describe('Accept a scene list', () => {
  it('adds the scenes with the size read at Accept time, resolves names again, removes the blank scene', async () => {
    const t = await setup()
    await withChapters(t)
    const p = await scenesProposal(t)
    await t.put((plan) => void plan.scenes.push(p))
    // A character added after planning, and a new story size.
    writeFileSync(join(t.folder, 'bible', 'oskar.md'), '---\nname: Oskar\nkind: character\n---\nA pilot.\n')
    await t.store.setSetup(t.folder, 1, { wordsPerScene: 1200 })
    const r = await acceptScenes(t, p)
    expect(r).toEqual({ ok: true, warnings: ['Not in the story bible, so left out: Zed.'] })
    const ch = (await t.state()).outline.chapters[0]
    expect(ch.scenes.map((s) => s.id)).toEqual(['s-n000001', 's-n000002'])
    expect(ch.scenes[0]).toMatchObject({ pov: 'mara', present: ['mara', 'oskar'], targetWords: 1200, status: 'beats', beats: 'Mara boards.' })
    expect((await t.plan()).scenes).toEqual([])
  })

  it('a structural change is a conflict with Replace anyway; Replace trashes unwritten scenes only', async () => {
    const t = await setup()
    await withChapters(t)
    const p = await scenesProposal(t)
    await t.put((plan) => void plan.scenes.push(p))
    await t.novel.outlinePatch(t.folder, [{ op: 'addScene', chapterId: 'c-k000001', sceneId: 's-typed01', title: 'Mine', index: null, beats: 'My beats.' }])
    const c = await acceptScenes(t, p)
    expect(c).toMatchObject({ ok: false, reason: 'conflict', canForce: true })
    const forced = await acceptScenes(t, p, true)
    expect(forced).toMatchObject({ ok: true })
    const ch = (await t.state()).outline.chapters[0]
    expect(ch.scenes.map((s) => s.id)).toEqual(['s-n000001', 's-n000002'])
    expect((await t.novel.trash(t.folder)).some((x) => x.label.includes('Mine'))).toBe(true)
  })

  it('an edit of a replaced scene since planning is a conflict (replaceBasis)', async () => {
    const t = await setup()
    await withChapters(t)
    await t.novel.outlinePatch(t.folder, [{ op: 'setScene', sceneId: 's-k000001', field: 'beats', value: 'Planned by hand.' }])
    const p = await scenesProposal(t, { replace: ['s-k000001'], replaceBasis: [{ id: 's-k000001', title: 'Scene 1', beats: 'Planned by hand.' }] })
    await t.put((plan) => void plan.scenes.push(p))
    await t.novel.outlinePatch(t.folder, [{ op: 'setScene', sceneId: 's-k000001', field: 'beats', value: 'Changed my mind.' }])
    expect(await acceptScenes(t, p)).toMatchObject({ ok: false, reason: 'conflict', canForce: true })
    expect((await t.state()).outline.chapters[0].scenes[0].beats).toBe('Changed my mind.')
  })

  it('never touches a chapter with a written scene, forced or not', async () => {
    const t = await setup()
    await withChapters(t)
    const p = await scenesProposal(t)
    await t.put((plan) => void plan.scenes.push(p))
    const file = join(t.folder, 'manuscript', (await t.state()).outline.chapters[0].scenes[0].file)
    writeFileSync(file, 'Written words.')
    for (const force of [false, true]) {
      const r = await acceptScenes(t, p, force)
      expect(r).toEqual({ ok: false, reason: 'conflict', message: 'Chapter 1 already has written scenes; plan the rest in the Editor.', canForce: false })
    }
    expect(readFileSync(file, 'utf8')).toBe('Written words.')
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-k000001'])
  })

  it('finishes the trash step after a crash between the outline write and the proposal removal', async () => {
    const t = await setup()
    await withChapters(t)
    await t.novel.outlinePatch(t.folder, [{ op: 'addScene', chapterId: 'c-k000001', sceneId: 's-old0001', title: 'Old', index: null, beats: 'Old beats.' }])
    const p = await scenesProposal(t, { replace: ['s-old0001'], replaceBasis: [{ id: 's-old0001', title: 'Old', beats: 'Old beats.' }] })
    await t.put((plan) => void plan.scenes.push(p))
    const st = await t.state()
    const built = planApplyOps({ outline: st.outline, words: st.words, proposal: p, request: { folder: t.folder, proposalId: p.id, kind: 'scenes', scenes: p.scenes }, wordsPerScene: 1800 })
    await t.novel.outlinePatch(t.folder, built.ops, built.expect)
    const r = await acceptScenes(t, p)
    expect(r).toMatchObject({ ok: true })
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-n000001', 's-n000002'])
    expect((await t.plan()).scenes).toEqual([])
    expect(await acceptScenes(t, p)).toEqual({ ok: false, reason: 'gone' })
  })

  /** A chapter with one planned scene "Old" that a stored list (with the full basis) replaces. */
  async function withReplaced(t: T): Promise<GuidedScenesProposal> {
    await withChapters(t)
    await t.novel.outlinePatch(t.folder, [
      { op: 'addScene', chapterId: 'c-k000001', sceneId: 's-old0001', title: 'Old', index: null, beats: 'Old beats.' },
      { op: 'setScene', sceneId: 's-old0001', field: 'pov', value: 'mara' }
    ])
    const old = (await t.state()).outline.chapters[0].scenes[1]
    const p = await scenesProposal(t, { replace: [old.id], replaceBasis: [replaceBasisOf(old)] })
    await t.put((plan) => void plan.scenes.push(p))
    return p
  }

  /** Accept's outline write without its trash step, as a crash between steps 4 and 5 leaves it. */
  async function crashAfterWrite(t: T, p: GuidedScenesProposal): Promise<void> {
    const st = await t.state()
    const built = planApplyOps({ outline: st.outline, words: st.words, proposal: p, request: { folder: t.folder, proposalId: p.id, kind: 'scenes', scenes: p.scenes }, wordsPerScene: 1800 })
    await t.novel.outlinePatch(t.folder, built.ops, built.expect)
  }

  it('an edit of any outline field of a replaced scene since planning is a conflict (pov here)', async () => {
    const t = await setup()
    const p = await withReplaced(t)
    await t.novel.outlinePatch(t.folder, [{ op: 'setScene', sceneId: 's-old0001', field: 'pov', value: null }])
    expect(await acceptScenes(t, p)).toMatchObject({ ok: false, reason: 'conflict', canForce: true })
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-k000001', 's-old0001'])
  })

  it('a replaced scene with unsaved edits is kept with a warning; the list is still added', async () => {
    const t = await setup()
    const p = await withReplaced(t)
    const old = (await t.state()).outline.chapters[0].scenes[1]
    await t.novel.journal(t.folder, `manuscript/${old.file}`, 'Typed, not saved.', '')
    const r = await acceptScenes(t, p)
    expect(r).toEqual({ ok: true, warnings: ['Not in the story bible, so left out: Oskar.', 'Not in the story bible, so left out: Zed.', 'The scene "Old" has text now, so it was kept.'] })
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-old0001', 's-n000001', 's-n000002'])
    expect(existsSync(join(t.folder, 'manuscript', old.file))).toBe(true)
    expect((await t.plan()).scenes).toEqual([])
  })

  it('after a crash before the trash step the list stays pending (get and later plan writes keep it) and Accept finishes it', async () => {
    const t = await setup()
    const p = await withReplaced(t)
    await crashAfterWrite(t, p)
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.plan?.scenes.map((x) => x.id)).toEqual([p.id])
    // Another plan write with the outline (a Reject of something else) does not prune it either.
    await t.call('guided:clearCheck', t.folder)
    await t.store.updatePlan(t.folder, (await t.state()).outline, () => ({ plan: null, result: undefined }))
    await t.put(() => undefined)
    expect((await t.plan()).scenes.map((x) => x.id)).toEqual([p.id])
    expect(await acceptScenes(t, p)).toEqual({ ok: true, warnings: ['Not in the story bible, so left out: Oskar.', 'Not in the story bible, so left out: Zed.'] })
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-n000001', 's-n000002'])
    expect((await t.plan()).scenes).toEqual([])
  })

  it('after a crash, a replaced scene edited since then is kept with a warning, not trashed', async () => {
    const t = await setup()
    const p = await withReplaced(t)
    await crashAfterWrite(t, p)
    await t.novel.outlinePatch(t.folder, [{ op: 'setScene', sceneId: 's-old0001', field: 'present', value: ['mara'] }])
    const r = await acceptScenes(t, p)
    expect(r).toMatchObject({ ok: true })
    expect(r.ok && r.warnings).toContain('The scene "Old" was changed after the list was planned, so it was kept.')
    expect((await t.state()).outline.chapters[0].scenes.map((s) => s.id)).toEqual(['s-old0001', 's-n000001', 's-n000002'])
    expect((await t.plan()).scenes).toEqual([])
    // Without a basis for it (an older file), it is kept too.
    const t2 = await setup()
    const p2 = await withReplaced(t2)
    await t2.put((plan) => void (plan.scenes[0].replaceBasis = undefined))
    await crashAfterWrite(t2, p2)
    const r2 = await acceptScenes(t2, p2)
    expect(r2.ok && r2.warnings).toContain('The scene "Old" was kept: it could not be checked against the plan.')
    expect((await t2.state()).outline.chapters[0].scenes.map((s) => s.id)).toContain('s-old0001')
  })
})

describe('Reject, Clear and a damaged plan', () => {
  it('Reject is idempotent and marks the lists planned on it; Clear forgets the check', async () => {
    const t = await setup()
    await withChapters(t)
    const first = await scenesProposal(t)
    const later = { ...(await scenesProposal(t)), id: 'g-eeeeeeeeeeee', chapterId: 'c-k000002', usedPending: [first.id] }
    await t.put((plan) => {
      plan.scenes.push(first, later)
      plan.check = { id: 'g-ffffffffffff', jobId: 'j', at: 'x', modelId: 'm', findings: [], warnings: [] }
    })
    await t.call('guided:dropProposal', t.folder, first.id)
    await t.call('guided:dropProposal', t.folder, first.id)
    const plan = await t.plan()
    expect(plan.scenes.map((p) => p.id)).toEqual(['g-eeeeeeeeeeee'])
    expect(plan.scenes[0]).toMatchObject({ usedPending: [], staleBasis: "Chapter 1's scene list it was planned on was not kept." })
    await t.call('guided:clearCheck', t.folder)
    expect((await t.plan()).check).toBeNull()
    await expect(t.call('guided:dropProposal', t.folder, '../x')).rejects.toThrow('not valid')
  })

  it('a damaged plan.json is reported by get and never written by Accept, Reject or Clear', async () => {
    const t = await setup()
    const file = join(t.folder, '.rulz', 'guided', 'plan.json')
    writeFileSync(file, '{ broken')
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.plan).toBeNull()
    expect(got.planDamaged).toMatch(/^The plan file is damaged/)
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [] })).toMatchObject({ ok: false, reason: 'error' })
    await expect(t.call('guided:dropProposal', t.folder, 'g-aaaaaaaaaaaa')).rejects.toThrow('damaged')
    await expect(t.call('guided:clearCheck', t.folder)).rejects.toThrow('damaged')
    expect(readFileSync(file, 'utf8')).toBe('{ broken')
  })
})

describe('story size through the overview save', () => {
  const save = (t: T, over: Record<string, unknown>) =>
    t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-000001' },
      before: {},
      values: { premise: 'A keeper.' },
      baseHash: '',
      rev: 1,
      ...over
    })

  it('saves the three numbers and null; refuses out-of-range values, a stale rev and another wizard', async () => {
    const t = await setup()
    const guided = join(t.folder, '.rulz', 'guided', 'guided.json')
    const before = readFileSync(guided, 'utf8')
    for (const bad of [{ chapters: 0 }, { chapters: 101 }, { scenesPerChapter: 2.5 }, { wordsPerScene: 'many' }]) {
      await expect(save(t, { setupPatch: bad })).rejects.toThrow(/must be a whole number/)
    }
    await expect(
      t.call('guided:saveDoc', { folder: t.folder, target: { kind: 'style' }, before: {}, values: {}, baseHash: '', rev: 1, setupPatch: { chapters: 4 } })
    ).rejects.toThrow('Only the story overview')
    expect(readFileSync(guided, 'utf8')).toBe(before)
    expect(await save(t, { rev: 7, setupPatch: { chapters: 6 } })).toMatchObject({ ok: false, reason: 'stale' })
    const r = await save(t, { setupPatch: { chapters: 6, scenesPerChapter: null, wordsPerScene: 2500 } })
    expect(r).toMatchObject({ ok: true, rev: 2 })
    expect(JSON.parse(readFileSync(guided, 'utf8')).setup).toMatchObject({ chapters: 6, scenesPerChapter: null, wordsPerScene: 2500 })
    // setSetup takes them too.
    expect((await t.call<{ setup: Record<string, unknown> }>('guided:setSetup', t.folder, 2, { wordsPerScene: null })).setup.wordsPerScene).toBeNull()
  })
})

describe('the phone', () => {
  it('checks the folder of every new channel', async () => {
    const t = await setup()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: (owner, f) => t.novel.ownersOf(f).includes(owner) })
    for (const channel of PHONE_GUIDED_CHANNELS) phone.register(channel, ((owner: string, ...args: unknown[]) => t.h[channel](owner, ...args)) as never)
    const calls: [string, unknown[]][] = [
      ['guided:planJob', [{ kind: 'planChapters', folder: t.folder, note: '' }]],
      ['guided:planJobs', [t.folder]],
      ['guided:applyProposal', [{ folder: t.folder, proposalId: 'g-aaaaaaaaaaaa', kind: 'chapters', chapters: [] }]],
      ['guided:dropProposal', [t.folder, 'g-aaaaaaaaaaaa']],
      ['guided:clearCheck', [t.folder]]
    ]
    for (const [channel, args] of calls) await expect(phone.invoke('phone:a', channel, args)).rejects.toThrow('That project is not open on this phone.')
    await t.novel.openProject(t.folder, 'phone:a')
    expect(await phone.invoke('phone:a', 'guided:planJobs', [t.folder])).toEqual([])
    await phone.invoke('phone:a', 'guided:clearCheck', [t.folder])
    expect(await phone.invoke('phone:a', 'guided:applyProposal', calls[2][1])).toEqual({ ok: false, reason: 'gone' })
  })

  it("passes a phone's outline expectations through to the store", async () => {
    const t = await setup()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: (owner, f) => t.novel.ownersOf(f).includes(owner) })
    phone.registerAll(novelPhoneHandlers(t.novel))
    await t.novel.openProject(t.folder, 'phone:a')
    const id = t.placeholder.id
    const op = { op: 'setChapter', chapterId: id, field: 'title', value: 'From the phone' }
    await expect(phone.invoke('phone:a', 'novel:outlinePatch', [t.folder, [op], [{ chapter: id, field: 'title', value: 'Stale' }]])).rejects.toThrow('changed on another screen')
    await phone.invoke('phone:a', 'novel:outlinePatch', [t.folder, [op], [{ chapter: id, field: 'title', value: 'Chapter 1' }]])
    expect((await t.state()).outline.chapters[0].title).toBe('From the phone')
  })

  it('a phone may stop a plan job only of a project it holds', async () => {
    const t = await setup()
    const job = await t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })
    await expect(t.h['guided:abort']('phone:b', job.id)).rejects.toThrow('That project is not open on this phone.')
    await t.call('guided:abort', job.id)
    for (let i = 0; i < 500 && t.runs.hasRunning(); i++) await new Promise((r) => setTimeout(r, 5))
    expect(t.runs.planList(t.folder)[0].status).toBe('stopped')
    expect(t.gate.heldBy()).toBeNull()
  })
})
