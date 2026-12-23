// What the guided scene reads touch on disk: the scene list, the "Written before" line, the look for a waiting
// continuity record and the book preview read only the files they use, and still give the same answers.
import { promises as fsp, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GuidedBookPreview } from '../src/shared/guided'
import { guidedTextHash, newContinuityRecord, newSceneIndex, type GuidedContinuityStatus, type GuidedEarlierApproval, type GuidedSceneList, type GuidedSceneView } from '../src/shared/guidedScene'
import { GuidedStore, readSceneDisk } from '../src/main/guided/store'
import { sha256 } from '../src/main/novel/files'
import { cleanDirs } from './helpers/guidedScene'
import { ended, recordOf, s4Project, type S4Project } from './helpers/s4Harness'

afterEach(() => {
  vi.restoreAllMocks()
  cleanDirs()
})

const at = (n: number): string => `2026-01-0${n}T00:00:00.000Z`

/** Approves a scene as Approve leaves it, with a round, a plan and a change file beside it. */
async function approve(p: S4Project, s: { id: string; file: string }, n: number, o: { at?: string; earlier?: boolean; status?: GuidedContinuityStatus } = {}): Promise<void> {
  const text = `Scene text number ${n}.\n`
  writeFileSync(p.fileOf(s), text)
  const v = `v-000000000${n}`
  const a = `a-000000000${n}`
  const textHash = guidedTextHash(text)
  const fileHash = sha256(readFileSync(p.fileOf(s)))
  const when = o.at ?? at(n)
  const earlier: GuidedEarlierApproval[] = [{ id: `a-100000000${n}`, versionId: v, textHash, fileHash, at: at(1), supersededBy: a, snapshot: false }]
  await p.w.store.scene(p.folder, s.id, async (tx) => {
    await tx.writeVersion(v, text)
    await tx.writeContinuity({ ...newContinuityRecord(a, v, fileHash), status: o.status ?? 'saved' })
    await tx.writeIndex({
      ...newSceneIndex(s.id, 'approved', at(1)),
      rounds: [{ id: `r-000000000${n}`, at: at(1), submitted: true }],
      plans: [{ id: `p-000000000${n}`, at: at(1), from: 'ai' }],
      activePlan: `p-000000000${n}`,
      versions: [{ id: v, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: at(1), finish: 'done', words: 4, textHash, beats: null }],
      activeVersion: v,
      approved: { id: a, versionId: v, textHash, fileHash, at: when },
      ...(o.earlier ? { earlier } : {})
    })
  })
  for (const rel of [`rounds/r-000000000${n}.json`, `plans/p-000000000${n}.json`, `changes/x-000000000${n}.json`]) put(p, s.id, rel, '{}')
}

function put(p: S4Project, id: string, rel: string, data: string | Buffer): void {
  const f = join(p.sceneDir(id), ...rel.split('/'))
  mkdirSync(dirname(f), { recursive: true })
  writeFileSync(f, data)
}

/** Runs `fn` and returns the files read below .rulz/guided/scenes meanwhile, as "<scene id>/<file>". */
async function readsOf<T>(fn: () => Promise<T>): Promise<{ out: T; reads: string[] }> {
  const reads: string[] = []
  const real = fsp.readFile
  const spy = vi.spyOn(fsp, 'readFile').mockImplementation((async (...a: Parameters<typeof fsp.readFile>) => {
    const m = /[\\/]guided[\\/]scenes[\\/](.+)$/.exec(String(a[0]))
    if (m) reads.push(m[1].replace(/\\/g, '/'))
    return real(...a)
  }) as never)
  try {
    return { out: await fn(), reads }
  } finally {
    spy.mockRestore()
  }
}
const heavy = (reads: string[]): string[] => reads.filter((r) => /\/(rounds|plans|changes)\//.test(r))

async function threeApproved(): Promise<S4Project> {
  const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
  await p.w.call('guided:start', p.folder, {})
  // A was approved again after B and C were written, so both show its "Written before" line.
  await approve(p, p.A, 1, { at: at(9), earlier: true })
  await approve(p, p.B, 2)
  await approve(p, p.C, 3)
  return p
}

describe('guided:scenes', () => {
  it('reads no rounds, plans or changes, and lists the scenes in outline order', async () => {
    const p = await threeApproved()
    const { out, reads } = await readsOf(() => p.w.call<GuidedSceneList>('guided:scenes', p.folder))
    expect(Object.keys(out.scenes)).toEqual([p.A.id, p.B.id, p.C.id])
    expect(out.finished).toBe(true)
    expect(out.scenes[p.A.id]).toMatchObject({ step: 'approved', words: 4, continuity: 'saved', approvalId: 'a-0000000001', reapproved: true, changedSinceApproval: false })
    expect(out.scenes[p.C.id].writtenBefore).toHaveLength(1)
    expect(heavy(reads)).toEqual([])
    expect(reads.sort()).toEqual([p.A, p.B, p.C].flatMap((s) => [`${s.id}/continuity.json`, `${s.id}/index.json`]).sort())
  })

  it('shows an edit made outside the app at once, a damaged index, and leaves out a scene without a folder', async () => {
    const p = await threeApproved()
    await p.w.call('guided:scenes', p.folder)
    writeFileSync(p.fileOf(p.A), 'Edited elsewhere.\n')
    put(p, p.B.id, 'index.json', '{ nope')
    rmSync(p.sceneDir(p.C.id), { recursive: true })
    const l = await p.w.call<GuidedSceneList>('guided:scenes', p.folder)
    expect(Object.keys(l.scenes)).toEqual([p.A.id, p.B.id])
    expect(l.scenes[p.A.id].changedSinceApproval).toBe(true)
    // The version file still locks the chapter.
    expect(l.scenes[p.B.id]).toMatchObject({ step: 'none', started: true, drafted: true, continuity: null })
    expect(l.scenes[p.B.id].damaged).toBeTruthy()
  })

  it('reads more than one batch of scenes in the order asked for', async () => {
    const p = await threeApproved()
    const ids = Array.from({ length: 20 }, (_, i) => [p.A.id, p.B.id, p.C.id][i % 3])
    expect((await p.w.store.readScenesLight(p.folder, ids)).map((d) => d.sceneId)).toEqual(ids)
    expect((await p.w.store.readSceneIndexes(p.folder, ids)).map((d) => d.index?.sceneId)).toEqual(ids)
  })

  it('a light read waits for a write to the project that is still running', async () => {
    const p = await threeApproved()
    let go = (): void => undefined
    const hold = new Promise<void>((r) => (go = r))
    const write = p.w.store.scene(p.folder, p.B.id, async (tx) => {
      const ix = (await tx.read()).index!
      await hold
      await tx.writeIndex({ ...ix, step: 'review', approved: null })
    })
    const light = p.w.store.readScenesLight(p.folder, [p.B.id])
    const index = p.w.store.readSceneIndexes(p.folder, [p.B.id])
    go()
    await write
    expect((await light)[0].index?.approved).toBeNull()
    expect((await index)[0].index?.approved).toBeNull()
  })
})

describe('the light read against the full read', () => {
  const states: [string, (p: S4Project) => void][] = [
    ['normal', () => undefined],
    ['a .part left over', (p) => put(p, p.A.id, 'versions/v-aaaaaaaaaa.part', 'Half a')],
    ['a damaged index', (p) => put(p, p.A.id, 'index.json', '{ nope')],
    ['an index that is not UTF-8', (p) => put(p, p.A.id, 'index.json', Buffer.from([0x7b, 0xff, 0x7d]))],
    ['a damaged continuity record', (p) => put(p, p.A.id, 'continuity.json', '{ nope')],
    ['a continuity record that is not UTF-8', (p) => put(p, p.A.id, 'continuity.json', Buffer.from([0xff]))],
    ['no index', (p) => rmSync(join(p.sceneDir(p.A.id), 'index.json'))],
    ['no folder', (p) => rmSync(p.sceneDir(p.A.id), { recursive: true })]
  ]
  it.each(states)('is the same for: %s', async (_name, change) => {
    const p = await s4Project({ summary: '', entities: [], changes: [] })
    await approve(p, p.A, 1)
    change(p)
    const store = new GuidedStore()
    const full = await readSceneDisk(p.folder, p.A.id)
    const { sceneId, index, damaged, parts, mdVersions, continuity, continuityDamaged } = full
    expect((await store.readScenesLight(p.folder, [p.A.id]))[0]).toMatchObject({ sceneId, index, damaged, parts, mdVersions, continuity, continuityDamaged })
    expect((await store.readSceneIndexes(p.folder, [p.A.id]))[0]).toEqual({ index, damaged })
  })
})

describe('guided:scene of an approved scene', () => {
  it('reads only index.json of the scenes before it; the line is the same, a damaged one is skipped', async () => {
    const p = await threeApproved()
    const { out, reads } = await readsOf(() => p.w.call<GuidedSceneView>('guided:scene', p.folder, p.C.id))
    expect(out.writtenBefore).toEqual([{ sceneId: p.A.id, label: expect.stringContaining('Chapter 1, Scene 1') }])
    expect(reads.filter((r) => !r.startsWith(p.C.id)).sort()).toEqual([`${p.A.id}/index.json`, `${p.B.id}/index.json`].sort())
    expect(reads.filter((r) => r === `${p.C.id}/index.json`)).toHaveLength(1)
    put(p, p.A.id, 'index.json', '{ nope')
    expect((await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.C.id)).writtenBefore).toEqual([])
  })
})

describe('the look for a waiting continuity record before a job', () => {
  const ask = (p: S4Project): Promise<{ ok: boolean; job?: { id: string } }> => p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.C.id, kind: 'questions', mode: 'first' })

  it('reads no rounds, plans or changes of the earlier scenes', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await p.w.call('guided:start', p.folder, {})
    await approve(p, p.A, 1)
    await approve(p, p.B, 2)
    const { reads } = await readsOf(async () => {
      const r = await ask(p)
      await ended(p.w, r.job!.id)
    })
    expect(reads.filter((r) => r === `${p.A.id}/continuity.json`).length).toBeGreaterThan(0)
    expect(heavy(reads)).toEqual([])
  })

  it('runs two waiting records in outline order, and passes a damaged one', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await p.w.call('guided:start', p.folder, {})
    await approve(p, p.A, 1, { status: 'waiting' })
    await approve(p, p.B, 2, { status: 'waiting' })
    const r = await ask(p)
    await ended(p.w, r.job!.id)
    const order = [...new Set(p.w.jobEvents.filter((j) => j.kind === 'continuity').map((j) => j.sceneId))]
    expect(order).toEqual([p.A.id, p.B.id])
    expect([recordOf(p, p.A.id).status, recordOf(p, p.B.id).status]).toEqual(['saved', 'saved'])
  })

  it('does not count a damaged record as waiting', async () => {
    const p = await s4Project({ summary: 'S.', entities: [], changes: [] })
    await p.w.call('guided:start', p.folder, {})
    await approve(p, p.A, 1, { status: 'waiting' })
    await approve(p, p.B, 2, { status: 'waiting' })
    put(p, p.A.id, 'continuity.json', '{ nope')
    const r = await ask(p)
    await ended(p.w, r.job!.id)
    expect([...new Set(p.w.jobEvents.filter((j) => j.kind === 'continuity').map((j) => j.sceneId))]).toEqual([p.B.id])
  })
})

describe('guided:book', () => {
  it('reads the records once (the list) and no rounds, plans or changes', async () => {
    const p = await threeApproved()
    const { out, reads } = await readsOf(() => p.w.call<GuidedBookPreview>('guided:book', p.folder))
    expect(out.problems).toEqual([])
    expect(out.chapters.flatMap((c) => c.scenes.map((s) => s.source))).toEqual(['approved', 'approved', 'approved'])
    expect(heavy(reads)).toEqual([])
    expect(reads.filter((r) => r.endsWith('/continuity.json'))).toHaveLength(3)
  })

  it('tells a damaged index from a scene that is not approved', async () => {
    const p = await threeApproved()
    put(p, p.A.id, 'index.json', '{ nope')
    rmSync(join(p.sceneDir(p.B.id), 'index.json'))
    const b = await p.w.call<GuidedBookPreview>('guided:book', p.folder)
    expect(b.problems).toEqual(['Chapter 1, Scene 1 cannot be read.', 'Chapter 1, Scene 2 is not approved.'])
  })
})
