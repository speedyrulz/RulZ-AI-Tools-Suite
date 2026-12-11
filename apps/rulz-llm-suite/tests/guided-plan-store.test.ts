// plan.json in the guided store (src/main/guided/store.ts, docs/guided-writing-design.md 10.1) on a temp folder: a
// missing file reads as an empty plan, writes are atomic, raise rev, keep unknown keys and run on the project's chain,
// a damaged file is never written, pruning, and the S2 story-size keys of the setup.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import type { GuidedPlanChange, GuidedScenesProposal } from '../src/shared/guided'
import { emptyPlan } from '../src/shared/guidedPlan'
import type { NovelOutline } from '../src/shared/novel'
import { checkSetupPatch, GuidedStore, NOT_GUIDED_MESSAGE, PlanDamagedError } from '../src/main/guided/store'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

async function setup(guided = true) {
  const folder = mkdtempSync(join(tmpdir(), 'guided-plan-store-'))
  dirs.push(folder)
  mkdirSync(join(folder, '.rulz'), { recursive: true })
  const changes: GuidedPlanChange[] = []
  const store = new GuidedStore({ emitPlan: (c) => changes.push(c) })
  if (guided) await store.start(folder, { planning: 'full', length: 'short' })
  const planFile = join(folder, '.rulz', 'guided', 'plan.json')
  return { folder, store, changes, planFile }
}

const outline = (chapters: { id: string; scenes: string[] }[]): NovelOutline => ({
  format: 1,
  chapters: chapters.map((c) => ({
    id: c.id,
    title: c.id,
    act: '',
    summary: '',
    summaryOf: '',
    scenes: c.scenes.map((s) => ({ id: s, title: s, file: `${s}.md`, beats: '', summary: '', summaryOf: '', pov: null, present: [], sticky: [], status: 'idea', targetWords: null }))
  }))
}) as unknown as NovelOutline

function scenes(id: string, chapterId: string, keys: string[]): GuidedScenesProposal {
  return {
    id,
    jobId: 'j',
    at: 'x',
    modelId: 'm',
    note: '',
    warnings: [],
    kind: 'scenes',
    chapterId,
    basis: { sceneIds: [], chapterKey: '' },
    replace: [],
    scenes: keys.map((key) => ({ key, title: key, beats: 'b', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 1 })),
    usedPending: [],
    staleBasis: null
  }
}

describe('plan.json', () => {
  it('reads a missing file as an empty plan; a write raises rev, keeps unknown keys, is LF with a newline and is announced', async () => {
    const t = await setup()
    expect(await t.store.readPlan(t.folder)).toEqual({ plan: emptyPlan(), damaged: null })
    expect(existsSync(t.planFile)).toBe(false)
    const r = await t.store.updatePlan(t.folder, null, (plan) => ({ plan: { ...plan, scenes: [scenes('g-aaaaaaaaaaaa', 'c1', ['s-1'])] }, result: 7 }))
    expect(r.result).toBe(7)
    expect(r.plan.rev).toBe(1)
    const text = readFileSync(t.planFile, 'utf8')
    expect(text.endsWith('}\n')).toBe(true)
    expect(text).not.toContain('\r')
    expect(t.changes).toHaveLength(1)
    expect(t.changes[0]).toMatchObject({ plan: { rev: 1 }, damaged: null })
    // Unknown keys written by a newer version are kept.
    const raw = JSON.parse(text)
    writeFileSync(t.planFile, JSON.stringify({ ...raw, future: { a: 1 } }))
    await t.store.updatePlan(t.folder, null, (plan) => ({ plan: { ...plan, check: null, chapters: null }, result: undefined }))
    const again = JSON.parse(readFileSync(t.planFile, 'utf8'))
    expect(again.future).toEqual({ a: 1 })
    expect(again.rev).toBe(2)
  })

  it('a change that returns null writes nothing', async () => {
    const t = await setup()
    await t.store.updatePlan(t.folder, null, () => ({ plan: null, result: undefined }))
    expect(existsSync(t.planFile)).toBe(false)
    expect(t.changes).toHaveLength(0)
  })

  it('a damaged or newer plan.json is reported and never written', async () => {
    const t = await setup()
    mkdirSync(join(t.folder, '.rulz', 'guided'), { recursive: true })
    for (const bad of ['{ nope', JSON.stringify({ format: 99, rev: 1 }), '[]']) {
      writeFileSync(t.planFile, bad)
      const r = await t.store.readPlan(t.folder)
      expect(r.plan).toBeNull()
      expect(r.damaged).toMatch(/^The plan file is damaged/)
      await expect(t.store.updatePlan(t.folder, null, (p) => ({ plan: p, result: undefined }))).rejects.toThrow(PlanDamagedError)
      expect(readFileSync(t.planFile, 'utf8')).toBe(bad)
    }
    expect(t.changes).toHaveLength(0)
  })

  it('is refused for a project that is not a guided story', async () => {
    const t = await setup(false)
    await expect(t.store.updatePlan(t.folder, null, (p) => ({ plan: p, result: undefined }))).rejects.toThrow(NOT_GUIDED_MESSAGE)
    expect(existsSync(t.planFile)).toBe(false)
  })

  it('prunes applied and orphaned proposals with the outline it is given', async () => {
    const t = await setup()
    await t.store.updatePlan(t.folder, null, (plan) => ({
      plan: { ...plan, scenes: [scenes('g-aaaaaaaaaaaa', 'c1', ['s-1']), scenes('g-bbbbbbbbbbbb', 'gone', ['s-2']), scenes('g-cccccccccccc', 'c2', ['s-3'])] },
      result: undefined
    }))
    // s-1 is in the outline (applied), chapter "gone" is not: both leave; the write happens though `change` changed nothing.
    const o = outline([{ id: 'c1', scenes: ['s-1'] }, { id: 'c2', scenes: ['s-x'] }])
    const r = await t.store.updatePlan(t.folder, o, () => ({ plan: null, result: undefined }))
    expect(r.plan.scenes.map((p) => p.id)).toEqual(['g-cccccccccccc'])
    expect(r.plan.rev).toBe(2)
  })

  it('runs writes one after the other, so two writers never lose each other', async () => {
    const t = await setup()
    const slow = t.store.updatePlan(t.folder, null, async (plan) => {
      await new Promise((r) => setTimeout(r, 30))
      return { plan: { ...plan, scenes: [...plan.scenes, scenes('g-aaaaaaaaaaaa', 'c1', ['s-1'])] }, result: undefined }
    })
    const fast = t.store.updatePlan(t.folder, null, (plan) => ({ plan: { ...plan, scenes: [...plan.scenes, scenes('g-bbbbbbbbbbbb', 'c2', ['s-2'])] }, result: undefined }))
    await Promise.all([slow, fast])
    const r = await t.store.readPlan(t.folder)
    expect(r.plan?.scenes.map((p) => p.id)).toEqual(['g-aaaaaaaaaaaa', 'g-bbbbbbbbbbbb'])
    expect(r.plan?.rev).toBe(2)
  })
})

describe('story size in the setup', () => {
  it('checkSetupPatch accepts the three numbers in range and null, and refuses anything else with a sentence', () => {
    expect(checkSetupPatch({ chapters: 1, scenesPerChapter: 12, wordsPerScene: 10000 })).toEqual({ chapters: 1, scenesPerChapter: 12, wordsPerScene: 10000 })
    expect(checkSetupPatch({ chapters: null, wordsPerScene: 300 })).toEqual({ chapters: null, wordsPerScene: 300 })
    expect(() => checkSetupPatch({ chapters: 0 })).toThrow('Chapters must be a whole number from 1 to 100.')
    expect(() => checkSetupPatch({ chapters: 101 })).toThrow('from 1 to 100')
    expect(() => checkSetupPatch({ scenesPerChapter: 2.5 })).toThrow(/whole number from 1 to 12/)
    expect(() => checkSetupPatch({ wordsPerScene: '2000' })).toThrow(/from 300 to 10,000/)
    expect(() => checkSetupPatch({ wordsPerScene: 299 })).toThrow(/from 300 to 10,000/)
  })

  it('setSetup saves them; a refused value writes nothing', async () => {
    const t = await setup()
    const file = join(t.folder, '.rulz', 'guided', 'guided.json')
    const next = await t.store.setSetup(t.folder, 1, { chapters: 6, wordsPerScene: null })
    expect(next.rev).toBe(2)
    expect(next.setup).toMatchObject({ chapters: 6, wordsPerScene: null, scenesPerChapter: null })
    const before = readFileSync(file, 'utf8')
    await expect(t.store.setSetup(t.folder, 2, { chapters: 101 })).rejects.toThrow('from 1 to 100')
    await expect(t.store.setSetup(t.folder, 1, { chapters: 5 })).rejects.toThrow()
    expect(readFileSync(file, 'utf8')).toBe(before)
  })
})
