// 0.58.0: scene ranges per chapter (docs/guided-writing-design.md 13), the data, API and planning side: the setup key
// `sceneRange` and its patch rules, storySize's precedence, plan.json `chapterScenes` (read, write, prune),
// guided:setChapterScenes (window and phone), the Plan scenes request's `range` and its resolution at job start, Plan
// all remaining's per-chapter ranges, the range prompt and the per-request schema in the request body, the fewer/more
// warnings and the proposal's `range`. Real Writing and guided stores on a temp folder, a fake chat; no model, no GPU.
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  applySetupPatch,
  checkSetupPatch,
  cleanSetup,
  DEFAULT_GUIDED_SETUP,
  GUIDED_CHAPTER_GONE_MESSAGE,
  GUIDED_SCENE_BOTH_MESSAGE,
  GUIDED_SCENE_RANGE_MESSAGE,
  guidedSceneRangeProblem,
  isSceneRange,
  parseGuidedStory,
  PHONE_GUIDED_CHANNELS,
  serializeGuidedStory,
  type GuidedGetResult,
  type GuidedPlanChange,
  type GuidedPlanFile,
  type GuidedScenesProposal,
  type GuidedSetChapterScenesResult,
  type GuidedSetup,
  type GuidedStory
} from '../src/shared/guided'
import {
  chapterOwnRange,
  chapterSceneRange,
  emptyPlan,
  lengthDefaults,
  parsePlanFile,
  prunePlan,
  sceneRangeFromFields,
  sceneRangeLabel,
  sceneRangeText,
  serializePlanFile,
  storedSceneRange,
  storySize
} from '../src/shared/guidedPlan'
import { planScenesPrompt, scenesBudget, scenesRangeSchema } from '../src/shared/guidedPlanPrompts'
import { OUTLINE_SCENES_SCHEMA, taskText } from '../src/shared/novelPrompts'
import type { NovelOutline } from '../src/shared/novel'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { buildRequestBody } from '../src/main/chat/service'
import { checkChapterScenesRequest, guidedHandlers } from '../src/main/guided/ipc'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore } from '../src/main/novel/store'
import { PhoneHandlers } from '../src/main/phone/registry'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'

// Real files and many store steps per test: under the full suite's load these take longer than the 5 s default.
vi.setConfig({ testTimeout: 30_000 })

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

const SETUP: GuidedSetup = { ...DEFAULT_GUIDED_SETUP }

// ---------------------------------------------------------------------------------------------
// Shared: setup keys, story size, patch rules
// ---------------------------------------------------------------------------------------------

describe('the story range in guided.json', () => {
  it('storySize: a stored range wins, else scenesPerChapter n is n-n, else the exact length default', () => {
    expect(storySize({ length: 'novel', scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    // The range wins even over a scenesPerChapter that disagrees (an older desktop's edit; see 13).
    expect(storySize({ length: 'novel', scenesPerChapter: 5, sceneRange: { min: 2, max: 4 } })).toMatchObject({ scenesPerChapter: 2, sceneRange: { min: 2, max: 4 } })
    expect(storySize({ length: 'novel', scenesPerChapter: 4 })).toMatchObject({ scenesPerChapter: 4, sceneRange: { min: 4, max: 4 } })
    // An old file: no keys at all.
    expect(storySize({ length: 'novella' })).toEqual(lengthDefaults('novella'))
    expect(storySize({ length: 'novella' }).sceneRange).toEqual({ min: 3, max: 3 })
    // A wrong range reads as absent: min = max, min > max, out of range, not whole, not an object.
    for (const bad of [{ min: 4, max: 4 }, { min: 5, max: 3 }, { min: 0, max: 3 }, { min: 2, max: 13 }, { min: 1.5, max: 3 }, 'x', null, [2, 4]]) {
      expect(storySize({ length: 'short', scenesPerChapter: 5, sceneRange: bad as never }).sceneRange, JSON.stringify(bad)).toEqual({ min: 5, max: 5 })
      expect(storySize({ length: 'short', sceneRange: bad as never }).sceneRange, JSON.stringify(bad)).toEqual({ min: 2, max: 2 })
    }
    expect(storedSceneRange({ scenesPerChapter: null })).toBeNull()
    expect(storedSceneRange({ scenesPerChapter: 13 })).toBeNull()
    expect(storedSceneRange({ scenesPerChapter: 2, sceneRange: { min: 2, max: 9 } })).toEqual({ min: 2, max: 9 })
  })

  it('cleanSetup keeps a missing range missing, reads a wrong one as null and keeps only min and max of a good one', () => {
    expect('sceneRange' in cleanSetup({ ...SETUP })).toBe(false)
    expect(cleanSetup({ ...SETUP, sceneRange: { min: 3, max: 3 } }).sceneRange).toBeNull()
    expect(cleanSetup({ ...SETUP, sceneRange: { min: 6, max: 3 } }).sceneRange).toBeNull()
    expect(cleanSetup({ ...SETUP, sceneRange: 'lots' }).sceneRange).toBeNull()
    expect(cleanSetup({ ...SETUP, sceneRange: { min: 3, max: 6, extra: 1 } }).sceneRange).toEqual({ min: 3, max: 6 })
    // A file round trip: a range and its min are written back as they are; a file without it gains nothing.
    const story: GuidedStory = { format: 1, rev: 2, createdAt: '', setup: { ...SETUP, scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } } }
    const again = parseGuidedStory(serializeGuidedStory(story))
    expect('story' in again && again.story.setup).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    expect(serializeGuidedStory({ ...story, setup: SETUP })).not.toContain('sceneRange')
  })

  it('checkSetupPatch: a range, an exact pair and null pass; both keys, and bad pairs, are refused with a sentence', () => {
    expect(checkSetupPatch({ sceneRange: { min: 3, max: 6, junk: true } })).toEqual({ sceneRange: { min: 3, max: 6 } })
    expect(checkSetupPatch({ sceneRange: { min: 4, max: 4 } })).toEqual({ sceneRange: { min: 4, max: 4 } })
    expect(checkSetupPatch({ sceneRange: null })).toEqual({ sceneRange: null })
    expect(checkSetupPatch({ scenesPerChapter: 5 })).toEqual({ scenesPerChapter: 5 })
    expect(() => checkSetupPatch({ scenesPerChapter: 3, sceneRange: { min: 3, max: 5 } })).toThrow(GUIDED_SCENE_BOTH_MESSAGE)
    expect(() => checkSetupPatch({ scenesPerChapter: null, sceneRange: null })).toThrow(GUIDED_SCENE_BOTH_MESSAGE)
    for (const bad of [{ min: 5, max: 3 }, { min: 0, max: 3 }, { min: 1, max: 13 }, { min: 2.5, max: 4 }, { min: 2 }, { min: '2', max: '4' }, 3, 'x', []]) {
      expect(() => checkSetupPatch({ sceneRange: bad }), JSON.stringify(bad)).toThrow(GUIDED_SCENE_RANGE_MESSAGE)
    }
    expect(GUIDED_SCENE_RANGE_MESSAGE).toBe('Scenes per chapter must be whole numbers from 1 to 12, the first no larger than the second.')
    // The single number keeps its own sentence.
    expect(() => checkSetupPatch({ scenesPerChapter: 13 })).toThrow('Scenes per chapter must be a whole number from 1 to 12.')
    expect(guidedSceneRangeProblem(null)).toBeNull()
    expect(guidedSceneRangeProblem({ min: 2, max: 2 })).toBeNull()
    expect(guidedSceneRangeProblem({ min: 3, max: 2 })).toBe(GUIDED_SCENE_RANGE_MESSAGE)
    expect(isSceneRange({ min: 2, max: 2 }, true)).toBe(false)
  })

  it('applySetupPatch rewrites both keys: a range stores its min, an exact pair or the old number drops the range, null clears both', () => {
    const ranged = applySetupPatch({ ...SETUP }, { sceneRange: { min: 3, max: 6 } })
    expect(ranged).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    const exact = applySetupPatch(ranged, { sceneRange: { min: 4, max: 4 } })
    expect(exact.scenesPerChapter).toBe(4)
    expect('sceneRange' in exact).toBe(false)
    // An older client's single number turns a range into that exact count.
    const old = applySetupPatch(ranged, { scenesPerChapter: 5 })
    expect(old.scenesPerChapter).toBe(5)
    expect('sceneRange' in old).toBe(false)
    for (const patch of [{ sceneRange: null }, { scenesPerChapter: null }]) {
      const cleared = applySetupPatch(ranged, patch)
      expect(cleared.scenesPerChapter).toBeNull()
      expect('sceneRange' in cleared).toBe(false)
    }
    // A patch that does not touch scenes leaves both alone; the input is not changed; unknown keys stay.
    const other = applySetupPatch({ ...ranged, future: 'x' } as GuidedSetup, { chapters: 9 })
    expect(other).toMatchObject({ chapters: 9, scenesPerChapter: 3, sceneRange: { min: 3, max: 6 }, future: 'x' })
    expect(ranged.chapters).toBeNull()
  })

  it('the form helpers read From / To fields and label a range', () => {
    expect(sceneRangeFromFields('', '')).toEqual({ range: null })
    expect(sceneRangeFromFields('3', '')).toEqual({ range: { min: 3, max: 3 } })
    expect(sceneRangeFromFields(' ', '5')).toEqual({ range: { min: 5, max: 5 } })
    expect(sceneRangeFromFields('3', '6')).toEqual({ range: { min: 3, max: 6 } })
    for (const [a, b] of [['6', '3'], ['0', '2'], ['2', '13'], ['2.5', '4'], ['two', '']]) {
      expect(sceneRangeFromFields(a, b), `${a}-${b}`).toEqual({ problem: GUIDED_SCENE_RANGE_MESSAGE })
    }
    expect(sceneRangeText({ min: 3, max: 6 })).toBe('3-6')
    expect(sceneRangeText({ min: 4, max: 4 })).toBe('4')
    expect(sceneRangeLabel({ min: 3, max: 6 })).toBe('Scenes 3-6')
    expect(sceneRangeLabel({ min: 4, max: 4 })).toBe('Scenes 4')
  })
})

// ---------------------------------------------------------------------------------------------
// Shared: plan.json chapterScenes
// ---------------------------------------------------------------------------------------------

const outlineOf = (...ids: string[]): NovelOutline =>
  ({ format: 1, chapters: ids.map((id) => ({ id, title: id, act: '', summary: '', scenes: [] })) }) as unknown as NovelOutline

describe('plan.json chapterScenes', () => {
  it('keeps good entries (exact ones too), drops bad ones, drops the key when none is left, and round trips', () => {
    const text = JSON.stringify({
      ...emptyPlan(),
      rev: 4,
      chapterScenes: { 'c-a': { min: 3, max: 6 }, 'c-b': { min: 4, max: 4 }, 'c-c': { min: 6, max: 3 }, 'c-d': { min: 0, max: 2 }, 'c-e': 'x', '': { min: 1, max: 2 } },
      future: 1
    })
    const r = parsePlanFile(text)
    if (!('plan' in r)) throw new Error('expected a plan')
    expect(r.plan.chapterScenes).toEqual({ 'c-a': { min: 3, max: 6 }, 'c-b': { min: 4, max: 4 } })
    expect(r.plan.future).toBe(1)
    const again = parsePlanFile(serializePlanFile(r.plan))
    expect('plan' in again && again.plan).toEqual(r.plan)
    for (const bad of [{ 'c-a': { min: 3, max: 1 } }, 'x', [1], null]) {
      const p = parsePlanFile(JSON.stringify({ ...emptyPlan(), chapterScenes: bad }))
      expect('plan' in p && 'chapterScenes' in p.plan, JSON.stringify(bad)).toBe(false)
    }
    // A plan without ranges writes no key.
    expect(serializePlanFile(emptyPlan())).not.toContain('chapterScenes')
  })

  it("a scene list's range is kept; a wrong one is left out", () => {
    const list = { id: 'g-aaaaaaaaaaaa', kind: 'scenes', chapterId: 'c-a', scenes: [], replace: [], usedPending: [], staleBasis: null }
    const r = parsePlanFile(JSON.stringify({ ...emptyPlan(), scenes: [{ ...list, range: { min: 2, max: 5 } }, { ...list, id: 'g-bbbbbbbbbbbb', range: { min: 5, max: 2 } }] }))
    if (!('plan' in r)) throw new Error('expected a plan')
    expect(r.plan.scenes[0].range).toEqual({ min: 2, max: 5 })
    expect('range' in r.plan.scenes[1]).toBe(false)
  })

  it('prunePlan drops the entries of chapters no longer in the outline, and returns the same object when none is', () => {
    const plan: GuidedPlanFile = { ...emptyPlan(), chapterScenes: { 'c-a': { min: 3, max: 6 }, 'c-gone': { min: 2, max: 2 } } }
    const pruned = prunePlan(plan, outlineOf('c-a', 'c-b'))
    expect(pruned.chapterScenes).toEqual({ 'c-a': { min: 3, max: 6 } })
    expect(plan.chapterScenes).toHaveProperty('c-gone')
    const none = prunePlan({ ...emptyPlan(), chapterScenes: { 'c-gone': { min: 2, max: 3 } } }, outlineOf('c-a'))
    expect('chapterScenes' in none).toBe(false)
    const same = { ...emptyPlan(), chapterScenes: { 'c-a': { min: 3, max: 6 } } }
    expect(prunePlan(same, outlineOf('c-a'))).toBe(same)
    const bare = emptyPlan()
    expect(prunePlan(bare, outlineOf('c-a'))).toBe(bare)
  })

  it("a chapter uses its own range, else the story's", () => {
    const plan = { chapterScenes: { 'c-a': { min: 4, max: 7 } } }
    const setup = { length: 'novel' as const, scenesPerChapter: 2, sceneRange: { min: 2, max: 3 } }
    expect(chapterSceneRange(plan, setup, 'c-a')).toEqual({ range: { min: 4, max: 7 }, own: true })
    expect(chapterSceneRange(plan, setup, 'c-b')).toEqual({ range: { min: 2, max: 3 }, own: false })
    expect(chapterSceneRange(null, { length: 'novella' }, 'c-a')).toEqual({ range: { min: 3, max: 3 }, own: false })
    expect(chapterOwnRange(plan, 'toString')).toBeNull()
  })
})

// ---------------------------------------------------------------------------------------------
// Shared: the prompt
// ---------------------------------------------------------------------------------------------

describe('the Plan scenes prompt', () => {
  const common = { style: 'Style.', povTense: 'third-past' as const, context: 'CTX', note: 'Keep it short.', guide: 'GUIDE', chapterNumber: 2, chapterTitle: 'Landfall', entryIds: 'IDS' }
  const SCHEMA_BEFORE = JSON.stringify(OUTLINE_SCENES_SCHEMA)

  it('an exact range is the prompt of before: same text, the shared schema, the same budget', () => {
    const byCount = planScenesPrompt({ ...common, count: 3 })
    const byRange = planScenesPrompt({ ...common, range: { min: 3, max: 3 } })
    expect(byRange).toEqual(byCount)
    expect(byCount.schema).toBe(OUTLINE_SCENES_SCHEMA)
    expect(byCount.maxTokens).toBe(scenesBudget(3))
    expect(byCount.user).toContain(taskText('outlineScenes', { count: 3, note: 'Keep it short.' }))
    expect(byCount.user).toContain('Outline 3 scenes for this chapter.')
    expect(byCount.user).not.toContain('Plan between')
  })

  it('min < max asks for a number between them, sends a schema copy with minItems and maxItems and budgets for max', () => {
    const p = planScenesPrompt({ ...common, range: { min: 3, max: 6 } })
    expect(p.user).toContain('Plan between 3 and 6 scenes for this chapter: choose the number that best suits its synopsis and events. Give each scene a title')
    expect(p.user).not.toContain('Outline')
    expect(p.user).toContain('Reply as JSON: {"scenes"')
    expect(p.user).toContain("The author's note: Keep it short.")
    expect(p.maxTokens).toBe(scenesBudget(6))
    const scenes = (p.schema as typeof OUTLINE_SCENES_SCHEMA & { properties: { scenes: { maxItems: number } } }).properties.scenes
    expect(scenes.minItems).toBe(3)
    expect(scenes.maxItems).toBe(6)
    expect(scenes.items).toEqual(OUTLINE_SCENES_SCHEMA.properties.scenes.items)
    // The Editor's schema is never changed.
    expect(JSON.stringify(OUTLINE_SCENES_SCHEMA)).toBe(SCHEMA_BEFORE)
    expect(scenesRangeSchema({ min: 1, max: 2 })).not.toBe(OUTLINE_SCENES_SCHEMA)
    // The Editor's own outlineScenes text, which never passes a range, is unchanged.
    expect(taskText('outlineScenes', { count: 4 })).toMatch(/^Outline 4 scenes for this chapter\. Give each scene/)
  })
})

// ---------------------------------------------------------------------------------------------
// Main: setup patches, guided:setChapterScenes, the phone
// ---------------------------------------------------------------------------------------------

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

async function ipcSetup() {
  const base = mkdtempSync(join(tmpdir(), 'guided-scene-ranges-'))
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
  const events: GuidedPlanChange[] = []
  const store = new GuidedStore({ emitPlan: (c) => events.push(c) })
  await store.start(folder, { planning: 'full', length: 'short' })
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: silentChat(),
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }) },
    gate: new ModelGate(),
    guided: store,
    holds: (owner, f) => novel.ownersOf(f).includes(owner),
    emit: () => undefined
  })
  const h = guidedHandlers({ novel, store, runs })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  const planText = () => readFileSync(join(folder, '.rulz', 'guided', 'plan.json'), 'utf8')
  const guidedText = () => readFileSync(join(folder, '.rulz', 'guided', 'guided.json'), 'utf8')
  const plan = async () => (await store.readPlan(folder)).plan as GuidedPlanFile
  return { novel, folder, store, h, call, events, plan, planText, guidedText, chapterId: st.outline.chapters[0].id }
}

describe('the story range through setSetup, saveDoc and start', () => {
  it('stores a range with its min, writes nothing for the same range, and an old single number drops it', async () => {
    const t = await ipcSetup()
    const s2 = await t.call<GuidedStory>('guided:setSetup', t.folder, 1, { sceneRange: { min: 3, max: 6 } })
    expect(s2.rev).toBe(2)
    expect(JSON.parse(t.guidedText()).setup).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })
    // The same range again: nothing written.
    expect((await t.call<GuidedStory>('guided:setSetup', t.folder, 2, { sceneRange: { min: 3, max: 6 } })).rev).toBe(2)
    // Both keys: refused, nothing written.
    const before = t.guidedText()
    await expect(t.call('guided:setSetup', t.folder, 2, { scenesPerChapter: 3, sceneRange: { min: 3, max: 6 } })).rejects.toThrow(GUIDED_SCENE_BOTH_MESSAGE)
    await expect(t.call('guided:setSetup', t.folder, 2, { sceneRange: { min: 6, max: 3 } })).rejects.toThrow(GUIDED_SCENE_RANGE_MESSAGE)
    expect(t.guidedText()).toBe(before)
    // An older phone sends scenesPerChapter: the exact count, the range gone.
    const s3 = await t.call<GuidedStory>('guided:setSetup', t.folder, 2, { scenesPerChapter: 5 })
    expect(s3.rev).toBe(3)
    const setup3 = JSON.parse(t.guidedText()).setup
    expect(setup3.scenesPerChapter).toBe(5)
    expect('sceneRange' in setup3).toBe(false)
    // min = max is stored as the single number; null clears both.
    await t.call('guided:setSetup', t.folder, 3, { sceneRange: { min: 2, max: 7 } })
    await t.call('guided:setSetup', t.folder, 4, { sceneRange: { min: 4, max: 4 } })
    expect(JSON.parse(t.guidedText()).setup.scenesPerChapter).toBe(4)
    expect('sceneRange' in JSON.parse(t.guidedText()).setup).toBe(false)
    await t.call('guided:setSetup', t.folder, 5, { sceneRange: { min: 2, max: 7 } })
    const s7 = await t.call<GuidedStory>('guided:setSetup', t.folder, 6, { sceneRange: null })
    expect(s7.setup.scenesPerChapter).toBeNull()
    expect('sceneRange' in s7.setup).toBe(false)
    expect(storySize(s7.setup).sceneRange).toEqual({ min: 2, max: 2 })
  })

  it('the overview save passes sceneRange through (checked twice without tripping "not both")', async () => {
    const t = await ipcSetup()
    const save = (rev: number, setupPatch: Record<string, unknown>) =>
      t.call<{ ok: boolean; rev?: number }>('guided:saveDoc', {
        folder: t.folder,
        target: { kind: 'new', template: 'overview', requestId: `req-00000${rev}` },
        before: {},
        values: { premise: 'A keeper.' },
        baseHash: '',
        rev,
        setupPatch
      })
    expect(await save(1, { chapters: 4, sceneRange: { min: 2, max: 5 } })).toMatchObject({ ok: true, rev: 2 })
    expect(JSON.parse(t.guidedText()).setup).toMatchObject({ chapters: 4, scenesPerChapter: 2, sceneRange: { min: 2, max: 5 } })
    await expect(save(2, { scenesPerChapter: 2, sceneRange: { min: 2, max: 5 } })).rejects.toThrow(GUIDED_SCENE_BOTH_MESSAGE)
  })

  it('guided:start takes a range too', async () => {
    const t = await ipcSetup()
    const other = await t.novel.createProject('Second')
    const story = await t.call<GuidedStory>('guided:start', other.folder, { ...DEFAULT_GUIDED_SETUP, scenesPerChapter: undefined, sceneRange: { min: 3, max: 4 } })
    expect(story.setup).toMatchObject({ scenesPerChapter: 3, sceneRange: { min: 3, max: 4 } })
  })
})

describe('guided:setChapterScenes', () => {
  it('sets, keeps and clears a chapter range with rev + 1 and the plan event; guided:get says sceneRanges', async () => {
    const t = await ipcSetup()
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.sceneRanges).toBe(true)
    const r1 = await t.call<GuidedSetChapterScenesResult>('guided:setChapterScenes', { folder: t.folder, chapterId: t.chapterId, range: { min: 3, max: 6 } })
    expect(r1.plan.chapterScenes).toEqual({ [t.chapterId]: { min: 3, max: 6 } })
    expect(r1.plan.rev).toBe(1)
    expect(JSON.parse(t.planText()).chapterScenes).toEqual({ [t.chapterId]: { min: 3, max: 6 } })
    expect(t.events.at(-1)?.plan?.chapterScenes).toEqual({ [t.chapterId]: { min: 3, max: 6 } })
    // An exact count is a chapter range too.
    const r2 = await t.call<GuidedSetChapterScenesResult>('guided:setChapterScenes', { folder: t.folder, chapterId: t.chapterId, range: { min: 4, max: 4 } })
    expect(r2.plan.chapterScenes).toEqual({ [t.chapterId]: { min: 4, max: 4 } })
    expect(r2.plan.rev).toBe(2)
    // The same range again: nothing written, no event.
    const n = t.events.length
    const same = await t.call<GuidedSetChapterScenesResult>('guided:setChapterScenes', { folder: t.folder, chapterId: t.chapterId, range: { min: 4, max: 4 } })
    expect(same.plan.rev).toBe(2)
    expect(t.events).toHaveLength(n)
    // null: back to the story's range; the key goes when no chapter has one.
    const r3 = await t.call<GuidedSetChapterScenesResult>('guided:setChapterScenes', { folder: t.folder, chapterId: t.chapterId, range: null })
    expect(r3.plan.rev).toBe(3)
    expect('chapterScenes' in r3.plan).toBe(false)
    expect(t.planText()).not.toContain('chapterScenes')
    expect((await t.call<GuidedGetResult>('guided:get', t.folder)).plan?.chapterScenes).toBeUndefined()
  })

  it('refuses a bad range, a missing chapter and a chapter no longer in the outline; writes nothing', async () => {
    const t = await ipcSetup()
    for (const range of [{ min: 5, max: 2 }, { min: 0, max: 2 }, { min: 1, max: 13 }, undefined, 'x']) {
      await expect(t.call('guided:setChapterScenes', { folder: t.folder, chapterId: t.chapterId, range }), JSON.stringify(range)).rejects.toThrow(GUIDED_SCENE_RANGE_MESSAGE)
    }
    await expect(t.call('guided:setChapterScenes', { folder: t.folder, chapterId: 'c-nothere', range: { min: 2, max: 3 } })).rejects.toThrow(GUIDED_CHAPTER_GONE_MESSAGE)
    await expect(t.call('guided:setChapterScenes', { folder: t.folder, chapterId: '', range: null })).rejects.toThrow('The chapter is missing.')
    await expect(t.call('guided:setChapterScenes', { folder: 'relative', chapterId: t.chapterId, range: null })).rejects.toThrow('full path')
    expect(t.events).toHaveLength(0)
    expect(checkChapterScenesRequest({ folder: t.folder, chapterId: 'c-x', range: { min: 2, max: 3, extra: 1 } })).toEqual({ folder: t.folder, chapterId: 'c-x', range: { min: 2, max: 3 } })
  })

  it("an entry of a removed chapter is left out of guided:get and dropped with the next plan write", async () => {
    const t = await ipcSetup()
    await t.store.updatePlan(t.folder, null, (p) => ({ plan: { ...p, chapterScenes: { [t.chapterId]: { min: 2, max: 3 }, 'c-gone0001': { min: 5, max: 6 } } }, result: undefined }))
    expect((await t.call<GuidedGetResult>('guided:get', t.folder)).plan?.chapterScenes).toEqual({ [t.chapterId]: { min: 2, max: 3 } })
    // Still in the file until the next write.
    expect(JSON.parse(t.planText()).chapterScenes).toHaveProperty('c-gone0001')
    await t.call('guided:clearCheck', t.folder)
    expect(JSON.parse(t.planText()).chapterScenes).toEqual({ [t.chapterId]: { min: 2, max: 3 } })
  })

  it('the phone: listed, and refused unless the phone holds the project', async () => {
    expect(PHONE_GUIDED_CHANNELS).toContain('guided:setChapterScenes')
    const t = await ipcSetup()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: (owner, f) => t.novel.ownersOf(f).includes(owner) })
    for (const channel of PHONE_GUIDED_CHANNELS) phone.register(channel, ((owner: string, ...args: unknown[]) => t.h[channel](owner, ...args)) as never)
    const args = [{ folder: t.folder, chapterId: t.chapterId, range: { min: 2, max: 4 } }]
    await expect(phone.invoke('phone:a', 'guided:setChapterScenes', args)).rejects.toThrow('That project is not open on this phone.')
    expect(t.events).toHaveLength(0)
    await t.novel.openProject(t.folder, 'phone:a')
    const r = (await phone.invoke('phone:a', 'guided:setChapterScenes', args)) as GuidedSetChapterScenesResult
    expect(r.plan.chapterScenes).toEqual({ [t.chapterId]: { min: 2, max: 4 } })
  })
})

// ---------------------------------------------------------------------------------------------
// Main: planning with ranges (fake chat)
// ---------------------------------------------------------------------------------------------

type Reply = string | { chunks: string[]; hold?: Promise<void> }

function makeChat(reply: (req: ChatRequest, n: number) => Reply) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  const chat: WritingChat = {
    countText: async (_m, text) => Math.ceil(text.length / 4),
    countTokens: async (_m, messages) => messages.reduce((n, m) => n + Math.ceil(String(m.content).length / 4) + 4, 0),
    start: async (req) => {
      requests.push(req)
      const send = (e: StreamEvent): void => handlers.get(req.requestId)?.(e)
      const r = reply(req, requests.length - 1)
      const spec = typeof r === 'string' ? { chunks: [r] } : r
      for (const c of spec.chunks) send({ type: 'delta', requestId: req.requestId, content: c })
      if (spec.hold) await spec.hold
      send({ type: 'done', requestId: req.requestId, stats: { stopReason: 'stop' } } as StreamEvent)
    },
    abort: () => undefined,
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
  return { chat, requests }
}

const SCENES = (n: number) => JSON.stringify({ scenes: Array.from({ length: n }, (_, i) => ({ title: `Scene ${i + 1}`, beats: `Beat ${i + 1}.`, pov: null, present: [] })) })

async function runSetup(opts: { reply?: (req: ChatRequest, n: number) => Reply; setup?: Partial<GuidedSetup> } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-scene-ranges-runs-'))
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
  writeFileSync(join(folder, 'bible', 'story-overview.md'), '---\nname: Story overview\nkind: lore\n---\n## Premise\nA keeper guards a lamp.\n')
  const guided = new GuidedStore()
  await guided.start(folder, { planning: 'full', length: 'short', ...opts.setup })
  const c = makeChat(opts.reply ?? (() => SCENES(3)))
  let n = 0
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: c.chat,
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 16384 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 16384 }) },
    gate: new ModelGate(),
    guided,
    emit: () => undefined,
    emitPlan: () => undefined,
    newId: () => `id${++n}`,
    throttleMs: 0
  })
  const ids = ['c-one0001', 'c-two0002', 'c-thr0003']
  await novel.outlinePatch(folder, [
    ...ids.flatMap((id, i) => [
      { op: 'addChapter' as const, chapterId: id, sceneId: `s-${id.slice(2)}`, title: `Part ${i + 1}`, index: null },
      { op: 'setChapter' as const, chapterId: id, field: 'summary' as const, value: `What happens in part ${i + 1}.` }
    ]),
    { op: 'removeBlankChapter', chapterId: st.outline.chapters[0].id }
  ])
  const plan = async () => (await guided.readPlan(folder)).plan as GuidedPlanFile
  const setRanges = (chapterScenes: Record<string, { min: number; max: number }>) =>
    guided.updatePlan(folder, null, (p) => ({ plan: { ...p, chapterScenes }, result: undefined }))
  const finished = async (jobId: string) => {
    for (let i = 0; i < 3000; i++) {
      const j = runs.planList(folder).find((x) => x.id === jobId)
      if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return j
      await new Promise((r) => setTimeout(r, 2))
    }
    throw new Error('the job did not finish')
  }
  return { ...c, novel, folder, guided, runs, plan, setRanges, finished, ids }
}

/** The scenes array of the schema in the HTTP body the chat service builds from a captured request. */
function bodyScenes(req: ChatRequest): { minItems?: number; maxItems?: number } {
  const body = buildRequestBody('m', [], req.sampling) as { response_format: { json_schema: { schema: { properties: { scenes: { minItems?: number; maxItems?: number } } } } } }
  return body.response_format.json_schema.schema.properties.scenes
}

describe('Plan scenes with a range', () => {
  it('a request range: the range prompt, minItems/maxItems in the request body, the budget by max, the range on the proposal', async () => {
    const t = await runSetup({ reply: () => SCENES(4) })
    const job = await t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: t.ids[0], range: { min: 3, max: 6 }, note: '' })
    const done = await t.finished(job.id)
    expect(done.status).toBe('done')
    expect(done.warnings).toEqual([])
    const req = t.requests[0]
    expect(req.resumeKey).toMatch(/^writing:./)
    expect(String(req.messages[1].content)).toContain('Plan between 3 and 6 scenes for this chapter: choose the number that best suits its synopsis and events.')
    expect(JSON.parse(req.sampling.jsonSchema).properties.scenes).toMatchObject({ minItems: 3, maxItems: 6 })
    expect(bodyScenes(req)).toMatchObject({ minItems: 3, maxItems: 6 })
    expect(req.sampling.maxTokens).toBe(scenesBudget(6))
    expect((buildRequestBody('m', [], req.sampling) as { max_tokens: number }).max_tokens).toBe(scenesBudget(6))
    const p = (await t.plan()).scenes[0]
    expect(p.range).toEqual({ min: 3, max: 6 })
    expect(p.scenes).toHaveLength(4)
    // Try again sends the proposal's range: the same request again.
    const again = await t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: p.chapterId, range: p.range, note: p.note })
    await t.finished(again.id)
    expect(JSON.parse(t.requests[1].sampling.jsonSchema).properties.scenes).toMatchObject({ minItems: 3, maxItems: 6 })
    expect((await t.plan()).scenes[0].range).toEqual({ min: 3, max: 6 })
  })

  it('more than max: the first max are kept with a warning; fewer than min: kept with a warning; never a failure', async () => {
    const more = await runSetup({ reply: () => SCENES(8) })
    const d1 = await more.finished((await more.runs.planJob({ kind: 'planScenes', folder: more.folder, chapterId: more.ids[0], range: { min: 2, max: 5 }, note: '' })).id)
    expect(d1.status).toBe('done')
    expect(d1.warnings).toContain('The model wrote 8 scenes; the first 5 were kept.')
    const p1 = (await more.plan()).scenes[0]
    expect(p1.scenes.map((s) => s.title)).toEqual(['Scene 1', 'Scene 2', 'Scene 3', 'Scene 4', 'Scene 5'])
    expect(p1.warnings).toContain('The model wrote 8 scenes; the first 5 were kept.')
    const fewer = await runSetup({ reply: () => SCENES(1) })
    const d2 = await fewer.finished((await fewer.runs.planJob({ kind: 'planScenes', folder: fewer.folder, chapterId: fewer.ids[0], range: { min: 3, max: 5 }, note: '' })).id)
    expect(d2.status).toBe('done')
    expect(d2.warnings).toContain('The model wrote 1 scenes, fewer than the 3 asked for.')
    expect((await fewer.plan()).scenes[0].scenes).toHaveLength(1)
  })

  it('an exact count plans as before: the Outline text, the shared schema, no range warnings, the range n-n recorded', async () => {
    const t = await runSetup({ reply: () => SCENES(4) })
    const done = await t.finished((await t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: t.ids[0], count: 2, note: '' })).id)
    expect(done.status).toBe('done')
    // Before 0.58.0 an exact count kept a longer reply (up to 12) without a warning; it still does.
    expect(done.warnings).toEqual([])
    const req = t.requests[0]
    expect(String(req.messages[1].content)).toContain('Outline 2 scenes for this chapter.')
    expect(String(req.messages[1].content)).not.toContain('Plan between')
    expect(req.sampling.jsonSchema).toBe(JSON.stringify(OUTLINE_SCENES_SCHEMA))
    expect(bodyScenes(req).maxItems).toBeUndefined()
    expect(req.sampling.maxTokens).toBe(scenesBudget(2))
    const p = (await t.plan()).scenes[0]
    expect(p.range).toEqual({ min: 2, max: 2 })
    expect(p.scenes).toHaveLength(4)
  })

  it('resolution at job start: range, then count, then the chapter entry, then the story range; both are refused', async () => {
    const t = await runSetup({ setup: { sceneRange: { min: 2, max: 4 } } })
    await t.setRanges({ [t.ids[1]]: { min: 5, max: 7 } })
    const run = async (req: Record<string, unknown>) => {
      const job = await t.runs.planJob({ kind: 'planScenes', folder: t.folder, note: '', ...req })
      await t.finished(job.id)
      return JSON.parse(t.requests.at(-1)!.sampling.jsonSchema).properties.scenes as { minItems: number; maxItems?: number }
    }
    // The story range (no chapter entry).
    expect(await run({ chapterId: t.ids[0] })).toMatchObject({ minItems: 2, maxItems: 4 })
    // The chapter's own entry.
    expect(await run({ chapterId: t.ids[1] })).toMatchObject({ minItems: 5, maxItems: 7 })
    // A count is exact for that run, over the chapter's entry.
    const counted = await run({ chapterId: t.ids[1], count: 3 })
    expect(counted.minItems).toBe(1)
    expect(counted.maxItems).toBeUndefined()
    expect(String(t.requests.at(-1)!.messages[1].content)).toContain('Outline 3 scenes')
    // A request range wins over the entry.
    expect(await run({ chapterId: t.ids[1], range: { min: 1, max: 2 } })).toMatchObject({ minItems: 1, maxItems: 2 })
    // count and range together, or a bad range: refused before anything runs.
    const n = t.requests.length
    await expect(t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: t.ids[2], count: 3, range: { min: 2, max: 4 }, note: '' })).rejects.toThrow(GUIDED_SCENE_BOTH_MESSAGE)
    await expect(t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: t.ids[2], range: { min: 4, max: 2 }, note: '' })).rejects.toThrow(GUIDED_SCENE_RANGE_MESSAGE)
    expect(t.requests).toHaveLength(n)
  })

  it('Plan all remaining: each chapter its own entry or the story range, all taken when the job starts', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const t = await runSetup({ setup: { scenesPerChapter: 3 }, reply: (_req, n) => (n === 0 ? { chunks: [SCENES(3)], hold } : SCENES(3)) })
    await t.setRanges({ [t.ids[1]]: { min: 2, max: 5 } })
    const job = await t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })
    for (let i = 0; i < 3000 && t.requests.length === 0; i++) await new Promise((r) => setTimeout(r, 2))
    // Changed while the job runs: not used by this job.
    await t.setRanges({ [t.ids[1]]: { min: 2, max: 5 }, [t.ids[2]]: { min: 6, max: 8 } })
    release()
    const done = await t.finished(job.id)
    expect(done.status).toBe('done')
    const schemas = t.requests.map((r) => JSON.parse(r.sampling.jsonSchema).properties.scenes as { minItems: number; maxItems?: number })
    expect(schemas).toHaveLength(3)
    expect(schemas[0].maxItems).toBeUndefined()
    expect(schemas[1]).toMatchObject({ minItems: 2, maxItems: 5 })
    expect(schemas[2].maxItems).toBeUndefined()
    expect(String(t.requests[2].messages[1].content)).toContain('Outline 3 scenes')
    const ranges = (await t.plan()).scenes.map((p: GuidedScenesProposal) => [p.chapterId, p.range])
    expect(ranges).toEqual([
      [t.ids[0], { min: 3, max: 3 }],
      [t.ids[1], { min: 2, max: 5 }],
      [t.ids[2], { min: 3, max: 3 }]
    ])
  })
})
