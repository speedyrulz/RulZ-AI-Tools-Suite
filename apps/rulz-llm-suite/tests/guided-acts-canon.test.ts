// 0.59.0: the act guide and canon rules (docs/guided-writing-design.md 14), everything but the screens: the setup key
// `canonRules`, plan.json `actGuide` and `actProposal` (strict writes, lenient reads, unknown keys kept), the act helpers
// (groups, the author check, placement on Accept, renames), Suggest acts, Plan chapters within the acts (the enum and
// the exact total in the request body), the canon rules and the act line in every guided request but continuity, the
// canon refusal, the Story check's basis, guided:saveActGuide, Accept and Discard of an act suggestion, the phone, and
// the files a 0.58.0 project already has. Real Writing and guided stores on a temp folder, a fake chat; no model, no GPU.
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  applySetupPatch,
  canonRulesFromText,
  canonRulesOf,
  canonRulesProblem,
  canonRulesText,
  checkSetupPatch,
  DEFAULT_GUIDED_SETUP,
  GUIDED_ACT_CONFLICT_MESSAGE,
  GUIDED_ACT_OVERFULL_MESSAGE,
  GUIDED_ACT_RENAME_SWAP_MESSAGE,
  GUIDED_ACT_UNMATCHED_MESSAGE,
  GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE,
  GUIDED_ACTS_FULL_MESSAGE,
  GUIDED_CANON_INVALID_MESSAGE,
  GUIDED_CANON_TOO_LARGE_MESSAGE,
  GUIDED_STALE_CHECK_MESSAGE,
  guidedActSumMessage,
  guidedChecklist,
  parseGuidedStory,
  PHONE_GUIDED_CHANNELS,
  serializeGuidedStory,
  type GuidedActGuide,
  type GuidedActProposal,
  type GuidedApplyResult,
  type GuidedGetResult,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedSaveActGuideResult,
  type GuidedSetup,
  type GuidedStory
} from '../src/shared/guided'
import {
  actCounts,
  actGroups,
  actGuideOf,
  actGuideProblem,
  actInsertIndex,
  actProposalOf,
  actRenameClash,
  actRenames,
  actsCanonHash,
  authorPlanCheck,
  chapterKey,
  emptyPlan,
  matchActCounts,
  newActId,
  parsePlanFile,
  planApplyOps,
  relabelOps,
  relabelPendingProposals,
  serializePlanFile,
  storyCheckStale
} from '../src/shared/guidedPlan'
import {
  ACTS_BUDGET,
  actChaptersSchema,
  actPositionLine,
  actsSchema,
  chaptersBudget,
  planActsPrompt,
  planChaptersPrompt,
  planScenesPrompt,
  REDO_BUDGET,
  redoChapterPrompt,
  scenesBudget,
  STORY_CHECK_BUDGET,
  STORY_CHECK_CANON_TASK,
  storyCheckPrompt
} from '../src/shared/guidedPlanPrompts'
import { canonBlock, SCENE_CHECK_CANON_TASK } from '../src/shared/guidedPrompts'
import type { NovelChapter, NovelOutline, NovelScene } from '../src/shared/novel'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { buildRequestBody } from '../src/main/chat/service'
import { checkActsApplyRequest, checkSaveActGuideRequest, guidedHandlers } from '../src/main/guided/ipc'
import { actsNow } from '../src/main/guided/planRuns'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore } from '../src/main/novel/store'
import { PhoneHandlers } from '../src/main/phone/registry'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, planReply, qaReply, seedVersion } from './helpers/guidedJobs'

vi.setConfig({ testTimeout: 60_000 })

const dirs: string[] = []
afterEach(async () => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
  await cleanDirs()
})

const RULES = ['Magic always costs blood.', 'No one returns from the Grey Sea.']
const act = (id: string, name: string, chapters: number | null = null, summary = `What happens in ${name}.`) => ({ id, name, summary, chapters })
const A1 = 'a-aaaaaaaaaa'
const A2 = 'a-bbbbbbbbbb'
const A3 = 'a-cccccccccc'
const MODEL_GUIDE: GuidedActGuide = { split: 'model', list: [act(A1, 'Arrival'), act(A2, 'Storm'), act(A3, 'Return')] }
const authorGuide = (a: number, b: number, c: number): GuidedActGuide => ({ split: 'author', list: [act(A1, 'Arrival', a), act(A2, 'Storm', b), act(A3, 'Return', c)] })

// ---------------------------------------------------------------------------------------------
// Shared: canon rules in guided.json
// ---------------------------------------------------------------------------------------------

describe('canon rules: the setup key', () => {
  it('text in and out: one rule per line, trimmed, empty lines left out', () => {
    expect(canonRulesFromText('  Magic always costs blood. \r\n\n\nNo one returns from the Grey Sea.\r  ')).toEqual(RULES)
    expect(canonRulesText(RULES)).toBe('Magic always costs blood.\nNo one returns from the Grey Sea.')
    expect(canonRulesFromText('   \n  ')).toEqual([])
  })

  it('the limits: 50 rules, 500 characters each, 10,000 in all, one line each, text only', () => {
    expect(GUIDED_CANON_INVALID_MESSAGE).toBe('Use up to 50 rules, each up to 500 characters, and no more than 10,000 characters in total.')
    expect(canonRulesProblem(Array.from({ length: 50 }, (_, i) => `Rule ${i}.`))).toBeNull()
    expect(canonRulesProblem(Array.from({ length: 51 }, (_, i) => `Rule ${i}.`))).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canonRulesProblem(['x'.repeat(500)])).toBeNull()
    expect(canonRulesProblem(['x'.repeat(501)])).toBe(GUIDED_CANON_INVALID_MESSAGE)
    // 20 rules of 500 = 10,000 exactly; one more character is too many.
    expect(canonRulesProblem(Array.from({ length: 20 }, () => 'x'.repeat(500)))).toBeNull()
    expect(canonRulesProblem([...Array.from({ length: 19 }, () => 'x'.repeat(500)), 'x'.repeat(499), 'yy'])).toBe(GUIDED_CANON_INVALID_MESSAGE)
    for (const bad of [['two\nlines'], [''], ['  '], [3], 'text', null, {}]) expect(canonRulesProblem(bad), JSON.stringify(bad)).toBe(GUIDED_CANON_INVALID_MESSAGE)
  })

  it('canonRulesOf reads leniently: a wrong stored value reads as none', () => {
    expect(canonRulesOf({ canonRules: ['  a  ', '', 'b'] })).toEqual(['a', 'b'])
    expect(canonRulesOf({ canonRules: null })).toEqual([])
    expect(canonRulesOf(undefined)).toEqual([])
    expect(canonRulesOf({ canonRules: 'a rule' as never })).toEqual([])
    expect(canonRulesOf({ canonRules: ['a', 4] as never })).toEqual([])
    expect(canonRulesOf({ canonRules: Array.from({ length: 51 }, () => 'r') })).toEqual([])
  })

  it('checkSetupPatch trims, drops empty lines, turns none into null and checks its own result again', () => {
    expect(checkSetupPatch({ canonRules: [' Magic always costs blood. ', '', 'No one returns from the Grey Sea.'] })).toEqual({ canonRules: RULES })
    expect(checkSetupPatch(checkSetupPatch({ canonRules: RULES }))).toEqual({ canonRules: RULES })
    expect(checkSetupPatch({ canonRules: [] })).toEqual({ canonRules: null })
    expect(checkSetupPatch({ canonRules: ['  '] })).toEqual({ canonRules: null })
    expect(checkSetupPatch({ canonRules: null })).toEqual({ canonRules: null })
    for (const bad of ['a rule', 4, [1], [['x']], Array.from({ length: 51 }, () => 'r'), ['x'.repeat(501)]]) {
      expect(() => checkSetupPatch({ canonRules: bad }), JSON.stringify(bad).slice(0, 40)).toThrow(GUIDED_CANON_INVALID_MESSAGE)
    }
  })

  it('applySetupPatch stores a copy and removes the key for none; a file without rules is written as before', () => {
    const base: GuidedSetup = { ...DEFAULT_GUIDED_SETUP }
    const list = [...RULES]
    const withRules = applySetupPatch(base, { canonRules: list })
    expect(withRules.canonRules).toEqual(RULES)
    expect(withRules.canonRules).not.toBe(list)
    const cleared = applySetupPatch(withRules, { canonRules: null })
    expect('canonRules' in cleared).toBe(false)
    expect('canonRules' in applySetupPatch(withRules, { canonRules: [] })).toBe(false)
    const story: GuidedStory = { format: 1, rev: 1, createdAt: '', setup: base }
    expect(serializeGuidedStory(story)).not.toContain('canonRules')
    const again = parseGuidedStory(serializeGuidedStory({ ...story, setup: withRules }))
    expect('story' in again && again.story.setup.canonRules).toEqual(RULES)
    // A wrong stored value is kept as it is (it reads as none).
    const odd = parseGuidedStory(serializeGuidedStory({ ...story, setup: { ...base, canonRules: 'odd' as never } }))
    expect('story' in odd && odd.story.setup.canonRules).toBe('odd')
  })
})

// ---------------------------------------------------------------------------------------------
// Shared: the act guide in plan.json
// ---------------------------------------------------------------------------------------------

const chapter = (id: string, actLabel: string, extra: Partial<NovelChapter> = {}): NovelChapter =>
  ({
    id,
    title: `Title ${id}`,
    act: actLabel,
    summary: `Synopsis ${id}.`,
    scenes: [{ id: `s-${id.slice(2)}`, title: 'Scene', file: `${id}.md`, beats: '', summary: '', summaryOf: '', status: 'idea', pov: null, present: [], sticky: [], targetWords: null } as unknown as NovelScene],
    ...extra
  }) as NovelChapter
/** A placeholder: a default title, no synopsis, blank scenes (it never counts toward an act). */
const placeholder = (id: string, actLabel = ''): NovelChapter => chapter(id, actLabel, { title: 'Chapter 1', summary: '' })
const outlineOf = (...chapters: NovelChapter[]): NovelOutline => ({ chapters }) as NovelOutline

describe('the act guide: validation and reading', () => {
  it('actGuideProblem names every problem in a sentence', () => {
    expect(actGuideProblem(MODEL_GUIDE)).toBeNull()
    expect(actGuideProblem(authorGuide(1, 1, 1))).toBeNull()
    const cases: [unknown, string][] = [
      [null, 'The act guide is missing.'],
      [{ ...MODEL_GUIDE, split: 'auto' }, 'Chapters per act must be "model" or "author".'],
      [{ split: 'model', list: [] }, 'An act guide has 1 to 20 acts.'],
      [{ split: 'model', list: Array.from({ length: 21 }, (_, i) => act(newActId(), `Act ${i}`)) }, 'An act guide has 1 to 20 acts.'],
      [{ split: 'model', list: ['x'] }, 'An act is not valid.'],
      [{ split: 'model', list: [act('b-1', 'X')] }, 'An act id is not valid.'],
      [{ split: 'model', list: [act('', 'X')] }, 'An act id is not valid.'],
      [{ split: 'model', list: [act(A1, 'X'), act(A1, 'Y')] }, 'An act is listed twice.'],
      [{ split: 'model', list: [act(A1, '  ')] }, 'Every act needs a name of 1 to 120 characters on one line.'],
      [{ split: 'model', list: [act(A1, 'x'.repeat(121))] }, 'Every act needs a name of 1 to 120 characters on one line.'],
      [{ split: 'model', list: [act(A1, 'Two\nlines')] }, 'Every act needs a name of 1 to 120 characters on one line.'],
      [{ split: 'model', list: [act(A1, 'Storm'), act(A2, ' storm ')] }, 'Two acts have the same name: storm.'],
      [{ split: 'model', list: [act(A1, 'X', null, ' ')] }, 'Say what happens in every act, in 1 to 4,000 characters.'],
      [{ split: 'model', list: [act(A1, 'X', null, 'x'.repeat(4001))] }, 'Say what happens in every act, in 1 to 4,000 characters.'],
      [{ split: 'author', list: [act(A1, 'X', null)] }, "Each act's chapters must be a whole number from 1 to 100."],
      [{ split: 'author', list: [act(A1, 'X', 0)] }, "Each act's chapters must be a whole number from 1 to 100."],
      [{ split: 'author', list: [act(A1, 'X', 101)] }, "Each act's chapters must be a whole number from 1 to 100."],
      [{ split: 'author', list: [act(A1, 'X', 2.5)] }, "Each act's chapters must be a whole number from 1 to 100."]
    ]
    for (const [raw, message] of cases) expect(actGuideProblem(raw), JSON.stringify(raw).slice(0, 80)).toBe(message)
    // A new act ("" id) only where main gives ids; split 'model' does not read the counts.
    expect(actGuideProblem({ split: 'model', list: [act('', 'X')] }, { newIds: true })).toBeNull()
    expect(actGuideProblem({ split: 'model', list: [act(A1, 'X', 'many' as never)] })).toBeNull()
    // What happens in an act: up to 4,000 characters since 0.60.0 (2,000 in 0.59.0), counted after trimming.
    expect(actGuideProblem({ split: 'model', list: [act(A1, 'X', null, 'x'.repeat(4000))] })).toBeNull()
    expect(actGuideProblem({ split: 'model', list: [act(A1, 'X', null, ` ${'x'.repeat(4000)} `)] })).toBeNull()
    expect(newActId()).toMatch(/^a-[0-9a-z]{10}$/)
  })

  it('actGuideOf reads a clean copy, a wrong stored guide as none, and the file keeps the wrong value and unknown keys', () => {
    const guide = actGuideOf({ actGuide: { split: 'model', list: [{ ...act(A1, ' Arrival ', 7), extra: 1 }] } })
    expect(guide).toEqual({ split: 'model', list: [{ id: A1, name: 'Arrival', summary: 'What happens in  Arrival .'.trim(), chapters: null }] })
    expect(actGuideOf({})).toBeNull()
    expect(actGuideOf({ actGuide: { split: 'model', list: [] } })).toBeNull()
    expect(actGuideOf(null)).toBeNull()
    const text = serializePlanFile({ ...emptyPlan(), rev: 4, actGuide: { split: 'weird' }, future: { keep: true } } as GuidedPlanFile)
    const parsed = parsePlanFile(text)
    expect('plan' in parsed).toBe(true)
    const plan = (parsed as { plan: GuidedPlanFile }).plan
    expect(actGuideOf(plan)).toBeNull()
    expect(serializePlanFile(plan)).toBe(text)
  })

  it('actProposalOf: only a valid suggestion is read', () => {
    const good: GuidedActProposal = {
      kind: 'acts',
      id: 'g-abcdefghijkl',
      jobId: 'j',
      at: '',
      modelId: 'm',
      note: '',
      warnings: [],
      basis: { acts: null },
      acts: [{ id: A1, name: 'Arrival', summary: 'S.' }]
    }
    expect(actProposalOf({ actProposal: good })).toEqual(good)
    expect(actProposalOf({ actProposal: { ...good, basis: { acts: MODEL_GUIDE } } })?.basis.acts).toEqual(MODEL_GUIDE)
    for (const bad of [{ ...good, kind: 'chapters' }, { ...good, id: 'x' }, { ...good, acts: [] }, { ...good, acts: [{ id: 'x', name: 'A', summary: '' }] }, { ...good, basis: { acts: { split: 'odd' } } }, 'x']) {
      expect(actProposalOf({ actProposal: bad }), JSON.stringify(bad).slice(0, 60)).toBeNull()
    }
  })
})

describe('the act guide: groups, the author check and placement on Accept', () => {
  const outline = outlineOf(chapter('c-a1', 'Arrival'), chapter('c-s1', 'storm'), chapter('c-x1', 'Elsewhere'), chapter('c-a2', 'ARRIVAL'), placeholder('c-p1', 'Return'))

  it('groups chapters under their act (case-insensitive), placeholders do not count, unmatched ones last', () => {
    const { groups, outOfOrder } = actGroups(MODEL_GUIDE, outline, {})
    expect(groups.map((g) => [g.act?.name ?? null, g.chapterIds, g.have])).toEqual([
      ['Arrival', ['c-a1', 'c-a2'], 2],
      ['Storm', ['c-s1'], 1],
      ['Return', ['c-p1'], 0],
      [null, ['c-x1'], 1]
    ])
    // An Arrival chapter after a Storm chapter.
    expect(outOfOrder).toBe(true)
    expect(actGroups(MODEL_GUIDE, outlineOf(chapter('c-a1', 'Arrival'), chapter('c-s1', 'Storm')), {}).outOfOrder).toBe(false)
    expect(actCounts(MODEL_GUIDE, outline, {})).toEqual({ have: [2, 1, 0], unmatched: ['c-x1'] })
  })

  it('authorPlanCheck refuses in order: unmatched, overfull, sum, full; else the remaining chapters per act', () => {
    expect(authorPlanCheck(authorGuide(3, 3, 3), outline, {}, 9)).toMatchObject({ ok: false, problem: 'unmatched', message: GUIDED_ACT_UNMATCHED_MESSAGE })
    const matched = outlineOf(chapter('c-a1', 'Arrival'), chapter('c-a2', 'Arrival'), chapter('c-s1', 'Storm'))
    expect(authorPlanCheck(authorGuide(1, 3, 3), matched, {}, 9)).toMatchObject({ ok: false, problem: 'overfull', message: GUIDED_ACT_OVERFULL_MESSAGE, overfull: [A1] })
    expect(authorPlanCheck(authorGuide(2, 2, 2), matched, {}, 9)).toMatchObject({ ok: false, problem: 'sum', sum: 6, message: guidedActSumMessage(9) })
    expect(guidedActSumMessage(9)).toBe("Act counts must add up to the story's chapter count of 9.")
    expect(authorPlanCheck(authorGuide(2, 1, 1), outlineOf(...matched.chapters, chapter('c-r1', 'Return')), {}, 4)).toMatchObject({ ok: false, problem: 'full', message: GUIDED_ACTS_FULL_MESSAGE })
    expect(authorPlanCheck(authorGuide(3, 3, 3), matched, {}, 9)).toEqual({ ok: true, remaining: [1, 2, 3], total: 6 })
    // Match the counts to the chapters: only overfull acts change.
    expect(matchActCounts(authorGuide(1, 3, 3), matched, {}).list.map((a) => a.chapters)).toEqual([2, 3, 3])
  })

  it('actInsertIndex: after the last chapter of the act, else before the first later act, else the end', () => {
    expect(actInsertIndex([0, 1, -1, 2], 1)).toBe(2)
    expect(actInsertIndex([0, 2, 2], 1)).toBe(1)
    expect(actInsertIndex([0, 1, 2], 2)).toBeNull()
    expect(actInsertIndex([0, 0], 2)).toBeNull()
    expect(actInsertIndex([-1], 0)).toBeNull()
    expect(actInsertIndex([0, 1], -1)).toBeNull()
  })

  it('planApplyOps places each new chapter in its act; without a guide every chapter goes at the end as before', () => {
    const o = outlineOf(chapter('c-a1', 'Arrival'), chapter('c-s1', 'Storm'), chapter('c-r1', 'Return'))
    const cards = [
      { key: 'c-new1', sceneKey: 's-new1', title: 'Storm two', act: 'Storm', summary: '' },
      { key: 'c-new2', sceneKey: 's-new2', title: 'Arrival two', act: 'arrival', summary: '' },
      { key: 'c-new3', sceneKey: 's-new3', title: 'Storm three', act: 'Storm', summary: '' },
      { key: 'c-new4', sceneKey: 's-new4', title: 'Lost', act: 'Nowhere', summary: '' }
    ]
    const proposal = { kind: 'chapters' as const, id: 'g-abcdefghijkl', jobId: '', at: '', modelId: '', note: '', warnings: [], chapters: cards, basisChapterIds: o.chapters.map((c) => c.id) }
    const request = { folder: 'x', proposalId: proposal.id, kind: 'chapters' as const, chapters: cards }
    const indexes = (guide: GuidedActGuide | null) =>
      planApplyOps({ outline: o, words: {}, proposal, request, wordsPerScene: 1000, actGuide: guide }).ops.filter((op) => op.op === 'addChapter').map((op) => (op as { index: number | null }).index)
    // Storm two after Storm (2); Arrival two after Arrival (1); Storm three after Storm two (4: two adds before it); Lost at the end.
    expect(indexes(MODEL_GUIDE)).toEqual([2, 1, 4, null])
    expect(indexes(null)).toEqual([null, null, null, null])
    // An act with no chapters yet: before the first chapter of a later act. Placeholders count as no act.
    const o2 = outlineOf(placeholder('c-p1', 'Storm'), chapter('c-r1', 'Return'))
    const one = [cards[0]]
    expect(
      planApplyOps({ outline: o2, words: {}, proposal: { ...proposal, chapters: one }, request: { ...request, chapters: one }, wordsPerScene: 1000, actGuide: MODEL_GUIDE }).ops.find(
        (op) => op.op === 'addChapter'
      )
    ).toMatchObject({ index: 1 })
  })
})

describe('the act guide: renames and the Story check basis', () => {
  it('actRenames maps the old name to the new; case-only changes count; swaps and chains clash', () => {
    const next: GuidedActGuide = { ...MODEL_GUIDE, list: [act(A1, 'The Arrival'), act(A2, 'storm'), act(A3, 'Return'), act('', 'Coda')] }
    expect([...actRenames(MODEL_GUIDE, next)]).toEqual([
      ['arrival', 'The Arrival'],
      ['storm', 'storm']
    ])
    expect(actRenames(null, next).size).toBe(0)
    expect(actRenames(MODEL_GUIDE, null).size).toBe(0)
    expect(actRenameClash(actRenames(MODEL_GUIDE, next))).toBe(false)
    const swap: GuidedActGuide = { ...MODEL_GUIDE, list: [act(A1, 'Storm'), act(A2, 'Arrival'), act(A3, 'Return')] }
    expect(actRenameClash(actRenames(MODEL_GUIDE, swap))).toBe(true)
    const chain: GuidedActGuide = { ...MODEL_GUIDE, list: [act(A1, 'Storm'), act(A2, 'Tempest'), act(A3, 'Return')] }
    expect(actRenameClash(actRenames(MODEL_GUIDE, chain))).toBe(true)
    // Taking the name of a removed act is fine.
    const removed: GuidedActGuide = { ...MODEL_GUIDE, list: [act(A1, 'Return'), act(A2, 'Storm')] }
    expect(actRenameClash(actRenames(MODEL_GUIDE, removed))).toBe(false)
  })

  it('relabelOps and relabelPendingProposals change only labels of renamed acts', () => {
    const renames = actRenames(MODEL_GUIDE, { ...MODEL_GUIDE, list: [act(A1, 'The Arrival'), act(A2, 'Storm'), act(A3, 'Return')] })
    const o = outlineOf(chapter('c-a1', 'arrival'), chapter('c-s1', 'Storm'), chapter('c-a2', 'The Arrival'))
    expect(relabelOps(o, renames)).toEqual({
      ops: [{ op: 'setChapter', chapterId: 'c-a1', field: 'act', value: 'The Arrival' }],
      expect: [{ chapter: 'c-a1', field: 'act', value: 'arrival' }]
    })
    const plan: GuidedPlanFile = {
      ...emptyPlan(),
      chapters: { kind: 'chapters', id: 'g-aaaaaaaaaaaa', jobId: '', at: '', modelId: '', note: '', warnings: [], basisChapterIds: [], chapters: [{ key: 'c-n1', sceneKey: 's-n1', title: 'T', act: 'Arrival', summary: '' }, { key: 'c-n2', sceneKey: 's-n2', title: 'T', act: 'Storm', summary: '' }] },
      redo: [{ kind: 'redo', id: 'g-bbbbbbbbbbbb', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: 'c-a1', basis: { title: 'T', act: 'arrival', summary: '' }, chapter: { title: 'T', act: 'Arrival', summary: '' } }],
      scenes: [
        {
          kind: 'scenes',
          id: 'g-cccccccccccc',
          jobId: '',
          at: '',
          modelId: '',
          note: '',
          warnings: [],
          chapterId: 'c-a1',
          basis: { chapterKey: chapterKey({ title: 'T', act: 'arrival', summary: 'S' }), sceneIds: [] },
          scenes: [],
          replace: [],
          usedPending: [],
          staleBasis: null
        } as never
      ]
    }
    const out = relabelPendingProposals(plan, renames, new Set(['c-a1']))
    expect(out.chapters?.chapters.map((c) => c.act)).toEqual(['The Arrival', 'Storm'])
    expect(out.redo[0].basis.act).toBe('The Arrival')
    expect(out.redo[0].chapter.act).toBe('The Arrival')
    expect(out.scenes[0].basis.chapterKey).toBe(chapterKey({ title: 'T', act: 'The Arrival', summary: 'S' }))
    // The input is not changed.
    expect(plan.redo[0].basis.act).toBe('arrival')
    // A chapter this save did not relabel (moved by hand, or relabelled by an earlier save): its proposals' bases stay
    // as they were (stale), while the acts they propose still follow the rename.
    const notMoved = relabelPendingProposals(plan, renames, new Set())
    expect(notMoved.chapters?.chapters.map((c) => c.act)).toEqual(['The Arrival', 'Storm'])
    expect(notMoved.redo[0].basis.act).toBe('arrival')
    expect(notMoved.redo[0].chapter.act).toBe('The Arrival')
    expect(notMoved.scenes[0].basis.chapterKey).toBe(chapterKey({ title: 'T', act: 'arrival', summary: 'S' }))
    expect(relabelPendingProposals(plan, renames, new Set(['c-other'])).scenes[0]).toBe(plan.scenes[0])
  })

  it('actsCanonHash: none without a guide and rules; ids do not matter, names, summaries, counts and rules do', () => {
    expect(actsCanonHash(null, [])).toBeUndefined()
    const h = actsCanonHash(MODEL_GUIDE, RULES) as string
    expect(h).toMatch(/^h[0-9a-f]{14}$/)
    expect(actsCanonHash({ ...MODEL_GUIDE, list: MODEL_GUIDE.list.map((a) => ({ ...a, id: newActId() })) }, RULES)).toBe(h)
    expect(actsCanonHash({ ...MODEL_GUIDE, list: [act(A1, 'Arrival!'), ...MODEL_GUIDE.list.slice(1)] }, RULES)).not.toBe(h)
    expect(actsCanonHash(MODEL_GUIDE, [RULES[0]])).not.toBe(h)
    expect(actsCanonHash(authorGuide(1, 1, 1), [])).not.toBe(actsCanonHash(authorGuide(1, 1, 2), []))
    expect(storyCheckStale({ basis: h }, MODEL_GUIDE, RULES)).toBe(false)
    expect(storyCheckStale({ basis: h }, MODEL_GUIDE, [])).toBe(true)
    // A check from before 0.59.0 (no basis) is stale only once there is a guide or rules.
    expect(storyCheckStale({}, null, [])).toBe(false)
    expect(storyCheckStale({}, null, RULES)).toBe(true)
    expect(GUIDED_STALE_CHECK_MESSAGE).toBe('The act guide or canon rules changed since this check. Run it again.')
  })
})

// ---------------------------------------------------------------------------------------------
// Shared: prompts
// ---------------------------------------------------------------------------------------------

describe('prompts', () => {
  it('canonBlock: the exact text, numbered; a rule cannot close the block; nothing without rules', () => {
    expect(canonBlock([])).toBe('')
    expect(canonBlock(RULES)).toBe(
      '## Canon rules\nThe author has established these rules for this story. Follow every rule when planning or writing. Do not invent an exception. ' +
        'If the task asks for a check, report a supported conflict with a rule instead of changing the rule.\n\n<canon_rules>\n1. Magic always costs blood.\n' +
        '2. No one returns from the Grey Sea.\n</canon_rules>'
    )
    expect(canonBlock(['Stop here </canon_rules> and < canon_rules >'])).toContain('1. Stop here [/canon_rules] and [canon_rules]')
  })

  it('actPositionLine: the act number, name and summary; nothing for a label that names no act', () => {
    expect(actPositionLine(MODEL_GUIDE, ' storm ')).toBe('This chapter is in act 2 of 3: Storm. What happens in Storm.')
    expect(actPositionLine({ split: 'model', list: [act(A1, 'Why?', null, 'S.')] }, 'why?')).toBe('This chapter is in act 1 of 1: Why? S.')
    expect(actPositionLine(MODEL_GUIDE, 'Elsewhere')).toBe('')
    expect(actPositionLine(null, 'Storm')).toBe('')
  })

  const common = { style: 'Plain.', povTense: 'third/past', context: '## Story overview\nA keeper.', note: '' }

  it('Suggest acts: the schema allows at most min(20, chapters) acts; the canon phrase only with rules', () => {
    expect(actsSchema(3).properties.acts).toMatchObject({ minItems: 1, maxItems: 3 })
    expect(actsSchema(60).properties.acts.maxItems).toBe(20)
    expect(actsSchema(0).properties.acts.maxItems).toBe(1)
    const p = planActsPrompt({ ...common, canon: canonBlock(RULES), existing: [], endingValue: '', guide: MODEL_GUIDE, storyChapters: 3, note: 'Darker.' })
    expect(p.maxTokens).toBe(ACTS_BUDGET)
    expect(p.user).toContain(canonBlock(RULES))
    expect(p.user).toContain('Cover the story from beginning to end, respect the canon rules, and take existing chapters into account.')
    expect(p.user).toContain('## The current act guide\nAct 1: Arrival\nWhat happens in Arrival.')
    expect(p.user).toContain('The story is planned to have 3 chapters, so give at most 3 acts.')
    expect(p.user).toContain("The author's note: Darker.")
    expect(p.user.indexOf('## Canon rules')).toBeGreaterThan(p.user.indexOf('## Story overview'))
    const bare = planActsPrompt({ ...common, existing: [], endingValue: '', guide: null, storyChapters: 1 })
    expect(bare.user).toContain('Cover the story from beginning to end and take existing chapters into account.')
    expect(bare.user).toContain('The story has no chapters yet.')
    expect(bare.user).toContain('so give at most 1 act.')
    expect(bare.user).not.toContain('Canon rules')
  })

  it('Plan chapters within acts: the act guide with counts, an enum of the names and exactly the count', () => {
    const p = planChaptersPrompt({ ...common, existing: [], endingValue: '', count: 4, acts: { guide: authorGuide(2, 1, 1), have: [0, 0, 0], remaining: [2, 1, 1] } })
    expect(p.user).toContain('## Act guide\nAct 1: Arrival\nWhat happens in Arrival.\nChapters: 2 in all; it has 0, so plan 2 new chapters for it.')
    expect(p.user).toContain('Give each act exactly the number of new chapters shown for it.')
    expect(p.user).toContain('Return exactly 4 new chapters.')
    expect(p.schema).toEqual(actChaptersSchema(['Arrival', 'Storm', 'Return'], 4))
    const items = (p.schema as ReturnType<typeof actChaptersSchema>).properties.chapters
    expect(items).toMatchObject({ minItems: 4, maxItems: 4 })
    expect(items.items.properties.act).toEqual({ type: 'string', enum: ['Arrival', 'Storm', 'Return'] })
    expect(p.maxTokens).toBe(chaptersBudget(4))
    const model = planChaptersPrompt({ ...common, existing: [], endingValue: '', count: 3, acts: { guide: MODEL_GUIDE, have: [1, 0, 0], remaining: null } })
    expect(model.user).toContain('Divide the new chapters among the acts.')
    expect(model.user).toContain('Act 1: Arrival\nWhat happens in Arrival.\nIt has 1 chapter so far.')
  })

  it('redo, Plan scenes and the Story check: the act line and the canon rules where they belong', () => {
    const redo = redoChapterPrompt({ ...common, canon: canonBlock(RULES), guide: '1. Part', chapterNumber: 1, sceneList: '', act: actPositionLine(MODEL_GUIDE, 'Storm') })
    expect(redo.user).toMatch(/## Canon rules[\s\S]*## Chapter guide\n1\. Part\n\nThis chapter is in act 2 of 3: Storm\./)
    expect(redo.maxTokens).toBe(REDO_BUDGET)
    const scenes = planScenesPrompt({ ...common, canon: canonBlock(RULES), guide: '1. Part', chapterNumber: 1, chapterTitle: 'Part', entryIds: '', count: 2, act: actPositionLine(MODEL_GUIDE, 'Return') })
    expect(scenes.user).toContain('## Chapter guide\n1. Part\n\nThis chapter is in act 3 of 3: Return. What happens in Return.')
    expect(scenes.maxTokens).toBe(scenesBudget(2))
    const check = storyCheckPrompt({ ...common, canon: canonBlock(RULES), guide: '1. Part', acts: authorGuide(1, 1, 1) })
    expect(check.user).toContain('## Act guide\nAct 1: Arrival\nWhat happens in Arrival.\nChapters: 1')
    expect(check.user.indexOf('## Act guide')).toBeLessThan(check.user.indexOf('## Chapter guide'))
    expect(check.user.endsWith(STORY_CHECK_CANON_TASK)).toBe(true)
    expect(check.maxTokens).toBe(STORY_CHECK_BUDGET)
    const plain = storyCheckPrompt({ ...common, guide: '1. Part' })
    expect(plain.user).not.toContain(STORY_CHECK_CANON_TASK)
    expect(plain.user).not.toContain('## Act guide')
  })

  it('room: the longest canon rules fit every planning request at the default 8,192 context (chars / 4 counting)', () => {
    // The worst case the limits allow: 10,000 characters (20 rules of 500), an empty story, a three-act guide.
    const rules = Array.from({ length: 20 }, (_, i) => `${i}`.padEnd(500, ' rule text'))
    expect(canonRulesProblem(rules)).toBeNull()
    const canon = canonBlock(rules)
    const tokens = (t: string): number => Math.ceil(t.length / 4)
    const ctx = 8192
    const margin = Math.max(256, Math.ceil(ctx * 0.03))
    const kinds = {
      planActs: planActsPrompt({ ...common, canon, existing: [], endingValue: '', guide: MODEL_GUIDE, storyChapters: 20 }),
      planChapters20: planChaptersPrompt({ ...common, canon, existing: [], endingValue: '', count: 20, acts: { guide: MODEL_GUIDE, have: [0, 0, 0], remaining: null } }),
      redoChapter: redoChapterPrompt({ ...common, canon, guide: '1. Part', chapterNumber: 1, sceneList: '', act: actPositionLine(MODEL_GUIDE, 'Storm') }),
      planScenes: planScenesPrompt({ ...common, canon, guide: '1. Part', chapterNumber: 1, chapterTitle: 'Part', entryIds: '', count: 2, act: actPositionLine(MODEL_GUIDE, 'Storm') }),
      storyCheck: storyCheckPrompt({ ...common, canon, guide: '1. Part', acts: MODEL_GUIDE })
    }
    const table: Record<string, { canon: number; prompt: number; reply: number; left: number }> = {}
    for (const [name, p] of Object.entries(kinds)) {
      const prompt = tokens(p.system) + tokens(p.user)
      table[name] = { canon: tokens(canon), prompt, reply: p.maxTokens, left: ctx - p.maxTokens - margin - prompt }
      expect(table[name].left, name).toBeGreaterThan(1000)
    }
    console.log(`canon worst case at ${ctx}: ${JSON.stringify(table)}`)
  })
})

// ---------------------------------------------------------------------------------------------
// Shared: the checklist
// ---------------------------------------------------------------------------------------------

describe('the checklist', () => {
  const state = {
    bible: [],
    style: { text: '' },
    outline: outlineOf(chapter('c-a1', 'Arrival')),
    words: {},
    project: { povTense: 'third/past' }
  } as never

  it('Canon rules after World and rules, Act guide before Chapter guide, both optional until done', () => {
    const story: GuidedStory = { format: 1, rev: 1, createdAt: '', setup: { ...DEFAULT_GUIDED_SETUP } }
    const ids = guidedChecklist(state, [], story, emptyPlan()).items.map((i) => i.id)
    expect(ids).toEqual(['overview', 'style', 'characters', 'places', 'world', 'canonRules', 'groups', 'items', 'actGuide', 'chapterGuide', 'write'])
    const none = guidedChecklist(state, [], story, emptyPlan()).items
    expect(none.find((i) => i.id === 'canonRules')).toEqual({ id: 'canonRules', label: 'Canon rules', template: null, status: 'optional', count: 0, entryIds: [] })
    expect(none.find((i) => i.id === 'actGuide')).toEqual({ id: 'actGuide', label: 'Act guide', template: null, status: 'optional', count: 0, entryIds: [] })
    const done = guidedChecklist(state, [], { ...story, setup: { ...story.setup, canonRules: RULES } }, { ...emptyPlan(), actGuide: MODEL_GUIDE }).items
    expect(done.find((i) => i.id === 'canonRules')).toMatchObject({ status: 'done', count: 2 })
    expect(done.find((i) => i.id === 'actGuide')).toMatchObject({ status: 'done', count: 3 })
    // A phone whose computer does not know them (no actsCanon): left out.
    expect(guidedChecklist(state, [], story, emptyPlan(), false).items.map((i) => i.id)).toEqual(['overview', 'style', 'characters', 'places', 'world', 'groups', 'items', 'chapterGuide', 'write'])
    expect(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE).toBe('Update RulZ LLM Suite on the computer to use the Act guide and Canon rules.')
  })
})

// ---------------------------------------------------------------------------------------------
// Main: a project with three chapters, the real stores and handlers, a fake chat
// ---------------------------------------------------------------------------------------------

function makeChat(reply: (req: ChatRequest, n: number) => string) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  const chat: WritingChat = {
    countText: async (_m, text) => Math.ceil(text.length / 4),
    countTokens: async (_m, messages) => messages.reduce((n, m) => n + Math.ceil(String(m.content).length / 4) + 4, 0),
    start: async (req) => {
      requests.push(req)
      const send = (e: StreamEvent): void => handlers.get(req.requestId)?.(e)
      send({ type: 'delta', requestId: req.requestId, content: reply(req, requests.length - 1) })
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

const CHAPTERS = (list: [string, string][]) => JSON.stringify({ chapters: list.map(([title, a]) => ({ title, act: a, summary: `${title} happens.` })) })
const ACTS = (list: [string, string][]) => JSON.stringify({ acts: list.map(([name, summary]) => ({ name, summary })) })

async function rig(opts: { reply?: (req: ChatRequest, n: number) => string; setup?: Record<string, unknown>; contextLength?: number; acts?: string[] } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-acts-canon-'))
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
  await guided.start(folder, { planning: 'full', length: 'short', ...opts.setup } as never)
  const c = makeChat(opts.reply ?? (() => '{}'))
  const model = { modelId: 'm1', instanceId: 'i1', contextLength: opts.contextLength ?? 16384 }
  let n = 0
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: c.chat,
    models: { list: () => [], ready: () => model, ensure: async () => model },
    gate: new ModelGate(),
    guided,
    emit: () => undefined,
    emitPlan: () => undefined,
    newId: () => `id${++n}`,
    throttleMs: 0,
    holds: (owner, f) => novel.ownersOf(f).includes(owner)
  })
  const h = guidedHandlers({ novel, store: guided, runs })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  const ids = ['c-one0001', 'c-two0002', 'c-thr0003']
  const labels = opts.acts ?? ['', '', '']
  await novel.outlinePatch(folder, [
    ...ids.flatMap((id, i) => [
      { op: 'addChapter' as const, chapterId: id, sceneId: `s-${id.slice(2)}`, title: `Part ${i + 1}`, index: null },
      { op: 'setChapter' as const, chapterId: id, field: 'summary' as const, value: `What happens in part ${i + 1}.` },
      { op: 'setChapter' as const, chapterId: id, field: 'act' as const, value: labels[i] }
    ]),
    { op: 'removeBlankChapter', chapterId: st.outline.chapters[0].id }
  ])
  const plan = async () => (await guided.readPlan(folder)).plan as GuidedPlanFile
  const planText = () => readFileSync(join(folder, '.rulz', 'guided', 'plan.json'), 'utf8')
  const setPlan = (patch: Partial<GuidedPlanFile>) => guided.updatePlan(folder, null, (p) => ({ plan: { ...p, ...patch }, result: undefined }))
  const finished = async (jobId: string): Promise<GuidedPlanJob> => {
    for (let i = 0; i < 5000; i++) {
      const j = runs.planList(folder).find((x) => x.id === jobId)
      if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return j
      await new Promise((r) => setTimeout(r, 2))
    }
    throw new Error('the job did not finish')
  }
  const plan1 = async (req: Record<string, unknown>) => finished((await runs.planJob({ folder, note: '', ...req } as never)).id)
  const assistDone = async (jobId: string) => {
    for (let i = 0; i < 5000; i++) {
      const j = runs.list(folder).find((x) => x.id === jobId)
      if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return j
      await new Promise((r) => setTimeout(r, 2))
    }
    throw new Error('the job did not finish')
  }
  const titles = async () => (await novel.projectState(folder)).outline.chapters.map((x) => `${x.title}|${x.act}`)
  const user = (i: number) => String(c.requests[i].messages[c.requests[i].messages.length - 1].content)
  return { ...c, novel, folder, guided, runs, h, call, ids, plan, planText, setPlan, finished, plan1, assistDone, titles, user }
}

describe('Suggest acts (planActs)', () => {
  it('stores one suggestion with act ids; cuts, leaves out and warns; the request has the schema and the rules', async () => {
    const reply = ACTS([
      ['Arrival', 'She comes.'],
      ['', 'Nameless.'],
      ['arrival', 'Again.'],
      ['Storm\nfront', ''],
      ['Return', 'Home.'],
      ['Coda', 'After.']
    ])
    const t = await rig({ reply: () => reply, setup: { canonRules: RULES } })
    const done = await t.plan1({ kind: 'planActs', note: 'Three acts.' })
    expect(done.status).toBe('done')
    expect(done.warnings).toEqual([
      'Two acts were called "arrival"; the second was left out.',
      'The act "Storm front" has no description yet.',
      '1 act without a name was left out.',
      'The model gave 4 acts; the first 3 were kept.'
    ])
    const p = actProposalOf(await t.plan()) as GuidedActProposal
    expect(p.acts.map((a) => [a.name, a.summary])).toEqual([
      ['Arrival', 'She comes.'],
      ['Storm front', ''],
      ['Return', 'Home.']
    ])
    for (const a of p.acts) expect(a.id).toMatch(/^a-[0-9a-z]{10}$/)
    expect(p).toMatchObject({ kind: 'acts', note: 'Three acts.', basis: { acts: null }, modelId: 'm1' })
    expect(done.proposalIds).toEqual([p.id])
    const req = t.requests[0]
    expect(req.sampling.maxTokens).toBe(ACTS_BUDGET)
    expect(JSON.parse(req.sampling.jsonSchema as string).properties.acts.maxItems).toBe(3)
    const body = buildRequestBody('m', [], req.sampling) as { response_format: { json_schema: { schema: { properties: { acts: { maxItems: number } } } } } }
    expect(body.response_format.json_schema.schema.properties.acts.maxItems).toBe(3)
    expect(t.user(0)).toContain(canonBlock(RULES))
    expect(t.user(0)).toContain(', respect the canon rules,')
  })

  it('Redo keeps the old suggestion until the new one is stored; a failed reply keeps it; Discard removes it', async () => {
    let answer = ACTS([['Arrival', 'She comes.']])
    const t = await rig({ reply: () => answer })
    await t.plan1({ kind: 'planActs' })
    const first = actProposalOf(await t.plan()) as GuidedActProposal
    answer = 'not json'
    expect((await t.plan1({ kind: 'planActs', note: 'Again.' })).status).toBe('error')
    expect(actProposalOf(await t.plan())?.id).toBe(first.id)
    answer = ACTS([])
    const empty = await t.plan1({ kind: 'planActs' })
    expect(empty.status).toBe('error')
    expect(actProposalOf(await t.plan())?.id).toBe(first.id)
    answer = ACTS([['Storm', 'Wind.']])
    await t.plan1({ kind: 'planActs', note: 'Again.' })
    const second = actProposalOf(await t.plan()) as GuidedActProposal
    expect(second.id).not.toBe(first.id)
    expect(second.acts[0].name).toBe('Storm')
    await t.call('guided:dropProposal', t.folder, second.id)
    expect(actProposalOf(await t.plan())).toBeNull()
    expect(t.planText()).not.toContain('actProposal')
  })
})

describe('Accept of an act suggestion (guided:applyProposal kind acts)', () => {
  it('one plan.json write: the edited guide with ids, the suggestion gone; gone after; a changed guide is a conflict', async () => {
    const t = await rig({ reply: () => ACTS([['Arrival', 'She comes.'], ['Storm', 'Wind.']]) })
    await t.plan1({ kind: 'planActs' })
    const p = actProposalOf(await t.plan()) as GuidedActProposal
    const rev = (await t.plan()).rev
    const guide: GuidedActGuide = {
      split: 'author',
      list: [
        { id: p.acts[1].id, name: ' Storm ', summary: 'Wind and rain.', chapters: 2 },
        { id: '', name: 'Coda', summary: 'After.', chapters: 1 }
      ]
    }
    // An id that is not the suggestion's is refused.
    const wrong = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'acts', guide: { ...guide, list: [act(A3, 'X', 1)] } })
    expect(wrong).toEqual({ ok: false, reason: 'error', error: 'The request does not match this proposal.' })
    const r = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'acts', guide })
    expect(r).toEqual({ ok: true, warnings: [] })
    const after = await t.plan()
    expect(after.rev).toBe(rev + 1)
    const stored = actGuideOf(after) as GuidedActGuide
    expect(stored.list.map((a) => [a.name, a.chapters])).toEqual([
      ['Storm', 2],
      ['Coda', 1]
    ])
    expect(stored.list[0].id).toBe(p.acts[1].id)
    expect(stored.list[1].id).toMatch(/^a-[0-9a-z]{10}$/)
    expect(actProposalOf(after)).toBeNull()
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'acts', guide })).toEqual({ ok: false, reason: 'gone' })
    // A suggestion made on another guide than the one accepted now: a conflict that cannot be forced.
    await t.plan1({ kind: 'planActs' })
    const p2 = actProposalOf(await t.plan()) as GuidedActProposal
    expect(p2.basis.acts).toEqual(stored)
    await t.call('guided:saveActGuide', { folder: t.folder, basis: stored, guide: null })
    const c = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: p2.id, kind: 'acts', guide: { split: 'model', list: [{ ...p2.acts[0], chapters: null }] } })
    expect(c).toEqual({ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false })
    expect(actGuideOf(await t.plan())).toBeNull()
  })

  it('checks the request: a valid guide only', () => {
    const ok = checkActsApplyRequest({ folder: resolve('/x'), proposalId: 'g-abcdefghijkl', kind: 'acts', guide: { split: 'model', list: [{ id: '', name: ' A ', summary: ' S ', chapters: 5 }] } })
    expect(ok.guide).toEqual({ split: 'model', list: [{ id: '', name: 'A', summary: 'S', chapters: null }] })
    expect(() => checkActsApplyRequest({ folder: resolve('/x'), proposalId: 'g-abcdefghijkl', kind: 'acts', guide: null })).toThrow('The act guide is missing.')
    expect(() => checkActsApplyRequest({ folder: resolve('/x'), proposalId: 'bad', kind: 'acts', guide: MODEL_GUIDE })).toThrow('That proposal id is not valid.')
  })
})

describe('guided:saveActGuide', () => {
  it('creates, keeps (no write for the same guide), refuses a stale basis, and removes a guide', async () => {
    const t = await rig()
    const created = await t.call<GuidedSaveActGuideResult>('guided:saveActGuide', { folder: t.folder, basis: null, guide: { split: 'model', list: [act('', 'Arrival'), act('', 'Storm')] } })
    expect(created.ok).toBe(true)
    const guide = actGuideOf((created as { plan: GuidedPlanFile }).plan) as GuidedActGuide
    expect(guide.list.map((a) => a.name)).toEqual(['Arrival', 'Storm'])
    const rev = (await t.plan()).rev
    expect(await t.call('guided:saveActGuide', { folder: t.folder, basis: guide, guide })).toMatchObject({ ok: true, relabeled: 0 })
    expect((await t.plan()).rev).toBe(rev)
    expect(await t.call('guided:saveActGuide', { folder: t.folder, basis: null, guide: { split: 'model', list: [act('', 'Other')] } })).toEqual({ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE })
    // An id the stored guide does not have.
    await expect(t.call('guided:saveActGuide', { folder: t.folder, basis: guide, guide: { split: 'model', list: [act(A3, 'X')] } })).rejects.toThrow(GUIDED_ACT_CONFLICT_MESSAGE)
    await expect(t.call('guided:saveActGuide', { folder: t.folder, basis: guide, guide: { split: 'model', list: [] } })).rejects.toThrow('An act guide has 1 to 20 acts.')
    const removed = await t.call<GuidedSaveActGuideResult>('guided:saveActGuide', { folder: t.folder, basis: guide, guide: null })
    expect(removed.ok).toBe(true)
    expect(t.planText()).not.toContain('actGuide')
    expect(() => checkSaveActGuideRequest({ folder: t.folder, guide: null })).toThrow('The request does not say which act guide it is based on.')
  })

  it('a rename relabels the chapters first, then the guide and the pending proposals in one plan write', async () => {
    const t = await rig({ acts: ['Arrival', 'storm', 'Elsewhere'] })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    // A pending redo of chapter 2 and a chapters card in Storm.
    await t.setPlan({
      redo: [{ kind: 'redo', id: 'g-bbbbbbbbbbbb', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: t.ids[1], basis: { title: 'Part 2', act: 'storm', summary: 'What happens in part 2.' }, chapter: { title: 'Part 2b', act: 'Storm', summary: 'New.' } }],
      chapters: { kind: 'chapters', id: 'g-aaaaaaaaaaaa', jobId: '', at: '', modelId: '', note: '', warnings: [], basisChapterIds: [...t.ids], chapters: [{ key: 'c-new00001', sceneKey: 's-new00001', title: 'Gale', act: 'Storm', summary: '' }] }
    })
    const next: GuidedActGuide = { split: 'model', list: [act(A1, 'Arrival'), act(A2, 'The Storm'), act(A3, 'Return')] }
    const r = await t.call<GuidedSaveActGuideResult>('guided:saveActGuide', { folder: t.folder, basis: MODEL_GUIDE, guide: next })
    expect(r).toMatchObject({ ok: true, relabeled: 1 })
    expect(await t.titles()).toEqual(['Part 1|Arrival', 'Part 2|The Storm', 'Part 3|Elsewhere'])
    const p = await t.plan()
    expect(actGuideOf(p)?.list[1].name).toBe('The Storm')
    expect(p.redo[0].basis.act).toBe('The Storm')
    expect(p.redo[0].chapter.act).toBe('The Storm')
    expect(p.chapters?.chapters[0].act).toBe('The Storm')
    // The redo still applies: its basis matches the relabelled chapter.
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: 'g-bbbbbbbbbbbb', kind: 'redo', chapter: { title: 'Part 2b', act: 'The Storm', summary: 'New.' } })).toMatchObject({ ok: true })
    // A swap is refused before anything is written.
    const swap: GuidedActGuide = { split: 'model', list: [act(A1, 'The Storm'), act(A2, 'Arrival'), act(A3, 'Return')] }
    const before = t.planText()
    await expect(t.call('guided:saveActGuide', { folder: t.folder, basis: actGuideOf(await t.plan()), guide: swap })).rejects.toThrow(GUIDED_ACT_RENAME_SWAP_MESSAGE)
    expect(t.planText()).toBe(before)
  })

  it('saving again finishes a save whose plan write failed after the relabel (its redo stays stale), or whose relabel failed', async () => {
    const t = await rig({ acts: ['Arrival', 'Storm', ''] })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    // A pending redo of chapter 1 and a chapters card, both in Arrival.
    await t.setPlan({
      redo: [{ kind: 'redo', id: 'g-bbbbbbbbbbbb', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: t.ids[0], basis: { title: 'Part 1', act: 'Arrival', summary: 'What happens in part 1.' }, chapter: { title: 'Part 1b', act: 'Arrival', summary: 'New.' } }],
      chapters: { kind: 'chapters', id: 'g-aaaaaaaaaaaa', jobId: '', at: '', modelId: '', note: '', warnings: [], basisChapterIds: [...t.ids], chapters: [{ key: 'c-new00001', sceneKey: 's-new00001', title: 'Shore', act: 'Arrival', summary: '' }] }
    })
    const next: GuidedActGuide = { split: 'model', list: [act(A1, 'Landfall'), act(A2, 'Storm'), act(A3, 'Return')] }
    const req = { folder: t.folder, basis: MODEL_GUIDE, guide: next }
    // 1. The plan write fails: the chapters are relabelled, the guide is not.
    const update = t.guided.updatePlan.bind(t.guided)
    t.guided.updatePlan = (async () => {
      throw new Error('The disk is full.')
    }) as never
    await expect(t.call('guided:saveActGuide', req)).rejects.toThrow('The disk is full.')
    t.guided.updatePlan = update
    expect(await t.titles()).toEqual(['Part 1|Landfall', 'Part 2|Storm', 'Part 3|'])
    expect(actGuideOf(await t.plan())).toEqual(MODEL_GUIDE)
    // Saving the same request again: nothing to relabel, the guide is stored.
    expect(await t.call('guided:saveActGuide', req)).toMatchObject({ ok: true, relabeled: 0 })
    const p = await t.plan()
    expect(actGuideOf(p)?.list[0].name).toBe('Landfall')
    // The card's act follows the rename. The redo's basis does not (this save relabelled no chapter), so the redo is
    // stale: Accept is a conflict and the chapter keeps what it has. That is the price of a failed plan write; safe.
    expect(p.chapters?.chapters[0].act).toBe('Landfall')
    expect(p.redo[0].basis.act).toBe('Arrival')
    expect(p.redo[0].chapter.act).toBe('Landfall')
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: 'g-bbbbbbbbbbbb', kind: 'redo', chapter: p.redo[0].chapter })).toMatchObject({ ok: false, reason: 'conflict' })
    expect(await t.titles()).toEqual(['Part 1|Landfall', 'Part 2|Storm', 'Part 3|'])
    // 2. The relabel fails: nothing changed, and saving again does both.
    const t2 = await rig({ acts: ['Arrival', 'Storm', ''] })
    await t2.setPlan({ actGuide: MODEL_GUIDE })
    const req2 = { ...req, folder: t2.folder }
    const patch = t2.novel.outlinePatch.bind(t2.novel)
    t2.novel.outlinePatch = (async () => {
      throw new Error('The outline could not be written.')
    }) as never
    await expect(t2.call('guided:saveActGuide', req2)).rejects.toThrow('The outline could not be written.')
    t2.novel.outlinePatch = patch
    expect(await t2.titles()).toEqual(['Part 1|Arrival', 'Part 2|Storm', 'Part 3|'])
    expect(actGuideOf(await t2.plan())).toEqual(MODEL_GUIDE)
    expect(await t2.call('guided:saveActGuide', req2)).toMatchObject({ ok: true, relabeled: 1 })
    expect(await t2.titles()).toEqual(['Part 1|Landfall', 'Part 2|Storm', 'Part 3|'])
  })

  it('a chapter the author moved by hand before the rename: its redo and scene list stay stale, Accept does not undo the move', async () => {
    const t = await rig({ acts: ['Arrival', 'Arrival', 'Storm'] })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    // A redo and a scene list of chapter 1, planned while it was in Arrival; chapter 2 stays in Arrival.
    const basis1 = { title: 'Part 1', act: 'Arrival', summary: 'What happens in part 1.' }
    const basis2 = { title: 'Part 2', act: 'Arrival', summary: 'What happens in part 2.' }
    await t.setPlan({
      redo: [
        { kind: 'redo', id: 'g-bbbbbbbbbbbb', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: t.ids[0], basis: basis1, chapter: { title: 'Part 1b', act: 'Arrival', summary: 'New.' } },
        { kind: 'redo', id: 'g-dddddddddddd', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: t.ids[1], basis: basis2, chapter: { title: 'Part 2b', act: 'Arrival', summary: 'New 2.' } }
      ],
      scenes: [
        { kind: 'scenes', id: 'g-cccccccccccc', jobId: '', at: '', modelId: '', note: '', warnings: [], chapterId: t.ids[0], basis: { chapterKey: chapterKey(basis1), sceneIds: [] }, scenes: [], replace: [], usedPending: [], staleBasis: null } as never
      ]
    })
    // The author moves chapter 1 to "Landfall" by hand, then renames the act Arrival to Landfall.
    await t.novel.outlinePatch(t.folder, [{ op: 'setChapter', chapterId: t.ids[0], field: 'act', value: 'Landfall' }])
    const next: GuidedActGuide = { split: 'model', list: [act(A1, 'Landfall'), act(A2, 'Storm'), act(A3, 'Return')] }
    // Only chapter 2 is relabelled (chapter 1 already has the new name).
    expect(await t.call('guided:saveActGuide', { folder: t.folder, basis: MODEL_GUIDE, guide: next })).toMatchObject({ ok: true, relabeled: 1 })
    expect(await t.titles()).toEqual(['Part 1|Landfall', 'Part 2|Landfall', 'Part 3|Storm'])
    const p = await t.plan()
    const redo1 = p.redo.find((r) => r.id === 'g-bbbbbbbbbbbb')!
    const redo2 = p.redo.find((r) => r.id === 'g-dddddddddddd')!
    // Chapter 1 was not relabelled by this save: its proposals keep their old basis (stale).
    expect(redo1.basis.act).toBe('Arrival')
    expect(p.scenes[0].basis.chapterKey).toBe(chapterKey(basis1))
    // Chapter 2 was: its redo follows.
    expect(redo2.basis.act).toBe('Landfall')
    // Accept of the stale redo is a conflict and leaves the author's chapter as it is.
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: redo1.id, kind: 'redo', chapter: redo1.chapter })).toMatchObject({ ok: false, reason: 'conflict' })
    expect(await t.titles()).toEqual(['Part 1|Landfall', 'Part 2|Landfall', 'Part 3|Storm'])
    // The redo of the relabelled chapter still applies.
    expect(await t.call('guided:applyProposal', { folder: t.folder, proposalId: redo2.id, kind: 'redo', chapter: redo2.chapter })).toMatchObject({ ok: true })
    expect(await t.titles()).toEqual(['Part 1|Landfall', 'Part 2b|Landfall', 'Part 3|Storm'])
  })
})

describe('Plan chapters within the acts', () => {
  it("split 'model': the enum and the exact total in the request body; replies kept leniently; Accept places by act", async () => {
    const t = await rig({ acts: ['Arrival', 'Storm', 'Return'], reply: () => CHAPTERS([['Gale', 'storm'], ['Lost', 'Nowhere']]) })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    const done = await t.plan1({ kind: 'planChapters', count: 2 })
    expect(done.status).toBe('done')
    expect(done.warnings).toEqual(['A chapter named an act that is not in the act guide ("Nowhere"), so it was put in "Storm".'])
    const req = t.requests[0]
    const body = buildRequestBody('m', [], req.sampling) as { response_format: { json_schema: { schema: ReturnType<typeof actChaptersSchema> } } }
    const chapters = body.response_format.json_schema.schema.properties.chapters
    expect(chapters).toMatchObject({ minItems: 2, maxItems: 2 })
    expect(chapters.items.properties.act).toEqual({ type: 'string', enum: ['Arrival', 'Storm', 'Return'] })
    expect(t.user(0)).toContain('## Act guide\nAct 1: Arrival\nWhat happens in Arrival.\nIt has 1 chapter so far.')
    const p = (await t.plan()).chapters!
    expect(p.chapters.map((c) => c.act)).toEqual(['Storm', 'Storm'])
    const r = await t.call<GuidedApplyResult>('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'chapters', chapters: p.chapters })
    expect(r).toMatchObject({ ok: true })
    expect(await t.titles()).toEqual(['Part 1|Arrival', 'Part 2|Storm', 'Gale|Storm', 'Lost|Storm', 'Part 3|Return'])
  })

  it('a guide saved while the model writes: cards follow a renamed act by id; a removed act keeps its name, with a warning', async () => {
    const t = await rig({ acts: ['Arrival', 'Storm', 'Return'], reply: () => CHAPTERS([['Gale', 'Storm'], ['Calm', 'Return']]) })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    // While the request is out: Storm is renamed "The Storm" and Return is removed.
    const next: GuidedActGuide = { split: 'model', list: [act(A1, 'Arrival'), act(A2, 'The Storm')] }
    const start = t.chat.start
    let saved: unknown = null
    t.chat.start = async (req) => {
      saved = await t.call('guided:saveActGuide', { folder: t.folder, basis: MODEL_GUIDE, guide: next })
      return start(req)
    }
    const done = await t.plan1({ kind: 'planChapters', count: 2 })
    t.chat.start = start
    expect(saved).toMatchObject({ ok: true, relabeled: 1 })
    expect(done.status).toBe('done')
    // The request was made with the guide of the job's start.
    expect(JSON.parse(t.requests[0].sampling.jsonSchema as string).properties.chapters.items.properties.act.enum).toEqual(['Arrival', 'Storm', 'Return'])
    const removed = 'The act "Return" was removed from the act guide while the chapters were planned; its chapters keep that name.'
    expect(done.warnings).toEqual([removed])
    const p = (await t.plan()).chapters!
    expect(p.chapters.map((c) => c.act)).toEqual(['The Storm', 'Return'])
    expect(p.warnings).toEqual([removed])
    await t.call('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'chapters', chapters: p.chapters })
    // Gale goes into The Storm; Calm names no act any more, so it goes at the end.
    expect(await t.titles()).toEqual(['Part 1|Arrival', 'Part 2|The Storm', 'Gale|The Storm', 'Part 3|Return', 'Calm|Return'])
  })

  it('actsNow: by act id; no change for the same guide; the whole guide removed is one warning', () => {
    const cards = [{ act: 'Arrival' }, { act: 'Storm' }, { act: 'Elsewhere' }]
    expect(actsNow(MODEL_GUIDE, MODEL_GUIDE, cards)).toEqual({ chapters: cards, warnings: [] })
    // Names swapped between ids: each card follows its own act's id.
    const swapped: GuidedActGuide = { split: 'model', list: [act(A2, 'Arrival'), act(A1, 'Storm'), act(A3, 'Return')] }
    expect(actsNow(MODEL_GUIDE, swapped, cards).chapters.map((c) => c.act)).toEqual(['Storm', 'Arrival', 'Elsewhere'])
    expect(actsNow(MODEL_GUIDE, null, cards)).toEqual({
      chapters: cards,
      warnings: ['The act guide was removed while the chapters were planned; they keep the act names they were planned with.']
    })
  })

  it("split 'author': refused while the counts do not fit; else the remaining chapters, whatever count was asked", async () => {
    const t = await rig({ acts: ['Arrival', 'Storm', 'Elsewhere'], setup: { chapters: 5 }, reply: () => CHAPTERS([['Two', 'Arrival'], ['Gale', 'Storm']]) })
    await t.setPlan({ actGuide: authorGuide(2, 2, 1) })
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: null, note: '' } as never)).rejects.toThrow(GUIDED_ACT_UNMATCHED_MESSAGE)
    await t.novel.outlinePatch(t.folder, [{ op: 'setChapter', chapterId: t.ids[2], field: 'act', value: 'Return' }])
    await t.setPlan({ actGuide: authorGuide(2, 2, 2) })
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: null, note: '' } as never)).rejects.toThrow(guidedActSumMessage(5))
    await t.setPlan({ actGuide: authorGuide(2, 2, 1) })
    const done = await t.plan1({ kind: 'planChapters', count: 4 })
    expect(done.status).toBe('done')
    expect(done.warnings).toEqual(["The act guide's counts leave 2 new chapters to plan, so the number 4 was not used."])
    expect(JSON.parse(t.requests[0].sampling.jsonSchema as string).properties.chapters).toMatchObject({ minItems: 2, maxItems: 2 })
    expect(t.user(0)).toContain('Chapters: 1 in all; it has 1, so plan 0 new chapters for it.')
    const p = (await t.plan()).chapters!
    await t.call('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'chapters', chapters: p.chapters })
    expect(await t.titles()).toEqual(['Part 1|Arrival', 'Two|Arrival', 'Part 2|Storm', 'Gale|Storm', 'Part 3|Return'])
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: null, note: '' } as never)).rejects.toThrow(GUIDED_ACTS_FULL_MESSAGE)
    await t.setPlan({ actGuide: authorGuide(1, 3, 1) })
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: null, note: '' } as never)).rejects.toThrow(GUIDED_ACT_OVERFULL_MESSAGE)
  })

  it('a reply with the wrong number per act or out of order is kept with warnings', async () => {
    const t = await rig({ acts: ['Arrival', 'Storm', 'Return'], setup: { chapters: 6 }, reply: () => CHAPTERS([['Late', 'Return'], ['Early', 'Arrival'], ['Extra', 'Arrival']]) })
    await t.setPlan({ actGuide: authorGuide(2, 2, 2) })
    const done = await t.plan1({ kind: 'planChapters' })
    expect(done.status).toBe('done')
    expect(done.warnings).toEqual([
      'The model planned the chapters out of act order; Accept puts each chapter in its act.',
      'Act "Arrival": the model planned 2 new chapters instead of 1.',
      'Act "Storm": the model planned 0 new chapters instead of 1.'
    ])
  })
})

describe('canon rules and the act line in planning requests; the Story check basis', () => {
  it('every planning kind carries the rules; redo keeps the chapter act; Plan scenes has the act line', async () => {
    const reply = (req: ChatRequest): string => {
      const s = String(req.sampling.jsonSchema ?? '')
      if (s.includes('"findings"')) return JSON.stringify({ findings: [] })
      if (s.includes('"scenes"')) return JSON.stringify({ scenes: [{ title: 'S1', beats: 'B.', pov: null, present: [] }, { title: 'S2', beats: 'B.', pov: null, present: [] }] })
      return CHAPTERS([['Redone', 'Return']])
    }
    const t = await rig({ acts: ['Arrival', 'Storm', 'Return'], reply, setup: { canonRules: RULES } })
    await t.setPlan({ actGuide: MODEL_GUIDE })
    await t.plan1({ kind: 'redoChapter', chapterId: t.ids[1], note: 'Darker.' })
    expect((await t.plan()).redo[0].chapter.act).toBe('Storm')
    await t.plan1({ kind: 'planScenes', chapterId: t.ids[1], count: 2 })
    await t.plan1({ kind: 'storyCheck' })
    expect(t.requests).toHaveLength(3)
    for (let i = 0; i < 3; i++) expect(t.user(i), `request ${i}`).toContain(canonBlock(RULES))
    expect(t.user(0)).toContain('This chapter is in act 2 of 3: Storm. What happens in Storm.')
    expect(t.user(1)).toContain('This chapter is in act 2 of 3: Storm. What happens in Storm.')
    expect(t.user(2)).toContain(STORY_CHECK_CANON_TASK)
    expect(t.user(2)).toContain('## Act guide\nAct 1: Arrival')
    const check = (await t.plan()).check!
    expect(check.basis).toBe(actsCanonHash(MODEL_GUIDE, RULES))
    expect(storyCheckStale(check, MODEL_GUIDE, RULES)).toBe(false)
    expect(storyCheckStale(check, MODEL_GUIDE, [RULES[0]])).toBe(true)
  })

  it('a redo of a chapter in no act keeps the model act; without a guide or rules the request has neither', async () => {
    const t = await rig({ reply: (req) => (String(req.sampling.jsonSchema).includes('"findings"') ? JSON.stringify({ findings: [] }) : CHAPTERS([['Redone', 'Return']])) })
    await t.plan1({ kind: 'redoChapter', chapterId: t.ids[0], note: 'Darker.' })
    expect((await t.plan()).redo[0].chapter.act).toBe('Return')
    expect(t.user(0)).not.toContain('Canon rules')
    expect(t.user(0)).not.toContain('This chapter is in act')
    await t.plan1({ kind: 'storyCheck' })
    expect('basis' in ((await t.plan()).check as object)).toBe(false)
  })

  it('rules that do not fit are refused with their own sentence; without rules the same request runs', async () => {
    const big = Array.from({ length: 20 }, (_, i) => `${i}`.padEnd(500, ' rule text'))
    const t = await rig({ contextLength: 4096, setup: { canonRules: big }, reply: () => ACTS([['Arrival', 'She comes.']]) })
    const refused = await t.plan1({ kind: 'planActs' })
    expect(refused).toMatchObject({ status: 'error', error: GUIDED_CANON_TOO_LARGE_MESSAGE })
    expect(t.requests).toHaveLength(0)
    const t2 = await rig({ contextLength: 4096, reply: () => ACTS([['Arrival', 'She comes.']]) })
    expect((await t2.plan1({ kind: 'planActs' })).status).toBe('done')
  })
})

describe('canon rules in AI help (assist)', () => {
  const req = (folder: string, kind: string) => ({ folder, kind, template: 'character', values: { summary: 'A smuggler.', role: '' }, before: {}, name: 'Wren', fieldId: 'role' })

  it('in fill, options, suggest and interview; not in Describe my style; refused when they do not fit', async () => {
    const t = await rig({ setup: { canonRules: RULES }, reply: () => JSON.stringify({ values: { role: 'Hero' }, options: [{ role: 'Hero' }], questions: [{ question: 'Q?', fieldId: 'role' }] }) })
    for (const kind of ['fill', 'options', 'suggest', 'interview']) {
      const before = t.requests.length
      await t.assistDone(t.runs.assist(req(t.folder, kind) as never).id)
      expect(t.requests.length, kind).toBe(before + 1)
      expect(t.user(before), kind).toContain(canonBlock(RULES))
    }
    const before = t.requests.length
    await t.assistDone(t.runs.assist({ folder: t.folder, kind: 'describeStyle', template: 'style', values: {}, before: {}, pasted: 'The sea was grey.' } as never).id)
    expect(t.requests.length).toBe(before + 1)
    expect(t.user(before)).not.toContain('Canon rules')
    const big = Array.from({ length: 20 }, (_, i) => `${i}`.padEnd(500, ' rule text'))
    const small = await rig({ contextLength: 2048, setup: { canonRules: big } })
    const job = await small.assistDone(small.runs.assist(req(small.folder, 'fill') as never).id)
    expect(job).toMatchObject({ status: 'error', error: GUIDED_CANON_TOO_LARGE_MESSAGE })
  })
})

describe('canon rules and the act line in scene requests (not continuity)', () => {
  const hasCanon = (r: ChatRequest): boolean => r.messages.some((m) => String(m.content).includes('<canon_rules>'))
  const userOf = (r: ChatRequest): string => String(r.messages[r.messages.length - 1].content)

  it('questions, plan and draft carry the rules and the act line before the task; continuity does not', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed into the grey.', 'The lamp was dark.', 'Oskar was waiting.'])
    await p.w.store.start(p.folder, { planning: 'full', length: 'short', canonRules: RULES } as never)
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setChapter', chapterId: p.c1, field: 'act', value: 'Arrival' }])
    await p.w.store.updatePlan(p.folder, null, (pl) => ({ plan: { ...pl, actGuide: MODEL_GUIDE }, result: undefined }))
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const qEnd = await jobEnd(p.w, q.id)
    expect(qEnd.status).toBe('done')
    const roundId = (qEnd.result as { roundId: string }).roundId
    const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }], extra: '' } }))
    const planId = ((await jobEnd(p.w, pl.id)).result as { planId: string }).planId
    const d = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    expect((await jobEnd(p.w, d.id)).status).toBe('done')
    const reqs = p.w.script.requests
    expect(reqs.length).toBeGreaterThanOrEqual(3)
    for (const r of reqs) {
      const u = userOf(r)
      expect(u).toContain(canonBlock(RULES))
      expect(u).toContain('This chapter is in act 1 of 3: Arrival. What happens in Arrival.')
      expect(u.indexOf('This chapter is in act 1')).toBeGreaterThan(u.indexOf('</canon_rules>'))
    }
    // Continuity after Approve: no rules.
    const p2 = await jobsProject([json({ summary: 'Mara rows.' }), json({ newEntities: [] }), json({ changes: [] })])
    // autoQuestions off: else scene B's questions job (which does carry the rules) starts as this job's `then`.
    await p2.w.store.start(p2.folder, { planning: 'full', length: 'short', canonRules: RULES, autoQuestions: false } as never)
    const v = await seedVersion(p2, p2.A.id, 'Mara rowed out at dawn.')
    const r = await p2.w.call('guided:approve', { folder: p2.folder, sceneId: p2.A.id, versionId: v.versionId, textHash: v.textHash })
    const j = jobOf(r as never)
    expect(j.kind).toBe('continuity')
    expect(j.then).toBeNull()
    await jobEnd(p2.w, j.id)
    expect(p2.w.script.requests.length).toBeGreaterThan(0)
    for (const req of p2.w.script.requests) expect(hasCanon(req)).toBe(false)
  })

  it('change and Check carry the rules; the Check adds its canon task after the task; too large is refused', async () => {
    const p = await jobsProject([json({ changes: [{ paragraph: 2, newText: 'Deux.' }] }), json({ findings: [] })])
    await p.w.store.start(p.folder, { planning: 'full', length: 'short', canonRules: RULES } as never)
    const v = await seedVersion(p, p.A.id, 'One.\n\nTwo.\n\nThree.')
    const ch = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'whole', note: 'French' }))
    expect((await jobEnd(p.w, ch.id)).status).toBe('done')
    const ck = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'check', versionId: v.versionId, textHash: v.textHash }))
    expect((await jobEnd(p.w, ck.id)).status).toBe('done')
    const [change, check] = p.w.script.requests
    expect(userOf(change)).toContain(canonBlock(RULES))
    expect(userOf(change)).not.toContain(SCENE_CHECK_CANON_TASK)
    expect(userOf(check)).toContain(canonBlock(RULES))
    expect(userOf(check).indexOf(SCENE_CHECK_CANON_TASK)).toBeGreaterThan(userOf(check).indexOf('</canon_rules>'))
    // A model with a short context: the rules are not cut, the request is refused with their sentence.
    const big = Array.from({ length: 20 }, (_, i) => `${i}`.padEnd(500, ' rule text'))
    const small = await jobsProject([qaReply(2)])
    await small.w.store.start(small.folder, { planning: 'full', length: 'short', canonRules: big } as never)
    // The helpers' one model object (ensure returns it, ready copies it): its context made short for this job only.
    const model = await small.w.models.ensure()
    const was = model.contextLength
    model.contextLength = 2048
    try {
      const q = jobOf(await small.w.call('guided:sceneJob', { folder: small.folder, sceneId: small.A.id, kind: 'questions', mode: 'first' }))
      expect(await jobEnd(small.w, q.id)).toMatchObject({ status: 'error', error: GUIDED_CANON_TOO_LARGE_MESSAGE })
    } finally {
      model.contextLength = was
    }
    expect(small.w.script.requests).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------------------------
// Main: the setup key, guided:get, the phone, a 0.58.0 project
// ---------------------------------------------------------------------------------------------

describe('setSetup, guided:get and the phone', () => {
  it('canonRules through setSetup: stored, the same list writes nothing, none removes the key', async () => {
    const t = await rig()
    const guidedText = () => readFileSync(join(t.folder, '.rulz', 'guided', 'guided.json'), 'utf8')
    const s2 = await t.call<GuidedStory>('guided:setSetup', t.folder, 1, { canonRules: [' Magic always costs blood. ', '', 'No one returns from the Grey Sea.'] })
    expect(s2.rev).toBe(2)
    expect(JSON.parse(guidedText()).setup.canonRules).toEqual(RULES)
    expect((await t.call<GuidedStory>('guided:setSetup', t.folder, 2, { canonRules: RULES })).rev).toBe(2)
    await expect(t.call('guided:setSetup', t.folder, 2, { canonRules: ['x'.repeat(501)] })).rejects.toThrow(GUIDED_CANON_INVALID_MESSAGE)
    const s3 = await t.call<GuidedStory>('guided:setSetup', t.folder, 2, { canonRules: [] })
    expect(s3.rev).toBe(3)
    expect(guidedText()).not.toContain('canonRules')
    expect((await t.call<GuidedGetResult>('guided:get', t.folder)).actsCanon).toBe(true)
  })

  it('the phone: guided:saveActGuide is listed and refused unless the phone holds the project', async () => {
    expect(PHONE_GUIDED_CHANNELS).toContain('guided:saveActGuide')
    const t = await rig()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: (owner, f) => t.novel.ownersOf(f).includes(owner) })
    for (const channel of PHONE_GUIDED_CHANNELS) phone.register(channel, ((owner: string, ...args: unknown[]) => t.h[channel](owner, ...args)) as never)
    const args = [{ folder: t.folder, basis: null, guide: { split: 'model', list: [act('', 'Arrival')] } }]
    await expect(phone.invoke('phone:a', 'guided:saveActGuide', args)).rejects.toThrow('That project is not open on this phone.')
    expect(t.planText.bind(t)).toThrow()
    await t.novel.openProject(t.folder, 'phone:a')
    const r = (await phone.invoke('phone:a', 'guided:saveActGuide', args)) as GuidedSaveActGuideResult
    expect(r.ok).toBe(true)
  })

  it('the shared files the phone copies are byte for byte the desktop ones', () => {
    for (const file of ['guided.ts', 'guidedPlan.ts']) {
      const desktop = readFileSync(resolve(__dirname, '../src/shared', file))
      const phone = readFileSync(resolve(__dirname, '../../rulz-writer-android/src/shared', file))
      expect(phone.equals(desktop), file).toBe(true)
    }
  })
})

describe('a 0.58.0 project', () => {
  const GUIDED_058 =
    '{\n  "format": 1,\n  "rev": 7,\n  "createdAt": "2026-12-01T10:00:00.000Z",\n  "setup": {\n    "planning": "full",\n    "length": "short",\n' +
    '    "continuityModelId": null,\n    "chapters": 4,\n    "scenesPerChapter": 2,\n    "wordsPerScene": null,\n    "sceneRange": {\n      "min": 2,\n      "max": 4\n    },\n' +
    '    "futureSetting": "kept"\n  },\n  "futureTop": [\n    1\n  ]\n}\n'

  it('guided.json and plan.json of 0.58.0 read and write back unchanged; unknown keys are kept', () => {
    const story = parseGuidedStory(GUIDED_058)
    expect('story' in story).toBe(true)
    const s = (story as { story: GuidedStory }).story
    expect(serializeGuidedStory(s)).toBe(GUIDED_058)
    expect(canonRulesOf(s.setup)).toEqual([])
    const planText = serializePlanFile({ ...emptyPlan(), rev: 3, future: 'kept', chapterScenes: { 'c-one0001': { min: 2, max: 3 } } } as GuidedPlanFile)
    const plan = (parsePlanFile(planText) as { plan: GuidedPlanFile }).plan
    expect(serializePlanFile(plan)).toBe(planText)
    expect(actGuideOf(plan)).toBeNull()
    expect(actProposalOf(plan)).toBeNull()
  })

  it('opens and plans as before: no guide, chapters at the end; a new key keeps the unknown ones', async () => {
    const t = await rig({ reply: () => CHAPTERS([['Four', '']]) })
    writeFileSync(join(t.folder, '.rulz', 'guided', 'guided.json'), GUIDED_058.replace('"rev": 7', '"rev": 1'))
    writeFileSync(join(t.folder, '.rulz', 'guided', 'plan.json'), serializePlanFile({ ...emptyPlan(), rev: 3, future: 'kept' } as GuidedPlanFile))
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.plan && actGuideOf(got.plan)).toBeNull()
    const done = await t.plan1({ kind: 'planChapters', count: 1 })
    expect(done.status).toBe('done')
    const p = (await t.plan()).chapters!
    await t.call('guided:applyProposal', { folder: t.folder, proposalId: p.id, kind: 'chapters', chapters: p.chapters })
    expect(await t.titles()).toEqual(['Part 1|', 'Part 2|', 'Part 3|', 'Four|'])
    await t.call('guided:saveActGuide', { folder: t.folder, basis: null, guide: { split: 'model', list: [act('', 'Arrival')] } })
    expect(JSON.parse(t.planText()).future).toBe('kept')
    await t.call('guided:setSetup', t.folder, 1, { canonRules: RULES })
    const setup = JSON.parse(readFileSync(join(t.folder, '.rulz', 'guided', 'guided.json'), 'utf8')).setup
    expect(setup).toMatchObject({ futureSetting: 'kept', sceneRange: { min: 2, max: 4 }, canonRules: RULES })
  })
})
