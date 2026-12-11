// S3 contract (docs/guided-writing-design.md section 11): the pure logic of src/shared/guidedScene.ts.
import { describe, expect, it } from 'vitest'
import {
  applyParagraphEdits,
  basisFactsHash,
  basisSummaryHash,
  beatsToPlan,
  beatText,
  checkSceneAction,
  continuityBlockedMessage,
  continuityCeilings,
  continuityCounts,
  continuityDamagedName,
  continuityEntityKind,
  continuityEntryText,
  continuityStatusOf,
  cutContinuityEntry,
  editedValue,
  GUIDED_CONTINUITY_DAMAGED_MESSAGE,
  GUIDED_CONTINUITY_GO_ON,
  GUIDED_NOTHING_TO_CHANGE,
  GUIDED_NOTHING_TO_UNDO,
  GUIDED_REPLY_TOKENS,
  GUIDED_SCENE_ACTIONS,
  GUIDED_SCENE_BUSY_MESSAGE,
  GUIDED_SCENE_FORMAT,
  GUIDED_SCENE_LIMITS,
  GUIDED_SCENE_NEWER_MESSAGE,
  GUIDED_SCENE_STALE_MESSAGE,
  GUIDED_SETTLE_CHANGED_REASON,
  GUIDED_SETTLE_DISPLAY_NOTE,
  GUIDED_TRASH_PATH,
  guidedModelLoadError,
  guidedTextHash,
  isLiveSceneJob,
  isNoOpItemChange,
  newContinuityRecord,
  newGuidedId,
  newSceneIndex,
  nextScene,
  paragraphSpans,
  parseContinuity,
  parseRound,
  parseSceneIndex,
  parseScenePlanFile,
  parseTrackedChange,
  pendingOpFor,
  perBeatWords,
  planToBeats,
  sameValue,
  sceneActions,
  sceneFolderPath,
  serializeSceneJson,
  settleEntryUndo,
  settlePendingOp,
  staleBasis,
  storyFinished,
  utf8Length,
  validGuidedId,
  validSceneId,
  widenToParagraphs,
  type GuidedBasisNow,
  type GuidedContinuityItem,
  type GuidedContinuityRecord,
  type GuidedContinuityStatus,
  type GuidedRound,
  type GuidedSceneAction,
  type GuidedSceneFacts,
  type GuidedSceneIndex,
  type GuidedScenePlan,
  type GuidedScenePlanFile,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedTrackedChange
} from '@shared/guidedScene'
import type { NovelChapter, NovelOutline, NovelScene, StateFact } from '@shared/novel'
import { checkOutlineExpect } from '@shared/novelOutline'
import { hashText } from '@shared/novelRun'
import { splitParagraphs } from '@shared/novelText'
// S4 (section 12).
import {
  carryItems,
  carryPlan,
  GUIDED_APPROVING_MESSAGE,
  GUIDED_REOPENED_MESSAGE,
  GUIDED_SCENE_BASE_FORMAT,
  GUIDED_UPDATE_EMPTY_MESSAGE,
  guidedCarryTooLongMessage,
  guidedNotRecordedWarning,
  guidedOlderValuesNote,
  indexFormatFor,
  matchRerunState,
  parseSnapshotName,
  parseSupersededRecord,
  recordApprovalId,
  recordFormatFor,
  rerunChapterNeeded,
  rerunStateFacts,
  restoreReplaced,
  sceneCheckOf,
  settleNewApproval,
  snapshotName,
  snapshotRole,
  summaryChangedOutside,
  writtenBefore,
  type GuidedApproving,
  type GuidedCheck
} from '@shared/guidedScene'

const AT = '2026-12-10T10:00:00.000Z'
const R1 = 'r-0000000001'
const R2 = 'r-0000000002'
const P1 = 'p-0000000001'
const V1 = 'v-0000000001'
const V2 = 'v-0000000002'
const X1 = 'x-0000000001'
const A1 = 'a-0000000001'
const A2 = 'a-0000000002'
const K1 = 'k-0000000001'

function ix(over: Partial<GuidedSceneIndex> = {}): GuidedSceneIndex {
  return { ...newSceneIndex('s1', 'questions', AT), ...over }
}

function version(id: string, over: Partial<GuidedSceneIndex['versions'][number]> = {}): GuidedSceneIndex['versions'][number] {
  return { id, from: 'draft', parent: null, planId: P1, note: '', modelId: 'm', at: AT, finish: 'done', words: 10, textHash: 'h', beats: null, ...over }
}

function facts(index: GuidedSceneIndex | null, over: Partial<GuidedSceneFacts> = {}): GuidedSceneFacts {
  return { index, damaged: null, fileWords: 0, pendingChange: false, continuity: null, staleBasis: false, ...over }
}

const allowed = (f: GuidedSceneFacts, live = false): GuidedSceneAction[] => GUIDED_SCENE_ACTIONS.filter((a) => checkSceneAction(f, a, live).ok)
const sorted = (a: readonly string[]): string[] => [...a].sort()

// ---------------------------------------------------------------------------------------------

describe('ids, paths and limits', () => {
  it('checks scene ids and guided ids by pattern', () => {
    for (const ok of ['s-k3f9x2', 'a', 'A9_z-', 'x'.repeat(64)]) expect(validSceneId(ok), ok).toBe(true)
    for (const bad of ['', '-s', '_s', 's/1', 's\\1', '..', 'x'.repeat(65), 's 1', 'é', 7, null]) expect(validSceneId(bad), String(bad)).toBe(false)
    expect(validGuidedId('r', R1)).toBe(true)
    expect(validGuidedId('p', R1)).toBe(false)
    for (const bad of ['r-000000000', 'r-00000000001', 'r-000000000A', 'r_0000000001', '../0000000001', 'r-0000/00001']) expect(validGuidedId('r', bad), bad).toBe(false)
    for (const p of ['r', 'p', 'v', 'x', 'k', 'a'] as const) {
      const id = newGuidedId(p)
      expect(validGuidedId(p, id), id).toBe(true)
    }
    expect(sceneFolderPath('s-1')).toBe('.rulz/guided/scenes/s-1')
    expect(() => sceneFolderPath('../x')).toThrow("This scene's id cannot be used for guided writing.")
  })

  it('the trash pattern takes the guided files and nothing else', () => {
    for (const ok of [
      '.rulz/guided/scenes/s-1/index.json',
      '.rulz/guided/scenes/s-1/continuity.json',
      '.rulz/guided/scenes/s-1/continuity.damaged-20261210T153002123.json',
      '.rulz/guided/scenes/s-1/replies/r-abcdefghij.txt',
      '.rulz/guided/scenes/s-1/rounds/r-abcdefghij.json',
      '.rulz/guided/scenes/s-1/plans/p-abcdefghij.json',
      '.rulz/guided/scenes/s-1/changes/x-abcdefghij.json',
      '.rulz/guided/scenes/s-1/versions/v-abcdefghij.md',
      '.rulz/guided/scenes/s-1/versions/v-abcdefghij.part'
    ]) {
      expect(GUIDED_TRASH_PATH.test(ok), ok).toBe(true)
    }
    for (const bad of [
      '.rulz/guided/guided.json',
      '.rulz/guided/plan.json',
      '.rulz/guided/scenes/../index.json',
      '.rulz/guided/scenes/s-1/other.json',
      '.rulz/guided/scenes/s-1/versions/v-abcdefghij.txt',
      '.rulz/guided/scenes/s-1/rounds/r-abcdefghij.json.bak',
      '.rulz/guided/scenes/s-1/sub/index.json',
      '.rulz/journal/x.json',
      '.rulz/guided/scenes/s-1/continuity.damaged-2026.json'
    ]) {
      expect(GUIDED_TRASH_PATH.test(bad), bad).toBe(false)
    }
  })

  it('names a damaged-record backup by UTC time', () => {
    const name = continuityDamagedName(new Date(Date.UTC(2026, 11, 10, 15, 30, 2, 123)))
    expect(name).toBe('continuity.damaged-20261210T153002123.json')
    expect(GUIDED_TRASH_PATH.test(`.rulz/guided/scenes/s1/${name}`)).toBe(true)
  })

  it('hashes text the same way as novelRun.ts hashText', () => {
    for (const t of ['', 'a', 'Mara crossed.\r\n\r\nThe end.', 'é漢字😀']) expect(guidedTextHash(t)).toBe(hashText(t))
    expect(basisSummaryHash('A', 'b')).toBe(hashText('A\nb'))
    const f = (id: string, value: string, until: string | null) => ({ id, value, until })
    expect(basisFactsHash([f('f2', 'x', null), f('f1', 'y', 's1')])).toBe(basisFactsHash([f('f1', 'y', 's1'), f('f2', 'x', null)]))
    expect(basisFactsHash([f('f1', 'y', 's1')])).not.toBe(basisFactsHash([f('f1', 'y', null)]))
  })

  it('counts UTF-8 bytes', () => {
    expect(utf8Length('abc')).toBe(3)
    expect(utf8Length('é')).toBe(2)
    expect(utf8Length('漢')).toBe(3)
    expect(utf8Length('😀')).toBe(4)
  })

  it('serializes scene JSON with LF and a trailing newline', () => {
    expect(serializeSceneJson({ a: 1, b: [1] })).toBe('{\n  "a": 1,\n  "b": [\n    1\n  ]\n}\n')
  })

  it('has the limits of 11.1', () => {
    expect(GUIDED_SCENE_LIMITS).toMatchObject({ versionChars: 200_000, versions: 100, rounds: 30, plans: 60, answer: 4000, indexBytes: 262_144, continuityBytes: 4_194_304, rawChars: 20_000, newEntries: 60, stateItems: 100 })
  })
})

// ---------------------------------------------------------------------------------------------

describe('the scene step rules (11.2)', () => {
  const rounds = (submitted: boolean[]): GuidedSceneIndex['rounds'] => submitted.map((s, i) => ({ id: `r-000000000${i + 1}`, at: AT, submitted: s }))

  it('not started: Start questions, Skip questions; Review the text it has only when the file has words', () => {
    expect(sorted(allowed(facts(null)))).toEqual(sorted(['startQuestions', 'skipQuestions']))
    expect(sorted(allowed(facts(null, { fileWords: 40 })))).toEqual(sorted(['startQuestions', 'skipQuestions', 'reviewFileText']))
    // An index written at the first job's start whose round never came is still "not started".
    expect(sorted(allowed(facts(ix({ step: 'questions' }), { fileWords: 40 })))).toEqual(sorted(['startQuestions', 'skipQuestions', 'reviewFileText']))
  })

  it('questions: an unsubmitted round allows Ask me more, Show the scene plan, Skip questions (and Redo)', () => {
    expect(sorted(allowed(facts(ix({ rounds: rounds([false]) }))))).toEqual(sorted(['askMore', 'showPlan', 'skipQuestions', 'redo']))
    expect(sorted(allowed(facts(ix({ rounds: rounds([true, false]) }))))).toEqual(sorted(['askMore', 'showPlan', 'skipQuestions', 'redo']))
  })

  it('questions: a submitted last round ("answers sent, nothing back") allows Retry, Use my answers, Skip questions', () => {
    expect(sorted(allowed(facts(ix({ rounds: rounds([true]) }))))).toEqual(sorted(['retry', 'useMyAnswers', 'skipQuestions']))
  })

  it('plan: Edit, Change something, Ask more questions, Write this scene (and Redo); without an active plan only Ask more questions', () => {
    const plan = ix({ step: 'plan', rounds: rounds([true]), plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1 })
    expect(sorted(allowed(facts(plan)))).toEqual(sorted(['savePlan', 'changePlan', 'askMoreQuestions', 'writeScene', 'redo']))
    expect(sorted(allowed(facts(ix({ step: 'plan' }))))).toEqual(['askMoreQuestions'])
  })

  it('drafting: only Stop, and only with a live job', () => {
    const d = ix({ step: 'drafting', activePlan: P1, plans: [{ id: P1, at: AT, from: 'ai' }] })
    expect(allowed(facts(d), true)).toEqual(['stop'])
    expect(allowed(facts(d), false)).toEqual([])
  })

  it('review: Approve, Edit, Ask for changes, decide a change, Write it again, Show another version, Change the plan', () => {
    const base = { step: 'review' as const, versions: [version(V1), version(V2)], activeVersion: V2, planSaved: { planId: P1, beats: '1. x', pov: null, present: [], targetWords: null } }
    // S4 (12.2) adds Check at review.
    expect(sorted(allowed(facts(ix(base), { pendingChange: true })))).toEqual(
      sorted(['approve', 'saveVersion', 'askForChanges', 'decideChange', 'writeAgain', 'selectVersion', 'backToPlan', 'check'])
    )
    // No change waiting and no plan saved (an imported file): no decideChange, no Write it again.
    expect(sorted(allowed(facts(ix({ ...base, planSaved: null }))))).toEqual(sorted(['approve', 'saveVersion', 'askForChanges', 'selectVersion', 'backToPlan', 'check']))
    // An Approve in progress (approving set): not again.
    const approving = ix({ ...base, approving: { approvalId: A1, versionId: V2, textHash: 'h', baseHash: '', at: AT } })
    expect(allowed(facts(approving))).not.toContain('approve')
  })

  it('approved: continuity and items by the record status', () => {
    const ap = ix({ step: 'approved', versions: [version(V1)], activeVersion: V1, approved: { id: A1, versionId: V1, textHash: 'h', fileHash: 'f', at: AT } })
    // S4 (12.2) adds Reopen in every status but running.
    const expectFor: Record<GuidedContinuityStatus, GuidedSceneAction[]> = {
      waiting: ['retryContinuity', 'undoItem', 'editItem', 'reopen'],
      running: [],
      saved: ['retryContinuity', 'undoItem', 'editItem', 'reopen'], // retry is ok with nothing to run
      partial: ['retryContinuity', 'stopContinuity', 'undoItem', 'editItem', 'reopen'],
      failed: ['retryContinuity', 'stopContinuity', 'undoItem', 'editItem', 'reopen'],
      blocked: ['stopContinuity', 'undoItem', 'editItem', 'reopen'],
      ended: ['retryContinuity', 'undoItem', 'editItem', 'reopen'],
      damaged: ['stopContinuity', 'reopen']
    }
    for (const [status, list] of Object.entries(expectFor)) {
      expect(sorted(allowed(facts(ap, { continuity: status as GuidedContinuityStatus }))), status).toEqual(sorted(list))
    }
    const f = (c: GuidedContinuityStatus): GuidedSceneFacts => facts(ap, { continuity: c })
    expect(checkSceneAction(f('saved'), 'retryContinuity', false)).toEqual({ ok: true, noop: true })
    expect(checkSceneAction(f('ended'), 'retryContinuity', false)).toEqual({ ok: true, noop: true })
    expect(checkSceneAction(f('running'), 'retryContinuity', false)).toEqual({ ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE })
    expect(checkSceneAction(f('running'), 'undoItem', false)).toMatchObject({ reason: 'busy' })
    expect(checkSceneAction(f('blocked'), 'retryContinuity', false)).toEqual({ ok: false, reason: 'conflict', cause: 'blocked', message: GUIDED_CONTINUITY_GO_ON })
    expect(checkSceneAction(f('damaged'), 'retryContinuity', false)).toEqual({ ok: false, reason: 'damaged', message: GUIDED_CONTINUITY_DAMAGED_MESSAGE })
    // Versions cannot be added or chosen once approved.
    expect(checkSceneAction(f('saved'), 'saveVersion', false)).toMatchObject({ reason: 'stale' })
    expect(checkSceneAction(f('saved'), 'approve', false)).toMatchObject({ reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE })
  })

  it('a live job refuses everything but Stop; a damaged index refuses everything', () => {
    const q = facts(ix({ rounds: rounds([false]) }))
    for (const a of GUIDED_SCENE_ACTIONS) {
      const c = checkSceneAction(q, a, true)
      if (a === 'stop') expect(c.ok).toBe(true)
      else expect(c, a).toEqual({ ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE })
    }
    const d = facts(ix(), { damaged: 'The scene index is not valid JSON.' })
    for (const a of GUIDED_SCENE_ACTIONS) expect(checkSceneAction(d, a, true), a).toEqual({ ok: false, reason: 'damaged', message: 'The scene index is not valid JSON.' })
    // Stop without a job is stale.
    expect(checkSceneAction(q, 'stop', false)).toMatchObject({ reason: 'stale' })
  })

  it('everything not in the table is refused as stale', () => {
    const cases: [GuidedSceneFacts, GuidedSceneAction][] = [
      [facts(null), 'approve'],
      [facts(null), 'writeScene'],
      [facts(null), 'askMore'],
      [facts(null), 'reviewFileText'],
      [facts(ix({ rounds: rounds([false]) })), 'retry'],
      [facts(ix({ rounds: rounds([false]) })), 'useMyAnswers'],
      [facts(ix({ rounds: rounds([true]) })), 'showPlan'],
      [facts(ix({ rounds: rounds([true]) })), 'startQuestions'],
      [facts(ix({ step: 'plan', activePlan: P1, plans: [{ id: P1, at: AT, from: 'ai' }] })), 'skipQuestions'],
      [facts(ix({ step: 'plan', activePlan: P1, plans: [{ id: P1, at: AT, from: 'ai' }] })), 'approve'],
      [facts(ix({ step: 'review', versions: [version(V1)], activeVersion: V1 })), 'writeScene'],
      [facts(ix({ step: 'review', versions: [version(V1)], activeVersion: V1 })), 'retryContinuity']
    ]
    for (const [f, a] of cases) expect(checkSceneAction(f, a, false), a).toEqual({ ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE })
  })

  it('sceneActions gives the screens the same table: only Stop while a job runs, Redo only with a stale basis, no no-op Retry', () => {
    const v = (index: GuidedSceneIndex | null, over: Partial<GuidedSceneView> = {}): GuidedSceneView => ({
      folder: 'F',
      sceneId: 's1',
      chapterId: 'c1',
      index,
      damaged: null,
      rounds: [],
      plan: null,
      change: null,
      continuity: null,
      damagedParts: [],
      staleBasis: [],
      file: { hash: '', words: 0, journal: false },
      job: null,
      ...over
    })
    const q = ix({ rounds: rounds([false]) })
    expect(sorted(sceneActions(v(q), null))).toEqual(sorted(['askMore', 'showPlan', 'skipQuestions']))
    const stale = [{ item: { kind: 'facts' as const, hash: 'h' }, label: 'The tracked facts were changed', bySceneId: null }]
    expect(sceneActions(v(q, { staleBasis: stale }), null)).toContain('redo')
    expect(sceneActions(v(q), { status: 'writing' })).toEqual(['stop'])
    expect(sceneActions(v(q), { status: 'done' })).not.toContain('stop')
    const ap = ix({ step: 'approved', versions: [version(V1)], activeVersion: V1, approved: { id: A1, versionId: V1, textHash: 'h', fileHash: 'f', at: AT } })
    const rec = newContinuityRecord(A1, V1, 'f')
    // S4 (12.2) adds Reopen to an approved scene.
    expect(sceneActions(v(ap, { continuity: { ...rec, status: 'saved' } }), null)).toEqual(['undoItem', 'editItem', 'reopen'])
    // Blocked and damaged panels offer only Stop continuity (plus the saved items' Undo and Edit for blocked).
    expect(sceneActions(v(ap, { continuity: { ...rec, status: 'blocked' } }), null)).toEqual(['stopContinuity', 'undoItem', 'editItem', 'reopen'])
    expect(sceneActions(v(ap, { continuity: null }), null)).toEqual(['stopContinuity', 'reopen'])
    expect(sceneActions(v(ap, { continuity: { ...rec, approvalId: A2 } }), null)).toEqual(['stopContinuity', 'reopen'])
    expect(isLiveSceneJob({ status: 'queued' })).toBe(true)
    expect(isLiveSceneJob({ status: 'error' })).toBe(false)
    expect(isLiveSceneJob(null)).toBe(false)
  })

  it('continuityStatusOf: null before approval, damaged for a missing or foreign record', () => {
    const approved = { approved: { id: A1, versionId: V1, textHash: 'h', fileHash: 'f', at: AT } }
    expect(continuityStatusOf(null, null)).toBeNull()
    expect(continuityStatusOf({ approved: null }, newContinuityRecord(A1, V1, 'f'))).toBeNull()
    expect(continuityStatusOf(approved, null)).toBe('damaged')
    expect(continuityStatusOf(approved, newContinuityRecord(A2, V1, 'f'))).toBe('damaged')
    expect(continuityStatusOf(approved, newContinuityRecord(A1, V1, 'f'))).toBe('waiting')
  })
})

// ---------------------------------------------------------------------------------------------

const PLAN: GuidedScenePlan = {
  beats: ['Mara boards the ferry.', 'The squall hits.', 'Oskar steers them home.'],
  pov: 'mara',
  present: ['oskar'],
  missingPov: null,
  missingPresent: [],
  where: 'The night ferry',
  mood: 'Tense',
  mustInclude: ['the brass key', 'a gull'],
  avoid: ['flashbacks'],
  targetWords: 1500,
  ending: 'They see the lighthouse.'
}

describe('beats and target length (11.4)', () => {
  it('planToBeats writes numbered beats and labelled lines; beatsToPlan reads them back', () => {
    const text = planToBeats(PLAN)
    expect(text).toBe(
      [
        '1. Mara boards the ferry.',
        '2. The squall hits.',
        '3. Oskar steers them home.',
        'Where: The night ferry',
        'Mood: Tense',
        'Must include: the brass key; a gull',
        'Avoid: flashbacks',
        'Ending: They see the lighthouse.'
      ].join('\n')
    )
    expect(beatsToPlan(text)).toEqual({ beats: PLAN.beats, where: PLAN.where, mood: PLAN.mood, mustInclude: PLAN.mustInclude, avoid: PLAN.avoid, ending: PLAN.ending })
    // Empty labelled fields are left out, and a beat with a line break becomes one line.
    const bare = planToBeats({ ...PLAN, beats: ['One\nline', 'Two'], where: '', mood: ' ', mustInclude: [], avoid: [], ending: '' })
    expect(bare).toBe('1. One line\n2. Two')
    expect(beatsToPlan(bare)).toEqual({ beats: ['One line', 'Two'], where: '', mood: '', mustInclude: [], avoid: [], ending: '' })
  })

  it('beatsToPlan reads free-text beats (S2, the Editor) as one beat per non-empty line', () => {
    expect(beatsToPlan('Mara boards.\r\n\r\n- The squall.\n  * Oskar steers.\n2) Home.').beats).toEqual(['Mara boards.', 'The squall.', 'Oskar steers.', 'Home.'])
    expect(beatsToPlan('')).toEqual({ beats: [], where: '', mood: '', mustInclude: [], avoid: [], ending: '' })
  })

  it('beatText: "Beat k of n", the plan lines, and Ending only on the last beat', () => {
    expect(beatText(PLAN, 0)).toBe(
      'Beat 1 of 3: Mara boards the ferry.\nWhere: The night ferry\nMood: Tense\nMust include: the brass key; a gull\nAvoid: flashbacks'
    )
    expect(beatText(PLAN, 2)).toBe(
      'Beat 3 of 3: Oskar steers them home.\nWhere: The night ferry\nMood: Tense\nMust include: the brass key; a gull\nAvoid: flashbacks\nEnding: They see the lighthouse.'
    )
    expect(() => beatText(PLAN, 3)).toThrow()
  })

  it('reply budgets and words per beat', () => {
    expect(perBeatWords(1500, 3)).toBe(500)
    expect(perBeatWords(1000, 3)).toBe(333)
    expect(GUIDED_REPLY_TOKENS.beat(500)).toBe(834)
    expect(GUIDED_REPLY_TOKENS.beat(100)).toBe(512)
    expect(GUIDED_REPLY_TOKENS.beat(5000)).toBe(4096)
    expect(GUIDED_REPLY_TOKENS.whole(1500)).toBe(2400)
    expect(GUIDED_REPLY_TOKENS.whole(20_000)).toBe(16384)
    expect(GUIDED_REPLY_TOKENS.change(100)).toBe(2048)
    expect(GUIDED_REPLY_TOKENS.change(20_000)).toBe(8192)
    expect(GUIDED_REPLY_TOKENS.part(100)).toBe(512)
    expect(GUIDED_REPLY_TOKENS.state(1024)).toBe(2048)
    expect(GUIDED_REPLY_TOKENS.state(3000)).toBe(3000)
  })
})

// ---------------------------------------------------------------------------------------------

describe('paragraphs', () => {
  const texts = [
    'One.\n\nTwo.\n\nThree.',
    'One.\r\n\r\nTwo.\r\n\r\nThree.\r\n',
    '\n\nOne.\n \n\t\n\nTwo two.\n\n\n',
    'Only one paragraph, no newline',
    '  Indented.\nSame paragraph.\n\nNext.  \n',
    '',
    '\n\n\n'
  ]

  it('paragraphSpans matches splitParagraphs block for block, on LF and CRLF', () => {
    for (const t of texts) {
      const spans = paragraphSpans(t)
      expect(spans.map((s) => t.slice(s.from, s.to)), JSON.stringify(t)).toEqual(splitParagraphs(t))
    }
    expect(paragraphSpans('A.\r\n\r\nB.')).toEqual([
      { from: 0, to: 2 },
      { from: 6, to: 8 }
    ])
  })

  it('applyParagraphEdits keeps every other byte, on LF and CRLF, last paragraph without newline', () => {
    const lf = 'One.\n\nTwo.\n\nThree.'
    const s = paragraphSpans(lf)
    expect(applyParagraphEdits(lf, [{ paragraph: 1, from: s[1].from, to: s[1].to, newText: 'TWO.' }])).toBe('One.\n\nTWO.\n\nThree.')
    expect(applyParagraphEdits(lf, [{ paragraph: 2, from: s[2].from, to: s[2].to, newText: 'End.' }])).toBe('One.\n\nTwo.\n\nEnd.')
    // Two edits, given out of order.
    expect(
      applyParagraphEdits(lf, [
        { paragraph: 2, from: s[2].from, to: s[2].to, newText: 'C' },
        { paragraph: 0, from: s[0].from, to: s[0].to, newText: 'A' }
      ])
    ).toBe('A\n\nTwo.\n\nC')
    const crlf = 'One.\r\n\r\nTwo.\r\nStill two.\r\n\r\nThree.\r\n'
    const c = paragraphSpans(crlf)
    const out = applyParagraphEdits(crlf, [{ paragraph: 1, from: c[1].from, to: c[1].to, newText: 'New two.\nNew line.' }])
    expect(out).toBe('One.\r\n\r\nNew two.\r\nNew line.\r\n\r\nThree.\r\n')
    // One edit spanning two paragraphs (a selected part), blank lines between kept outside it.
    const span = applyParagraphEdits(crlf, [{ paragraph: 0, from: c[0].from, to: c[1].to, newText: 'Merged.' }])
    expect(span).toBe('Merged.\r\n\r\nThree.\r\n')
    // No edits: the same text.
    expect(applyParagraphEdits(crlf, [])).toBe(crlf)
  })

  it('applyParagraphEdits refuses edits that do not fit the base', () => {
    const t = 'One.\n\nTwo.\n\nThree.'
    const s = paragraphSpans(t)
    expect(() => applyParagraphEdits(t, [{ paragraph: 1, from: s[1].from + 1, to: s[1].to, newText: 'x' }])).toThrow('does not fit')
    expect(() => applyParagraphEdits(t, [{ paragraph: 1, from: s[1].from, to: s[1].to - 1, newText: 'x' }])).toThrow('does not fit')
    expect(() => applyParagraphEdits(t, [{ paragraph: 5, from: 0, to: 1, newText: 'x' }])).toThrow('does not fit')
    expect(() => applyParagraphEdits(t, [{ paragraph: 1, from: s[1].from, to: s[0].to, newText: 'x' }])).toThrow('does not fit')
    expect(() =>
      applyParagraphEdits(t, [
        { paragraph: 0, from: s[0].from, to: s[1].to, newText: 'x' },
        { paragraph: 1, from: s[1].from, to: s[1].to, newText: 'y' }
      ])
    ).toThrow('overlap')
  })

  it('widenToParagraphs widens a selection to whole paragraphs', () => {
    const t = 'One one.\n\nTwo two.\n\nThree three.'
    const s = paragraphSpans(t)
    expect(widenToParagraphs(t, { from: 2, to: 4 })).toEqual({ from: s[0].from, to: s[0].to, first: 0, last: 0 })
    expect(widenToParagraphs(t, { from: 4, to: s[1].from + 2 })).toEqual({ from: s[0].from, to: s[1].to, first: 0, last: 1 })
    // Backwards selections and selections starting in a blank gap.
    expect(widenToParagraphs(t, { from: s[2].from + 3, to: s[0].to + 1 })).toEqual({ from: s[1].from, to: s[2].to, first: 1, last: 2 })
    // A caret inside (or at the edge of) a paragraph is that paragraph.
    expect(widenToParagraphs(t, { from: s[1].from + 1, to: s[1].from + 1 })).toEqual({ from: s[1].from, to: s[1].to, first: 1, last: 1 })
    expect(widenToParagraphs(t, { from: s[1].to, to: s[1].to })).toEqual({ from: s[1].from, to: s[1].to, first: 1, last: 1 })
    // Only blank lines: nothing.
    expect(widenToParagraphs(t, { from: s[0].to + 1, to: s[1].from })).toBeNull()
    expect(widenToParagraphs('', { from: 0, to: 0 })).toBeNull()
    // CRLF.
    const c = 'A a.\r\n\r\nB b.\r\n'
    expect(widenToParagraphs(c, { from: 7, to: 9 })).toEqual({ from: 8, to: 12, first: 1, last: 1 })
  })
})

// ---------------------------------------------------------------------------------------------

function scene(id: string, over: Partial<NovelScene> = {}): NovelScene {
  return { id, title: 'Scene', file: `${id}.md`, beats: 'Beats.', summary: '', summaryOf: '', status: 'beats', pov: null, present: [], sticky: [], targetWords: null, ...over }
}
function chapter(id: string, scenes: NovelScene[], over: Partial<NovelChapter> = {}): NovelChapter {
  return { id, title: 'The ferry', act: '', summary: '', summaryOf: '', scenes, ...over }
}
function summary(sceneId: string, over: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary {
  return {
    sceneId,
    step: 'review',
    damaged: null,
    started: true,
    words: 10,
    approved: null,
    changedSinceApproval: false,
    continuity: null,
    rev: 1,
    continuityRev: 0,
    ...over
  }
}
const approvedSummary = (id: string, continuity: GuidedContinuityStatus = 'saved'): GuidedSceneSummary =>
  summary(id, { step: 'approved', approved: { at: AT, fileHash: 'f' }, continuity })

describe('nextScene (11.7)', () => {
  const blankPlaceholder = chapter('c0', [scene('s0', { beats: '', status: 'idea' })], { title: 'Chapter 1' })
  const outline: NovelOutline = {
    format: 1,
    chapters: [blankPlaceholder, chapter('c1', [scene('s1'), scene('s2')]), chapter('c2', [scene('s3')], { title: 'Landfall' })]
  }

  it('is the first scene not approved, skipping blank chapters', () => {
    expect(nextScene(outline, {}, {})).toEqual({ chapterId: 'c1', sceneId: 's1' })
    expect(nextScene(outline, {}, { s1: approvedSummary('s1') })).toEqual({ chapterId: 'c1', sceneId: 's2' })
    expect(nextScene(outline, {}, { s1: approvedSummary('s1'), s2: approvedSummary('s2') })).toEqual({ chapterId: 'c2', sceneId: 's3' })
    // A scene in review or with answers is not approved: it is the next one.
    expect(nextScene(outline, {}, { s1: summary('s1') })).toEqual({ chapterId: 'c1', sceneId: 's1' })
  })

  it('a blank chapter with guided work is not skipped', () => {
    expect(nextScene(outline, {}, { s0: summary('s0', { step: 'questions', words: 0 }) })).toEqual({ chapterId: 'c0', sceneId: 's0' })
  })

  it('moves on past blocked, failed and ended continuity, and stops at a damaged scene', () => {
    for (const c of ['blocked', 'failed', 'ended', 'partial', 'damaged'] as const) {
      expect(nextScene(outline, {}, { s1: approvedSummary('s1', c) }), c).toEqual({ chapterId: 'c1', sceneId: 's2' })
    }
    const damaged = { s1: approvedSummary('s1'), s2: summary('s2', { damaged: 'The scene index is not valid JSON.' }) }
    expect(nextScene(outline, {}, damaged)).toBeNull()
    expect(storyFinished(outline, {}, damaged)).toBe(false)
  })

  it('is null and finished when every scene of every non-blank chapter is approved', () => {
    const all = { s1: approvedSummary('s1'), s2: approvedSummary('s2'), s3: approvedSummary('s3', 'blocked') }
    expect(nextScene(outline, {}, all)).toBeNull()
    expect(storyFinished(outline, {}, all)).toBe(true)
    expect(storyFinished({ format: 1, chapters: [blankPlaceholder] }, {}, {})).toBe(false)
    expect(storyFinished(outline, {}, {})).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------

describe('staleBasis (11.6)', () => {
  const now = (over: Partial<GuidedBasisNow> = {}): GuidedBasisNow => ({
    sceneSummaries: { s1: 'h1' },
    chapterSummaries: { c1: 'hc' },
    entries: { mara: 'he' },
    facts: 'hf',
    sceneFiles: { s1: 'hs' },
    names: { scenes: { s1: 'Scene 2' }, chapters: { c1: 'Chapter 1' }, entries: { mara: 'Mara' } },
    ...over
  })
  const basis = [
    { kind: 'sceneSummary' as const, sceneId: 's1', hash: 'h1' },
    { kind: 'chapterSummary' as const, chapterId: 'c1', hash: 'hc' },
    { kind: 'entry' as const, entryId: 'mara', hash: 'he' },
    { kind: 'facts' as const, hash: 'hf' },
    { kind: 'previousScene' as const, sceneId: 's1', hash: 'hs' }
  ]

  it('is empty when nothing changed', () => {
    expect(staleBasis(basis, now())).toEqual([])
    expect(staleBasis([], now())).toEqual([])
  })

  it('lists each changed or gone item with a plain label and the scene whose Undo changed it', () => {
    const r = staleBasis(basis, now({ sceneSummaries: { s1: 'other' }, entries: {}, facts: 'x', changedBy: { 'sceneSummary:s1': 's9' } }))
    expect(r.map((x) => x.label)).toEqual(["Scene 2's summary was changed", "Mara's entry was changed", 'The tracked facts were changed'])
    expect(r[0].bySceneId).toBe('s9')
    expect(r[1].bySceneId).toBeNull()
    const prev = staleBasis(basis, now({ sceneFiles: { s1: 'changed' }, chapterSummaries: { c1: 'x' } }))
    expect(prev.map((x) => x.label)).toEqual(["Chapter 1's summary was changed", 'Scene 2 was changed'])
  })

  it('does not report facts it could not work out, and lists an item once', () => {
    expect(staleBasis(basis, now({ facts: null }))).toEqual([])
    expect(staleBasis([...basis, basis[0]], now({ sceneSummaries: {} }))).toHaveLength(1)
  })
})

// ---------------------------------------------------------------------------------------------

function item(over: Partial<GuidedContinuityItem> = {}): GuidedContinuityItem {
  return {
    id: K1,
    kind: 'summary',
    label: 'Summary of Scene 2',
    status: 'saved',
    rev: 0,
    reason: null,
    target: { kind: 'scene', sceneId: 's1' },
    before: { summary: 'Old.', summaryOf: 'o' },
    after: { summary: 'New.', summaryOf: 'n' },
    savedAt: AT,
    pending: null,
    ...over
  }
}
const FACT: StateFact = { id: 'f1', entity: 'mara', kind: 'location', value: 'the lighthouse', about: null, from: 's1', until: null }

describe('continuity record helpers (11.5)', () => {
  it('counts saved items and writes the blocked message', () => {
    const rec = { items: [item(), item({ status: 'edited' }), item({ status: 'undone' }), item({ status: 'planned' }), item({ status: 'skipped' }), item({ status: 'notSaved' }), item({ status: 'abandoned' })] }
    expect(continuityCounts(rec)).toEqual({ saved: 3, total: 7, notSaved: 4 })
    expect(continuityBlockedMessage(rec)).toBe(
      'The scene changed after approval. 3 of 7 items were saved before that; 4 were not. Stop continuity for this scene to go on; a later version can update it.'
    )
    expect(continuityBlockedMessage({ items: [] })).toBe(
      'The scene changed after approval. Nothing was saved for continuity. Stop continuity for this scene to go on; a later version can update it.'
    )
    expect(continuityBlockedMessage({ items: [item({ status: 'planned' })] })).toBe(
      'The scene changed after approval. Nothing was saved for continuity. Stop continuity for this scene to go on; a later version can update it.'
    )
    expect(continuityBlockedMessage({ items: [item(), item({ status: 'planned' })] })).toContain('1 of 2 items were saved before that; 1 was not.')
  })

  it('makes a new waiting record with every step todo', () => {
    // S4: new records are still written as format 1 (GUIDED_SCENE_FORMAT, the newest readable, is 2).
    expect(newContinuityRecord(A1, V1, 'fh')).toEqual({
      format: 1,
      rev: 0,
      approvalId: A1,
      versionId: V1,
      fileHash: 'fh',
      status: 'waiting',
      steps: { summary: 'todo', entries: 'todo', state: 'todo', chapter: 'todo' },
      items: [],
      notes: [],
      failures: [],
      runId: null
    })
  })

  it('writes the new entry body and picks its kind', () => {
    expect(continuityEntryText('The ferryman.', { chapter: 3, scene: 2, title: 'Night crossing' })).toBe('The ferryman.\n\nFirst seen in Chapter 3, Scene 2, "Night crossing".')
    expect(continuityEntryText('  ', { chapter: 1, scene: 1, title: '' })).toBe('First seen in Chapter 1, Scene 1.')
    expect(continuityEntityKind('character')).toEqual({ kind: 'character', template: 'character' })
    expect(continuityEntityKind('group')).toEqual({ kind: 'other', template: 'group' })
    expect(continuityEntityKind('item')).toEqual({ kind: 'other', template: 'item' })
  })

  it('size ceilings: 70 entities and 120 state changes', () => {
    const e = Array.from({ length: 70 }, (_, i) => `e${i}`)
    const s = Array.from({ length: 120 }, (_, i) => `s${i}`)
    const r = continuityCeilings(e, s)
    expect(r.entries.planned).toHaveLength(60)
    expect(r.entries.notSaved).toEqual(e.slice(60))
    expect(r.entries.more).toBe(0)
    expect(r.state.planned).toHaveLength(100)
    expect(r.state.notSaved).toEqual(s.slice(100))
    expect(r.state.more).toBe(0)
  })

  it('size ceilings: 500 entities give 60 planned, 200 rows and one summary row of 240', () => {
    const e = Array.from({ length: 500 }, (_, i) => i)
    const r = continuityCeilings(e, [])
    expect(r.entries.planned).toEqual(e.slice(0, 60))
    expect(r.entries.notSaved).toEqual(e.slice(60, 260))
    expect(r.entries.more).toBe(240)
    expect(r.state).toEqual({ planned: [], notSaved: [], more: 0 })
  })

  it('cuts long names and descriptions with a warning', () => {
    const r = cutContinuityEntry('N'.repeat(150), 'D'.repeat(2500))
    expect(r.name).toHaveLength(100)
    expect(r.description).toHaveLength(2000)
    expect(r.warnings).toHaveLength(2)
    expect(cutContinuityEntry(' Oskar ', ' Ferryman. ')).toEqual({ name: 'Oskar', description: 'Ferryman.', warnings: [] })
  })

  it('model load errors name the model', () => {
    expect(guidedModelLoadError('project', 'out of memory')).toBe("The project's model could not be loaded: out of memory. Load it in LLM Suite, then Retry.")
    expect(guidedModelLoadError('continuity', 'gone')).toBe('The continuity model could not be loaded: gone. Load it in LLM Suite, then Retry.')
  })
})

describe('Undo and Edit: no-op refusals and the pending op (11.5)', () => {
  it('refuses an Edit to the same value and an Undo of an item that changed nothing', () => {
    expect(isNoOpItemChange(item(), 'edit', { kind: 'text', text: 'New.' })).toBe(GUIDED_NOTHING_TO_CHANGE)
    expect(isNoOpItemChange(item(), 'edit', { kind: 'text', text: 'Newer.' })).toBeNull()
    expect(isNoOpItemChange(item(), 'undo')).toBeNull()
    expect(isNoOpItemChange(item({ before: { summary: 'Same.', summaryOf: 'x' }, after: { summary: 'Same.', summaryOf: 'x' } }), 'undo')).toBe(GUIDED_NOTHING_TO_UNDO)
    const add = item({ kind: 'stateAdd', target: { kind: 'fact', factId: 'f1' }, before: null, after: FACT })
    expect(isNoOpItemChange(add, 'edit', { kind: 'fact', value: 'the lighthouse' })).toBe(GUIDED_NOTHING_TO_CHANGE)
    expect(isNoOpItemChange(add, 'edit', { kind: 'fact', value: 'the harbour' })).toBeNull()
    expect(isNoOpItemChange(add, 'undo')).toBeNull()
    const end = item({ kind: 'stateEnd', target: { kind: 'fact', factId: 'f1' }, before: { until: null }, after: { until: 's1' } })
    expect(isNoOpItemChange(end, 'undo')).toBeNull()
    expect(() => isNoOpItemChange(end, 'edit', { kind: 'text', text: 'x' })).toThrow('only be undone')
    const entry = item({ kind: 'entry', target: { kind: 'entry', entryId: 'oskar' }, before: null, after: { name: 'Oskar', kind: 'character', text: 'x', hash: 'he' } })
    expect(isNoOpItemChange(entry, 'undo')).toBeNull()
    expect(() => editedValue(entry, { kind: 'text', text: 'x' })).toThrow('wizard')
    expect(() => editedValue(item(), { kind: 'fact', value: 'x' })).toThrow()
  })

  it('edited values: summary text keeps summaryOf; a fact takes the given fields', () => {
    expect(editedValue(item(), { kind: 'text', text: 'Edited.' })).toEqual({ summary: 'Edited.', summaryOf: 'n' })
    const add = item({ kind: 'stateAdd', target: { kind: 'fact', factId: 'f1' }, before: null, after: FACT })
    expect(editedValue(add, { kind: 'fact', value: 'the harbour', factKind: 'condition', about: null })).toEqual({ ...FACT, value: 'the harbour', kind: 'condition' })
  })

  it('pendingOpFor: expectBefore is after; expectAfter is before for Undo and the new value for Edit', () => {
    expect(pendingOpFor(item({ rev: 2 }), 'undo', AT)).toEqual({
      op: 'undo',
      rev: 2,
      target: { kind: 'scene', sceneId: 's1' },
      expectBefore: { summary: 'New.', summaryOf: 'n' },
      expectAfter: { summary: 'Old.', summaryOf: 'o' },
      requested: null,
      trashId: null,
      at: AT
    })
    const edit = pendingOpFor(item(), 'edit', AT, { edit: { kind: 'text', text: 'E.' } })
    expect(edit).toMatchObject({ op: 'edit', expectAfter: { summary: 'E.', summaryOf: 'n' }, requested: { kind: 'text', text: 'E.' }, trashId: null })
    const entry = item({ kind: 'entry', target: { kind: 'entry', entryId: 'oskar' }, before: null, after: { name: 'Oskar', kind: 'character', text: 'x', hash: 'he' } })
    expect(pendingOpFor(entry, 'undo', AT, { trashId: 't-1' })).toMatchObject({ expectAfter: null, trashId: 't-1' })
    expect(() => pendingOpFor(entry, 'undo', AT)).toThrow('trash id')
    expect(() => pendingOpFor(item(), 'edit', AT)).toThrow('new value')
  })
})

describe('settling a pending op (11.5 tables)', () => {
  it('summary, chapter summary and facts: every row', () => {
    const p = { expectBefore: { summary: 'New.', summaryOf: 'n' }, expectAfter: { summary: 'Old.', summaryOf: 'o' } }
    expect(settlePendingOp(p, { summary: 'New.', summaryOf: 'n' })).toEqual({ settle: 'notRun' })
    expect(settlePendingOp(p, { summary: 'Old.', summaryOf: 'o' })).toEqual({ settle: 'displayOnly', note: GUIDED_SETTLE_DISPLAY_NOTE })
    expect(settlePendingOp(p, { summary: 'Third.', summaryOf: 'o' })).toEqual({ settle: 'changedOutside', reason: GUIDED_SETTLE_CHANGED_REASON })
    // A fact Undo of stateAdd: absent (null) is expectAfter.
    const add = { expectBefore: FACT, expectAfter: null }
    expect(settlePendingOp(add, FACT)).toEqual({ settle: 'notRun' })
    expect(settlePendingOp(add, null)).toMatchObject({ settle: 'displayOnly' })
    expect(settlePendingOp(add, undefined)).toMatchObject({ settle: 'displayOnly' })
    expect(settlePendingOp(add, { ...FACT, value: 'elsewhere' })).toMatchObject({ settle: 'changedOutside' })
    // stateEnd Undo.
    const end = { expectBefore: { until: 's1' }, expectAfter: { until: null } }
    expect(settlePendingOp(end, { until: 's1' })).toEqual({ settle: 'notRun' })
    expect(settlePendingOp(end, { until: null })).toMatchObject({ settle: 'displayOnly' })
    expect(settlePendingOp(end, { until: 's7' })).toMatchObject({ settle: 'changedOutside' })
    // A fact that is gone while an Edit was pending is a third value.
    expect(settlePendingOp({ expectBefore: FACT, expectAfter: { ...FACT, value: 'x' } }, null)).toMatchObject({ settle: 'changedOutside' })
  })

  it('compares values deeply, ignoring undefined keys', () => {
    expect(sameValue({ a: 1, b: undefined }, { a: 1 })).toBe(true)
    expect(sameValue(null, undefined)).toBe(true)
    expect(sameValue([1, { x: 2 }], [1, { x: 2 }])).toBe(true)
    expect(sameValue([1, 2], [2, 1])).toBe(false)
  })

  it('the entry Undo proof: every row of the table', () => {
    const H = 'hash-after'
    // Before the manifest: the entry is there, no manifest.
    expect(settleEntryUndo({ op: null, entryHash: H }, H, 'Oskar')).toEqual({ settle: 'notRun' })
    // Manifest moving, entry still there, nothing in the trash folder.
    expect(settleEntryUndo({ op: { status: 'moving', copyHash: null }, entryHash: H }, H, 'Oskar')).toEqual({ settle: 'removeManifest' })
    // After the move, before the final manifest.
    expect(settleEntryUndo({ op: { status: 'moving', copyHash: H }, entryHash: null }, H, 'Oskar')).toEqual({ settle: 'finalize' })
    // After the final manifest.
    expect(settleEntryUndo({ op: { status: 'final', copyHash: H }, entryHash: null }, H, 'Oskar')).toEqual({ settle: 'ran' })
    // Restored from the trash outside guided writing.
    expect(settleEntryUndo({ op: { status: 'final', copyHash: null }, entryHash: H }, H, 'Oskar')).toEqual({ settle: 'restored' })
  })

  it('the entry Undo proof: anything else is changed outside, never a completed Undo', () => {
    const H = 'hash-after'
    const outside = { settle: 'changedOutside', reason: "Oskar's entry was changed or deleted outside guided writing; nothing was undone" }
    const cases = [
      { op: { status: 'final' as const, copyHash: null }, entryHash: null }, // manifest without the copy, no entry
      { op: null, entryHash: null }, // absent with no manifest (an outside delete)
      { op: null, entryHash: 'other' }, // edited outside
      { op: { status: 'final' as const, copyHash: 'other' }, entryHash: null }, // the trash copy edited
      { op: { status: 'moving' as const, copyHash: 'other' }, entryHash: null },
      { op: { status: 'moving' as const, copyHash: null }, entryHash: null }, // moving, nothing anywhere
      { op: { status: 'moving' as const, copyHash: null }, entryHash: 'other' },
      { op: { status: 'final' as const, copyHash: H }, entryHash: H }, // both places
      { op: { status: 'moving' as const, copyHash: H }, entryHash: H }
    ]
    for (const c of cases) expect(settleEntryUndo(c, H, 'Oskar'), JSON.stringify(c)).toEqual(outside)
  })
})

// ---------------------------------------------------------------------------------------------

describe('parsers (never throw; damaged gives the reason)', () => {
  const index = (): GuidedSceneIndex => ({
    ...newSceneIndex('s1', 'review', AT),
    rev: 4,
    rounds: [{ id: R1, at: AT, submitted: true }],
    plans: [{ id: P1, at: AT, from: 'ai' }],
    activePlan: P1,
    planSaved: { planId: P1, beats: '1. x', pov: 'mara', present: [], targetWords: 1500 },
    versions: [version(V1), version(V2, { from: 'edit', parent: V1, planId: null })],
    activeVersion: V2,
    fileBase: ''
  })

  it('reads an index and keeps unknown keys (S4 check)', () => {
    const i = { ...index(), check: { at: AT } }
    const r = parseSceneIndex(serializeSceneJson(i), 's1')
    expect(r).toEqual({ index: i })
    expect(parseSceneIndex(String.fromCharCode(0xfeff) + serializeSceneJson(i))).toEqual({ index: i })
  })

  it('reports a damaged, newer or oversized index', () => {
    const bad = (text: string): string => {
      const r = parseSceneIndex(text, 's1')
      if (!('damaged' in r)) throw new Error(`not damaged: ${text.slice(0, 80)}`)
      return r.damaged
    }
    expect(bad('{ nope')).toBe('The scene index is not valid JSON.')
    expect(bad('[]')).toBe('The scene index is not a JSON object.')
    expect(bad(JSON.stringify({ ...index(), format: GUIDED_SCENE_FORMAT + 1 }))).toBe(GUIDED_SCENE_NEWER_MESSAGE)
    expect(bad(JSON.stringify({ ...index(), format: 0 }))).toContain('format')
    expect(bad(JSON.stringify({ ...index(), rev: -1 }))).toContain('rev')
    expect(bad(JSON.stringify({ ...index(), sceneId: 's2' }))).toContain('another scene')
    expect(bad(JSON.stringify({ ...index(), step: 'reopened' }))).toContain('step')
    expect(bad(JSON.stringify({ ...index(), activeVersion: 'v-9999999999' }))).toContain('activeVersion')
    expect(bad(JSON.stringify({ ...index(), versions: [version('../../x')] }))).toContain('version')
    expect(bad(JSON.stringify({ ...index(), rounds: [{ id: 'r-../../../x', at: AT, submitted: false }] }))).toContain('round')
    expect(bad(JSON.stringify({ ...index(), approving: { approvalId: 'b-0000000001', versionId: V1, textHash: 'h', baseHash: '', at: AT } }))).toContain('approving')
    // Size: exactly at the limit reads; one byte more is damaged.
    const base = JSON.stringify({ ...index(), pad: '' })
    const room = GUIDED_SCENE_LIMITS.indexBytes - utf8Length(base)
    const atLimit = JSON.stringify({ ...index(), pad: 'x'.repeat(room) })
    expect(utf8Length(atLimit)).toBe(GUIDED_SCENE_LIMITS.indexBytes)
    expect('index' in parseSceneIndex(atLimit)).toBe(true)
    const over = JSON.stringify({ ...index(), pad: 'x'.repeat(room + 1) })
    expect(bad(over)).toContain('larger than 256 KB')
  })

  const round = (): GuidedRound => ({
    id: R1,
    at: AT,
    jobId: 'j1',
    modelId: 'm',
    recap: 'Here is what I plan.',
    questions: [
      { question: 'Who?', suggestions: ['Mara', 'Oskar'] },
      { question: 'Where?', suggestions: ['Ferry', 'Dock'] }
    ],
    answers: [{ kind: 'text', text: 'Mara' }, { kind: 'youDecide' }],
    extra: '',
    submittedAt: AT,
    basis: [{ kind: 'facts', hash: 'h' }],
    warnings: []
  })

  it('reads rounds and refuses bad ones', () => {
    expect(parseRound(serializeSceneJson(round()), R1)).toEqual({ round: round() })
    expect(parseRound(serializeSceneJson({ ...round(), answers: null, submittedAt: null }))).toHaveProperty('round')
    expect(parseRound(serializeSceneJson(round()), R2)).toHaveProperty('damaged')
    expect(parseRound(serializeSceneJson({ ...round(), answers: [{ kind: 'blank' }] }))).toHaveProperty('damaged') // wrong count
    expect(parseRound(serializeSceneJson({ ...round(), submittedAt: null }))).toHaveProperty('damaged')
    expect(parseRound(serializeSceneJson({ ...round(), answers: [{ kind: 'text' }, { kind: 'blank' }] }))).toHaveProperty('damaged')
    expect(parseRound(serializeSceneJson({ ...round(), basis: [{ kind: 'entry', hash: 'h' }] }))).toHaveProperty('damaged')
    expect(parseRound('')).toHaveProperty('damaged')
  })

  const planFile = (): GuidedScenePlanFile => ({ id: P1, at: AT, from: 'ai', jobId: 'j', modelId: 'm', roundIds: [R1], note: '', plan: PLAN, basis: [], warnings: [] })

  it('reads plan files and refuses bad ones', () => {
    expect(parseScenePlanFile(serializeSceneJson(planFile()), P1)).toEqual({ plan: planFile() })
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), from: 'outline', jobId: null, modelId: null, roundIds: [] }))).toHaveProperty('plan')
    // Shape only: a plan made from an S2 outline with ten beat lines, no beats, or a small Editor target still reads.
    const s2 = beatsToPlan(Array.from({ length: 10 }, (_, i) => `Line ${i + 1}`).join('\n'))
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), from: 'outline', plan: { ...PLAN, ...s2, targetWords: 200 } }))).toHaveProperty('plan')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), from: 'outline', plan: { ...PLAN, ...beatsToPlan('') } }))).toHaveProperty('plan')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), plan: { ...PLAN, targetWords: -5 } }))).toHaveProperty('damaged')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), plan: { ...PLAN, beats: [1, 2] } }))).toHaveProperty('damaged')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), plan: { ...PLAN, pov: 3 } }))).toHaveProperty('damaged')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), roundIds: ['nope'] }))).toHaveProperty('damaged')
    expect(parseScenePlanFile(serializeSceneJson({ ...planFile(), from: 'model' }))).toHaveProperty('damaged')
  })

  const change = (): GuidedTrackedChange => ({
    id: X1,
    at: AT,
    jobId: 'j',
    modelId: 'm',
    kind: 'whole',
    baseVersionId: V1,
    baseTextHash: 'h',
    note: 'Shorter.',
    edits: [{ paragraph: 0, from: 0, to: 4, newText: 'One' }],
    warnings: []
  })

  it('reads tracked changes and refuses bad ones', () => {
    expect(parseTrackedChange(serializeSceneJson(change()), X1)).toEqual({ change: change() })
    expect(parseTrackedChange(serializeSceneJson({ ...change(), kind: 'part', edits: [] }))).toHaveProperty('damaged')
    expect(parseTrackedChange(serializeSceneJson({ ...change(), kind: 'fix' }))).toHaveProperty('damaged')
    expect(parseTrackedChange(serializeSceneJson({ ...change(), edits: [{ paragraph: 0, from: 5, to: 4, newText: '' }] }))).toHaveProperty('damaged')
    expect(parseTrackedChange(serializeSceneJson({ ...change(), baseVersionId: 'v1' }))).toHaveProperty('damaged')
  })

  const record = (): GuidedContinuityRecord => ({
    ...newContinuityRecord(A1, V1, 'fh'),
    rev: 3,
    status: 'partial',
    steps: { summary: 'done', entries: 'failed', state: 'recorded', chapter: 'todo' },
    items: [
      item({ pending: pendingOpFor(item(), 'undo', AT) }),
      item({ id: 'k-0000000002', kind: 'entry', target: { kind: 'entry', entryId: null }, status: 'planned', before: null, after: { name: 'Oskar', kind: 'character', text: 't', hash: '' } })
    ],
    notes: ['Already in the story bible: Mara'],
    failures: [{ step: 'entries', error: 'Bad JSON.', raw: '{' }],
    runId: null,
    replies: { entries: R2 }
  })

  it('reads a continuity record and keeps unknown keys', () => {
    const r = { ...record(), future: 1 }
    expect(parseContinuity(serializeSceneJson(r), A1)).toEqual({ record: r })
    const { replies: _r, ...noReplies } = record()
    expect(parseContinuity(serializeSceneJson(noReplies))).toHaveProperty('record')
  })

  it('reports a damaged, newer, foreign or oversized record (damaged is never a stored status)', () => {
    expect(parseContinuity(serializeSceneJson(record()), A2)).toEqual({ damaged: 'The continuity record is for another approval.' })
    // S4 (12.1): format 2 is read now; 3 is newer.
    expect(parseContinuity(serializeSceneJson({ ...record(), format: 3 }))).toEqual({ damaged: GUIDED_SCENE_NEWER_MESSAGE })
    expect(parseContinuity(serializeSceneJson({ ...record(), status: 'damaged' }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...record(), steps: { summary: 'done' } }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...record(), items: [item({ id: 'k-1' })] }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...record(), items: [item({ status: 'gone' as never })] }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...record(), replies: { entries: '../x' } }))).toHaveProperty('damaged')
    expect(parseContinuity('not json')).toHaveProperty('damaged')
    // 4 MB: at the limit reads, over it is damaged.
    const base = JSON.stringify({ ...record(), pad: '' })
    const room = GUIDED_SCENE_LIMITS.continuityBytes - utf8Length(base)
    expect('record' in parseContinuity(JSON.stringify({ ...record(), pad: 'x'.repeat(room) }))).toBe(true)
    expect(parseContinuity(JSON.stringify({ ...record(), pad: 'x'.repeat(room + 1) }))).toHaveProperty('damaged')
  })
})

// ---------------------------------------------------------------------------------------------

describe('the file OutlineExpect (novel.ts, novelOutline.ts)', () => {
  const o: NovelOutline = { format: 1, chapters: [chapter('c1', [scene('s1')])] }
  it('checkOutlineExpect validates its shape and leaves the hash to the store', () => {
    expect(() => checkOutlineExpect(o, [{ file: 'manuscript/s1.md', hash: 'abc' }])).not.toThrow()
    expect(() => checkOutlineExpect(o, [{ file: 'manuscript/../x.md', hash: 'abc' }])).toThrow('is not a scene file')
    expect(() => checkOutlineExpect(o, [{ file: 'bible/x.md', hash: 'abc' }])).toThrow('is not a scene file')
    expect(() => checkOutlineExpect(o, [{ file: 'manuscript/s1.md' } as never])).toThrow('needs the hash')
    // Mixed with a field expectation, the field is still checked.
    expect(() => checkOutlineExpect(o, [{ file: 'manuscript/s1.md', hash: 'x' }, { scene: 's1', field: 'beats', value: 'Other.' }])).toThrow()
  })
})

// ---------------------------------------------------------------------------------------------
// S4 (section 12)
// ---------------------------------------------------------------------------------------------

describe('S4 formats and files (12.1)', () => {
  const APPROVAL = { id: A1, versionId: V1, textHash: 'h', fileHash: 'f', at: AT }
  const intent = (over: Partial<GuidedApproving> = {}): GuidedApproving => ({ approvalId: A2, versionId: V2, textHash: 'h2', baseHash: 'b', at: AT, ...over })

  it('reads format 2, refuses 3, and still writes new files as format 1', () => {
    expect(GUIDED_SCENE_FORMAT).toBe(2)
    expect(GUIDED_SCENE_BASE_FORMAT).toBe(1)
    expect(newSceneIndex('s1', 'questions', AT).format).toBe(1)
    expect(newContinuityRecord(A1, V1, 'f').format).toBe(1)
  })

  it('indexFormatFor: 2 only with an S4-only field, 1 again once it is gone', () => {
    const base = ix({ step: 'approved', approved: APPROVAL })
    expect(indexFormatFor(base)).toBe(1)
    // S3's own intent and a check alone stay format 1.
    expect(indexFormatFor({ ...base, approving: intent() })).toBe(1)
    expect(indexFormatFor(ix({ ...base, check: null }))).toBe(1)
    expect(indexFormatFor({ ...base, approving: intent({ record: { choiceId: '0123456789abcdef', at: AT } }) })).toBe(2)
    expect(indexFormatFor({ ...base, approving: intent({ previous: A1 }) })).toBe(2)
    expect(indexFormatFor({ ...base, approving: intent({ kind: 'update' }) })).toBe(2)
    expect(indexFormatFor(ix({ ...base, approved: null, step: 'review', reopened: { approval: APPROVAL, at: AT } }))).toBe(2)
    expect(indexFormatFor({ ...base, earlier: [] })).toBe(1)
    expect(indexFormatFor({ ...base, earlier: [{ ...APPROVAL, supersededBy: A2, snapshot: true }] })).toBe(2)
    expect(indexFormatFor({ ...base, reopened: null, approving: null })).toBe(1)
  })

  it('recordFormatFor: 2 for a rerun record only', () => {
    expect(recordFormatFor({})).toBe(1)
    expect(recordFormatFor({ mode: 'first' })).toBe(1)
    expect(recordFormatFor({ mode: 'rerun' })).toBe(2)
  })

  it('names snapshots by the two approval ids and tells published, provisional and leftover apart', () => {
    expect(snapshotName(A1, A2)).toBe(`${A1}--${A2}.json`)
    expect(() => snapshotName('../x', A2)).toThrow()
    expect(() => snapshotName(A1, 'k-0000000001')).toThrow()
    expect(parseSnapshotName(`${A1}--${A2}.json`)).toEqual({ oldId: A1, newId: A2 })
    expect(parseSnapshotName('a-1--a-2.json')).toBeNull()
    const A3 = 'a-0000000003'
    const index = { approving: intent({ approvalId: A3, previous: A2 }), earlier: [{ ...APPROVAL, supersededBy: A2, snapshot: true }] }
    expect(snapshotRole(snapshotName(A1, A2), index)).toBe('published')
    expect(snapshotRole(snapshotName(A2, A3), index)).toBe('provisional')
    expect(snapshotRole(snapshotName(A1, A3), index)).toBe('leftover')
    // An earlier entry without a snapshot does not publish a file of that name.
    expect(snapshotRole(snapshotName(A1, A2), { approving: null, earlier: [{ ...APPROVAL, supersededBy: A2, snapshot: false }] })).toBe('leftover')
    expect(snapshotRole('other.json', index)).toBe('leftover')
  })

  it('the trash pattern takes continuity-old snapshots and training.json', () => {
    expect(GUIDED_TRASH_PATH.test(`.rulz/guided/scenes/s-1/continuity-old/${A1}--${A2}.json`)).toBe(true)
    expect(GUIDED_TRASH_PATH.test('.rulz/guided/scenes/s-1/training.json')).toBe(true)
    expect(GUIDED_TRASH_PATH.test('.rulz/guided/scenes/s-1/continuity-old/../index.json')).toBe(false)
    expect(GUIDED_TRASH_PATH.test(`.rulz/guided/scenes/s-1/continuity-old/${A1}.json`)).toBe(false)
  })

  it('parses the S4 index fields and refuses bad ones', () => {
    const ok = ix({ step: 'review', versions: [version(V1)], activeVersion: V1, reopened: { approval: APPROVAL, at: AT }, earlier: [{ ...APPROVAL, supersededBy: A2, snapshot: true }], format: 2 })
    expect(parseSceneIndex(serializeSceneJson(ok), 's1')).toEqual({ index: ok })
    const withIntent = ix({ format: 2, approving: intent({ kind: 'update', previous: A1, record: { choiceId: '0123456789abcdef', at: AT } }) })
    expect(parseSceneIndex(serializeSceneJson(withIntent))).toEqual({ index: withIntent })
    const bad = (over: Record<string, unknown>): unknown => parseSceneIndex(serializeSceneJson({ ...ok, ...over }))
    expect(bad({ reopened: { approval: { id: 'x' }, at: AT } })).toHaveProperty('damaged')
    expect(bad({ step: 'approved' })).toHaveProperty('damaged') // reopened is only ever at review (or drafting)
    expect(bad({ step: 'drafting' })).toHaveProperty('index') // Write it again on a reopened scene
    expect(bad({ approved: APPROVAL })).toHaveProperty('damaged')
    expect(bad({ earlier: [{ ...APPROVAL, supersededBy: 'nope', snapshot: true }] })).toHaveProperty('damaged')
    expect(bad({ earlier: [{ ...APPROVAL, supersededBy: A2 }] })).toHaveProperty('damaged')
    expect(bad({ approving: intent({ kind: 'redo' as never }) })).toHaveProperty('damaged')
    expect(bad({ approving: intent({ previous: '../a' }) })).toHaveProperty('damaged')
    expect(bad({ approving: intent({ record: { choiceId: 'XYZ', at: AT } }) })).toHaveProperty('damaged')
    expect(bad({ format: 3 })).toEqual({ damaged: GUIDED_SCENE_NEWER_MESSAGE })
  })

  it('a check that is not a GuidedCheck is kept and read as no check', () => {
    const check: GuidedCheck = {
      id: 'c-0000000001',
      versionId: V1,
      textHash: 'h',
      at: AT,
      modelId: 'm',
      findings: [{ type: 'continuity', quote: 'q', problem: 'p', conflictsWith: 'c', suggestion: 's', key: 'k1' }],
      warnings: []
    }
    expect(sceneCheckOf(ix({ check }))).toEqual(check)
    const odd = ix({ check: { kept: true } as never })
    expect(parseSceneIndex(serializeSceneJson(odd))).toEqual({ index: odd })
    expect(sceneCheckOf(odd)).toBeNull()
    expect(sceneCheckOf(null)).toBeNull()
  })

  it('parses rerun records, carried items and superseded records', () => {
    const rec: GuidedContinuityRecord = {
      ...newContinuityRecord(A2, V2, 'f2'),
      format: 2,
      mode: 'rerun',
      previous: { approvalId: A1 },
      items: [
        item({ carriedFrom: A1 }),
        item({ id: 'k-0000000002', status: 'replaced', replacedFrom: 'edited', carriedFrom: A1 }),
        item({ id: 'k-0000000003', kind: 'stateEdit', target: { kind: 'fact', factId: 'f1' }, before: FACT, after: { ...FACT, value: 'x' }, replaces: 'k-0000000002' })
      ]
    }
    expect(parseContinuity(serializeSceneJson(rec), A2)).toEqual({ record: rec })
    expect(parseContinuity(serializeSceneJson({ ...rec, mode: 'third' }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...rec, previous: { approvalId: 'x' } }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...rec, items: [item({ replacedFrom: 'undone' as never })] }))).toHaveProperty('damaged')
    expect(parseContinuity(serializeSceneJson({ ...rec, items: [item({ carriedFrom: 'k-0000000001' })] }))).toHaveProperty('damaged')
    const old = { ...newContinuityRecord(A1, V1, 'f'), supersededBy: A2, supersededAt: AT, sourceRev: 4 }
    expect(parseSupersededRecord(serializeSceneJson(old), A1, A2)).toEqual({ record: old })
    expect(parseSupersededRecord(serializeSceneJson(old), A1, 'a-0000000009')).toHaveProperty('damaged')
    expect(parseSupersededRecord(serializeSceneJson({ ...old, sourceRev: -1 }))).toHaveProperty('damaged')
    expect(parseSupersededRecord(serializeSceneJson(old), A2)).toEqual({ damaged: 'The continuity record is for another approval.' })
  })
})

describe('S4 state machine rows (12.2)', () => {
  const APPROVAL = { id: A1, versionId: V1, textHash: 'h', fileHash: 'f', at: AT }
  const approved = ix({ step: 'approved', versions: [version(V1)], activeVersion: V1, approved: APPROVAL })
  const reopened = ix({ step: 'review', versions: [version(V1)], activeVersion: V1, approved: null, reopened: { approval: APPROVAL, at: AT } })
  const s4intent = { approvalId: A2, versionId: V1, textHash: 'h', baseHash: 'b', at: AT, previous: A1 }

  it('approved: Reopen; Update continuity only when the file changed and has words', () => {
    expect(allowed(facts(approved, { continuity: 'saved' }))).toContain('reopen')
    expect(allowed(facts(approved, { continuity: 'saved' }))).not.toContain('updateContinuity')
    expect(allowed(facts(approved, { continuity: 'blocked', fileChanged: true, fileWords: 40 }))).toContain('updateContinuity')
    expect(checkSceneAction(facts(approved, { continuity: 'saved', fileChanged: true, fileWords: 0 }), 'updateContinuity', false)).toEqual({
      ok: false,
      reason: 'stale',
      message: GUIDED_UPDATE_EMPTY_MESSAGE
    })
    expect(checkSceneAction(facts(approved, { continuity: 'running' }), 'reopen', false)).toEqual({ ok: false, reason: 'busy', message: GUIDED_SCENE_BUSY_MESSAGE })
    expect(checkSceneAction(facts(approved, { continuity: 'running', fileChanged: true, fileWords: 9 }), 'updateContinuity', false)).toMatchObject({ reason: 'busy' })
    expect(checkSceneAction(facts(approved, { continuity: 'saved', fileChanged: true, fileWords: 9, journal: true }), 'updateContinuity', false)).toMatchObject({
      reason: 'conflict',
      cause: 'journal'
    })
    expect(checkSceneAction(facts(approved, { continuity: 'saved', fileChanged: true, fileWords: 9, carryRefused: guidedCarryTooLongMessage(700) }), 'updateContinuity', false)).toEqual({
      ok: false,
      reason: 'conflict',
      cause: 'size',
      message: guidedCarryTooLongMessage(700)
    })
    // A live job refuses the new actions like every other.
    expect(checkSceneAction(facts(approved, { continuity: 'saved' }), 'reopen', true)).toMatchObject({ reason: 'busy' })
  })

  it('reopened: Review, Cancel reopen, Check, Undo and Edit on the old record; no continuity runs and no Back to plan', () => {
    const f = facts(reopened, { continuity: 'saved' })
    const list = allowed(f)
    for (const a of ['approve', 'askForChanges', 'saveVersion', 'selectVersion', 'cancelReopen', 'check', 'undoItem', 'editItem'] as const) expect(list, a).toContain(a)
    for (const a of ['backToPlan', 'reopen', 'updateContinuity', 'retryContinuity', 'stopContinuity'] as const) expect(list, a).not.toContain(a)
    // Write it again stays (the scene drafts and comes back to review, still reopened).
    expect(allowed(facts({ ...reopened, planSaved: { planId: P1, beats: '1. x', pov: null, present: [], targetWords: null } }))).toContain('writeAgain')
    expect(checkSceneAction(f, 'retryContinuity', false)).toEqual({ ok: false, reason: 'stale', message: GUIDED_REOPENED_MESSAGE })
    expect(checkSceneAction(f, 'stopContinuity', false)).toEqual({ ok: false, reason: 'stale', message: GUIDED_REOPENED_MESSAGE })
    expect(checkSceneAction(facts(reopened, { continuity: 'running' }), 'undoItem', false)).toMatchObject({ reason: 'busy' })
    // Approve of a reopened scene over the size limit.
    expect(checkSceneAction(facts(reopened, { continuity: 'saved', carryRefused: 'too long' }), 'approve', false)).toEqual({ ok: false, reason: 'conflict', cause: 'size', message: 'too long' })
    // The record belongs to the reopened approval.
    expect(recordApprovalId(reopened)).toBe(A1)
    expect(continuityStatusOf(reopened, { ...newContinuityRecord(A1, V1, 'f'), status: 'saved' })).toBe('saved')
    expect(continuityStatusOf(reopened, newContinuityRecord(A2, V1, 'f'))).toBe('damaged')
    // A plain review has no Cancel reopen and no Undo.
    const review = ix({ step: 'review', versions: [version(V1)], activeVersion: V1 })
    expect(allowed(facts(review))).not.toContain('cancelReopen')
    expect(allowed(facts(review, { continuity: 'saved' }))).not.toContain('undoItem')
  })

  it('an approval being saved refuses Undo, Edit, Cancel reopen, Reopen and Update continuity with busy', () => {
    for (const a of ['undoItem', 'editItem', 'cancelReopen'] as const) {
      expect(checkSceneAction(facts({ ...reopened, approving: s4intent }, { continuity: 'saved' }), a, false), a).toEqual({ ok: false, reason: 'busy', message: GUIDED_APPROVING_MESSAGE })
    }
    for (const a of ['undoItem', 'editItem', 'reopen', 'updateContinuity'] as const) {
      expect(checkSceneAction(facts({ ...approved, approving: { ...s4intent, kind: 'update' } }, { continuity: 'saved', fileChanged: true, fileWords: 5 }), a, false), a).toMatchObject({
        reason: 'busy',
        message: GUIDED_APPROVING_MESSAGE
      })
    }
  })

  it('Fix and Dismiss need a check; Check needs an active version', () => {
    const check: GuidedCheck = { id: 'c-0000000001', versionId: V1, textHash: 'h', at: AT, modelId: 'm', findings: [], warnings: [] }
    const review = ix({ step: 'review', versions: [version(V1)], activeVersion: V1 })
    expect(allowed(facts(review))).not.toContain('fix')
    expect(allowed(facts(review))).not.toContain('dismiss')
    expect(allowed(facts({ ...review, check }))).toEqual(expect.arrayContaining(['check', 'fix', 'dismiss']))
    expect(allowed(facts(ix({ step: 'review' })))).not.toContain('check')
  })

  it('sceneActionFacts fills fileChanged and journal from the view', () => {
    const view: GuidedSceneView = {
      folder: 'F',
      sceneId: 's1',
      chapterId: 'c1',
      index: approved,
      damaged: null,
      rounds: [],
      plan: null,
      change: null,
      continuity: { ...newContinuityRecord(A1, V1, 'f'), status: 'saved' },
      damagedParts: [],
      staleBasis: [],
      file: { hash: 'other', words: 12, journal: false },
      job: null
    }
    expect(sceneActions(view, null)).toEqual(['undoItem', 'editItem', 'reopen', 'updateContinuity'])
    expect(sceneActions({ ...view, file: { hash: 'f', words: 12, journal: false } }, null)).not.toContain('updateContinuity')
    // Unsaved Editor edits keep the button; main answers with the journal conflict.
    expect(sceneActions({ ...view, file: { hash: 'other', words: 12, journal: true } }, null)).toContain('updateContinuity')
  })
})

describe('S4 continuity runs again (12.4, 12.5)', () => {
  const live = (id: string, over: Partial<GuidedContinuityItem> = {}): GuidedContinuityItem => item({ id, ...over })
  const fact = (id: string, over: Partial<StateFact> = {}): StateFact => ({ ...FACT, id, ...over })
  const stateAdd = (id: string, f: StateFact, over: Partial<GuidedContinuityItem> = {}): GuidedContinuityItem =>
    item({ id, kind: 'stateAdd', target: { kind: 'fact', factId: f.id }, before: null, after: f, ...over })

  it('restoreReplaced goes back to the recorded status', () => {
    expect(restoreReplaced({ replacedFrom: 'edited' })).toBe('edited')
    expect(restoreReplaced({ replacedFrom: 'saved' })).toBe('saved')
    expect(restoreReplaced({})).toBe('saved')
  })

  it('carryItems: saved, edited and replaced items, same ids, carriedFrom kept from the first record, pending null', () => {
    const items = [
      live('k-0000000001', { pending: pendingOpFor(item(), 'undo', AT) }),
      live('k-0000000002', { status: 'edited', carriedFrom: 'a-0000000009' }),
      live('k-0000000003', { status: 'replaced', replacedFrom: 'saved' }),
      live('k-0000000004', { status: 'undone' }),
      live('k-0000000005', { status: 'skipped' }),
      live('k-0000000006', { status: 'planned' }),
      live('k-0000000007', { status: 'notSaved' }),
      live('k-0000000008', { status: 'abandoned' })
    ]
    const out = carryItems({ approvalId: A1, items })
    expect(out.map((i) => i.id)).toEqual(['k-0000000001', 'k-0000000002', 'k-0000000003'])
    expect(out.map((i) => i.carriedFrom)).toEqual([A1, 'a-0000000009', A1])
    expect(out.every((i) => i.pending === null)).toBe(true)
  })

  it('carryPlan refuses over 600 live items or 2.5 MB of live items, never dropping a live item', () => {
    const many = Array.from({ length: 601 }, (_, n) => live(`k-${String(n).padStart(10, '0')}`))
    const p = carryPlan({ approvalId: A1, items: many })
    expect(p.refused).toBe(guidedCarryTooLongMessage(601))
    expect(p.items).toHaveLength(601)
    expect(carryPlan({ approvalId: A1, items: many.slice(0, 600) }).refused).toBeNull()
    const big = 'x'.repeat(700_000)
    const heavy = [0, 1, 2, 3].map((n) => live(`k-000000000${n}`, { after: { summary: big, summaryOf: '' } }))
    expect(carryPlan({ approvalId: A1, items: heavy }).refused).toContain('(4 items)')
    expect(guidedCarryTooLongMessage(1200)).toBe(
      "This scene's continuity list is too long to run again (1,200 items). Undo items you no longer need in the continuity panel, then try again."
    )
  })

  it('carryPlan trims replaced items oldest first past 2.5 MB and unlinks them', () => {
    const big = 'x'.repeat(900_000)
    const items = [
      live('k-0000000001', { status: 'replaced', savedAt: '2026-12-01T00:00:00.000Z', after: { summary: big, summaryOf: '' } }),
      live('k-0000000002', { status: 'replaced', savedAt: '2026-12-02T00:00:00.000Z', after: { summary: big, summaryOf: '' } }),
      live('k-0000000003', { status: 'replaced', savedAt: '2026-12-03T00:00:00.000Z', after: { summary: big, summaryOf: '' } }),
      live('k-0000000004', { replaces: 'k-0000000001' }),
      live('k-0000000005', { replaces: 'k-0000000002' }),
      live('k-0000000006', { replaces: 'k-0000000003' })
    ]
    const p = carryPlan({ approvalId: A1, items })
    expect(p.refused).toBeNull()
    expect(p.dropped).toBe(1)
    expect(p.note).toBe(guidedOlderValuesNote(1))
    expect(p.items.map((i) => i.id)).toEqual(['k-0000000002', 'k-0000000003', 'k-0000000004', 'k-0000000005', 'k-0000000006'])
    expect(p.items.find((i) => i.id === 'k-0000000004')?.replaces).toBeNull()
    expect(p.carriedBytes).toBeLessThanOrEqual(GUIDED_SCENE_LIMITS.carryBytes)
    expect(guidedOlderValuesNote(3)).toBe('Older values of 3 items are no longer listed.')
  })

  it('rerunStateFacts shows the facts as if the earlier run had not happened', () => {
    const added = fact('f1')
    const ended = fact('f2', { until: 's1' })
    const other = fact('f3')
    const carried = [
      stateAdd('k-0000000001', added),
      item({ id: 'k-0000000002', kind: 'stateEnd', target: { kind: 'fact', factId: 'f2' }, before: { ...ended, until: null }, after: ended }),
      // An undone stateAdd is not live: its fact (if still there) stays listed.
      stateAdd('k-0000000003', other, { status: 'undone' })
    ]
    expect(rerunStateFacts([added, ended, other], carried)).toEqual([{ ...ended, until: null }, other])
  })

  it('matchRerunState pairs by entity + kind + about, equal values first, folding case and spaces', () => {
    const a = fact('f1', { value: 'The lighthouse' })
    const b = fact('f2', { value: 'the ferry' })
    const carried = [
      stateAdd('k-0000000001', a),
      stateAdd('k-0000000002', b),
      item({ id: 'k-0000000003', kind: 'stateEnd', target: { kind: 'fact', factId: 'f9' }, before: null, after: null })
    ]
    const { matches, kept } = matchRerunState(carried, [
      { op: 'add', entity: 'mara', kind: 'location', value: '  the FERRY ', about: null },
      { op: 'add', entity: 'mara', kind: 'location', value: 'the dock', about: null },
      { op: 'add', entity: 'oskar', kind: 'location', value: 'home', about: null },
      { op: 'end', factId: 'f9', reason: '' },
      { op: 'end', factId: 'f7', reason: '' }
    ])
    expect(matches[0]).toEqual({ index: 0, kind: 'same', itemId: 'k-0000000002' })
    expect(matches[1]).toMatchObject({ index: 1, kind: 'edit', itemId: 'k-0000000001', factId: 'f1', before: a, after: { ...a, value: 'the dock' } })
    expect(matches[2]).toEqual({ index: 2, kind: 'add' })
    expect(matches[3]).toEqual({ index: 3, kind: 'endSame', itemId: 'k-0000000003' })
    expect(matches[4]).toEqual({ index: 4, kind: 'end' })
    expect(kept).toEqual([])
    // A carried fact with no proposal is kept.
    expect(matchRerunState(carried, []).kept).toEqual(['k-0000000001', 'k-0000000002', 'k-0000000003'])
  })

  it('rerunChapterNeeded: every scene approved and unchanged, and the last scene or a chapter summary already there', () => {
    expect(rerunChapterNeeded({ allApprovedUnchanged: true, isLastScene: true, chapterHasSummary: false })).toBe(true)
    expect(rerunChapterNeeded({ allApprovedUnchanged: true, isLastScene: false, chapterHasSummary: true })).toBe(true)
    expect(rerunChapterNeeded({ allApprovedUnchanged: true, isLastScene: false, chapterHasSummary: false })).toBe(false)
    expect(rerunChapterNeeded({ allApprovedUnchanged: false, isLastScene: true, chapterHasSummary: true })).toBe(false)
  })

  it('summaryChangedOutside: only against a live carried item', () => {
    const c = item()
    expect(summaryChangedOutside(c, { summary: 'New.', summaryOf: 'n' })).toBe(false)
    expect(summaryChangedOutside(c, { summary: 'Typed.', summaryOf: 'n' })).toBe(true)
    expect(summaryChangedOutside({ ...c, status: 'undone' }, { summary: 'Typed.', summaryOf: 'n' })).toBe(false)
    expect(summaryChangedOutside(null, 'x')).toBe(false)
  })

  it('settleNewApproval: the 12.4 replay rows', () => {
    const base: GuidedApproving = { approvalId: A2, versionId: V2, textHash: 'h2', baseHash: 'b', at: AT }
    const seen = (approving: GuidedApproving, over: { recordApprovalId?: string | null; fileHash?: string; fileIsVersion?: boolean } = {}) =>
      settleNewApproval({ approving, recordApprovalId: A1, fileHash: 'b', fileIsVersion: false, ...over })
    expect(seen(base)).toEqual({ settle: 's3' })
    expect(seen({ ...base, record: { choiceId: '0123456789abcdef', at: AT } })).toEqual({ settle: 's3' })
    const after = { ...base, previous: A1 }
    expect(seen(after, { recordApprovalId: A2 })).toEqual({ settle: 'mark' })
    expect(seen(after, { fileHash: 'new', fileIsVersion: true })).toEqual({ settle: 'finish', fileHash: 'new' })
    expect(seen(after)).toEqual({ settle: 'clear', stays: 'reopened', conflict: null })
    expect(seen(after, { fileHash: 'typed' })).toEqual({ settle: 'clear', stays: 'reopened', conflict: 'file' })
    const update = { ...base, previous: A1, kind: 'update' as const }
    expect(seen(update, { recordApprovalId: A2 })).toEqual({ settle: 'mark' })
    expect(seen(update)).toEqual({ settle: 'finish', fileHash: 'b' })
    expect(seen(update, { fileHash: 'typed' })).toEqual({ settle: 'clear', stays: 'approved', conflict: null })
  })

  it('the not-recorded warning names the reason', () => {
    expect(guidedNotRecordedWarning('the training file is damaged.')).toBe('This approval was not recorded for training: the training file is damaged.')
  })
})

describe('S4 later scenes (12.2 writtenBefore)', () => {
  const o: NovelOutline = { format: 1, chapters: [chapter('c1', [scene('s1'), scene('s2')]), chapter('c2', [scene('s3')])] }

  it('lists later scenes approved before an earlier scene was approved again', () => {
    const lines = writtenBefore(o, {
      s1: { approvedAt: '2026-12-10T12:00:00.000Z', reapproved: true },
      s2: { approvedAt: '2026-12-10T11:00:00.000Z', reapproved: false },
      s3: { approvedAt: '2026-12-10T13:00:00.000Z', reapproved: false }
    })
    expect(lines).toEqual({ s2: [{ sceneId: 's1', label: 'Written before Chapter 1, Scene 1 was approved again.' }] })
  })

  it('says nothing without a re-approval or for unapproved scenes', () => {
    expect(writtenBefore(o, { s1: { approvedAt: AT, reapproved: false }, s2: { approvedAt: '2026-01-01T00:00:00.000Z', reapproved: false } })).toEqual({})
    expect(writtenBefore(o, { s1: { approvedAt: AT, reapproved: true }, s2: { approvedAt: null, reapproved: false } })).toEqual({})
  })
})
