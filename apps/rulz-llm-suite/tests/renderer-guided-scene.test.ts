/// <reference lib="dom" />
// Guided writing S3, desktop: the scene loop's rules (lib/guidedSceneView.ts) and its store (stores/guidedScene.ts) with a fake
// window API. No component is rendered. Design: docs/guided-writing-design.md, section 11.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import type { GuidedSceneJob, GuidedSceneSummary, GuidedSceneView } from '../src/shared/guidedScene'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners: Record<string, (payload: never) => void> = {}
const toastMock = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
const novelFake = vi.hoisted(() => ({ reloadState: vi.fn(async () => undefined) }))

vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (channel: string, fn: (payload: never) => void) => {
    listeners[channel] = fn
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  const useNovel = create(() => ({ folder: 'C:/books/ferry' as string | null, state: null as unknown, reloadState: novelFake.reloadState }))
  return { useNovel }
})

import {
  acceptJob,
  acceptView,
  applyChunk,
  applyVersionAnswer,
  askMoreFromPlanRequest,
  changeCards,
  changeFits,
  acceptedText,
  continuityModel,
  entryAddOf,
  isDrafted,
  emptySheet,
  hasMineForLastRound,
  lfToTextOffset,
  noVersionText,
  outcomeOf,
  parsePlanForm,
  parseSheet,
  partRange,
  planFromForm,
  planFormOf,
  retryChoice,
  sceneCan,
  sceneChangeAction,
  sceneMark,
  serializeSheet,
  submitOf,
  textLikeBase,
  textToLfOffset,
  toLf,
  typedOwnerGone,
  versionReadable
} from '../src/renderer/src/lib/guidedSceneView'
import { useGuidedScene } from '../src/renderer/src/stores/guidedScene'

const FOLDER = 'C:/books/ferry'

const job = (patch: Partial<GuidedSceneJob> = {}): GuidedSceneJob => ({
  id: 'j1',
  folder: FOLDER,
  sceneId: 's1',
  kind: 'draft',
  status: 'writing',
  versionId: 'v1',
  progress: null,
  chars: 0,
  stream: null,
  raw: null,
  error: null,
  warnings: [],
  result: null,
  then: null,
  startedAt: 1,
  endedAt: null,
  ...patch
})

const plan = {
  beats: ['She leaves the dock.', 'The ferry stalls.', 'A stranger helps.'],
  pov: null,
  present: [] as string[],
  missingPov: null,
  missingPresent: [] as string[],
  where: 'The ferry',
  mood: 'Tense',
  mustInclude: [] as string[],
  avoid: [] as string[],
  targetWords: 1200,
  ending: 'She lands.'
}

interface Fixture {
  rev?: number
  step?: string
  rounds?: { id: string; submitted: boolean }[]
  activePlan?: string | null
  versions?: string[]
  activeVersion?: string | null
  approved?: boolean
  continuity?: string | null
  damagedParts?: string[]
  words?: number
  sceneId?: string
}

/** A scene view in the shape main sends; only the fields the rules read are filled. */
function view(f: Fixture = {}): GuidedSceneView {
  const rounds = f.rounds ?? []
  const sceneId = f.sceneId ?? 's1'
  const approved = f.approved ? { id: 'a1', versionId: f.activeVersion ?? 'v1', textHash: 'h', fileHash: 'fh', at: 't' } : null
  const hasIndex = f.step !== undefined || !!f.rounds || !!f.versions || !!f.activePlan
  const index = !hasIndex ? null : {
    format: 1,
    rev: f.rev ?? 1,
    sceneId,
    createdAt: 't',
    step: f.step ?? 'questions',
    rounds: rounds.map((r) => ({ id: r.id, at: 't', submitted: r.submitted })),
    plans: f.activePlan ? [{ id: f.activePlan, at: 't', from: 'ai' }] : [],
    activePlan: f.activePlan ?? null,
    planSaved: null,
    versions: (f.versions ?? []).map((id) => ({ id, from: 'draft', parent: null, planId: null, note: '', modelId: null, at: 't', finish: 'done', words: 10, textHash: `hash-${id}`, beats: null })),
    activeVersion: f.activeVersion ?? null,
    fileBase: null,
    approving: null,
    approved
  }
  const continuity = f.continuity
    ? {
        format: 1,
        rev: 1,
        approvalId: 'a1',
        versionId: 'v1',
        fileHash: 'fh',
        status: f.continuity,
        steps: { summary: 'done', entries: 'done', state: 'done', chapter: 'done' },
        items: [
          { id: 'k1', kind: 'summary', label: 'Summary saved', status: 'saved', rev: 1, reason: null, target: { kind: 'scene', sceneId }, before: { summary: '', summaryOf: '' }, after: { summary: 'S', summaryOf: 'x' }, savedAt: 't', pending: null },
          { id: 'k2', kind: 'entry', label: 'New character: Oskar', status: 'notSaved', rev: 0, reason: 'Past the ceiling.', target: { kind: 'entry', entryId: null }, before: null, after: { name: 'Oskar', description: 'The ferryman.' }, savedAt: null, pending: null }
        ],
        notes: [],
        failures: [],
        runId: null
      }
    : null
  return {
    folder: FOLDER,
    sceneId,
    chapterId: 'c1',
    index,
    damaged: null,
    rounds: rounds.map((r) => ({ id: r.id, at: 't', jobId: 'j', modelId: 'm', recap: 'Plan', questions: [{ question: 'Q1', suggestions: ['a', 'b'] }, { question: 'Q2', suggestions: [] }], answers: r.submitted ? [{ kind: 'blank' }, { kind: 'blank' }] : null, extra: '', submittedAt: r.submitted ? 't' : null, basis: [], warnings: [] })),
    plan: f.activePlan ? { id: f.activePlan, at: 't', from: 'ai', jobId: null, modelId: null, roundIds: [], note: '', plan, basis: [], warnings: [] } : null,
    change: null,
    continuity,
    damagedParts: f.damagedParts ?? [],
    staleBasis: [],
    file: { hash: 'fh', words: f.words ?? 0, journal: false },
    job: null
  } as unknown as GuidedSceneView
}

const summary = (patch: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({ sceneId: 's1', step: 'questions', damaged: null, started: true, words: 0, approved: null, changedSinceApproval: false, continuity: null, rev: 1, continuityRev: 0, ...patch })

const ok = (v: GuidedSceneView, j: GuidedSceneJob | null = null): GuidedSceneResult => ({ ok: true, view: v, job: j, warnings: [] })

const can = (v: GuidedSceneView, j: GuidedSceneJob | null = null, mine = true) => sceneCan(v, j, { mineForLastRound: mine })

describe('guidedSceneView: buttons (sceneCan)', () => {
  it('offers Show the scene plan, Ask me more and Skip on an unanswered round', () => {
    const c = can(view({ step: 'questions', rounds: [{ id: 'r1', submitted: false }] }))
    expect(c.showPlan).toBe(true)
    expect(c.askMore).toBe(true)
    expect(c.skipQuestions).toBe(true)
    expect(c.useMyAnswers).toBe(false)
    expect(c.retry).toBe(false)
  })

  it('offers Use my answers and Retry only on a submitted round, and Use my answers only with typed answers', () => {
    const v = view({ step: 'questions', rounds: [{ id: 'r1', submitted: true }] })
    expect(can(v, null, true).useMyAnswers).toBe(true)
    expect(can(v, null, true).retry).toBe(true)
    expect(can(v, null, false).useMyAnswers).toBe(false)
    expect(can(v, null, false).showPlan).toBe(false)
  })

  it('offers only Stop while a job is live, and Stop only then', () => {
    const v = view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' })
    const live = can(v, job({ kind: 'plan', status: 'writing' }))
    expect(Object.entries(live).filter(([, on]) => on).map(([k]) => k)).toEqual(['stop'])
    expect(can(v, null).stop).toBe(false)
    expect(can(v, job({ status: 'done' })).stop).toBe(false)
    expect(can(v, null).writeScene).toBe(true)
  })

  it('drops Approve and Ask for changes when the active version is damaged', () => {
    const ok1 = can(view({ step: 'review', versions: ['v1'], activeVersion: 'v1' }))
    expect(ok1.approve).toBe(true)
    expect(ok1.askForChanges).toBe(true)
    const bad = can(view({ step: 'review', versions: ['v1'], activeVersion: 'v1', damagedParts: ['v1'] }))
    expect(bad.approve).toBe(false)
    expect(bad.askForChanges).toBe(false)
    expect(versionReadable({ damagedParts: ['v1'] }, 'v1')).toBe(false)
  })

  it('offers nothing on a damaged scene file', () => {
    const v = { ...view({ step: 'questions', rounds: [{ id: 'r1', submitted: false }] }), damaged: 'bad' } as GuidedSceneView
    expect(Object.values(can(v)).some(Boolean)).toBe(false)
  })

  it('reads Use my answers from the typed sheet', () => {
    const v = view({ step: 'questions', rounds: [{ id: 'r1', submitted: true }] })
    const sheet = emptySheet(2)
    expect(hasMineForLastRound(v, serializeSheet(sheet))).toBe(false)
    sheet.boxes[1].text = 'by boat'
    expect(hasMineForLastRound(v, serializeSheet(sheet))).toBe(true)
    expect(hasMineForLastRound(v, '')).toBe(false)
  })

  it('remembers what Retry repeats', () => {
    expect(retryChoice(job({ kind: 'plan' }), null)).toBe('plan')
    expect(retryChoice(null, 'questions')).toBe('questions')
    expect(retryChoice(null, null)).toBe('either')
  })

  it('marks scenes for the chapter guide', () => {
    expect(sceneMark(undefined).label).toBe('Not started')
    expect(sceneMark(summary({ damaged: 'x' })).label).toBe('Damaged')
    expect(sceneMark(summary({ approved: { at: 't', fileHash: 'h' }, step: 'approved' })).label).toBe('Approved')
    expect(sceneMark(summary({ approved: { at: 't', fileHash: 'h' }, step: 'approved', changedSinceApproval: true })).label).toBe('Changed since approval')
  })
})

describe('guidedSceneView: streaming and late answers', () => {
  const have = { versionId: 'v1', text: 'Hello', live: true, textHash: null }

  it('appends a chunk that starts where the text ends', () => {
    const s = applyChunk(have, { versionId: 'v1', from: 5, text: ' there' })
    expect(s.next.text).toBe('Hello there')
    expect(s.catchUp).toBeNull()
  })

  it('asks for a catch-up from what it has when there is a gap', () => {
    const s = applyChunk(have, { versionId: 'v1', from: 9, text: 'later' })
    expect(s.next.text).toBe('Hello')
    expect(s.catchUp).toBe(5)
  })

  it('keeps only the part beyond what it has when chunks overlap', () => {
    expect(applyChunk(have, { versionId: 'v1', from: 3, text: 'lo there' }).next.text).toBe('Hello there')
    expect(applyChunk(have, { versionId: 'v1', from: 0, text: 'Hello' }).next.text).toBe('Hello')
  })

  it('starts a new text for another version', () => {
    const s = applyChunk(have, { versionId: 'v2', from: 0, text: 'New' })
    expect(s.next).toMatchObject({ versionId: 'v2', text: 'New' })
  })

  it('replaces the text with a whole read of a finished version, and appends a partial answer', () => {
    const whole = applyVersionAnswer(have, 'v1', { text: 'Final text', from: 0, length: 10, live: false, textHash: 'h' })
    expect(whole.next).toMatchObject({ text: 'Final text', live: false, textHash: 'h' })
    const part = applyVersionAnswer(have, 'v1', { text: ' more', from: 5, length: 10, live: true, textHash: null })
    expect(part.next.text).toBe('Hello more')
    expect(part.next.live).toBe(true)
  })

  it('drops a view for another scene or project, and one older than what is shown', () => {
    const open = { folder: FOLDER, sceneId: 's1' }
    const shown = view({ rev: 5, rounds: [{ id: 'r1', submitted: false }] })
    expect(acceptView(open, shown, view({ rev: 6, step: 'questions' }))).toBe(true)
    expect(acceptView(open, shown, view({ rev: 4, step: 'questions' }))).toBe(false)
    expect(acceptView(open, shown, view({ rev: 9, step: 'questions', sceneId: 's2' }))).toBe(false)
    expect(acceptView(null, shown, view({ rev: 9, step: 'questions' }))).toBe(false)
    expect(acceptView(open, null, view({ rev: 1, step: 'questions' }))).toBe(true)
  })

  it('drops a job of another scene, and an older job of the same scene', () => {
    const open = { folder: FOLDER, sceneId: 's1' }
    expect(acceptJob(open, null, job({ sceneId: 's2' }))).toBe(false)
    expect(acceptJob(open, job({ id: 'j1', startedAt: 5 }), job({ id: 'j0', startedAt: 2 }))).toBe(false)
    expect(acceptJob(open, job({ id: 'j1', status: 'done', startedAt: 5 }), job({ id: 'j2', startedAt: 1 }))).toBe(true)
  })

  it('follows scene-changed events by rev', () => {
    const open = { folder: FOLDER, sceneId: 's1' }
    const shown = view({ rev: 3, rounds: [{ id: 'r1', submitted: false }] })
    expect(sceneChangeAction(open, shown, summary({ rev: 3 }), { folder: FOLDER, sceneId: 's1', summary: summary({ rev: 4 }) })).toEqual({ row: 'set', reload: true })
    expect(sceneChangeAction(open, shown, summary({ rev: 3 }), { folder: FOLDER, sceneId: 's1', summary: summary({ rev: 2 }) })).toEqual({ row: 'ignore', reload: false })
    expect(sceneChangeAction(open, shown, undefined, { folder: 'C:/other', sceneId: 's1', summary: summary({ rev: 9 }) }).row).toBe('ignore')
    expect(sceneChangeAction(open, shown, summary(), { folder: FOLDER, sceneId: 's9', summary: null })).toEqual({ row: 'remove', reload: false })
  })

  it('maps outcomes: stale and conflict keep the text with a choice, the rest keep it as an error', () => {
    const v = view({ rev: 2 })
    expect(outcomeOf(ok(v))).toBe('ok')
    expect(outcomeOf({ ok: false, reason: 'stale', message: 'm', view: v })).toBe('conflict')
    expect(outcomeOf({ ok: false, reason: 'busy', message: 'm' })).toBe('error')
    expect(outcomeOf({ ok: false, reason: 'gone', message: 'm' })).toBe('error')
    expect(outcomeOf({ ok: false, reason: 'damaged', message: 'm' })).toBe('error')
    expect(outcomeOf(null)).toBe('error')
  })
})

describe('guidedSceneView: offsets, plan form, changes', () => {
  it('maps a CodeMirror selection on CRLF text to text offsets and whole paragraphs', () => {
    const text = 'First para.\r\n\r\nSecond para.\r\n\r\nThird.'
    const lf = toLf(text)
    expect(lf).toBe('First para.\n\nSecond para.\n\nThird.')
    const at = lf.indexOf('Second')
    expect(lfToTextOffset(text, at)).toBe(text.indexOf('Second'))
    expect(textToLfOffset(text, text.indexOf('Third'))).toBe(lf.indexOf('Third'))
    const range = partRange(text, { from: at + 2, to: at + 8 })
    expect(range).not.toBeNull()
    expect(text.slice(range!.from, range!.to)).toBe('Second para.')
    expect(range!.first).toBe(1)
    expect(range!.last).toBe(1)
  })

  it('keeps the version own line ending when an edit is saved', () => {
    expect(textLikeBase('a\r\nb', 'x\ny')).toBe('x\r\ny')
    expect(textLikeBase('a\nb', 'x\r\ny')).toBe('x\ny')
  })

  it('validates the plan form: beats 3 to 7, 300 to 10,000 words, nothing cut', () => {
    const form = planFormOf(plan)
    expect('plan' in planFromForm(form, plan)).toBe(true)
    expect(planFromForm({ ...form, beats: ['one', 'two'] }, plan)).toMatchObject({ problem: expect.stringContaining('beats') })
    expect(planFromForm({ ...form, beats: ['1', '2', '3', '4', '5', '6', '7', '8'] }, plan)).toMatchObject({ problem: expect.stringContaining('beats') })
    expect(planFromForm({ ...form, targetWords: '100' }, plan)).toMatchObject({ problem: expect.stringContaining('Target words') })
    expect(planFromForm({ ...form, targetWords: 'many' }, plan)).toMatchObject({ problem: expect.stringContaining('Target words') })
    const edited = planFromForm({ ...form, mustInclude: 'a lantern\n\n the key ', targetWords: '2000' }, plan)
    expect(edited).toMatchObject({ plan: { mustInclude: ['a lantern', 'the key'], targetWords: 2000 } })
    expect(parsePlanForm('not json', plan)).toEqual(form)
  })

  it('builds Ask more questions on the plan step from the last round', () => {
    const v = view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' })
    const req = askMoreFromPlanRequest(FOLDER, 's1', v.rounds[0])
    expect(req).toMatchObject({ kind: 'questions', mode: 'more', submit: { roundId: 'r1', asNewRound: true } })
  })

  it('shows one card per edit, fits only the version it was made for, and applies only accepted edits', () => {
    const base = 'One.\n\nTwo.\n\nThree.'
    const change = { baseTextHash: 'h1', edits: [{ paragraph: 0, from: 0, to: 4, newText: 'Uno.' }, { paragraph: 2, from: 12, to: 18, newText: 'Tres.' }] }
    const cards = changeCards(base, change)
    expect(cards.map((c) => [c.index, c.oldText, c.newText])).toEqual([[0, 'One.', 'Uno.'], [1, 'Three.', 'Tres.']])
    expect(changeFits(base, 'h1', change)).toBe(true)
    expect(changeFits(base, 'h2', change)).toBe(false)
    expect(changeFits(null, 'h1', change)).toBe(false)
    expect(acceptedText(base, change, new Set([1]))).toBe('One.\n\nTwo.\n\nTres.')
    expect(acceptedText(base, change, new Set())).toBe(base)
  })
})

describe('guidedSceneView: continuity panels', () => {
  const approved = (status: string) => view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: status })

  it('an approved scene offers no Approve, Edit the text, Ask for changes, Write it again, Back to the plan or Use this version', () => {
    for (const status of ['saved', 'blocked', 'partial', 'failed']) {
      const c = can(approved(status))
      expect([c.approve, c.saveVersion, c.askForChanges, c.writeAgain, c.backToPlan, c.selectVersion]).toEqual([false, false, false, false, false, false])
    }
  })

  it('a blocked record keeps Undo and Edit on saved items and offers only Stop continuity', () => {
    const v = approved('blocked')
    const c = can(v)
    expect(c.stopContinuity).toBe(true)
    expect(c.retryContinuity).toBe(false)
    const m = continuityModel(v, c, new Set())
    expect(m.status).toBe('blocked')
    expect(m.retry).toBeNull()
    expect(m.canStop).toBe(true)
    const saved = m.groups.flatMap((g) => g.rows).find((r) => r.item.id === 'k1')!
    expect(saved.canUndo).toBe(true)
    expect(saved.canEdit).toBe(true)
  })

  it('a damaged record shows only the explanation and Stop continuity', () => {
    const v = { ...approved('saved'), continuity: null } as GuidedSceneView
    const c = can(v)
    const m = continuityModel(v, c, new Set())
    expect(m.status).toBe('damaged')
    expect(m.explanation).toBeTruthy()
    expect(m.groups).toEqual([])
    expect(m.steps).toEqual([])
    expect(m.retry).toBeNull()
    expect(c.undoItem).toBe(false)
    expect(c.editItem).toBe(false)
    expect(c.retryContinuity).toBe(false)
    expect(c.stopContinuity).toBe(true)
  })

  it('a refused Undo turns Undo off for that item and keeps Edit', () => {
    const v = approved('saved')
    const m = continuityModel(v, can(v), new Set(['k1']))
    const row = m.groups.flatMap((g) => g.rows).find((r) => r.item.id === 'k1')!
    expect(row.canUndo).toBe(false)
    expect(row.canEdit).toBe(true)
  })

  it('a new entry that was not saved offers Add with its name and description', () => {
    const v = approved('partial')
    const row = continuityModel(v, can(v), new Set()).groups.flatMap((g) => g.rows).find((r) => r.item.id === 'k2')!
    expect(row.add).toMatchObject({ name: 'Oskar', description: 'The ferryman.' })
    expect(row.canUndo).toBe(false)
  })
})

describe('engine follow-ups', () => {
  it('Retry follows what the round was submitted for', () => {
    expect(retryChoice(null, 'questions', 'plan')).toBe('plan')
    expect(retryChoice(job({ kind: 'questions' }), null, 'plan')).toBe('plan')
    expect(retryChoice(null, null, null)).toBe('either')
  })

  it('the chapter lock reads drafted from the summary', () => {
    expect(isDrafted(undefined)).toBe(false)
    expect(isDrafted(summary({ step: 'review' }))).toBe(false)
    expect(isDrafted(summary({ step: 'review', drafted: true }))).toBe(true)
  })

  it('reads a not-saved entry as a GuidedEntryValue', () => {
    const add = entryAddOf({ kind: 'entry', label: 'x', after: { name: 'Oskar', kind: 'character', aliases: [], description: 'The ferryman.', text: 'The ferryman.\n\nFirst seen in Chapter 1, Scene 1.', hash: null } })
    expect(add).toEqual({ name: 'Oskar', description: 'The ferryman.', template: 'character' })
  })

  it('offers the whole reply of a failed step by its reply id', () => {
    const v = view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: 'failed' })
    v.continuity!.failures = [{ step: 'summary', error: 'bad', raw: 'cut' }]
    v.continuity!.replies = { summary: 'r-9' }
    const m = continuityModel(v, can(v), new Set())
    expect(m.failures[0]).toMatchObject({ replyId: 'r-9', raw: 'cut' })
  })
})

describe('typed boxes', () => {
  it('knows when what a box was typed for is gone', () => {
    const v = view({ step: 'questions', rounds: [{ id: 'r1', submitted: false }, { id: 'r2', submitted: false }] })
    expect(typedOwnerGone('answers', 'r2', v)).toBe(false)
    expect(typedOwnerGone('answers', 'r1', v)).toBe(true)
    const p = view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' })
    expect(typedOwnerGone('planEdit', 'p1', p)).toBe(false)
    expect(typedOwnerGone('planNote', 'p0', p)).toBe(true)
    const r = view({ step: 'review', versions: ['v1', 'v2'], activeVersion: 'v2' })
    expect(typedOwnerGone('versionEdit', 'v1', r)).toBe(false)
    expect(typedOwnerGone('versionEdit', 'v9', r)).toBe(true)
  })

  it('sends answers as a new round when the last round was already submitted', () => {
    const sheet = emptySheet(2)
    sheet.boxes[0].text = 'by boat'
    sheet.boxes[1].decide = true
    expect(submitOf({ id: 'r1' }, sheet, false)).toEqual({ roundId: 'r1', answers: [{ kind: 'text', text: 'by boat' }, { kind: 'youDecide' }], extra: '' })
    expect(submitOf({ id: 'r1' }, sheet, true)).toMatchObject({ asNewRound: true })
    expect(parseSheet('{"boxes":[{"text":"x"}]}', 2).boxes).toHaveLength(2)
  })
})

/** The store with a fake main: scene views by id, answers to the changing calls set per test. */
function fakeMain(views: Record<string, GuidedSceneView>, answers: Record<string, (...args: unknown[]) => unknown> = {}): void {
  invokeMock.mockImplementation(async (channel: string, ...args: unknown[]) => {
    if (answers[channel]) return answers[channel](...args)
    switch (channel) {
      case 'guided:scenes':
        return { scenes: {}, next: null, finished: false }
      case 'guided:scene':
        return views[args[1] as string]
      case 'guided:sceneJobs':
        return []
      case 'guided:versionText':
        return { text: '', from: 0, length: 0, live: false, textHash: 'h' }
      case 'guided:dismiss':
        return undefined
      default:
        return undefined
    }
  })
}

const store = () => useGuidedScene.getState()
const calls = (channel: string) => invokeMock.mock.calls.filter((c) => c[0] === channel)

describe('stores/guidedScene', () => {
  beforeEach(async () => {
    invokeMock.mockReset()
    fakeMain({})
    await store().init()
    invokeMock.mockReset()
    toastMock.error.mockClear()
    toastMock.warning.mockClear()
    store().enter(null)
  })

  async function openScene(v: GuidedSceneView, answers: Record<string, (...args: unknown[]) => unknown> = {}) {
    fakeMain({ s1: v }, answers)
    store().enter(FOLDER)
    await store().openScene('s1')
  }

  it('opens a scene and holds its view', async () => {
    const v = view({ step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    await openScene(v)
    expect(store().view?.sceneId).toBe('s1')
    expect(store().loading).toBe(false)
  })

  it('keeps typed answers on a stale answer, then Keep mine sends them as a new round', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    const v2 = view({ rev: 2, step: 'questions', rounds: [{ id: 'r1', submitted: true }] })
    let n = 0
    await openScene(v1, {
      'guided:sceneJob': () => (++n === 1 ? { ok: false, reason: 'stale', message: 'This scene was changed on another screen. It has been reloaded.', view: v2 } : ok(view({ rev: 3, step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' }), job({ kind: 'plan' })))
    })
    const sheet = emptySheet(2)
    sheet.boxes[0].text = 'by boat'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    await store().submitAnswers('plan')
    expect(store().view?.index?.rev).toBe(2)
    const st = store().typedState('answers', 'r1')
    expect(st.conflict).toBe(true)
    expect(parseSheet(st.text, 2).boxes[0].text).toBe('by boat')
    expect(store().banner?.text).toContain('changed on another screen')
    // Keep mine: the typed text goes on the fresh round as a new one.
    store().keepMine('answers', 'r1')
    await vi.waitFor(() => expect(calls('guided:sceneJob')).toHaveLength(2))
    const second = calls('guided:sceneJob')[1][1] as { kind: string; mode: string; submit: { roundId: string; asNewRound?: boolean; answers: unknown[] } }
    expect(second).toMatchObject({ kind: 'plan', mode: 'answers', submit: { roundId: 'r1', asNewRound: true } })
    expect(second.submit.answers[0]).toEqual({ kind: 'text', text: 'by boat' })
  })

  it('Use theirs drops the typed text after a conflict', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    const v2 = view({ rev: 2, step: 'questions', rounds: [{ id: 'r1', submitted: true }] })
    await openScene(v1, { 'guided:sceneJob': () => ({ ok: false, reason: 'stale', message: 'stale', view: v2 }) })
    const sheet = emptySheet(2)
    sheet.boxes[1].text = 'mine'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    await store().submitAnswers('more')
    expect(store().typedState('answers', 'r1').conflict).toBe(true)
    store().useTheirs('answers', 'r1')
    expect(store().typedState('answers', 'r1').text).toBe('')
    expect(store().typedState('answers', 'r1').conflict).toBe(false)
  })

  it('keeps typed answers when the call fails, without a conflict', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    await openScene(v1, { 'guided:sceneJob': () => ({ ok: false, reason: 'busy', message: 'A guided step is running for this scene.' }) })
    const sheet = emptySheet(2)
    sheet.boxes[0].text = 'kept'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    await store().submitAnswers('plan')
    const st = store().typedState('answers', 'r1')
    expect(st.failed).toBe(true)
    expect(st.conflict).toBe(false)
    expect(st.dirty).toBe(true)
    expect(store().banner?.tone).toBe('warn')
  })

  it('shows typed text once as Not sent when its round is gone', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    const v2 = view({ rev: 2, step: 'questions', rounds: [{ id: 'r1', submitted: true }, { id: 'r2', submitted: false }] })
    await openScene(v1, { 'guided:scene': () => v2 })
    const sheet = emptySheet(2)
    sheet.boxes[0].text = 'lost answer'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    expect(store().unsentLabels()).toHaveLength(1)
    await store().reload()
    expect(store().orphans).toHaveLength(1)
    expect(store().orphans[0].text).toContain('lost answer')
    expect(store().unsentLabels()).toHaveLength(0)
    store().dismissOrphan(store().orphans[0].id)
    expect(store().orphans).toHaveLength(0)
  })

  it('drops a result for a scene the author has left', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    let release: (r: unknown) => void = () => undefined
    await openScene(v1, { 'guided:sceneJob': () => new Promise((resolve) => (release = resolve)) })
    const pending = store().skipQuestions()
    store().closeScene()
    release(ok(view({ rev: 9, step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' }), job({ kind: 'plan' })))
    await pending
    expect(store().view).toBeNull()
    expect(store().job).toBeNull()
  })

  it('ignores a job event for another scene (only the strip), and follows one for this scene', async () => {
    await openScene(view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' }))
    listeners['guided:sceneJob'](job({ id: 'jx', sceneId: 's2', kind: 'questions' }) as never)
    expect(store().job).toBeNull()
    expect(store().elsewhere?.sceneId).toBe('s2')
    listeners['guided:sceneJob'](job({ id: 'j7', kind: 'draft', versionId: 'v1' }) as never)
    expect(store().job?.id).toBe('j7')
  })

  it('streams a draft: appends, then catches up once after a gap', async () => {
    await openScene(view({ step: 'drafting', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1', versions: ['v1'], activeVersion: 'v1' }))
    let release: (r: unknown) => void = () => undefined
    invokeMock.mockClear()
    invokeMock.mockImplementation(async (channel: string) => {
      if (channel === 'guided:versionText') return new Promise((resolve) => (release = resolve))
      return undefined
    })
    const send = (from: number, text: string) => listeners['guided:sceneJob'](job({ id: 'j9', versionId: 'v1', stream: { versionId: 'v1', from, text } }) as never)
    send(0, 'Hello')
    send(5, ' there')
    expect(store().text.text).toBe('Hello there')
    // A gap asks for the missing text after what is held; a second gap while it runs does not ask again.
    send(20, 'far')
    send(30, 'farther')
    await vi.waitFor(() => expect(calls('guided:versionText')).toHaveLength(1))
    expect(calls('guided:versionText')[0].slice(1)).toEqual([FOLDER, 's1', 'v1', 11])
    // The answer is applied by the same rule: it starts where we hold.
    release({ text: ' and more', from: 11, length: 20, live: true, textHash: null })
    await vi.waitFor(() => expect(store().text.text).toBe('Hello there and more'))
  })

  it('Write this scene with an outline conflict reloads the project and offers to go on', async () => {
    const v = view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' })
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    useNovel.setState({ state: { outline: { chapters: [{ id: 'c1', title: 'One', act: '', summary: '', scenes: [{ id: 's1', title: 'Dock', beats: 'old', pov: null, present: [], targetWords: null, file: 'f' }] }] } } as never })
    await openScene(v, { 'guided:writeScene': () => ({ ok: false, reason: 'conflict', cause: 'outline', message: 'The scene plan fields changed.', view: v, canForce: true }) })
    await store().writeScene()
    expect(novelFake.reloadState).toHaveBeenCalled()
    expect(store().conflict).toMatchObject({ action: 'write', cause: 'outline', canForce: true })
    expect(calls('guided:writeScene')[0][1]).toMatchObject({ sceneId: 's1', planId: 'p1', shown: { beats: 'old' } })
    store().clearConflict()
    expect(store().conflict).toBeNull()
  })

  it('a refused Undo marks the item so only Edit is left', async () => {
    const v = view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: 'saved' })
    await openScene(v, { 'guided:undoItem': () => ({ ok: false, reason: 'conflict', cause: 'changed', message: 'This summary was changed since it was saved. Edit it instead.', view: v, canForce: false }) })
    await store().undoItem(v.continuity!.items[0])
    expect(store().refusedUndo.k1).toBe(true)
    expect(store().conflict).toMatchObject({ action: 'item', itemId: 'k1' })
  })

  it('a late conflict from approve, writeScene or undoItem does not reach the scene now open', async () => {
    const { useNovel } = await import('../src/renderer/src/stores/novel')
    useNovel.setState({ state: { outline: { chapters: [{ id: 'c1', title: 'One', act: '', summary: '', scenes: [{ id: 's1', title: 'Dock', beats: 'old', pov: null, present: [], targetWords: null, file: 'f' }, { id: 's2', title: 'Quay', beats: '', pov: null, present: [], targetWords: null, file: 'g' }] }] } } as never })
    const rev = view({ step: 'review', versions: ['v1'], activeVersion: 'v1' })
    const plan1 = view({ step: 'plan', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1' })
    const appr = view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: 'saved' })
    const cases: [string, GuidedSceneView, () => Promise<void>, Record<string, unknown>][] = [
      ['guided:approve', rev, () => store().approve(), { ok: false, reason: 'conflict', cause: 'file', message: 'file changed', view: rev, canForce: true, disk: { hash: 'h', words: 1, text: 't' } }],
      ['guided:writeScene', plan1, () => store().writeScene(), { ok: false, reason: 'conflict', cause: 'outline', message: 'outline', view: plan1, canForce: true }],
      ['guided:undoItem', appr, () => store().undoItem(appr.continuity!.items[0]), { ok: false, reason: 'conflict', cause: 'changed', message: 'changed', view: appr, canForce: false }]
    ]
    for (const [channel, v, run, answer] of cases) {
      let release: (r: unknown) => void = () => undefined
      await openScene(v, { [channel]: () => new Promise((resolve) => (release = resolve)) })
      const pending = run()
      // The author moves to scene 2 while the call is out.
      fakeMain({ s2: view({ sceneId: 's2', step: 'questions' }) })
      await store().openScene('s2')
      release(answer)
      await pending
      expect(store().open?.sceneId).toBe('s2')
      expect(store().conflict).toBeNull()
      expect(store().refusedUndo).toEqual({})
    }
  })

  it('keeps the old scene typed answers when its stale answer comes late', async () => {
    const v1 = view({ rev: 1, step: 'questions', rounds: [{ id: 'r1', submitted: false }] })
    const v2 = view({ rev: 2, step: 'questions', rounds: [{ id: 'r1', submitted: true }] })
    let release: (r: unknown) => void = () => undefined
    await openScene(v1, { 'guided:sceneJob': () => new Promise((resolve) => (release = resolve)) })
    const sheet = emptySheet(2)
    sheet.boxes[0].text = 'keep me'
    store().setTyped('answers', 'r1', serializeSheet(sheet))
    const pending = store().submitAnswers('plan')
    fakeMain({ s2: view({ sceneId: 's2', step: 'questions' }) })
    await store().openScene('s2')
    release({ ok: false, reason: 'stale', message: 'stale', view: v2 })
    await pending
    expect(store().conflict).toBeNull()
    fakeMain({ s1: v2 })
    await store().openScene('s1')
    const st = store().typedState('answers', 'r1')
    expect(parseSheet(st.text, 2).boxes[0].text).toBe('keep me')
    expect(st.dirty).toBe(true)
  })

  it('a duplicate and a follow-on chunk during a pending catch-up give the complete text once', async () => {
    await openScene(view({ step: 'drafting', rounds: [{ id: 'r1', submitted: true }], activePlan: 'p1', versions: ['v1'], activeVersion: 'v1' }))
    let release: (r: unknown) => void = () => undefined
    invokeMock.mockClear()
    invokeMock.mockImplementation(async (channel: string) => (channel === 'guided:versionText' ? new Promise((resolve) => (release = resolve)) : undefined))
    const send = (from: number, text: string) => listeners['guided:sceneJob'](job({ id: 'j9', versionId: 'v1', stream: { versionId: 'v1', from, text } }) as never)
    send(0, 'Hello')
    send(10, 'gap') // a gap: the catch-up asks from 5
    await vi.waitFor(() => expect(calls('guided:versionText')).toHaveLength(1))
    // While it is pending: the missing text arrives as chunks, one of them twice, then a follow-on.
    send(5, ' brave')
    send(5, ' brave')
    send(11, ' new')
    release({ text: ' brave new', from: 5, length: 15, live: true, textHash: null })
    await vi.waitFor(() => expect(store().text.text).toBe('Hello brave new'))
    send(15, ' world')
    expect(store().text.text).toBe('Hello brave new world')
  })

  it('sends Stop continuity with the approval id of the open scene', async () => {
    const v = view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: 'blocked' })
    await openScene(v, { 'guided:stopContinuity': () => ok(v) })
    await store().stopContinuity()
    expect(calls('guided:stopContinuity')[0][1]).toMatchObject({ sceneId: 's1', approvalId: 'a1' })
  })

  it('reads the whole reply through guided:replyText, and drops it after the scene is left', async () => {
    await openScene(view({ step: 'approved', versions: ['v1'], activeVersion: 'v1', approved: true, continuity: 'failed' }), { 'guided:replyText': () => ({ text: 'whole reply', cut: false }) })
    expect(await store().replyText('r-9')).toEqual({ text: 'whole reply', cut: false })
    expect(calls('guided:replyText')[0].slice(1)).toEqual([FOLDER, 's1', 'r-9'])
    store().closeScene()
    expect(await store().replyText('r-9')).toBeNull()
  })

  it('reloads the open scene on guided:changed kind scenes, not on a story change', async () => {
    vi.useFakeTimers()
    try {
      await openScene(view({ step: 'questions', rounds: [{ id: 'r1', submitted: false }] }))
      invokeMock.mockClear()
      listeners['guided:changed']({ folder: FOLDER, story: null, kind: 'story' } as never)
      await vi.advanceTimersByTimeAsync(400)
      expect(calls('guided:scene')).toHaveLength(0)
      listeners['guided:changed']({ folder: FOLDER, story: null, kind: 'scenes' } as never)
      await vi.advanceTimersByTimeAsync(400)
      expect(calls('guided:scene')).toHaveLength(1)
      expect(calls('guided:scenes').length).toBeGreaterThan(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a failed Skip leaves the scene fresh and offers Skip again', async () => {
    const fresh = view({ step: 'questions' })
    await openScene(fresh, { 'guided:sceneJob': () => ({ ok: false, reason: 'error', error: 'The model did not answer.' }) })
    await store().skipQuestions()
    expect(store().banner?.text).toContain('did not answer')
    expect(sceneCan(store().view, store().job, { mineForLastRound: false }).skipQuestions).toBe(true)
  })

  it('applies a whole read of the active version', async () => {
    const v = view({ step: 'review', versions: ['v1'], activeVersion: 'v1' })
    await openScene(v, { 'guided:versionText': () => ({ text: 'The ferry left.', from: 0, length: 15, live: false, textHash: 'hash-v1' }) })
    await vi.waitFor(() => expect(store().text.text).toBe('The ferry left.'))
    expect(store().text).toMatchObject({ versionId: 'v1', live: false })
    expect(noVersionText().versionId).toBeNull()
  })
})
