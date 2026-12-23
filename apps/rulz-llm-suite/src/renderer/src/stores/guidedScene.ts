// Guided writing S3, desktop: the open scene's view, the version text and its stream, the job being followed, and every typed
// box (answers, notes, plan edits, a version being edited). Every call and every AI job runs in main (the guided:* channels);
// a screen never writes a guided file. Design: docs/guided-writing-design.md, section 11.
//
// The rules that hold everywhere here (S2's reviews):
//   - typed text is never lost: each typed box is a DraftCore that only flushes on its button; a stale or conflict answer keeps
//     the text (Keep mine / Use theirs), an error keeps it, and a box whose round, plan or version is gone is shown once as
//     "Not sent" with Copy;
//   - a result or event for another project, scene or job is dropped (it only refreshes the scene's row in the list);
//   - every request carries the ids, hashes and revs the screen showed.
import { useMemo } from 'react'
import { create } from 'zustand'
import { toast } from 'sonner'
import type { GuidedSceneResult } from '@shared/guided'
import {
  checkSceneAction,
  isLiveSceneJob,
  planToBeats,
  sceneActionFacts,
  type GuidedContinuityItem,
  type GuidedItemEdit,
  type GuidedSceneCheckFinding,
  type GuidedSceneJob,
  type GuidedSceneJobRequest,
  type GuidedSceneList,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedSupersededRecord
} from '@shared/guidedScene'
import { errorMessage, invoke, on } from '../lib/api'
import { DraftCore } from '../lib/draftCore'
import { sameFolder } from '../lib/guidedForm'
import {
  acceptJob,
  acceptView,
  applyChunk,
  applyVersionAnswer,
  askMoreFromPlanRequest,
  emptySheet,
  hasMineForLastRound,
  isOpenScene,
  lastRound,
  noVersionText,
  outcomeOf,
  outlineShownOf,
  parsePlanForm,
  parseSheet,
  parseStoredSheet,
  planFormOf,
  planFromForm,
  fixNoteId,
  parseFixNoteId,
  resultBanner,
  resultView,
  sceneCan,
  sceneChangeAction,
  sceneLocation,
  serializeSheet,
  sheetHasText,
  sheetProblem,
  submitOf,
  textLikeBase,
  typedOwnerGone,
  typedReadable,
  typedLabel,
  updateRefusalView,
  type Banner,
  type CallOutcome,
  type OpenScene,
  type SceneCan,
  type TypedKind,
  type VersionText
} from '../lib/guidedSceneView'
import { once } from '../lib/once'
import { useNovel } from './novel'

/** A typed box whose owner is gone: shown once as "Not sent" with Copy. */
export interface Orphan {
  id: string
  label: string
  text: string
}

/** A conflict that needs the author's choice (Approve's file or journal, Write this scene's outline, an item). */
export interface SceneConflict {
  action: 'approve' | 'write' | 'import' | 'item' | 'update'
  cause: string
  message: string
  /** Approve, cause file: the scene file now. */
  disk?: { hash: string; words: number; text: string }
  canForce: boolean
  /** Write this scene, cause outline: what the plan would write and what the outline holds now. */
  outline?: { plan: string; now: string }
  itemId?: string
}

type Mode = 'more' | 'plan'

interface GuidedSceneState {
  folder: string | null
  list: GuidedSceneList | null
  listError: string | null
  open: OpenScene | null
  view: GuidedSceneView | null
  loading: boolean
  loadError: string | null
  /** The job of the open scene being followed (live, or one that ended with an error). */
  job: GuidedSceneJob | null
  /** A live job of another scene of this project (the gate allows one at a time). */
  elsewhere: GuidedSceneJob | null
  /** The last request kind of this window for the open scene, so Retry knows what to repeat (the job may be gone after a reload). */
  lastKind: 'questions' | 'plan' | null
  /** The text of the version being shown or written. */
  text: VersionText
  /** Finished versions' texts that were read (Compare, a change's base). */
  texts: Record<string, string>
  banner: Banner | null
  conflict: SceneConflict | null
  /** Items whose Undo was refused as changed since: they offer Edit instead. */
  refusedUndo: Record<string, true>
  orphans: Orphan[]
  /** A call is in flight (buttons wait). */
  calling: number
  /** Bumped when a typed box changes, so components read the boxes again. */
  tick: number
  /** S4: the Check panel lists dismissed findings too (Show dismissed). */
  showDismissed: boolean
  /** S4: superseded records read for the Earlier approvals list (by approval id); 'loading' while a read is out. */
  superseded: Record<string, { record: GuidedSupersededRecord | null; damaged: string | null } | 'loading'>

  init: () => Promise<void>
  enter: (folder: string | null) => void
  /** The guided view is on screen or gone (GuidedView calls it). While it is gone, changes are read when it is back. */
  setShown: (on: boolean) => void
  /** Reads the project's scene list. Never two reads at once: a call during a read resolves after one more read that follows it. */
  loadList: () => Promise<void>
  openScene: (sceneId: string) => Promise<void>
  closeScene: () => void
  reload: () => Promise<void>
  dismissBanner: () => void
  dismissOrphan: (id: string) => void
  dismissJob: () => void

  // typed boxes
  typed: (kind: TypedKind, id: string) => string
  typedState: (kind: TypedKind, id: string) => { text: string; conflict: boolean; failed: boolean; committing: boolean; dirty: boolean }
  setTyped: (kind: TypedKind, id: string, text: string) => void
  keepMine: (kind: TypedKind, id: string) => void
  useTheirs: (kind: TypedKind, id: string) => void
  unsentLabels: () => string[]

  // the loop
  startQuestions: () => Promise<void>
  skipQuestions: () => Promise<void>
  reviewFileText: () => Promise<void>
  /** Ask me more / Show the scene plan with the typed answers; also Use my answers when the round was already submitted. */
  submitAnswers: (mode: Mode) => Promise<void>
  retry: (kind: 'questions' | 'plan') => Promise<void>
  redo: () => Promise<void>
  askMoreQuestions: () => Promise<void>
  beginPlanEdit: () => void
  savePlanEdit: () => Promise<void>
  changePlan: () => Promise<void>
  writeScene: () => Promise<void>
  stop: () => Promise<void>
  selectVersion: (versionId: string) => Promise<void>
  beginVersionEdit: () => void
  saveVersionEdit: () => Promise<void>
  askForChanges: (scope: 'whole' | 'part', range?: { from: number; to: number }) => Promise<void>
  writeAgain: () => Promise<void>
  decideChange: (accepted: number[]) => Promise<void>
  backToPlan: () => Promise<void>
  approve: (force?: boolean) => Promise<void>
  useFileText: (fileHash: string) => Promise<void>
  clearConflict: () => void
  retryContinuity: () => Promise<void>
  stopContinuity: () => Promise<void>
  // S4 (12.2, 12.4, 12.6)
  reopen: () => Promise<void>
  cancelReopen: () => Promise<void>
  updateContinuity: () => Promise<void>
  /** Update continuity from Story finished: the scene is not open, so it reads the scene itself and returns a sentence for the row. */
  updateSceneContinuity: (sceneId: string) => Promise<Banner | null>
  checkScene: () => Promise<void>
  setShowDismissed: (on: boolean) => void
  dismissFinding: (finding: GuidedSceneCheckFinding, dismissed: boolean) => Promise<void>
  /** Fix: sends the Fix note box as a part change of the finding's paragraphs (or the author's selection), with the finding's key. */
  askFix: (versionId: string, key: string, scope: 'whole' | 'part', range?: { from: number; to: number }) => Promise<void>
  /** Reads one superseded record (Earlier approvals, unfolded); cached while the scene stays open. */
  loadSuperseded: (approvalId: string) => Promise<void>
  undoItem: (item: GuidedContinuityItem) => Promise<void>
  beginItemEdit: (item: GuidedContinuityItem, initial: unknown) => void
  saveItemEdit: (item: GuidedContinuityItem) => Promise<void>
  /** The whole kept reply of a continuity step (replies/<id>.txt), or null when it cannot be read or the scene was left. */
  replyText: (replyId: string) => Promise<{ text: string; cut: boolean } | null>
  /** The text of a version (cached), or null when it cannot be read. */
  versionText: (versionId: string) => Promise<string | null>
}

// Typed boxes live outside the zustand state (they are class instances with their own change callback). The key holds the
// project, the scene, the kind and the id of the round, plan, version or item the text belongs to.
const cores = new Map<string, DraftCore>()
/** What a box's button did last, so Keep mine repeats it on the fresh ids. */
const lastMode = new Map<string, Mode>()
const lastScope = new Map<string, { scope: 'whole' | 'part'; range?: { from: number; to: number } }>()
/** Keep mine was pressed: the next commit of this box is explicit and goes on the fresh plan or item. */
const keeping = new Set<string>()

const keyOf = (folder: string, sceneId: string, kind: TypedKind, id: string): string => JSON.stringify([folder.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase(), sceneId, kind, id])
const parseKey = (key: string): { folder: string; sceneId: string; kind: TypedKind; id: string } => {
  const [folder, sceneId, kind, id] = JSON.parse(key) as [string, string, TypedKind, string]
  return { folder, sceneId, kind, id }
}

let refreshTimer: ReturnType<typeof setTimeout> | null = null
let listTimer: ReturnType<typeof setTimeout> | null = null
let epoch = 0
/** The project being read: the list belongs to it, so opening another scene does not drop a list on its way. */
let project = 0
/** The list read that runs now, with the one read that follows it (asked for while it ran). */
let listRun: { project: number; done: Promise<void>; next: Promise<void> | null } | null = null
/** The guided view is on screen; nothing else shows the list or the open scene. */
let viewShown = true
/** The list missed a change while the guided view was away. */
let listStale = false
/** The open scene missed a change while the guided view was away. */
let sceneStale = false
let catching = false
let catchAgain = false
let orphanSeq = 0

export const useGuidedScene = create<GuidedSceneState>((set, get) => {
  const bump = (): void => set((s) => ({ tick: s.tick + 1 }))

  const openOf = (): OpenScene | null => get().open

  /** Did the open scene (and project) stay the same since `ctx` was taken? */
  const still = (ctx: OpenScene, e0 = epoch): boolean => e0 === epoch && isOpenScene(get().open, ctx.folder, ctx.sceneId)

  const setBanner = (banner: Banner | null): void => set({ banner })

  // ---- typed boxes ---------------------------------------------------------------------------

  const coreFor = (kind: TypedKind, id: string): DraftCore | null => {
    const o = get().open
    if (!o) return null
    const key = keyOf(o.folder, o.sceneId, kind, id)
    let c = cores.get(key)
    if (!c) {
      c = new DraftCore('', (text) => commitTyped(key, text), bump)
      cores.set(key, c)
    }
    return c
  }

  /** Sends a typed box's text. The ids are the ones the box was typed for; the view is read now. */
  const commitTyped = async (key: string, text: string): Promise<CallOutcome> => {
    const { folder, sceneId, kind, id } = parseKey(key)
    const open = get().open
    const view = get().view
    if (!open || !view || !isOpenScene(open, folder, sceneId) || !view.index) return 'error'
    const ctx = { folder: open.folder, sceneId }
    const ix = view.index
    const fresh = (call: () => Promise<GuidedSceneResult>): Promise<CallOutcome> => callScene(ctx, call, key).then((r) => r.outcome)
    switch (kind) {
      case 'answers': {
        const last = lastRound(view)
        const round = view.rounds.find((r) => r.id === id)
        if (!last || last.id !== id || !round) {
          setBanner({ tone: 'warn', text: 'These questions are no longer the last ones. Your answers are kept; copy them if you need them.' })
          return 'error'
        }
        const sheet = parseSheet(text, round.questions.length)
        const problem = sheetProblem(sheet)
        if (problem) {
          setBanner({ tone: 'danger', text: problem })
          return 'error'
        }
        const mode = lastMode.get(key) ?? 'plan'
        const submit = submitOf(round, sheet, last.submitted)
        const req: GuidedSceneJobRequest = mode === 'more' ? { ...ctx, kind: 'questions', mode: 'more', submit } : { ...ctx, kind: 'plan', mode: 'answers', submit }
        set({ lastKind: mode === 'more' ? 'questions' : 'plan' })
        return fresh(() => invoke('guided:sceneJob', req))
      }
      case 'planNote': {
        const note = text.trim()
        if (!note) return 'error'
        return fresh(() => invoke('guided:sceneJob', { ...ctx, kind: 'plan', mode: 'change', basePlanId: id, note }))
      }
      case 'planEdit': {
        const base = view.plan
        const explicit = keeping.delete(key)
        // The plan changed on another screen: the typed form is kept, and only Keep mine sends it on the new plan.
        if (!base || (base.id !== id && !explicit)) return 'conflict'
        const r = planFromForm(parsePlanForm(text, base.plan), base.plan)
        if ('problem' in r) {
          setBanner({ tone: 'danger', text: r.problem })
          return 'error'
        }
        return fresh(() => invoke('guided:savePlan', { ...ctx, basePlanId: base.id, plan: r.plan }))
      }
      case 'versionEdit': {
        const base = await get().versionText(id)
        if (base === null) {
          setBanner({ tone: 'danger', text: 'That version could not be read, so your edit was not saved. It is kept here.' })
          return 'error'
        }
        return fresh(() => invoke('guided:saveVersion', { ...ctx, baseVersionId: id, text: textLikeBase(base, text) }))
      }
      case 'changeNote': {
        const meta = ix.versions.find((v) => v.id === id)
        const scope = lastScope.get(key) ?? { scope: 'whole' as const }
        const note = text.trim()
        if (!meta || !note) return 'error'
        const req: GuidedSceneJobRequest = { ...ctx, kind: 'change', versionId: id, textHash: meta.textHash, scope: scope.scope, note, ...(scope.scope === 'part' && scope.range ? { range: scope.range } : {}) }
        set({ lastKind: null })
        return fresh(() => invoke('guided:sceneJob', req))
      }
      case 'fixNote': {
        // A Fix is a part change with the suggestion as its note, plus the finding's key (12.6).
        const { versionId, key: findingKey } = parseFixNoteId(id)
        const meta = ix.versions.find((v) => v.id === versionId)
        const scope = lastScope.get(key) ?? { scope: 'whole' as const }
        const note = text.trim()
        if (!meta || !note) return 'error'
        const req: GuidedSceneJobRequest = { ...ctx, kind: 'change', versionId, textHash: meta.textHash, scope: scope.scope, note, ...(scope.scope === 'part' && scope.range ? { range: scope.range } : {}), findingKey }
        set({ lastKind: null })
        return fresh(() => invoke('guided:sceneJob', req))
      }
      case 'againNote': {
        const planId = ix.planSaved?.planId
        if (!planId) return 'error'
        return fresh(() => invoke('guided:sceneJob', { ...ctx, kind: 'draft', planId, again: { note: text.trim() } }))
      }
      case 'itemEdit': {
        const record = view.continuity
        const [approvalId, itemId] = id.split('/')
        const item = record?.items.find((i) => i.id === itemId)
        const explicit = keeping.delete(key)
        if (!record || !item || record.approvalId !== approvalId) return 'conflict'
        let typed: { rev: number; value: GuidedItemEdit }
        try {
          typed = JSON.parse(text) as { rev: number; value: GuidedItemEdit }
        } catch {
          return 'error'
        }
        // The item changed (an Undo or Edit elsewhere) since the author began: the typed value waits for Keep mine.
        if (item.rev !== typed.rev && !explicit) return 'conflict'
        return fresh(() => invoke('guided:editItem', { ...ctx, approvalId, itemId, itemRev: item.rev, value: typed.value }))
      }
    }
  }

  /**
   * Typed boxes whose round, plan, version or item is gone: shown once as "Not sent", with Copy. `answered` is the box whose
   * send was just answered; a box whose send still runs is left alone until its own answer comes.
   */
  const reconcileTyped = (view: GuidedSceneView, answered?: { key: string; ok: boolean }): void => {
    const gone: Orphan[] = []
    for (const [key, core] of [...cores]) {
      const p = parseKey(key)
      if (!isOpenScene({ folder: view.folder, sceneId: view.sceneId }, p.folder, p.sceneId)) continue
      if (!typedOwnerGone(p.kind, p.id, view)) continue
      const own = answered?.key === key ? answered : null
      if (core.committing && !own) continue
      if ((core.dirty || own?.ok === false) && core.draft.trim() !== '') {
        const readable = typedReadable(p.kind, p.id, core.draft, view)
        if (readable.trim() !== '') gone.push({ id: `o${++orphanSeq}`, label: typedLabel(p.kind), text: readable })
      }
      cores.delete(key)
      lastMode.delete(key)
      lastScope.delete(key)
    }
    if (gone.length > 0) set((s) => ({ orphans: [...s.orphans, ...gone] }))
  }

  // ---- views and text ------------------------------------------------------------------------

  /** Takes a view (a result, an event's reload) if it is for the open scene and not older than the one shown. */
  const takeView = (ctx: OpenScene, view: GuidedSceneView, answered?: { key: string; ok: boolean }): boolean => {
    if (!still(ctx) || !acceptView(get().open, get().view, view)) return false
    set({ view, loading: false, loadError: null })
    reconcileTyped(view, answered)
    void syncText()
    return true
  }

  /** The version the screen shows: the one being written, else the active one. */
  const wantedVersion = (): string | null => {
    const job = get().job
    if (job && job.kind === 'draft' && job.versionId && (job.status === 'queued' || job.status === 'waiting' || job.status === 'writing')) return job.versionId
    return get().view?.index?.activeVersion ?? null
  }

  const applyAnswer = (ctx: OpenScene, versionId: string, answer: { text: string; from: number; length: number; live: boolean; textHash: string | null }): number | null => {
    if (!still(ctx) || wantedVersion() !== versionId) return null
    const step = applyVersionAnswer(get().text, versionId, answer)
    set({ text: step.next })
    return step.catchUp
  }

  /** Reads a version's text whole (opening, a finished draft). */
  const readWhole = async (ctx: OpenScene, versionId: string): Promise<void> => {
    try {
      const a = await invoke('guided:versionText', ctx.folder, ctx.sceneId, versionId)
      applyAnswer(ctx, versionId, a)
      if (!a.live) set((s) => ({ texts: { ...s.texts, [versionId]: a.text } }))
    } catch (e) {
      if (!still(ctx)) return
      setBanner({ tone: 'danger', text: `The version could not be read: ${errorMessage(e)}` })
      // The placeholder goes, so the next view reads it again.
      if (get().text.versionId === versionId && get().text.reading) set({ text: noVersionText() })
    }
  }

  /** After a gap: asks for the text after what is held, one request at a time; chunks that come meanwhile are applied by offset. */
  const catchUp = async (ctx: OpenScene, versionId: string): Promise<void> => {
    if (catching) {
      catchAgain = true
      return
    }
    catching = true
    try {
      let rounds = 0
      do {
        catchAgain = false
        const have = get().text
        const from = have.versionId === versionId ? have.text.length : 0
        const a = await invoke('guided:versionText', ctx.folder, ctx.sceneId, versionId, from).catch(() => null)
        if (!a || !still(ctx) || wantedVersion() !== versionId) return
        // A gap that main cannot fill (its answer starts after what we hold) is not asked for again and again.
        if (applyAnswer(ctx, versionId, a) !== null) return
        rounds++
      } while (catchAgain && rounds < 5)
    } finally {
      catching = false
    }
  }

  /** Makes the text on screen the wanted version's: read whole when another version is wanted. */
  const syncText = async (): Promise<void> => {
    const ctx = openOf()
    if (!ctx) return
    const want = wantedVersion()
    if (!want) {
      if (get().text.versionId !== null) set({ text: noVersionText() })
      return
    }
    const have = get().text
    if (have.versionId === want) {
      // A finished version that was shown while it was live is read once more, whole: the file is the authority.
      const finished = get().view?.index?.versions.some((v) => v.id === want) ?? false
      if (have.live && finished && !(get().job && get().job?.versionId === want && get().job?.status === 'writing')) await readWhole(ctx, want)
      return
    }
    set({ text: { versionId: want, text: '', live: false, textHash: null, reading: true } })
    await readWhole(ctx, want)
  }

  // ---- calls ---------------------------------------------------------------------------------

  /** One changing call: the result is applied only for the scene still open; the rest only refreshes the list row. `key`: the typed box it sends. */
  const callScene = async (ctx: OpenScene, call: () => Promise<GuidedSceneResult>, key?: string): Promise<{ outcome: CallOutcome; res: GuidedSceneResult | null }> => {
    const e0 = epoch
    set((s) => ({ calling: s.calling + 1, banner: null }))
    let res: GuidedSceneResult | null = null
    try {
      res = await call()
    } catch (e) {
      if (still(ctx, e0)) {
        setBanner({ tone: 'danger', text: errorMessage(e) })
        const shown = get().view
        if (key && shown) reconcileTyped(shown, { key, ok: false })
      }
      set((s) => ({ calling: Math.max(0, s.calling - 1) }))
      return { outcome: 'error', res: null }
    }
    set((s) => ({ calling: Math.max(0, s.calling - 1) }))
    if (!still(ctx, e0)) {
      // The author left the scene: only its row in the list changes.
      scheduleList()
      // `res: null`: a late answer is unusable by callers (no conflict panel, no item marks); the typed box keeps its text by the outcome.
      return { outcome: outcomeOf(res), res: null }
    }
    const view = resultView(res)
    const answered = key ? { key, ok: res.ok } : undefined
    const taken = view ? takeView(ctx, view, answered) : false
    // The view on screen may already be newer than the answer.
    const shown = get().view
    if (!taken && answered && shown) reconcileTyped(shown, answered)
    if (res.ok) {
      set({ conflict: null })
      if (res.job) followJob(ctx, res.job)
      for (const w of res.warnings) toast.warning(w)
    } else {
      const banner = resultBanner(res)
      if (banner) setBanner(banner)
      if (res.reason === 'gone' || res.reason === 'damaged') void get().reload()
      // S4: a refusal may carry warnings too (the old record could not be settled).
      for (const w of res.warnings ?? []) toast.warning(w)
    }
    scheduleList()
    return { outcome: outcomeOf(res), res }
  }

  /** The job a call started: followed like an event of it. */
  const followJob = (ctx: OpenScene, job: GuidedSceneJob): void => {
    if (isOpenScene(ctx, job.folder, job.sceneId)) onSceneJob(job)
  }

  /** A job ended: read the scene again, then forget a job that has nothing more to say. */
  const jobEnded = async (ctx: OpenScene, job: GuidedSceneJob): Promise<void> => {
    await get().reload()
    if (!still(ctx)) return
    if (job.status === 'error') {
      // Kept until Retry or Dismiss (the reply and the error are shown with it).
      return
    }
    if (get().job?.id === job.id) set({ job: null })
    void invoke('guided:dismiss', job.id).catch(() => undefined)
    scheduleList()
  }

  const onSceneJob = (job: GuidedSceneJob): void => {
    const open = get().open
    if (!open || !sameFolder(open.folder, job.folder)) return
    if (job.sceneId !== open.sceneId) {
      // Another scene's job (the continuity job's `then`, or a job started on another screen): only the strip and the list.
      const live = job.status === 'queued' || job.status === 'waiting' || job.status === 'writing'
      set({ elsewhere: live ? job : get().elsewhere?.id === job.id ? null : get().elsewhere })
      if (!live) scheduleList()
      return
    }
    if (!acceptJob(open, get().job, job)) return
    const prev = get().job
    // A new job replaces one that ended with an error: that one is forgotten now (its error was shown until this).
    if (prev && prev.id !== job.id && prev.status === 'error') void invoke('guided:dismiss', prev.id).catch(() => undefined)
    set({ job })
    if (job.stream && job.kind === 'draft') {
      const have = get().text
      const base: VersionText = have.versionId === job.stream.versionId ? have : { versionId: job.stream.versionId, text: '', live: true, textHash: null }
      const step = applyChunk({ ...base, live: true }, job.stream)
      if (wantedVersion() === job.stream.versionId) set({ text: step.next })
      if (step.catchUp !== null) void catchUp(open, job.stream.versionId)
    } else if (job.kind === 'draft' && job.versionId && get().text.versionId !== job.versionId && (job.status === 'writing' || job.status === 'waiting' || job.status === 'queued')) {
      // A draft began: its text starts empty (an earlier chunk, if one was missed, is caught up when the next one arrives).
      set({ text: { versionId: job.versionId, text: '', live: true, textHash: null } })
    }
    if (job.status === 'done' || job.status === 'stopped' || job.status === 'error') {
      if (prev?.id !== job.id || prev.status !== job.status) void jobEnded(open, job)
    }
  }

  const onSceneChanged = (c: { folder: string; sceneId: string; summary: GuidedSceneSummary | null }): void => {
    const open = get().open
    const list = get().list
    const act = sceneChangeAction(open, get().view, list?.scenes[c.sceneId], c)
    if (act.row === 'set' && list && c.summary) {
      // A single event summary leaves writtenBefore out: the row keeps what the list gave it until the list is read again.
      const kept = c.summary.writtenBefore === undefined ? list.scenes[c.sceneId]?.writtenBefore : c.summary.writtenBefore
      const row = kept === undefined ? c.summary : { ...c.summary, writtenBefore: kept }
      set({ list: { ...list, scenes: { ...list.scenes, [c.sceneId]: row } } })
    }
    else if (act.row === 'remove' && list) {
      const { [c.sceneId]: _gone, ...rest } = list.scenes
      void _gone
      set({ list: { ...list, scenes: rest } })
    }
    // With no scene open the event is not used, but a view that is away reads the list when it is back.
    if (act.row !== 'ignore' || (!viewShown && sameFolder(c.folder, get().folder))) scheduleList()
    if (act.reload) scheduleRefresh()
  }

  /** Reads the list shortly: a call and the event it causes, or a burst of events, share one read. */
  const scheduleList = (): void => {
    if (!viewShown) {
      listStale = true
      return
    }
    if (listTimer) clearTimeout(listTimer)
    listTimer = setTimeout(() => {
      listTimer = null
      void get().loadList()
    }, 250)
  }

  /** Reads the open scene shortly; while the guided view is away, once when it is back. */
  const scheduleRefresh = (): void => {
    if (!viewShown) {
      sceneStale = true
      return
    }
    if (refreshTimer) clearTimeout(refreshTimer)
    refreshTimer = setTimeout(() => {
      refreshTimer = null
      void get().reload()
    }, 200)
  }

  /** A request builder for the buttons that need only the open scene and its view. */
  const send = async (build: (ctx: OpenScene, view: GuidedSceneView) => GuidedSceneJobRequest | null, kind?: 'questions' | 'plan'): Promise<void> => {
    const open = get().open
    const view = get().view
    if (!open || !view) return
    const req = build(open, view)
    if (!req) return
    if (kind) set({ lastKind: kind })
    await callScene(open, () => invoke('guided:sceneJob', req))
  }

  return {
    folder: null,
    list: null,
    listError: null,
    open: null,
    view: null,
    loading: false,
    loadError: null,
    job: null,
    elsewhere: null,
    lastKind: null,
    text: noVersionText(),
    texts: {},
    banner: null,
    conflict: null,
    refusedUndo: {},
    orphans: [],
    calling: 0,
    tick: 0,
    showDismissed: false,
    superseded: {},

    init: once(async () => {
      on('guided:sceneJob', onSceneJob)
      on('guided:sceneChanged', onSceneChanged)
      on('guided:changed', (c) => {
        if (!sameFolder(c.folder, get().folder)) return
        scheduleList()
        // kind 'scenes': a scene's guided files changed (a story-only change has no kind or 'story').
        if (c.kind === 'scenes' && get().open) scheduleRefresh()
      })
      on('novel:changed', (e) => {
        if (!sameFolder(e.folder, get().folder)) return
        scheduleList()
        // The scene file may have changed (Changed since approval, the file's words and journal).
        if (get().open && !(get().job && get().job?.status === 'writing')) scheduleRefresh()
      })
      useNovel.subscribe((s) => {
        if ((s.folder ?? null) !== get().folder) get().enter(s.folder ?? null)
      })
      get().enter(useNovel.getState().folder ?? null)
    }),

    enter: (folder) => {
      epoch++
      project++
      listStale = false
      sceneStale = false
      cores.clear()
      lastMode.clear()
      lastScope.clear()
      catching = false
      catchAgain = false
      if (refreshTimer) clearTimeout(refreshTimer)
      if (listTimer) clearTimeout(listTimer)
      refreshTimer = null
      listTimer = null
      keeping.clear()
      set({ folder, list: null, listError: null, open: null, view: null, loading: false, loadError: null, job: null, elsewhere: null, lastKind: null, text: noVersionText(), texts: {}, banner: null, conflict: null, refusedUndo: {}, orphans: [], calling: 0, tick: 0, showDismissed: false, superseded: {} })
      if (folder) void get().loadList()
    },

    setShown: (on) => {
      viewShown = on
      if (!on) return
      if (listStale) void get().loadList()
      // The scene stays open behind the other panes, and the finished story's Update continuity sends the file hash of its view.
      // When the scene loop is the pane shown, it has asked for this read already.
      if (sceneStale) void get().reload()
    },

    loadList: async () => {
      const folder = get().folder
      if (!folder) return
      const p0 = project
      // The read that runs may have passed the change already: one more read follows it, shared by all who ask meanwhile.
      if (listRun?.project === p0) return (listRun.next ??= listRun.done.then(() => (p0 === project ? get().loadList() : undefined)))
      listStale = false
      const read = async (): Promise<void> => {
        try {
          const list = await invoke('guided:scenes', folder)
          if (p0 === project) set({ list, listError: null })
        } catch (e) {
          if (p0 === project) set({ listError: errorMessage(e) })
        }
        if (listRun === run) listRun = null
      }
      const run: NonNullable<typeof listRun> = { project: p0, done: Promise.resolve(), next: null }
      listRun = run
      run.done = read()
      return run.done
    },

    openScene: async (sceneId) => {
      const folder = get().folder
      if (!folder) return
      const cur = get().open
      if (cur && cur.sceneId === sceneId && sameFolder(cur.folder, folder)) {
        void get().reload()
        return
      }
      const e0 = ++epoch
      sceneStale = false
      set({ open: { folder, sceneId }, view: null, loading: true, loadError: null, job: null, text: noVersionText(), banner: null, conflict: null, refusedUndo: {}, showDismissed: false, superseded: {} })
      const ctx = { folder, sceneId }
      try {
        const [view, jobs] = await Promise.all([invoke('guided:scene', folder, sceneId), invoke('guided:sceneJobs', folder).catch(() => [] as GuidedSceneJob[])])
        if (e0 !== epoch) return
        const mine = jobs.filter((j) => j.sceneId === sceneId)
        const live = mine.find((j) => j.status === 'queued' || j.status === 'waiting' || j.status === 'writing')
        const failed = mine.filter((j) => j.status === 'error').sort((a, b) => b.startedAt - a.startedAt)[0]
        const job = live ?? failed ?? (view.job && view.job.sceneId === sceneId ? view.job : null)
        const other = jobs.find((j) => j.sceneId !== sceneId && (j.status === 'queued' || j.status === 'waiting' || j.status === 'writing')) ?? null
        set({ job, elsewhere: other })
        takeView(ctx, view)
      } catch (e) {
        if (e0 === epoch) set({ loading: false, loadError: errorMessage(e) })
      }
    },

    closeScene: () => {
      epoch++
      set({ open: null, view: null, job: null, text: noVersionText(), banner: null, conflict: null, loading: false, loadError: null, showDismissed: false, superseded: {} })
    },

    reload: async () => {
      const open = get().open
      if (!open) return
      sceneStale = false
      const ctx = { ...open }
      try {
        const view = await invoke('guided:scene', ctx.folder, ctx.sceneId)
        takeView(ctx, view)
        const j = get().job
        // A job that is not live any more is forgotten unless it failed (its error and reply stay until Dismiss or Retry).
        if (j && still(ctx) && j.status !== 'error' && j.status !== 'queued' && j.status !== 'waiting' && j.status !== 'writing') set({ job: null })
      } catch (e) {
        if (still(ctx) && !get().view) set({ loading: false, loadError: errorMessage(e) })
      }
    },

    dismissBanner: () => set({ banner: null }),
    dismissOrphan: (id) => set((s) => ({ orphans: s.orphans.filter((o) => o.id !== id) })),

    dismissJob: () => {
      const j = get().job
      if (!j) return
      set({ job: null })
      void invoke('guided:dismiss', j.id).catch(() => undefined)
    },

    // ---- typed boxes ----
    typed: (kind, id) => {
      void get().tick
      const o = get().open
      return o ? (cores.get(keyOf(o.folder, o.sceneId, kind, id))?.draft ?? '') : ''
    },

    typedState: (kind, id) => {
      const o = get().open
      const c = o ? cores.get(keyOf(o.folder, o.sceneId, kind, id)) : undefined
      return { text: c?.draft ?? '', conflict: c?.conflict ?? false, failed: c?.failed ?? false, committing: c?.committing ?? false, dirty: c?.dirty ?? false }
    },

    setTyped: (kind, id, text) => {
      const c = coreFor(kind, id)
      if (!c) return
      if (text === '' && !c.dirty && !c.conflict) return
      c.type(text)
    },

    keepMine: (kind, id) => {
      const o = get().open
      const c = coreFor(kind, id)
      if (!o || !c) return
      // Explicit: the typed text goes on the fresh ids (a new round for answers, the new plan, the item as it is now).
      keeping.add(keyOf(o.folder, o.sceneId, kind, id))
      c.keepMine()
    },

    useTheirs: (kind, id) => {
      const o = get().open
      if (!o) return
      const key = keyOf(o.folder, o.sceneId, kind, id)
      cores.get(key)?.discardMine()
      cores.delete(key)
      lastMode.delete(key)
      lastScope.delete(key)
      bump()
    },

    unsentLabels: () => {
      const out: string[] = []
      for (const [key, core] of cores) {
        if (!(core.dirty && core.draft.trim() !== '')) continue
        const p = parseKey(key)
        const loc = sceneLocation(useNovel.getState().state?.outline ?? null, p.sceneId)
        if (p.kind === 'answers' && !sheetHasText(parseStoredSheet(core.draft))) continue
        out.push(`${typedLabel(p.kind)}${loc ? ` (Chapter ${loc.chapterNo}, Scene ${loc.sceneNo})` : ''}`)
      }
      return out
    },

    // ---- the loop ----
    startQuestions: () => send((c) => ({ ...c, kind: 'questions', mode: 'first' }), 'questions'),

    skipQuestions: () => send((c) => ({ ...c, kind: 'plan', mode: 'skip' }), 'plan'),

    reviewFileText: async () => {
      const open = get().open
      const view = get().view
      if (!open || !view) return
      const { res } = await callScene(open, () => invoke('guided:importFile', { ...open, fileHash: view.file.hash }))
      if (res && !res.ok && res.reason === 'conflict') set({ conflict: { action: 'import', cause: res.cause, message: res.message, disk: res.disk, canForce: false } })
    },

    submitAnswers: async (mode) => {
      const view = get().view
      const last = lastRound(view)
      const c = last ? coreFor('answers', last.id) : null
      if (!view || !last || !c) return
      const o = get().open
      if (!o) return
      // Untouched boxes are an empty sheet: every question is left to the model.
      if (!c.dirty && !c.conflict) c.type(serializeSheet(emptySheet(view.rounds.find((r) => r.id === last.id)?.questions.length ?? 0)))
      // The sheet is built from the typed boxes; boxes the author did not touch are still sent (blank), so each question has an answer.
      lastMode.set(keyOf(o.folder, o.sceneId, 'answers', last.id), mode)
      // After a stale answer the typed text waits: this is Use my answers, so it goes on the fresh (already answered) round as a new one.
      if (c.conflict) {
        get().keepMine('answers', last.id)
        return
      }
      await c.flush()
    },

    retry: (kind) =>
      send((c, view) => {
        const last = lastRound(view)
        if (!last) return null
        return kind === 'questions' ? { ...c, kind: 'questions', mode: 'retry', roundId: last.id } : { ...c, kind: 'plan', mode: 'retry', roundId: last.id, basePlanId: null }
      }, kind),

    redo: () =>
      send((c, view) => {
        const last = lastRound(view)
        const ix = view.index
        if (ix?.step === 'questions' && last) return { ...c, kind: 'questions', mode: 'redo', roundId: last.id }
        if (ix?.step === 'plan' && ix.activePlan) return { ...c, kind: 'plan', mode: 'redo', roundId: last?.id ?? null, basePlanId: ix.activePlan }
        return null
      }),

    askMoreQuestions: () =>
      send((c, view) => {
        const last = view.rounds.find((r) => r.id === lastRound(view)?.id)
        return last ? askMoreFromPlanRequest(c.folder, c.sceneId, last) : null
      }, 'questions'),

    beginPlanEdit: () => {
      const view = get().view
      const plan = view?.plan
      if (!plan) return
      const c = coreFor('planEdit', plan.id)
      if (c && !c.dirty) c.type(JSON.stringify(planFormOf(plan.plan)))
    },

    savePlanEdit: async () => {
      const plan = get().view?.plan
      if (!plan) return
      await coreFor('planEdit', plan.id)?.flush()
    },

    changePlan: async () => {
      const plan = get().view?.plan
      if (!plan) return
      set({ lastKind: 'plan' })
      await coreFor('planNote', plan.id)?.flush()
    },

    writeScene: async () => {
      const open = get().open
      const view = get().view
      const planId = view?.index?.activePlan
      if (!open || !view || !planId) return
      // The outline fields as the screen shows them now; the project state is read again after a conflict, so Write this scene again passes.
      const loc = sceneLocation(useNovel.getState().state?.outline ?? null, open.sceneId)
      if (!loc) {
        setBanner({ tone: 'danger', text: 'This scene is no longer in the outline.' })
        return
      }
      const shown = outlineShownOf(loc.scene)
      const planBeats = view.plan ? planToBeats(view.plan.plan) : ''
      const { res } = await callScene(open, () => invoke('guided:writeScene', { ...open, planId, shown }))
      if (res && !res.ok && res.reason === 'conflict') {
        await useNovel.getState().reloadState()
        const now = sceneLocation(useNovel.getState().state?.outline ?? null, open.sceneId)?.scene.beats ?? ''
        set({ conflict: { action: 'write', cause: res.cause, message: res.message, canForce: true, outline: { plan: planBeats, now } } })
      }
    },

    stop: async () => {
      const job = get().job
      if (!job) return
      try {
        await invoke('guided:abort', job.id)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    selectVersion: async (versionId) => {
      const open = get().open
      if (!open) return
      await callScene(open, () => invoke('guided:selectVersion', { ...open, versionId }))
    },

    beginVersionEdit: () => {
      const id = get().view?.index?.activeVersion
      const text = get().text
      if (!id || text.versionId !== id || text.live || text.reading) return
      const c = coreFor('versionEdit', id)
      // The editor works on LF text; the version's own line ending comes back when it is saved.
      if (c && !c.dirty) c.type(text.text.replace(/\r\n?/g, '\n'))
    },

    saveVersionEdit: async () => {
      const id = get().view?.index?.activeVersion
      if (!id) return
      await coreFor('versionEdit', id)?.flush()
    },

    askForChanges: async (scope, range) => {
      const o = get().open
      const id = get().view?.index?.activeVersion
      if (!o || !id) return
      lastScope.set(keyOf(o.folder, o.sceneId, 'changeNote', id), { scope, range })
      await coreFor('changeNote', id)?.flush()
    },

    writeAgain: async () => {
      const id = get().view?.index?.activeVersion
      if (!id) return
      set({ lastKind: null })
      const c = coreFor('againNote', id)
      if (!c) return
      // An empty note is allowed: the box is marked as typed so that it is sent.
      if (!c.dirty && !c.conflict) c.type(c.draft)
      await c.flush()
    },

    decideChange: async (accepted) => {
      const open = get().open
      const change = get().view?.change
      if (!open || !change) return
      await callScene(open, () => invoke('guided:decideChange', { ...open, changeId: change.id, accepted }))
    },

    backToPlan: async () => {
      const open = get().open
      const view = get().view
      if (!open || !view) return
      await callScene(open, () => invoke('guided:backToPlan', { ...open, versionId: view.index?.activeVersion ?? null }))
    },

    approve: async (force) => {
      const open = get().open
      const view = get().view
      const ix = view?.index
      const meta = ix?.versions.find((v) => v.id === ix.activeVersion)
      if (!open || !view || !meta) return
      const { res } = await callScene(open, () => invoke('guided:approve', { ...open, versionId: meta.id, textHash: meta.textHash, ...(force ? { force: true } : {}) }))
      if (res && !res.ok && res.reason === 'conflict') set({ conflict: { action: 'approve', cause: res.cause, message: res.message, disk: res.disk, canForce: res.canForce } })
    },

    useFileText: async (fileHash) => {
      const open = get().open
      if (!open) return
      await callScene(open, () => invoke('guided:importFile', { ...open, fileHash }))
    },

    clearConflict: () => set({ conflict: null }),

    retryContinuity: async () => {
      const open = get().open
      const approvalId = get().view?.index?.approved?.id
      if (!open || !approvalId) return
      await callScene(open, () => invoke('guided:sceneJob', { ...open, kind: 'continuity', approvalId }))
    },

    stopContinuity: async () => {
      const open = get().open
      const approvalId = get().view?.index?.approved?.id
      if (!open || !approvalId) return
      await callScene(open, () => invoke('guided:stopContinuity', { ...open, approvalId }))
    },

    reopen: async () => {
      const open = get().open
      const view = get().view
      const approved = view?.index?.approved
      if (!open || !view || !approved) return
      // The approval id and the scene file's hash the screen showed: main refuses (stale) when either moved.
      await callScene(open, () => invoke('guided:reopen', { ...open, approvalId: approved.id, fileHash: view.file.hash }))
    },

    cancelReopen: async () => {
      const open = get().open
      const reopened = get().view?.index?.reopened
      if (!open || !reopened) return
      await callScene(open, () => invoke('guided:cancelReopen', { ...open, approvalId: reopened.approval.id }))
    },

    updateContinuity: async () => {
      const open = get().open
      const view = get().view
      const approved = view?.index?.approved
      if (!open || !view || !approved) return
      const { res } = await callScene(open, () => invoke('guided:updateContinuity', { ...open, approvalId: approved.id, fileHash: view.file.hash }))
      // The refusal is shown once: a real hash conflict by the panel, the rest by the banner with Open in the Editor.
      const shown = res ? updateRefusalView(res) : null
      if (res && !res.ok && shown) {
        set({ banner: shown.banner })
        if (shown.panel && res.reason === 'conflict') set({ conflict: { action: 'update', cause: res.cause, message: res.message, canForce: false } })
      }
    },

    updateSceneContinuity: async (sceneId) => {
      const folder = get().folder
      if (!folder) return null
      const open = get().open
      // The open scene goes through the normal path (its view, its conflict panel).
      if (open && open.sceneId === sceneId && sameFolder(open.folder, folder)) {
        await get().updateContinuity()
        return null
      }
      const e0 = epoch
      try {
        // A newer engine puts the approval id and the file's hash on the list row: no extra read. An older one omits them.
        const row = get().list?.scenes[sceneId]
        let approvalId: string
        let fileHash: string
        if (row && row.step === 'approved' && typeof row.approvalId === 'string' && typeof row.fileHash === 'string') {
          approvalId = row.approvalId
          fileHash = row.fileHash
        } else {
          const view = await invoke('guided:scene', folder, sceneId)
          const approved = view.index?.approved
          if (!approved) return { tone: 'warn', text: 'This scene is not approved any more.' }
          const check = checkSceneAction(sceneActionFacts(view), 'updateContinuity', isLiveSceneJob(view.job))
          if (!check.ok) return { tone: 'warn', text: check.message }
          approvalId = approved.id
          fileHash = view.file.hash
        }
        const res = await invoke('guided:updateContinuity', { folder, sceneId, approvalId, fileHash })
        if (e0 === epoch) scheduleList()
        if (!res.ok) for (const w of res.warnings ?? []) toast.warning(w)
        return res.ok ? null : resultBanner(res)
      } catch (e) {
        return { tone: 'danger', text: errorMessage(e) }
      }
    },

    checkScene: () =>
      send((c, view) => {
        const ix = view.index
        const meta = ix?.versions.find((v) => v.id === ix.activeVersion)
        if (!meta) return null
        return { ...c, kind: 'check', versionId: meta.id, textHash: meta.textHash }
      }),

    setShowDismissed: (on) => set({ showDismissed: on }),

    dismissFinding: async (finding, dismissed) => {
      const open = get().open
      if (!open) return
      const ctx = { ...open }
      // The Editor's Checks tab shares .rulz/checks.json: the novel store saves it and keeps its own list in step.
      await useNovel.getState().dismissFinding(ctx.sceneId, finding, dismissed)
      if (still(ctx)) await get().reload()
    },

    askFix: async (versionId, key, scope, range) => {
      const o = get().open
      if (!o) return
      const id = fixNoteId(versionId, key)
      lastScope.set(keyOf(o.folder, o.sceneId, 'fixNote', id), { scope, range })
      await coreFor('fixNote', id)?.flush()
    },

    loadSuperseded: async (approvalId) => {
      const open = get().open
      if (!open || get().superseded[approvalId]) return
      const ctx = { ...open }
      set((s) => ({ superseded: { ...s.superseded, [approvalId]: 'loading' } }))
      let answer: { record: GuidedSupersededRecord | null; damaged: string | null }
      try {
        answer = await invoke('guided:supersededRecord', ctx.folder, ctx.sceneId, approvalId)
      } catch (e) {
        answer = { record: null, damaged: errorMessage(e) }
      }
      // A late answer for a scene that was left is dropped.
      if (!still(ctx)) return
      set((s) => ({ superseded: { ...s.superseded, [approvalId]: answer } }))
    },

    undoItem: async (item) => {
      const open = get().open
      const record = get().view?.continuity
      if (!open || !record) return
      const { res } = await callScene(open, () => invoke('guided:undoItem', { ...open, approvalId: record.approvalId, itemId: item.id, itemRev: item.rev }))
      if (res && !res.ok && res.reason === 'conflict' && res.cause === 'changed') {
        // The target changed since it was saved: Undo is off for this item, Edit is offered instead.
        set((s) => ({ refusedUndo: { ...s.refusedUndo, [item.id]: true }, conflict: { action: 'item', cause: res.cause, message: res.message, canForce: false, itemId: item.id } }))
      }
    },

    beginItemEdit: (item, initial) => {
      const record = get().view?.continuity
      if (!record) return
      const c = coreFor('itemEdit', `${record.approvalId}/${item.id}`)
      // The item's rev goes with the text: an edit begun on an older rev waits for Keep mine.
      if (c && !c.dirty) c.type(JSON.stringify({ rev: item.rev, value: initial }))
    },

    saveItemEdit: async (item) => {
      const record = get().view?.continuity
      if (!record) return
      await coreFor('itemEdit', `${record.approvalId}/${item.id}`)?.flush()
    },

    replyText: async (replyId) => {
      const open = get().open
      if (!open) return null
      const ctx = { ...open }
      try {
        const r = await invoke('guided:replyText', ctx.folder, ctx.sceneId, replyId)
        return still(ctx) ? r : null
      } catch (e) {
        if (still(ctx)) setBanner({ tone: 'danger', text: `The reply could not be read: ${errorMessage(e)}` })
        return null
      }
    },

    versionText: async (versionId) => {
      const cached = get().texts[versionId]
      if (cached !== undefined) return cached
      const shown = get().text
      if (shown.versionId === versionId && !shown.live && !shown.reading) return shown.text
      const open = get().open
      if (!open) return null
      try {
        const a = await invoke('guided:versionText', open.folder, open.sceneId, versionId)
        if (!a.live) set((s) => ({ texts: { ...s.texts, [versionId]: a.text } }))
        return a.text
      } catch {
        return null
      }
    }
  }
})

/** What the open scene's buttons offer now (sceneActions, and the local conditions of the lib). */
export function useSceneCan(): SceneCan {
  const view = useGuidedScene((s) => s.view)
  const job = useGuidedScene((s) => s.job)
  const tick = useGuidedScene((s) => s.tick)
  return useMemo(() => {
    const last = lastRound(view)
    const typed = last ? useGuidedScene.getState().typed('answers', last.id) : ''
    return sceneCan(view, job, { mineForLastRound: hasMineForLastRound(view, typed) })
    // The typed boxes change without the view changing: `tick` says so.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, job, tick])
}
