import { toast } from 'sonner'
import { create } from 'zustand'
import { findScene } from '@shared/novelOutline'
import {
  GUIDED_PHONE_UPDATE_MESSAGE,
  type GuidedBookFormat,
  type GuidedBookPreview,
  type GuidedSceneChange,
  type GuidedSceneResult,
  type GuidedStory
} from '@shared/guided'
import {
  GUIDED_SCENE_STALE_MESSAGE,
  planToBeats,
  sceneActions,
  type GuidedOutlineShown,
  type GuidedSceneJob,
  type GuidedSceneJobRequest,
  type GuidedSceneList,
  type GuidedSceneSummary,
  type GuidedScenePlan,
  type GuidedSceneView,
  type GuidedSupersededRecord
} from '@shared/guidedScene'
import {
  activeRound,
  askKey,
  BOOK_SHARE_LIMIT,
  bookFields,
  bookShown,
  bookTooLongMessage,
  buildAnswers,
  catchUpText,
  bookDraftKey,
  settingsDraftKey,
  draftKey,
  draftPrefix,
  earlierKey,
  isHere,
  isSceneJobLive,
  itemNoOp,
  itemEdit,
  itemOwnerId,
  newerSummary,
  outlineShown,
  ownerNow,
  rangeOffsets,
  sameFolder,
  sceneError,
  settleDrafts,
  streamStep,
  viewLostFile,
  viewNotOlder,
  type AskKind,
  type DraftField,
  type LiveText,
  type NotSent,
  type ParagraphRange,
  type SceneDraft
} from '../lib/guidedScene'
import { mimeOf } from '../lib/manuscript'
import { link } from '../lib/remote'
import { shareText } from '../lib/share'
import { guidedKept, keepGuided, onGuidedRead } from './guidedKeep'
import { useProject } from './project'

/** An Approve that found the scene file changed (or unsaved edits on the computer): both values, and the author chooses. */
export interface ApproveConflict {
  cause: 'file' | 'journal'
  message: string
  versionId: string
  textHash: string
  canForce: boolean
  disk: { hash: string; words: number; text: string } | null
}

/** Write this scene found the scene's plan fields changed elsewhere: both values, and the author chooses. */
export interface OutlineConflict {
  planId: string
  message: string
  /** What the outline holds now. */
  theirs: GuidedOutlineShown
  /** What the plan would write. */
  mine: string
}

interface Sent {
  key: string
  text: string
  youDecide: boolean
}

interface SceneStore {
  folder: string | null
  /** False once the computer refused a scene channel (0.53.0 or older): the loop shows the update line (11.8). */
  supported: boolean
  /** False once the computer refused an S4 call (0.54.0): Reopen, Update continuity, Check and the book show the update line. */
  s4: boolean
  list: GuidedSceneList | null
  listLoaded: boolean
  openId: string | null
  view: GuidedSceneView | null
  viewLoading: boolean
  loadError: string
  jobs: Record<string, GuidedSceneJob>
  ownJobs: string[]
  /** What each submitted round was asked for (a later Retry), in memory. */
  asked: Record<string, AskKind>
  /** Finished version texts (written once, so they can be kept). */
  texts: Record<string, string>
  /** The text of the version being drafted, as it streams. */
  live: LiveText | null
  busy: boolean
  drafts: Record<string, SceneDraft>
  notSent: NotSent[]
  selection: ParagraphRange
  raw: { title: string; text: string; cut?: boolean } | null
  changeOpen: boolean
  versionsOpen: boolean
  approveConflict: ApproveConflict | null
  outlineConflict: OutlineConflict | null
  /** Ended jobs the author has dismissed from the strip. */
  hidden: string[]
  /** S4: the story settings sheet. */
  settingsOpen: boolean
  /** S4: choosing the paragraphs of a part (Ask for changes, Fix). */
  picking: boolean
  /** S4: Show dismissed findings. */
  showDismissed: boolean
  /** S4: the approval whose earlier record is open (Earlier approvals), and the records read so far. */
  earlierOpen: string | null
  superseded: Record<string, { record: GuidedSupersededRecord | null; damaged: string | null }>
  /** S4: Story finished and the book. ookOpen = the view is on screen: a book result is dropped otherwise. */
  bookOpen: boolean
  book: GuidedBookPreview | null
  bookLoading: boolean
  bookBusy: boolean
  bookError: string
  bookResult: { files: string[]; warnings: string[] } | null

  reset: () => void
  loadList: (folder: string) => Promise<void>
  /** After a reconnect or when the tab is shown again: list, jobs, the open scene and its stream. */
  catchUp: () => Promise<void>
  open: (sceneId: string) => Promise<void>
  close: () => void
  loadView: () => Promise<void>
  loadText: (versionId: string) => Promise<string | null>
  job: (job: GuidedSceneJob) => void
  changed: (change: GuidedSceneChange) => void

  setDraft: (field: DraftField, index: number, text: string, extra?: { youDecide?: boolean; label?: string; ownerId?: string; suggested?: boolean }) => void
  removeDraft: (field: DraftField, index?: number) => void
  keepMine: (field: DraftField, index?: number) => void
  useTheirs: (field: DraftField) => void
  dismissNotSent: (id: string) => void
  setSelection: (sel: ParagraphRange) => void
  setRaw: (raw: { title: string; text: string; cut?: boolean } | null) => void
  /** Show the full kept reply of a continuity step (guided:replyText). */
  showReply: (replyId: string, title: string) => Promise<boolean>
  setChangeOpen: (open: boolean) => void
  setVersionsOpen: (open: boolean) => void
  dismissJob: (id: string) => void
  clearApproveConflict: () => void
  clearOutlineConflict: () => void

  /** skip = the story's skipQuestions setting: Start this scene then makes the plan (12.2). */
  startQuestions: (skip?: boolean) => Promise<boolean>
  skipQuestions: () => Promise<boolean>
  reviewFile: () => Promise<boolean>
  submit: (next: 'more' | 'plan', asNew?: boolean) => Promise<boolean>
  retryAsk: (kind: AskKind) => Promise<boolean>
  redo: () => Promise<boolean>
  askMoreQuestions: () => Promise<boolean>
  changePlan: (note: string) => Promise<boolean>
  savePlan: (plan: GuidedScenePlan) => Promise<boolean>
  /** planId = the plan the conflict sheet showed: nothing is written when another plan is active now. */
  writeScene: (shown?: GuidedOutlineShown, planId?: string) => Promise<boolean>
  stop: () => Promise<void>
  /** shown = the version the conflict sheet showed: nothing is approved when another version or text is active now. */
  approve: (force?: boolean, shown?: { versionId: string; textHash: string }) => Promise<boolean>
  saveVersion: (text: string) => Promise<boolean>
  selectVersion: (versionId: string) => Promise<boolean>
  askForChanges: (scope: 'whole' | 'part', note: string) => Promise<boolean>
  decide: (accepted: number[]) => Promise<boolean>
  writeAgain: (note: string) => Promise<boolean>
  backToPlan: () => Promise<boolean>
  retryContinuity: () => Promise<boolean>
  stopContinuity: () => Promise<boolean>
  undoItem: (itemId: string) => Promise<boolean>
  editItem: (itemId: string, text: string) => Promise<boolean>

  // S4 (design 12)
  setSettingsOpen: (open: boolean) => void
  setShowDismissed: (show: boolean) => void
  setPicking: (picking: boolean) => void
  reopen: () => Promise<boolean>
  cancelReopen: () => Promise<boolean>
  updateContinuity: () => Promise<boolean>
  check: () => Promise<boolean>
  /** Fix of a finding: the selected part (whole paragraphs, offsets in the version text), the suggestion as the note. */
  fixFinding: (findingKey: string, index: number, note: string) => Promise<boolean>
  dismissFinding: (key: string, dismissed: boolean) => Promise<boolean>
  openEarlier: (approvalId: string | null) => Promise<void>
  setBookOpen: (open: boolean) => void
  /** The typed author / language of the book sheet: kept until saved, or Use saved. */
  setBookDraft: (field: 'bookAuthor' | 'bookLanguage', text: string) => void
  discardBookDrafts: () => void
  /** Clears a typed field only when it still equals what was sent; newer typing stays. */
  clearBookDraftsIf: (sent: { author: string; language: string }, folder?: string) => void
  setSettingsDraft: (text: string) => void
  /** Without only: Discard. With it: only if the draft still is exactly that text (after a save of those values). */
  clearSettingsDraft: (only?: string, folder?: string) => boolean
  loadBook: () => Promise<void>
  exportBook: (req: { changed: 'approved' | 'file'; author: string; language: string; formats?: GuidedBookFormat[] }) => Promise<boolean>
  /** The whole book as Markdown or text for the share sheet; 'shared', 'copied', 'cancelled' or null when it did not work. */
  shareBook: (req: { format: 'markdown' | 'text'; changed: 'approved' | 'file'; author: string; language: string }) => Promise<'shared' | 'copied' | 'cancelled' | null>
}

/** What the store needs from the guided story (it lives in the guided store, which imports this one). */
export interface StoryAccess {
  get: () => GuidedStory | null
  adopt: (story: GuidedStory) => void
}
let storyAccess: StoryAccess = { get: () => null, adopt: () => undefined }
export function setStoryAccess(access: StoryAccess): void {
  storyAccess = access
}

const FRESH = {
  folder: null as string | null,
  supported: true,
  s4: true,
  list: null as GuidedSceneList | null,
  listLoaded: false,
  openId: null as string | null,
  view: null as GuidedSceneView | null,
  viewLoading: false,
  loadError: '',
  jobs: {} as Record<string, GuidedSceneJob>,
  ownJobs: [] as string[],
  asked: {} as Record<string, AskKind>,
  texts: {} as Record<string, string>,
  live: null as LiveText | null,
  busy: false,
  selection: null as ParagraphRange,
  raw: null as { title: string; text: string; cut?: boolean } | null,
  changeOpen: false,
  versionsOpen: false,
  approveConflict: null as ApproveConflict | null,
  outlineConflict: null as OutlineConflict | null,
  hidden: [] as string[],
  settingsOpen: false,
  picking: false,
  showDismissed: false,
  earlierOpen: null as string | null,
  superseded: {} as Record<string, { record: GuidedSupersededRecord | null; damaged: string | null }>,
  bookOpen: false,
  book: null as GuidedBookPreview | null,
  bookLoading: false,
  bookBusy: false,
  bookError: '',
  bookResult: null as { files: string[]; warnings: string[] } | null
}

const clamp = (s: string, n: number): string => s.trim().slice(0, n)
const NOTE_MAX = 4000

/** The computer the typed texts in the store were typed for. */
let typedFor = ''

export const useGuidedScene = create<SceneStore>((set, get) => {
  // Counters that make a late answer harmless: an answer applies only when nothing newer was asked since.
  let listSeq = 0
  let viewSeq = 0
  // How many views were applied: a reload knows whether a call's newer answer came in while it was asked.
  let applied = 0
  let replySeq = 0
  let bookSeq = 0
  // Reading the book has its own counter: it must not make a running export or share look outdated, nor the other way round.
  let bookLoadSeq = 0
  let earlierSeq = 0
  let catching = ''
  // Which call owns `busy`: an answer that settles late must not clear the flag of a newer call.
  let busySeq = 0
  // Scene rows an event changed (null = removed) since the newest list request was sent: its older answer must not undo them.
  const listEvents = new Map<string, GuidedSceneSummary | null>()
  const dismissed = new Set<string>()

  const here = (folder: string, sceneId: string): boolean => isHere({ folder: get().folder, sceneId: get().openId }, folder, sceneId)
  const sameProject = (folder: string): boolean => get().folder !== null && sameFolder(get().folder!, folder)

  // An S4 call a 0.54.0 computer refuses only turns the S4 parts off (s4); the S3 loop keeps working (12.10).
  const failed = (e: unknown, s4 = false): string => {
    const message = sceneError(e)
    if (message === GUIDED_PHONE_UPDATE_MESSAGE) set(s4 ? { s4: false } : { supported: false })
    toast.error(message)
    return message
  }

  const shownJob = (): GuidedSceneJob | null => {
    const { jobs, folder, openId, view } = get()
    if (!folder || !openId) return null
    const live = Object.values(jobs).filter((j) => j.sceneId === openId && sameFolder(j.folder, folder) && isSceneJobLive(j)).sort((a, b) => b.startedAt - a.startedAt)[0]
    return live ?? (view?.job && isSceneJobLive(view.job) ? view.job : null)
  }

  /** The list an answer brought, with the rows events changed or removed since it was asked for (an event is newer than the answer). */
  const withListEvents = (list: GuidedSceneList): GuidedSceneList => {
    if (listEvents.size === 0) return list
    const scenes = { ...list.scenes }
    for (const [id, seen] of listEvents) {
      const row = scenes[id]
      if (seen === null) delete scenes[id]
      // Same rule as a live event: an equal rev still wins (the file hash and "changed since approval" can move without it).
      else if (newerSummary(row, seen)) {
        scenes[id] = seen.writtenBefore === undefined && row?.writtenBefore ? { ...seen, writtenBefore: row.writtenBefore } : seen
      }
    }
    return { ...list, scenes }
  }

  /** The text of a draft that no longer runs goes, unless it is the version under review (loadText replaces that one). */
  const dropEndedLive = (): void => {
    const live = get().live
    if (live && !shownJob() && live.versionId !== get().view?.index?.activeVersion) set({ live: null })
  }

  const refreshList = async (): Promise<void> => {
    const folder = get().folder
    if (!folder) return
    const held = get().jobs[shownJob()?.id ?? '']
    await get().loadList(folder)
    // The list took out the job the open scene waited for: its result is in the scene's files.
    if (held && !get().jobs[held.id] && here(held.folder, held.sceneId)) {
      await get().loadView()
      dropEndedLive()
    }
  }

  /**
   * Takes a fresh view of the open scene: only when it is this scene and not older than the one shown. `reread` = a read
   * of the scene with nothing applied since it was asked: a missing index or continuity record is then really gone.
   */
  const applyView = (view: GuidedSceneView, reread = false): boolean => {
    if (!here(view.folder, view.sceneId)) return false
    if (!viewNotOlder(get().view, view) && !(reread && viewLostFile(get().view, view))) return false
    applied++
    const prefix = draftPrefix(get().folder!, view.sceneId)
    const settled = settleDrafts(get().drafts, view, prefix)
    const changedVersion = get().view?.index?.activeVersion !== view.index?.activeVersion
    set((s) => ({
      view,
      drafts: settled.drafts,
      notSent: [...s.notSent, ...settled.notSent],
      selection: changedVersion ? null : s.selection,
      changeOpen: view.change ? s.changeOpen : false
    }))
    void ensureTexts()
    return true
  }

  const ensureTexts = async (): Promise<void> => {
    const view = get().view
    if (!view?.index) return
    const ids = new Set<string>()
    if (view.index.activeVersion) ids.add(view.index.activeVersion)
    const live = shownJob()
    if (live?.kind === 'draft' && live.versionId && !get().live) ids.add(live.versionId)
    for (const id of ids) void get().loadText(id)
  }

  /** Stream chunks that arrived while a catch-up was waiting for the computer; merged by offset after its answer. */
  let buffered: { versionId: string; from: number; text: string }[] = []

  const followStream = async (job: GuidedSceneJob): Promise<void> => {
    const s = job.stream
    if (!s || job.kind !== 'draft') return
    // A catch-up is under way for this version: its answer replaces the held text, so the chunk waits for it.
    if (catching === s.versionId) {
      buffered.push({ versionId: s.versionId, from: s.from, text: s.text })
      return
    }
    const step = streamStep(get().live, s)
    if (step.kind === 'append') set({ live: { versionId: s.versionId, text: step.text } })
    else if (step.kind === 'gap') await catchUpStream(job.folder, job.sceneId, s.versionId, s)
  }

  /**
   * guided:versionText(from): what came while an event was missed (a reload, a reconnect), joined to what is held.
   * Chunks that arrive during the wait are buffered and merged by offset: overlap dropped, the rest appended; only a
   * real gap asks again.
   */
  const catchUpStream = async (folder: string, sceneId: string, versionId: string, first: { from: number; text: string } | null): Promise<void> => {
    if (catching === versionId) return
    catching = versionId
    buffered = first ? [{ versionId, from: first.from, text: first.text }] : []
    try {
      for (let attempt = 0; attempt < 3; attempt++) {
        const held = get().live?.versionId === versionId ? get().live!.text : ''
        const got = await link.invoke('guided:versionText', folder, sceneId, versionId, attempt === 0 ? held.length : 0)
        if (!here(folder, sceneId)) return
        // Another version's catch-up took over while this one waited: its buffer and live text are not this one's.
        if (catching !== versionId) return
        if (!got.live) {
          // The draft has ended: the stored text was cleaned up, so offsets in the stream do not fit it. Only the whole
          // stored text counts, never a part of it (or a chunk that waited) joined to what was streamed.
          if (got.from > 0) continue
          set((s) => ({ live: { versionId, text: got.text }, texts: { ...s.texts, [versionId]: got.text } }))
          return
        }
        const joined = catchUpText(attempt === 0 ? held : '', got)
        if (joined === null) continue
        let text = joined
        let gap = false
        const chunks = buffered.filter((c) => c.versionId === versionId).sort((x, y) => x.from - y.from)
        buffered = []
        for (const c of chunks) {
          const step = streamStep({ versionId, text }, c)
          if (step.kind === 'append') text = step.text
          else if (step.kind === 'gap') gap = true
        }
        set({ live: { versionId, text } })
        if (!gap) return
        // A chunk starts beyond what is known: ask again from the start.
      }
    } catch (e) {
      // The next event or the end of the job brings the text; nothing is lost on the computer.
      void e
    } finally {
      // Only the catch-up that owns the buffer clears it: another scene's catch-up may have started meanwhile.
      if (catching === versionId) {
        catching = ''
        buffered = []
      }
    }
  }
  const consume = (sent: Sent[]): void => {
    set((s) => {
      const drafts = { ...s.drafts }
      for (const x of sent) {
        const d = drafts[x.key]
        // Text typed while the request was on its way stays (it is not what was sent).
        if (d && d.text === x.text && d.youDecide === x.youDecide) delete drafts[x.key]
      }
      return { drafts }
    })
  }

  const sentOf = (folder: string, sceneId: string, fields: [DraftField, number][]): Sent[] => {
    const out: Sent[] = []
    for (const [field, index] of fields) {
      const key = draftKey(folder, sceneId, field, index)
      const d = get().drafts[key]
      if (d) out.push({ key, text: d.text, youDecide: d.youDecide })
    }
    return out
  }

  /**
   * Every changing call goes through here: the screen's ids go in `build`, the answer is dropped when the author has left
   * the scene or the project, a stale or conflicting answer brings its fresh view in under whatever was typed, and what was
   * sent is taken out of the typed texts only after the computer said yes.
   */
  const call = async (
    build: (view: GuidedSceneView) => Promise<GuidedSceneResult> | null,
    opts: { sent?: Sent[]; s4?: boolean; onConflict?: (res: Extract<GuidedSceneResult, { reason: 'conflict' }>) => void | Promise<void> } = {}
  ): Promise<boolean> => {
    const { folder, openId, view } = get()
    if (!folder || !openId || !view || get().busy) return false
    const promise = build(view)
    if (!promise) return false
    set({ busy: true })
    const token = ++busySeq
    try {
      const res = await promise
      if (!here(folder, openId)) {
        // Late: the author left. Only the scene's row may change.
        if (res.ok && sameProject(folder)) void refreshList()
        return false
      }
      if (res.ok) {
        consume(opts.sent ?? [])
        applyView(res.view)
        if (res.job) {
          set((s) => ({ ownJobs: s.ownJobs.includes(res.job!.id) ? s.ownJobs : [...s.ownJobs, res.job!.id] }))
          get().job(res.job)
        }
        for (const w of new Set(res.warnings)) toast.warning(w)
        void refreshList()
        return true
      }
      // A refused result may carry warnings too (shown before the refusal itself).
      for (const w of new Set(res.warnings ?? [])) toast.warning(w)
      if (res.reason === 'stale') {
        applyView(res.view)
        toast.error(res.message || GUIDED_SCENE_STALE_MESSAGE)
        return false
      }
      if (res.reason === 'conflict') {
        applyView(res.view)
        if (opts.onConflict) await opts.onConflict(res)
        else toast.error(res.message)
        return false
      }
      if (res.reason === 'gone') {
        toast.error(res.message)
        get().close()
        void refreshList()
        useProject.getState().reopen().catch(() => undefined)
        return false
      }
      if (res.reason === 'damaged') {
        toast.error(res.message)
        void get().loadView()
        return false
      }
      toast.error(res.reason === 'error' ? res.error : res.message)
      // The answers may have been stored before the job could not start: read the scene again.
      void get().loadView()
      return false
    } catch (e) {
      failed(e, opts.s4)
      return false
    } finally {
      if (token === busySeq) set({ busy: false })
    }
  }

  const sceneJob = (req: GuidedSceneJobRequest, sent?: Sent[]): Promise<boolean> => call(() => link.invoke('guided:sceneJob', req), { sent })

  const ref = (view: GuidedSceneView): { folder: string; sceneId: string } => ({ folder: get().folder!, sceneId: view.sceneId })

  const allowed = (view: GuidedSceneView, action: ReturnType<typeof sceneActions>[number]): boolean => sceneActions(view, shownJob()).includes(action)

  return {
    ...FRESH,
    drafts: {},
    notSent: [],

    reset: () => {
      listSeq++
      viewSeq++
      bookSeq++
      bookLoadSeq++
      earlierSeq++
      listEvents.clear()
      dismissed.clear()
      catching = ''
      // Typed texts are kept (they are keyed by project and scene): leaving a project must not lose them.
      set({ ...FRESH })
    },

    loadList: async (folder) => {
      // Another project: everything of the old one goes (typed texts of the old project are kept only by the old store state).
      if (get().folder !== null && !sameFolder(get().folder!, folder)) get().reset()
      // Another computer can have a project in the same folder: each has its own typed texts.
      const computer = link.computerId ?? ''
      if (computer !== typedFor) {
        typedFor = computer
        const { drafts, notSent } = guidedKept(computer)
        set({ drafts, notSent })
      }
      const mine = ++listSeq
      listEvents.clear()
      set({ folder })
      // The jobs running here before the computer is asked: one it no longer lists has ended (a job started meanwhile is not one of these).
      const running = Object.values(get().jobs).filter((j) => sameFolder(j.folder, folder) && isSceneJobLive(j))
      try {
        // null = the jobs could not be read, which says nothing about them.
        const [list, jobs] = await Promise.all([link.invoke('guided:scenes', folder), link.invoke('guided:sceneJobs', folder).catch(() => null)])
        if (mine !== listSeq || !sameProject(folder)) return
        set({ list: withListEvents(list), listLoaded: true, supported: true })
        if (!jobs) return
        const gone = running.filter((j) => isSceneJobLive(get().jobs[j.id]) && !jobs.some((x) => x.id === j.id))
        if (gone.length > 0) {
          // It ended while the phone was away and the computer has forgotten it: how it ended is in the scene's files.
          set((s) => ({ jobs: Object.fromEntries(Object.entries(s.jobs).filter(([id]) => !gone.some((j) => j.id === id))) }))
        }
        for (const j of jobs) get().job(j)
      } catch (e) {
        if (mine !== listSeq || !sameProject(folder)) return
        const message = sceneError(e)
        // A 0.53.0 computer refuses the channel: the loop shows the update line and S1/S2 keep working (11.8).
        if (message === GUIDED_PHONE_UPDATE_MESSAGE) set({ supported: false, listLoaded: true })
        else set({ listLoaded: true })
      }
    },

    catchUp: async () => {
      const folder = get().folder
      if (!folder) return
      await get().loadList(folder)
      if (get().openId) {
        await get().loadView()
        dropEndedLive()
        const live = shownJob()
        if (live?.kind === 'draft' && live.versionId) await catchUpStream(folder, get().openId!, live.versionId, null)
      }
    },

    open: async (sceneId) => {
      if (!get().folder) return
      viewSeq++
      set({ openId: sceneId, view: null, viewLoading: true, loadError: '', texts: {}, live: null, selection: null, raw: null, changeOpen: false, versionsOpen: false, approveConflict: null, outlineConflict: null, earlierOpen: null, showDismissed: false })
      await get().loadView()
    },

    close: () => {
      viewSeq++
      earlierSeq++
      set({ earlierOpen: null, openId: null, view: null, viewLoading: false, live: null, selection: null, raw: null, changeOpen: false, versionsOpen: false, approveConflict: null, outlineConflict: null, texts: {} })
    },

    loadView: async () => {
      const { folder, openId } = get()
      if (!folder || !openId) return
      const mine = ++viewSeq
      const before = applied
      try {
        const view = await link.invoke('guided:scene', folder, openId)
        if (mine !== viewSeq || !here(folder, openId)) return
        set({ loadError: '' })
        applyView(view, applied === before)
        // A scene that is drafting: read the text so far first, then follow the events (11.3).
        const live = shownJob() ?? (view.job && isSceneJobLive(view.job) ? view.job : null)
        if (live?.kind === 'draft' && live.versionId) {
          set((s) => ({ jobs: { ...s.jobs, [live.id]: live } }))
          void catchUpStream(folder, openId, live.versionId, null)
        }
      } catch (e) {
        if (mine !== viewSeq || !here(folder, openId)) return
        const message = sceneError(e)
        if (message === GUIDED_PHONE_UPDATE_MESSAGE) set({ supported: false })
        set({ loadError: message })
      } finally {
        if (mine === viewSeq) set({ viewLoading: false })
      }
    },

    loadText: async (versionId) => {
      const cached = get().texts[versionId]
      if (cached !== undefined) return cached
      const { folder, openId } = get()
      if (!folder || !openId) return null
      try {
        const r = await link.invoke('guided:versionText', folder, openId, versionId, 0)
        if (!here(folder, openId)) return null
        if (r.live) {
          // Still being written: the stream owns it.
          if (!get().live || get().live!.versionId !== versionId || get().live!.text.length < r.text.length) set({ live: { versionId, text: r.text } })
          return r.text
        }
        set((s) => ({ texts: { ...s.texts, [versionId]: r.text }, live: s.live?.versionId === versionId ? null : s.live }))
        return r.text
      } catch {
        return null
      }
    },

    job: (job) => {
      const folder = get().folder
      if (!folder || !sameFolder(folder, job.folder)) return
      const openHere = get().openId === job.sceneId
      const own = get().ownJobs.includes(job.id)
      if (!openHere && !own) return
      // An ended job stays ended: an older snapshot (guided:sceneJobs, the answer of a start) must not make it run again.
      const had = get().jobs[job.id]
      if (had && !isSceneJobLive(had) && isSceneJobLive(job)) return
      set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }))
      if (openHere && isSceneJobLive(job)) void followStream(job)
      if (!isSceneJobLive(job) && !dismissed.has(job.id)) {
        dismissed.add(job.id)
        if (own) for (const w of new Set(job.warnings)) toast.warning(w)
        if (openHere) {
          // The result is in the scene's files: read the scene again, then the text.
          void get().loadView().then(() => {
            // The change sheet belongs to the scene the job was for: not to the one the author moved to meanwhile.
            if (job.kind === 'change' && job.result?.changeId && own && job.status === 'done' && here(job.folder, job.sceneId)) set({ changeOpen: true })
            dropEndedLive()
          })
        }
        void refreshList()
        if (own) void link.invoke('guided:dismiss', job.id).catch(() => undefined)
      }
    },

    changed: (change) => {
      const folder = get().folder
      if (!folder || !sameFolder(folder, change.folder)) return
      listEvents.set(change.sceneId, change.summary)
      const list = get().list
      if (list) {
        if (change.summary === null) {
          const { [change.sceneId]: _gone, ...rest } = list.scenes
          set({ list: { ...list, scenes: rest } })
        } else if (newerSummary(list.scenes[change.sceneId], change.summary)) {
          // An event leaves writtenBefore out: the row keeps what the list gave it, and the list is read again when the approval changed.
          const had = list.scenes[change.sceneId]
          const row = change.summary.writtenBefore === undefined && had?.writtenBefore ? { ...change.summary, writtenBefore: had.writtenBefore } : change.summary
          set({ list: { ...list, scenes: { ...list.scenes, [change.sceneId]: row } } })
          if (had && (had.approved?.at !== change.summary.approved?.at || had.reapproved !== change.summary.reapproved)) void refreshList()
        }
      }
      if (get().openId !== change.sceneId) return
      if (change.summary === null) {
        toast.error('This scene is no longer in the story.')
        get().close()
        return
      }
      // An event older than what is shown is dropped; a newer one is read again (the view is the truth).
      const have = get().view
      const rev = have?.index?.rev ?? -1
      const crev = have?.continuity?.rev ?? -1
      const fileChanged = !!have?.index?.approved && have.file.hash !== have.index.approved.fileHash
      const approvedNow = !!have?.index?.approved
      if (!have || change.summary.rev > rev || change.summary.continuityRev > crev || (approvedNow && change.summary.changedSinceApproval !== fileChanged)) void get().loadView()
    },

    setDraft: (field, index, text, extra = {}) => {
      const { folder, openId, view } = get()
      if (!folder || !openId || !view) return
      const key = draftKey(folder, openId, field, index)
      const had = get().drafts[key]
      const owner = had?.ownerId ?? extra.ownerId ?? ownerNow(view, field, index) ?? ''
      const label = had?.label ?? extra.label ?? field
      set((s) => ({
        drafts: { ...s.drafts, [key]: { field, index, ownerId: owner, text, youDecide: extra.youDecide ?? had?.youDecide ?? false, conflict: had?.conflict ?? false, label, ...(extra.suggested ? { suggested: true } : {}) } }
      }))
    },

    removeDraft: (field, index = 0) => {
      const { folder, openId } = get()
      if (!folder || !openId) return
      const key = draftKey(folder, openId, field, index)
      set((s) => {
        const { [key]: _gone, ...rest } = s.drafts
        return { drafts: rest }
      })
    },

    // Keep mine: the box moves onto the fresh ids; the author then presses the button again.
    keepMine: (field, index = 0) => {
      const { folder, openId, view } = get()
      if (!folder || !openId || !view) return
      const key = draftKey(folder, openId, field, index)
      const d = get().drafts[key]
      if (!d) return
      let owner = ownerNow(view, field, index) ?? d.ownerId
      if (field === 'itemEdit' && view.continuity) {
        // An item is found by its id; its owner is the approval, the id and the rev it has now.
        const item = view.continuity.items.find((i) => i.id === d.ownerId.split(':')[1])
        if (item) owner = itemOwnerId(view.continuity, item)
      }
      set((s) => ({ drafts: { ...s.drafts, [key]: { ...d, ownerId: owner, conflict: false } } }))
    },

    // Use theirs: the box (all boxes of the same kind of text) goes back to what the other screen has.
    useTheirs: (field) => {
      const { folder, openId } = get()
      if (!folder || !openId) return
      const group: DraftField[] = field === 'answer' || field === 'extra' ? ['answer', 'extra'] : [field]
      const prefix = draftPrefix(folder, openId)
      set((s) => ({ drafts: Object.fromEntries(Object.entries(s.drafts).filter(([k, d]) => !(k.startsWith(prefix) && group.includes(d.field)))) }))
    },

    dismissNotSent: (id) => set((s) => ({ notSent: s.notSent.filter((n) => n.id !== id) })),
    setSelection: (selection) => set({ selection }),
    setRaw: (raw) => set({ raw }),
    setChangeOpen: (changeOpen) => set({ changeOpen }),
    setVersionsOpen: (versionsOpen) => set({ versionsOpen }),
    dismissJob: (id) => set((s) => ({ hidden: [...s.hidden, id] })),
    clearApproveConflict: () => set({ approveConflict: null }),
    clearOutlineConflict: () => set({ outlineConflict: null }),

    // ---------------------------------------------------------------------------------------------
    // The loop
    // ---------------------------------------------------------------------------------------------

    startQuestions: (skip = false) =>
      call((v) => {
        // The story skips the questions: Start this scene makes the plan (the same request as Skip, 12.2).
        if (skip && allowed(v, 'skipQuestions')) return link.invoke('guided:sceneJob', { ...ref(v), kind: 'plan', mode: 'skip' })
        return allowed(v, 'startQuestions') ? link.invoke('guided:sceneJob', { ...ref(v), kind: 'questions', mode: 'first' }) : null
      }),

    skipQuestions: () => call((v) => (allowed(v, 'skipQuestions') ? link.invoke('guided:sceneJob', { ...ref(v), kind: 'plan', mode: 'skip' }) : null)),

    reviewFile: () => call((v) => (allowed(v, 'reviewFileText') ? link.invoke('guided:importFile', { ...ref(v), fileHash: v.file.hash }) : null)),

    submit: async (next, asNew = false) => {
      const view = get().view
      const folder = get().folder
      const round = activeRound(view)
      if (!view || !folder || !round) return false
      if (!allowed(view, asNew ? 'useMyAnswers' : next === 'more' ? 'askMore' : 'showPlan')) return false
      const n = round.questions.length
      const fields: [DraftField, number][] = [...Array.from({ length: n }, (_, i) => ['answer', i] as [DraftField, number]), ['extra', 0]]
      const sent = sentOf(folder, view.sceneId, fields)
      const answers = buildAnswers(round, (i) => get().drafts[draftKey(folder, view.sceneId, 'answer', i)])
      const extra = clamp(get().drafts[draftKey(folder, view.sceneId, 'extra', 0)]?.text ?? '', NOTE_MAX)
      const submit = { roundId: round.id, answers, extra, ...(asNew ? { asNewRound: true } : {}) }
      set((s) => ({ asked: { ...s.asked, [askKey(folder, view.sceneId, round.id)]: next === 'more' ? 'questions' : 'plan' } }))
      return sceneJob(next === 'more' ? { ...ref(view), kind: 'questions', mode: 'more', submit } : { ...ref(view), kind: 'plan', mode: 'answers', submit }, sent)
    },

    retryAsk: (kind) =>
      call((v) => {
        const round = activeRound(v)
        if (!round || !allowed(v, 'retry')) return null
        return link.invoke('guided:sceneJob', kind === 'questions' ? { ...ref(v), kind: 'questions', mode: 'retry', roundId: round.id } : { ...ref(v), kind: 'plan', mode: 'retry', roundId: round.id, basePlanId: v.index?.activePlan ?? null })
      }),

    redo: () =>
      call((v) => {
        if (!allowed(v, 'redo')) return null
        if (v.index?.step === 'plan' && v.index.activePlan) {
          return link.invoke('guided:sceneJob', { ...ref(v), kind: 'plan', mode: 'redo', roundId: activeRound(v)?.id ?? null, basePlanId: v.index.activePlan })
        }
        const round = activeRound(v)
        return round ? link.invoke('guided:sceneJob', { ...ref(v), kind: 'questions', mode: 'redo', roundId: round.id }) : null
      }),

    // From the plan step: `questions` / `more` on the last round's answers as a new round. `first` is only for a scene
    // with no round yet (after Skip), and the computer refuses it as stale otherwise.
    askMoreQuestions: () =>
      call((v) => {
        if (!allowed(v, 'askMoreQuestions')) return null
        const last = v.rounds[v.rounds.length - 1]
        if (!last) return link.invoke('guided:sceneJob', { ...ref(v), kind: 'questions', mode: 'first' })
        return link.invoke('guided:sceneJob', { ...ref(v), kind: 'questions', mode: 'more', submit: { roundId: last.id, answers: last.answers ?? last.questions.map(() => ({ kind: 'blank' as const })), extra: last.extra, asNewRound: true } })
      }),

    showReply: async (replyId, title) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const mySeq = ++replySeq
      try {
        const res = await link.invoke('guided:replyText', folder, openId, replyId)
        if (mySeq !== replySeq || get().folder !== folder || get().openId !== openId) return false
        set({ raw: { title, text: res.text, cut: res.cut } })
        return true
      } catch (e) {
        if (mySeq === replySeq) toast.error(sceneError(e))
        return false
      }
    },

    changePlan: async (note) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['planNote', 0]])
      return call(
        (v) => {
          const base = v.index?.activePlan
          const d = get().drafts[draftKey(folder, openId, 'planNote', 0)]
          if (!base || !allowed(v, 'changePlan') || d?.conflict) return null
          return link.invoke('guided:sceneJob', { ...ref(v), kind: 'plan', mode: 'change', basePlanId: d?.ownerId || base, note: clamp(note, NOTE_MAX) })
        },
        { sent }
      )
    },

    savePlan: async (plan) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['planEdit', 0]])
      return call(
        (v) => {
          const d = get().drafts[draftKey(folder, openId, 'planEdit', 0)]
          const base = d?.ownerId || v.index?.activePlan
          if (!base || !allowed(v, 'savePlan') || d?.conflict) return null
          return link.invoke('guided:savePlan', { ...ref(v), basePlanId: base, plan })
        },
        { sent }
      )
    },

    writeScene: (shownOverride, shownPlan) =>
      call(
        (v) => {
          const planId = v.index?.activePlan
          if (shownPlan !== undefined && shownPlan !== planId) {
            toast.error(GUIDED_SCENE_STALE_MESSAGE)
            return null
          }
          const found = findScene(useProject.getState().state?.outline ?? { format: 1, chapters: [] }, v.sceneId)
          if (!planId || !found || !allowed(v, 'writeScene')) return null
          return link.invoke('guided:writeScene', { ...ref(v), planId, shown: shownOverride ?? outlineShown(found.scene) })
        },
        {
          onConflict: async (res) => {
            if (res.cause !== 'outline') {
              toast.error(res.message)
              return
            }
            // Both values: what the plan would write, and what the outline holds now (read again from the computer).
            const at = { folder: get().folder, sceneId: get().openId }
            await useProject.getState().reopen()
            // The author may have moved to another scene or project while the outline was read.
            if (!at.folder || !at.sceneId || !here(at.folder, at.sceneId)) return
            const view = get().view
            const found = view ? findScene(useProject.getState().state?.outline ?? { format: 1, chapters: [] }, view.sceneId) : null
            const plan = get().view?.plan
            if (!view || !found || !plan || !view.index?.activePlan) {
              toast.error(res.message)
              return
            }
            set({ outlineConflict: { planId: view.index.activePlan, message: res.message, theirs: outlineShown(found.scene), mine: planToBeats(plan.plan) } })
          }
        }
      ),

    stop: async () => {
      const job = shownJob()
      if (!job) return
      try {
        await link.invoke('guided:abort', job.id)
      } catch (e) {
        failed(e)
      }
    },

    approve: (force = false, shown) =>
      call(
        (v) => {
          const id = v.index?.activeVersion
          const meta = v.index?.versions.find((x) => x.id === id)
          // The author chose the version the sheet showed: one that another screen made active meanwhile is not approved for it.
          if (shown && (shown.versionId !== id || shown.textHash !== meta?.textHash)) {
            toast.error(GUIDED_SCENE_STALE_MESSAGE)
            return null
          }
          if (!id || !meta || !allowed(v, 'approve')) return null
          return link.invoke('guided:approve', { ...ref(v), versionId: id, textHash: meta.textHash, ...(force ? { force: true } : {}) })
        },
        {
          onConflict: (res) => {
            if (res.cause === 'file' || res.cause === 'journal') {
              const v = get().view
              const id = v?.index?.activeVersion ?? ''
              const meta = v?.index?.versions.find((x) => x.id === id)
              set({ approveConflict: { cause: res.cause, message: res.message, versionId: id, textHash: meta?.textHash ?? '', canForce: res.canForce && res.cause === 'file', disk: res.disk ?? null } })
              return
            }
            toast.error(res.message)
          }
        }
      ),

    saveVersion: async (text) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['versionEdit', 0]])
      return call(
        (v) => {
          const d = get().drafts[draftKey(folder, openId, 'versionEdit', 0)]
          const base = d?.ownerId || v.index?.activeVersion
          if (!base || !allowed(v, 'saveVersion') || d?.conflict) return null
          return link.invoke('guided:saveVersion', { ...ref(v), baseVersionId: base, text })
        },
        { sent }
      )
    },

    selectVersion: (versionId) => call((v) => (allowed(v, 'selectVersion') ? link.invoke('guided:selectVersion', { ...ref(v), versionId }) : null)),

    askForChanges: async (scope, note) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['changeNote', 0]])
      const text = get().view?.index?.activeVersion ? get().texts[get().view!.index!.activeVersion!] : undefined
      return call(
        (v) => {
          const id = v.index?.activeVersion
          const meta = v.index?.versions.find((x) => x.id === id)
          const d = get().drafts[draftKey(folder, openId, 'changeNote', 0)]
          if (!id || !meta || !allowed(v, 'askForChanges') || d?.conflict || note.trim() === '') return null
          if (scope === 'whole') return link.invoke('guided:sceneJob', { ...ref(v), kind: 'change', versionId: id, textHash: meta.textHash, scope: 'whole', note: clamp(note, NOTE_MAX) })
          const range = text !== undefined ? rangeOffsets(text, get().selection) : null
          if (!range) return null
          return link.invoke('guided:sceneJob', { ...ref(v), kind: 'change', versionId: id, textHash: meta.textHash, scope: 'part', note: clamp(note, NOTE_MAX), range })
        },
        { sent }
      )
    },

    decide: (accepted) =>
      call((v) => {
        const change = v.change
        if (!change || !allowed(v, 'decideChange')) return null
        return link.invoke('guided:decideChange', { ...ref(v), changeId: change.id, accepted })
      }).then((ok) => {
        if (ok) set({ changeOpen: false })
        return ok
      }),

    writeAgain: async (note) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['againNote', 0]])
      return call(
        (v) => {
          const planId = v.index?.planSaved?.planId
          const d = get().drafts[draftKey(folder, openId, 'againNote', 0)]
          if (!planId || !allowed(v, 'writeAgain') || d?.conflict) return null
          return link.invoke('guided:sceneJob', { ...ref(v), kind: 'draft', planId, again: { note: clamp(note, NOTE_MAX) } })
        },
        { sent }
      )
    },

    backToPlan: () =>
      call((v) => (allowed(v, 'backToPlan') ? link.invoke('guided:backToPlan', { ...ref(v), versionId: v.index?.activeVersion ?? null }) : null)),

    retryContinuity: () =>
      call((v) => {
        const a = v.index?.approved
        return a && allowed(v, 'retryContinuity') ? link.invoke('guided:sceneJob', { ...ref(v), kind: 'continuity', approvalId: a.id }) : null
      }),

    stopContinuity: () =>
      call((v) => {
        const a = v.index?.approved
        return a && allowed(v, 'stopContinuity') ? link.invoke('guided:stopContinuity', { ...ref(v), approvalId: a.id }) : null
      }),

    undoItem: (itemId) =>
      call((v) => {
        const record = v.continuity
        const item = record?.items.find((i) => i.id === itemId)
        if (!record || !item || !allowed(v, 'undoItem')) return null
        const noop = itemNoOp(item, 'undo')
        if (noop) {
          toast.error(noop)
          return null
        }
        return link.invoke('guided:undoItem', { ...ref(v), approvalId: record.approvalId, itemId, itemRev: item.rev })
      }),

    editItem: async (itemId, text) => {
      const { folder, openId, view } = get()
      if (!folder || !openId || !view) return false
      const index = view.continuity?.items.findIndex((i) => i.id === itemId) ?? -1
      const sent = sentOf(folder, openId, [['itemEdit', index]])
      return call(
        (v) => {
          const record = v.continuity
          const item = record?.items.find((i) => i.id === itemId)
          const d = get().drafts[draftKey(folder, openId, 'itemEdit', index)]
          if (!record || !item || !allowed(v, 'editItem') || d?.conflict) return null
          const noop = itemNoOp(item, 'edit', text)
          if (noop) {
            toast.error(noop)
            return null
          }
          return link.invoke('guided:editItem', { ...ref(v), approvalId: record.approvalId, itemId, itemRev: item.rev, value: itemEdit(item, text) })
        },
        { sent }
      )
    },

    // ---------------------------------------------------------------------------------------------
    // S4 (design 12): Reopen, Update continuity, Check, the earlier records, the book
    // ---------------------------------------------------------------------------------------------

    setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
    setShowDismissed: (showDismissed) => set({ showDismissed }),
    setPicking: (picking) => set({ picking }),

    // Each call names the approval and the scene file's hash the screen showed; a stale answer brings the fresh view in.
    reopen: () =>
      call((v) => {
        const a = v.index?.approved
        return a && allowed(v, 'reopen') ? link.invoke('guided:reopen', { ...ref(v), approvalId: a.id, fileHash: v.file.hash }) : null
      }, { s4: true }),

    cancelReopen: () =>
      call((v) => {
        const r = v.index?.reopened
        return r && allowed(v, 'cancelReopen') ? link.invoke('guided:cancelReopen', { ...ref(v), approvalId: r.approval.id }) : null
      }, { s4: true }),

    updateContinuity: () =>
      call((v) => {
        const a = v.index?.approved
        return a && allowed(v, 'updateContinuity') ? link.invoke('guided:updateContinuity', { ...ref(v), approvalId: a.id, fileHash: v.file.hash }) : null
      }, { s4: true }),

    check: () =>
      call((v) => {
        const id = v.index?.activeVersion
        const meta = v.index?.versions.find((x) => x.id === id)
        if (!id || !meta || !allowed(v, 'check')) return null
        return link.invoke('guided:sceneJob', { ...ref(v), kind: 'check', versionId: id, textHash: meta.textHash })
      }, { s4: true }),

    fixFinding: async (findingKey, index, note) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      const sent = sentOf(folder, openId, [['fixNote', index]])
      const text = get().view?.index?.activeVersion ? get().texts[get().view!.index!.activeVersion!] : undefined
      const ok = await call(
        (v) => {
          const id = v.index?.activeVersion
          const meta = v.index?.versions.find((x) => x.id === id)
          const d = get().drafts[draftKey(folder, openId, 'fixNote', index)]
          if (!id || !meta || !allowed(v, 'fix') || d?.conflict || note.trim() === '') return null
          // The check was made for this version and text (a stale finding is not fixed).
          const range = text !== undefined ? rangeOffsets(text, get().selection) : null
          if (!range) return null
          return link.invoke('guided:sceneJob', { ...ref(v), kind: 'change', versionId: id, textHash: meta.textHash, scope: 'part', note: clamp(note, NOTE_MAX), range, findingKey })
        },
        { sent }
      )
      if (ok) set({ selection: null, picking: false })
      return ok
    },

    dismissFinding: async (key, dismissedNow) => {
      const { folder, openId } = get()
      if (!folder || !openId) return false
      try {
        await useProject.getState().dismissFinding(openId, key, dismissedNow)
        if (!here(folder, openId)) return false
        await get().loadView()
        return true
      } catch (e) {
        failed(e)
        return false
      }
    },

    openEarlier: async (approvalId) => {
      set({ earlierOpen: approvalId })
      const { folder, openId } = get()
      if (!approvalId || !folder || !openId) return
      const key = earlierKey(folder, openId, approvalId)
      if (get().superseded[key]) return
      const mine = ++earlierSeq
      try {
        const res = await link.invoke('guided:supersededRecord', folder, openId, approvalId)
        if (mine !== earlierSeq || !here(folder, openId)) return
        set((s) => ({ superseded: { ...s.superseded, [key]: res } }))
      } catch (e) {
        if (mine === earlierSeq) failed(e)
      }
    },

    // The book belongs to the project, not to a scene. A result that arrives after Story finished was closed is dropped,
    // except the story the computer saved the author and language into: the next settings save needs its rev.
    setBookDraft: (field, text) => {
      const folder = get().folder
      if (!folder) return
      const key = bookDraftKey(folder, field)
      set((s) => ({ drafts: { ...s.drafts, [key]: { field, index: 0, ownerId: '', text, youDecide: false, conflict: false, label: field === 'bookAuthor' ? 'The book author' : 'The book language' } } }))
    },

    discardBookDrafts: () => {
      const folder = get().folder
      if (!folder) return
      const keys = [bookDraftKey(folder, 'bookAuthor'), bookDraftKey(folder, 'bookLanguage')]
      set((s) => ({ drafts: Object.fromEntries(Object.entries(s.drafts).filter(([k]) => !keys.includes(k))) }))
    },

    clearBookDraftsIf: (sent, forFolder) => {
      // The project the request was sent for, not the one open now.
      const folder = forFolder ?? get().folder
      if (!folder) return
      const ka = bookDraftKey(folder, 'bookAuthor')
      const kl = bookDraftKey(folder, 'bookLanguage')
      set((s) => {
        const next = { ...s.drafts }
        if (next[ka] && next[ka].text === sent.author) delete next[ka]
        if (next[kl] && next[kl].text === sent.language) delete next[kl]
        return { drafts: next }
      })
    },

    setSettingsDraft: (text) => {
      const folder = get().folder
      if (!folder) return
      set((s) => ({ drafts: { ...s.drafts, [settingsDraftKey(folder)]: { field: 'settingsDraft', index: 0, ownerId: '', text, youDecide: false, conflict: false, label: 'Your unsaved scene settings' } } }))
    },

    clearSettingsDraft: (only, forFolder) => {
      const folder = forFolder ?? get().folder
      if (!folder) return false
      const k = settingsDraftKey(folder)
      const d = get().drafts[k]
      if (!d) return true
      if (only !== undefined && d.text !== only) return false
      set((s) => {
        const { [k]: _gone, ...rest } = s.drafts
        return { drafts: rest }
      })
      return true
    },

    setBookOpen: (bookOpen) => {
      if (!bookOpen) {
        bookSeq++
        bookLoadSeq++
      }
      set(bookOpen ? { bookOpen } : { bookOpen, bookBusy: false, bookLoading: false, bookResult: null })
    },

    loadBook: async () => {
      const folder = get().folder
      if (!folder || get().bookBusy) return
      const mine = ++bookLoadSeq
      set({ bookLoading: true, bookError: '' })
      try {
        const preview = await link.invoke('guided:book', folder)
        // An export that started meanwhile was sent for the preview on screen, and its answer brings a newer one if there is one.
        if (mine !== bookLoadSeq || !get().bookOpen || get().bookBusy || !sameProject(folder)) return
        set({ book: preview })
      } catch (e) {
        if (mine !== bookLoadSeq || !sameProject(folder)) return
        const message = sceneError(e)
        if (message === GUIDED_PHONE_UPDATE_MESSAGE) set({ s4: false })
        set({ bookError: message })
      } finally {
        if (mine === bookLoadSeq) set({ bookLoading: false })
      }
    },

    exportBook: async ({ changed, author, language, formats }) => {
      const typed = { author, language }
      const folder = get().folder
      const preview = get().book
      const story = storyAccess.get()
      if (!folder || !preview || !story || !get().bookOpen || get().bookBusy) return false
      const fields = bookFields(author, language)
      if ('problem' in fields) {
        toast.error(fields.problem)
        return false
      }
      const mine = ++bookSeq
      set({ bookBusy: true, bookResult: null })
      try {
        const res = await link.invoke('guided:exportBook', {
          folder,
          changed,
          shown: bookShown(preview),
          author: fields.author,
          language: fields.language,
          rev: story.rev,
          formats: formats ?? ['markdown', 'docx', 'epub', 'text'],
          to: { kind: 'project' }
        })
        // The story the computer saved the two fields into is the story now, whatever happened to the book.
        if (res.saved && sameProject(folder)) {
          storyAccess.adopt(res.saved)
          get().clearBookDraftsIf(typed, folder)
        }
        if (mine !== bookSeq || !get().bookOpen || !sameProject(folder)) return false
        if (res.ok) {
          set({ bookResult: { files: res.files, warnings: res.warnings } })
          return true
        }
        if (res.reason === 'stale' || res.reason === 'notReady') {
          set({ book: res.preview })
          toast.error(res.message)
        } else if (res.reason === 'settings') {
          if (res.story && sameProject(folder)) storyAccess.adopt(res.story)
          toast.error(res.message)
        } else toast.error(res.error)
        return false
      } catch (e) {
        if (mine === bookSeq) failed(e, true)
        return false
      } finally {
        if (mine === bookSeq) set({ bookBusy: false })
      }
    },

    shareBook: async ({ format, changed, author, language }) => {
      const typed = { author, language }
      const folder = get().folder
      const preview = get().book
      const story = storyAccess.get()
      if (!folder || !preview || !story || !get().bookOpen || get().bookBusy) return null
      const fields = bookFields(author, language)
      if ('problem' in fields) {
        toast.error(fields.problem)
        return null
      }
      const mine = ++bookSeq
      set({ bookBusy: true })
      try {
        const res = await link.invoke('guided:bookText', { folder, changed, shown: bookShown(preview), author: fields.author, language: fields.language, rev: story.rev, format })
        if (res.saved && sameProject(folder)) {
          storyAccess.adopt(res.saved)
          get().clearBookDraftsIf(typed, folder)
        }
        if (mine !== bookSeq || !get().bookOpen || !sameProject(folder)) return null
        if (!res.ok) {
          if (res.reason === 'stale' || res.reason === 'notReady') {
            set({ book: res.preview })
            toast.error(res.message)
          } else if (res.reason === 'settings') {
            if (res.story && sameProject(folder)) storyAccess.adopt(res.story)
            toast.error(res.message)
          } else if (res.reason === 'tooLong') toast.error(bookTooLongMessage(res.chars))
          else if ('error' in res) toast.error(res.error)
          return null
        }
        // The computer may be able to build more than the share sheet can take.
        if (res.text.length > BOOK_SHARE_LIMIT) {
          toast.error(bookTooLongMessage(res.text.length))
          return null
        }
        for (const w of new Set(res.warnings)) toast.warning(w)
        const shared = await shareText({ title: res.name, name: res.name, mime: mimeOf(format), text: res.text })
        if (shared === 'copied') toast.success('Copied the book')
        return shared
      } catch (e) {
        if (mine === bookSeq) failed(e, true)
        return null
      } finally {
        if (mine === bookSeq) set({ bookBusy: false })
      }
    }
  }
})

// Every typed text goes to the phone too: Android may close the app in the background at any time.
useGuidedScene.subscribe((s, p) => {
  if (s.drafts === p.drafts && s.notSent === p.notSent) return
  const kept = guidedKept(typedFor)
  // (Every fresh view makes new maps of the same texts: those are not written again.)
  const same = (a: object, b: object): boolean => {
    const [x, y] = [Object.entries(a), Object.entries(b)]
    return x.length === y.length && x.every(([k, v]) => (b as Record<string, unknown>)[k] === v)
  }
  if (!same(kept.drafts, s.drafts) || !same(kept.notSent, s.notSent)) keepGuided(typedFor, { drafts: s.drafts, notSent: s.notSent })
})
onGuidedRead(() => {
  const { folder, openId, view } = useGuidedScene.getState()
  const { drafts, notSent } = guidedKept(typedFor)
  // The open scene was read before these texts were: what no longer fits it is listed as Not sent, as after any view.
  const settled = folder && openId && view ? settleDrafts(drafts, view, draftPrefix(folder, openId)) : { drafts, notSent: [] }
  useGuidedScene.setState({ drafts: settled.drafts, notSent: [...notSent, ...settled.notSent] })
})

/** Events from the computer: a scene job moved, or a scene's summary changed. A 0.53.0 computer never sends them. */
export function listenForGuidedSceneChanges(): void {
  link.on('guided:sceneJob', (job) => useGuidedScene.getState().job(job))
  link.on('guided:sceneChanged', (change) => useGuidedScene.getState().changed(change))
}
