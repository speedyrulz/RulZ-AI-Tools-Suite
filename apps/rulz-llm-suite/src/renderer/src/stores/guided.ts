// Guided writing, desktop: the checklist, the open wizard forms (kept while you switch between wizards), AI help jobs and
// saving. All file work and every AI job run in main (the guided:* channels); this store holds what the screens show.
// Design: docs/guided-writing-design.md, sections 5 to 8.
import { create } from 'zustand'
import { toast } from 'sonner'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_OVERVIEW_ID,
  GUIDED_STALE_MESSAGE,
  applySetupPatch,
  type GuidedAssistKind,
  type GuidedDocRef,
  type GuidedExtraBlock,
  type GuidedInterviewQuestion,
  type GuidedJob,
  type GuidedPlanFile,
  type GuidedPlanJob,
  type GuidedSaveDocResult,
  type GuidedSaveTarget,
  type GuidedStory,
  type GuidedSuggestCard,
  type GuidedTemplateId
} from '@shared/guided'
import { templateOfKind } from '@shared/guidedTemplates'
import { aiBusyReason } from '../lib/aiBusy'
import { errorMessage, invoke, on } from '../lib/api'
import {
  afterSave,
  assistRequest,
  buildSaveRequest,
  canSuggest,
  cloneForm,
  emptyFieldIds,
  formFromCard,
  formFromFile,
  isDirty,
  needsName,
  newRequestId,
  refusedValue,
  sameFolder,
  sceneTextOf,
  scenesValue,
  sizeTextOf,
  sizeValue,
  suggestionsFrom,
  useSceneDefault,
  useSizeDefault,
  withFieldText,
  withLength,
  withSceneText,
  withSizeText,
  type GuidedForm,
  type GuidedFormSizeKey,
  type GuidedSceneText,
  type ProjectBits
} from '../lib/guidedForm'
import { activePlanJob } from '../lib/guidedPlanView'
import { once } from '../lib/once'
import { flushAll, useNovel } from './novel'

export type GuidedMode = 'guided' | 'editor'

/** What the right-hand side shows. */
export type GuidedPane =
  | { kind: 'list'; template: GuidedTemplateId | 'other' }
  | { kind: 'wizard'; key: string }
  /** S2: the chapter guide. */
  | { kind: 'chapters' }
  /** 0.59.0: the Canon rules form. */
  | { kind: 'canon' }
  /** 0.59.0: the Act guide. */
  | { kind: 'acts' }
  /** S2: Ready to write. */
  | { kind: 'ready' }
  /** What Start writing opens: the scene loop of the next scene (S3). */
  | { kind: 'write' }
  /** S3: the scene loop of one scene. */
  | { kind: 'scene'; sceneId: string }
  | null

export interface DraftMessage {
  tone: 'danger' | 'warn' | 'info'
  text: string
}

/** What AI help left under the fields of one form. Nothing here is saved. */
export interface DraftAids {
  /** Field id → suggested text (shown greyed under the field). */
  suggestions: Record<string, string>
  /** Field id → alternative texts from Options. */
  options: Record<string, string[]>
  questions: GuidedInterviewQuestion[] | null
  answers: string[]
  sample: string | null
}

/** What a request carries besides the form. */
export interface AssistMore {
  fieldId?: string
  pasted?: string
  questions?: string[]
  answers?: string[]
}

export const noAids = (): DraftAids => ({ suggestions: {}, options: {}, questions: null, answers: [], sample: null })

export interface GuidedDraft {
  key: string
  template: GuidedTemplateId
  target: GuidedSaveTarget
  loading: boolean
  /** The file could not be read: the form is not shown. */
  loadError: string | null
  /** Set when the file is not valid UTF-8: the form is shown read-only. */
  readOnly: boolean
  form: GuidedForm
  /** The form as last loaded or saved. */
  saved: GuidedForm
  /** The file's sections that no field matches (read-only). */
  extra: GuidedExtraBlock[]
  /** Hash of the file the form is based on ('' for a new file). */
  baseHash: string
  saving: boolean
  savedAt: number | null
  message: DraftMessage | null
  /** `entryId`: the entry that already holds the file (a new entry's conflict); null when it is unknown. */
  conflict: { diskHash: string; diskText: string; entryId: string | null } | null
  aids: DraftAids
  /** The job this form started and waits for. */
  jobId: string | null
  /** A reply that did not parse: the raw text, shown with Retry. `id` is the job to forget afterwards. */
  jobError: { id: string; error: string; text: string } | null
  lastAssist: { kind: GuidedAssistKind; more?: AssistMore } | null
}

interface GuidedState {
  folder: string | null
  loaded: boolean
  loadError: string | null
  story: GuidedStory | null
  damaged: string | null
  docs: GuidedDocRef[]
  /** S2: plan.json as `guided:get` and `guided:planChanged` send it (pruned; null when not a guided story or damaged). */
  plan: GuidedPlanFile | null
  /** S2: set when plan.json is damaged (never written then). */
  planDamaged: string | null
  /** S2: planning jobs of this folder. */
  planJobs: Record<string, GuidedPlanJob>
  /** A wizard field to scroll to and focus once its form is shown (Fix it, Open). */
  focusField: { key: string; fieldId: string } | null
  mode: GuidedMode
  modeChosen: boolean
  pane: GuidedPane
  drafts: Record<string, GuidedDraft>
  jobs: Record<string, GuidedJob>
  /** Suggested cast, places, groups and items per list (nothing is created until Use). */
  cards: Partial<Record<GuidedTemplateId, GuidedSuggestCard[]>>
  cardsError: Partial<Record<GuidedTemplateId, { id: string; error: string; text: string }>>
  cardsJob: GuidedTemplateId | null

  init: () => Promise<void>
  enter: (folder: string | null) => void
  refresh: () => Promise<void>
  setMode: (mode: GuidedMode) => Promise<void>
  startGuided: () => Promise<boolean>
  createProject: (title: string, kind: 'guided' | 'blank') => Promise<void>

  openList: (template: GuidedTemplateId | 'other') => void
  openWizard: (template: GuidedTemplateId, entryId?: string) => void
  openNew: (template: GuidedTemplateId, card?: GuidedSuggestCard) => void
  openChapters: () => void
  openCanon: () => void
  openActs: () => void
  openReady: () => void
  openWrite: () => void
  /** S3: opens the scene loop of a scene (a scene row of the chapter guide, Start this scene). */
  openScene: (sceneId: string) => void
  /** Leaves guided view for the Editor on a scene (Open in the Editor). */
  openInEditor: (sceneId: string | null) => Promise<void>
  /** Shows a wizard field: opens the form and asks it to focus the field. */
  focusWizardField: (template: GuidedTemplateId, entryId: string | null, fieldId: string | null) => void
  clearFocusField: () => void
  upsertPlanJob: (job: GuidedPlanJob) => void
  forgetPlanJob: (id: string) => void
  ensurePane: () => void
  reloadDraft: (key: string) => Promise<void>
  discardAll: () => void

  setField: (key: string, fieldId: string, text: string) => void
  setForm: (key: string, patch: Partial<GuidedForm>) => void
  /** The overview's Story length: picking one fills the three size numbers with its defaults (saved as null). */
  setLength: (key: string, length: GuidedForm['length']) => void
  setSize: (key: string, size: GuidedFormSizeKey, text: string) => void
  resetSize: (key: string, size: GuidedFormSizeKey) => void
  /** Scenes per chapter: the From or To text, and Use default (both empty, saved as null). */
  setScenes: (key: string, part: keyof GuidedSceneText, text: string) => void
  resetScenes: (key: string) => void
  save: (key: string) => Promise<boolean>
  resolveConflict: (key: string, how: 'reload' | 'mine') => Promise<void>

  assist: (key: string, kind: GuidedAssistKind, more?: AssistMore) => Promise<void>
  retryAssist: (key: string) => Promise<void>
  useSuggestion: (key: string, fieldId: string) => void
  useAllSuggestions: (key: string) => void
  dismissSuggestion: (key: string, fieldId: string) => void
  useOption: (key: string, fieldId: string, text: string) => void
  dismissOptions: (key: string, fieldId: string) => void
  setAnswer: (key: string, index: number, text: string) => void
  useAnswerSuggestion: (key: string, index: number) => void
  submitInterview: (key: string) => Promise<void>
  dismissInterview: (key: string) => void
  dismissSample: (key: string) => void
  dismissJobError: (key: string) => void
  suggestCards: (template: GuidedTemplateId) => Promise<void>
  dismissCards: (template: GuidedTemplateId) => void
  abort: () => void
}

const RUNNING = ['queued', 'waiting', 'writing']
export const isRunning = (job: GuidedJob | null | undefined): boolean => !!job && RUNNING.includes(job.status)

/** The planning job that is running for this folder, if any. */
export function activePlanJobOf(jobs: Record<string, GuidedPlanJob>, folder: string | null): GuidedPlanJob | null {
  return activePlanJob(jobs, folder, sameFolder)
}

/** Jobs this window started: job id → the form (or list) that waits for the result. */
const mine = new Map<string, { key: string | null; template: GuidedTemplateId }>()
/** New forms whose first save gave them another key: old key → new key. */
const movedKeys = new Map<string, string>()
let refreshTimer: ReturnType<typeof setTimeout> | null = null
let epoch = 0

const projectBits = (): ProjectBits => {
  const p = useNovel.getState().state?.project
  return { title: p?.title ?? '', povTense: p?.povTense ?? '' }
}

export function keyOfTarget(target: GuidedSaveTarget): string {
  if (target.kind === 'style') return 'style'
  if (target.kind === 'new') return target.template === 'overview' ? 'overview' : `new:${target.requestId}`
  return target.id === GUIDED_OVERVIEW_ID ? 'overview' : `entry:${target.id}`
}

const filePathOf = (target: GuidedSaveTarget): string | null => (target.kind === 'style' ? 'style.md' : target.kind === 'entry' ? `bible/${target.id}.md` : null)

/** The entry id a form belongs to (for the AI prompt), or null. */
export const entryIdOf = (target: GuidedSaveTarget): string | null => (target.kind === 'entry' ? target.id : null)

/** Forms with changes that were not saved. */
export function dirtyDrafts(drafts: Record<string, GuidedDraft>): GuidedDraft[] {
  return Object.values(drafts).filter((d) => !d.loading && !d.loadError && isDirty(d.template, d.form, d.saved))
}

/** The job that is running for this folder, if any. */
export function activeJobOf(jobs: Record<string, GuidedJob>, folder: string | null): GuidedJob | null {
  return Object.values(jobs).find((j) => isRunning(j) && sameFolder(j.folder, folder)) ?? null
}

export const useGuided = create<GuidedState>((set, get) => {
  const patchDraft = (key: string, fn: Partial<GuidedDraft> | ((d: GuidedDraft) => Partial<GuidedDraft>)): void =>
    set((s) => {
      const d = s.drafts[key]
      if (!d) return s
      return { drafts: { ...s.drafts, [key]: { ...d, ...(typeof fn === 'function' ? fn(d) : fn) } } }
    })

  const blankDraft = (key: string, template: GuidedTemplateId, target: GuidedSaveTarget): GuidedDraft => {
    const { form } = formFromFile({ template, id: '', fileText: null, project: projectBits(), setup: get().story?.setup ?? DEFAULT_GUIDED_SETUP })
    return {
      key,
      template,
      target,
      loading: true,
      loadError: null,
      readOnly: false,
      form,
      saved: cloneForm(form),
      extra: [],
      baseHash: '',
      saving: false,
      savedAt: null,
      message: null,
      conflict: null,
      aids: noAids(),
      jobId: null,
      jobError: null,
      lastAssist: null
    }
  }

  /** Reads the file of a form and sets form and saved to it. A new entry has no file. */
  const loadDraft = async (key: string): Promise<void> => {
    const folder = get().folder
    const d = get().drafts[key]
    if (!folder || !d) return
    const e0 = epoch
    const path = filePathOf(d.target)
    const setup = get().story?.setup ?? DEFAULT_GUIDED_SETUP
    try {
      if (path === null) {
        const { form } = formFromFile({ template: d.template, id: '', fileText: null, project: projectBits(), setup })
        if (e0 === epoch) patchDraft(key, { loading: false, loadError: null, form, saved: cloneForm(form), extra: [], baseHash: '' })
        return
      }
      const file = await invoke('novel:readFile', folder, path)
      if (e0 !== epoch || !get().drafts[key]) return
      const id = d.target.kind === 'entry' ? d.target.id : ''
      const { form, extra } = formFromFile({ template: d.template, id, fileText: file.text, project: projectBits(), setup })
      patchDraft(key, { loading: false, loadError: null, readOnly: file.readOnly, form, saved: cloneForm(form), extra, baseHash: file.hash, conflict: null })
    } catch (e) {
      if (e0 === epoch) patchDraft(key, { loading: false, loadError: errorMessage(e) })
    }
  }

  const addDraft = (draft: GuidedDraft): void => set((s) => ({ drafts: { ...s.drafts, [draft.key]: draft } }))

  /** A form with nothing changed is dropped when you leave it, so it is read again (fresh) when you come back. */
  const dropIfClean = (key: string | null): void => {
    if (!key) return
    const d = get().drafts[key]
    if (!d || d.saving || d.jobId || isDirty(d.template, d.form, d.saved)) return
    set((s) => {
      const rest = { ...s.drafts }
      delete rest[key]
      return { drafts: rest }
    })
  }
  const paneKey = (): string | null => {
    const p = get().pane
    return p?.kind === 'wizard' ? p.key : null
  }

  /** Reloads the forms with no changes whose file (or project settings) changed elsewhere. */
  const reloadClean = async (): Promise<void> => {
    const folder = get().folder
    if (!folder) return
    const e0 = epoch
    for (const d of Object.values(get().drafts)) {
      const cur = get().drafts[d.key]
      if (!cur || cur.loading || cur.saving || cur.loadError || isDirty(cur.template, cur.form, cur.saved)) continue
      const path = filePathOf(cur.target)
      if (path === null) continue
      try {
        const file = await invoke('novel:readFile', folder, path)
        const now = get().drafts[cur.key]
        if (e0 !== epoch || !now || now.saving || isDirty(now.template, now.form, now.saved)) continue
        const id = now.target.kind === 'entry' ? now.target.id : ''
        const fresh = formFromFile({ template: now.template, id, fileText: file.text, project: projectBits(), setup: get().story?.setup ?? DEFAULT_GUIDED_SETUP })
        const differs = file.hash !== now.baseHash || isDirty(now.template, fresh.form, now.saved)
        if (differs) patchDraft(now.key, { form: fresh.form, saved: cloneForm(fresh.form), extra: fresh.extra, baseHash: file.hash, readOnly: file.readOnly, conflict: null })
      } catch {
        // The file may have gone; the next change event tries again.
      }
    }
  }

  const refreshSoon = (): void => {
    if (refreshTimer) clearTimeout(refreshTimer)
    refreshTimer = setTimeout(() => {
      refreshTimer = null
      void get().refresh().then(() => reloadClean())
    }, 200)
  }

  // A draft that already sits at the key a form is about to move to, and holds edits that are not saved, must not be overwritten.
  const blockedBy = (oldKey: string, newKey: string): boolean => {
    const other = get().drafts[newKey]
    return newKey !== oldKey && !!other && (other.loading || dirtyDrafts({ [newKey]: other }).length > 0)
  }
  const OPEN_ELSEWHERE = 'That entry is already open in another form with changes that are not saved. Save or discard those changes first.'

  const rekey = (oldKey: string, draft: GuidedDraft): void => {
    // A job the form waits for must find it under its new key.
    movedKeys.set(oldKey, draft.key)
    for (const rec of mine.values()) if (rec.key === oldKey) rec.key = draft.key
    set((s) => {
      const rest = { ...s.drafts }
      delete rest[oldKey]
      rest[draft.key] = draft
      const pane: GuidedPane = s.pane?.kind === 'wizard' && s.pane.key === oldKey ? { kind: 'wizard', key: draft.key } : s.pane
      return { drafts: rest, pane }
    })
  }

  // ---- job results ----------------------------------------------------------------------------

  const applyJob = (job: GuidedJob): void => {
    const rec = mine.get(job.id)
    if (!rec || isRunning(job)) return
    mine.delete(job.id)
    const finish = (): void => void invoke('guided:dismiss', job.id).catch(() => undefined)
    const key = rec.key
    if (key === null) {
      set({ cardsJob: null })
      if (job.status === 'done' && job.result && 'cards' in job.result) {
        const cards = job.result.cards
        set((s) => ({ cards: { ...s.cards, [rec.template]: cards }, cardsError: { ...s.cardsError, [rec.template]: undefined } }))
        if (cards.length === 0) toast.message('No new suggestions. Everything it came up with is already in the story.')
      } else if (job.status === 'error') {
        set((s) => ({ cardsError: { ...s.cardsError, [rec.template]: { id: job.id, error: job.error ?? 'The reply could not be used.', text: job.text } } }))
        return // kept until Retry or Dismiss
      }
      return finish()
    }
    const d = get().drafts[key]
    if (!d) return finish()
    if (job.status === 'error') {
      patchDraft(key, { jobId: null, jobError: { id: job.id, error: job.error ?? 'The reply could not be used.', text: job.text } })
      return // the raw reply stays until Retry or Dismiss
    }
    if (job.status === 'stopped') {
      patchDraft(key, { jobId: null, message: { tone: 'info', text: 'Stopped. Nothing was changed.' } })
      return finish()
    }
    const result = job.result
    const note = job.warnings.length > 0 ? job.warnings.join(' ') : null
    if (job.status === 'done' && result) {
      if ('values' in result) {
        const suggestions = suggestionsFrom(d.template, d.form, result.values)
        patchDraft(key, (x) => ({
          jobId: null,
          aids: { ...x.aids, suggestions: { ...x.aids.suggestions, ...suggestions }, questions: job.kind === 'interviewFill' ? null : x.aids.questions },
          message: Object.keys(suggestions).length === 0 ? { tone: 'info', text: 'The model had nothing to add to the empty fields.' } : note ? { tone: 'info', text: note } : null
        }))
      } else if ('options' in result) {
        const fieldId = job.fieldId ?? ''
        patchDraft(key, (x) => ({
          jobId: null,
          aids: { ...x.aids, options: { ...x.aids.options, [fieldId]: result.options } },
          message: result.options.length === 0 ? { tone: 'info', text: 'No options came back. Try again.' } : null
        }))
      } else if ('questions' in result) {
        patchDraft(key, (x) => ({ jobId: null, aids: { ...x.aids, questions: result.questions, answers: result.questions.map(() => '') }, message: note ? { tone: 'info', text: note } : null }))
      } else if ('text' in result) {
        patchDraft(key, (x) => ({ jobId: null, aids: { ...x.aids, sample: result.text }, message: null }))
      } else patchDraft(key, { jobId: null })
    } else patchDraft(key, { jobId: null })
    finish()
  }

  return {
    folder: null,
    loaded: false,
    loadError: null,
    story: null,
    damaged: null,
    docs: [],
    plan: null,
    planDamaged: null,
    planJobs: {},
    focusField: null,
    mode: 'editor',
    modeChosen: false,
    pane: null,
    drafts: {},
    jobs: {},
    cards: {},
    cardsError: {},
    cardsJob: null,

    init: once(async () => {
      on('guided:job', (job) => {
        if (!sameFolder(job.folder, get().folder)) return
        set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }))
        applyJob(job)
      })
      on('guided:planJob', (job) => {
        if (!sameFolder(job.folder, get().folder)) return
        get().upsertPlanJob(job)
      })
      on('guided:planChanged', (c) => {
        if (!sameFolder(c.folder, get().folder)) return
        set({ plan: c.plan, planDamaged: c.damaged })
      })
      on('guided:changed', (c) => {
        if (!sameFolder(c.folder, get().folder)) return
        set({ story: c.story, damaged: null })
        if (!c.story) set({ mode: 'editor', pane: null })
        // The setup (length, planning) may have changed on another screen: forms with no changes follow it.
        refreshSoon()
      })
      on('novel:changed', (e) => {
        if (sameFolder(e.folder, get().folder)) refreshSoon()
      })
      useNovel.subscribe((s) => {
        if ((s.folder ?? null) !== get().folder) get().enter(s.folder ?? null)
      })
      get().enter(useNovel.getState().folder ?? null)
    }),

    enter: (folder) => {
      epoch++
      mine.clear()
      movedKeys.clear()
      if (refreshTimer) clearTimeout(refreshTimer)
      refreshTimer = null
      set({ folder, loaded: false, loadError: null, story: null, damaged: null, docs: [], plan: null, planDamaged: null, planJobs: {}, focusField: null, mode: 'editor', modeChosen: false, pane: null, drafts: {}, jobs: {}, cards: {}, cardsError: {}, cardsJob: null })
      if (!folder) return
      void get()
        .refresh()
        .then(async () => {
          // A job that is still running (the window was reloaded) shows up in the progress strip.
          try {
            const jobs = await invoke('guided:jobs', folder)
            if (get().folder === folder) set({ jobs: Object.fromEntries(jobs.map((j) => [j.id, j])) })
          } catch {
            // No jobs shown.
          }
          try {
            const planJobs = await invoke('guided:planJobs', folder)
            if (get().folder === folder && Array.isArray(planJobs)) set({ planJobs: Object.fromEntries(planJobs.map((j) => [j.id, j])) })
          } catch {
            // An older computer has no planning jobs.
          }
        })
    },

    refresh: async () => {
      const folder = get().folder
      if (!folder) return
      try {
        const r = await invoke('guided:get', folder)
        if (get().folder !== folder) return
        set((s) => ({ story: r.story, damaged: r.damaged, docs: r.docs, plan: r.plan ?? null, planDamaged: r.planDamaged ?? null, loaded: true, loadError: null, ...(!s.modeChosen && r.story ? { mode: 'guided' as GuidedMode } : {}) }))
      } catch (e) {
        if (get().folder === folder) set({ loaded: true, loadError: errorMessage(e) })
      }
    },

    setMode: async (mode) => {
      if (mode === 'guided') {
        // What was typed in the Editor is on disk before the forms read it.
        const r = await flushAll()
        if (!r.ok) {
          toast.error('Some text in the Editor could not be saved, so the guided view stays closed: ' + r.failed.join(', '))
          return
        }
        set({ mode, modeChosen: true })
        await get().refresh()
        get().ensurePane()
        return
      }
      set({ mode, modeChosen: true })
    },

    startGuided: async () => {
      const folder = get().folder
      if (!folder) return false
      try {
        const story = await invoke('guided:start', folder, DEFAULT_GUIDED_SETUP)
        if (get().folder !== folder) return false
        set({ story, damaged: null, mode: 'guided', modeChosen: true })
        await get().refresh()
        get().openWizard('overview')
        return true
      } catch (e) {
        toast.error(`Could not make this a guided story: ${errorMessage(e)}`)
        return false
      }
    },

    createProject: async (title, kind) => {
      // false: nothing was created, and the project that was open may still be.
      if ((await useNovel.getState().createProject(title)) === false) return
      const folder = useNovel.getState().folder
      if (!folder || kind !== 'guided') return
      if (get().folder !== folder) get().enter(folder)
      await get().startGuided()
    },

    openList: (template) => {
      const before = paneKey()
      set({ pane: { kind: 'list', template } })
      dropIfClean(before)
    },

    openWizard: (template, entryId) => {
      const before = paneKey()
      let target: GuidedSaveTarget
      if (template === 'style') target = { kind: 'style' }
      else if (template === 'overview') {
        const has = useNovel.getState().state?.bible.some((e) => e.id === GUIDED_OVERVIEW_ID)
        target = has ? { kind: 'entry', id: GUIDED_OVERVIEW_ID, template: 'overview' } : { kind: 'new', template: 'overview', requestId: newRequestId() }
      } else {
        if (!entryId) return
        target = { kind: 'entry', id: entryId, template }
      }
      const key = keyOfTarget(target)
      set({ pane: { kind: 'wizard', key } })
      if (!get().drafts[key]) {
        addDraft(blankDraft(key, template, target))
        void loadDraft(key)
      }
      if (before !== key) dropIfClean(before)
    },

    openNew: (template, card) => {
      if (!needsName(template)) return
      const before = paneKey()
      const target: GuidedSaveTarget = { kind: 'new', template, requestId: newRequestId() }
      const key = keyOfTarget(target)
      const draft = blankDraft(key, template, target)
      if (card) {
        const form = formFromCard(template, card, projectBits(), get().story?.setup ?? DEFAULT_GUIDED_SETUP)
        draft.form = form
      }
      draft.loading = false
      addDraft(draft)
      set({ pane: { kind: 'wizard', key } })
      dropIfClean(before)
    },

    openChapters: () => {
      const before = paneKey()
      set({ pane: { kind: 'chapters' } })
      dropIfClean(before)
    },

    openCanon: () => {
      const before = paneKey()
      set({ pane: { kind: 'canon' } })
      dropIfClean(before)
    },

    openActs: () => {
      const before = paneKey()
      set({ pane: { kind: 'acts' } })
      dropIfClean(before)
    },

    openReady: () => {
      const before = paneKey()
      set({ pane: { kind: 'ready' } })
      dropIfClean(before)
    },

    openWrite: () => {
      const before = paneKey()
      set({ pane: { kind: 'write' } })
      dropIfClean(before)
    },

    openScene: (sceneId) => {
      const before = paneKey()
      set({ pane: { kind: 'scene', sceneId } })
      dropIfClean(before)
    },

    openInEditor: async (sceneId) => {
      await get().setMode('editor')
      if (sceneId) await useNovel.getState().selectScene(sceneId)
    },

    focusWizardField: (template, entryId, fieldId) => {
      get().openWizard(template, entryId ?? undefined)
      const pane = get().pane
      if (fieldId && pane?.kind === 'wizard') set({ focusField: { key: pane.key, fieldId } })
    },

    clearFocusField: () => set({ focusField: null }),

    upsertPlanJob: (job) => set((s) => ({ planJobs: { ...s.planJobs, [job.id]: job } })),

    forgetPlanJob: (id) =>
      set((s) => {
        const { [id]: _gone, ...rest } = s.planJobs
        void _gone
        return { planJobs: rest }
      }),

    ensurePane: () => {
      if (!get().pane && get().story) get().openWizard('overview')
    },

    reloadDraft: async (key) => {
      patchDraft(key, { loading: true, message: null, conflict: null, aids: noAids(), jobError: null })
      await loadDraft(key)
    },

    discardAll: () => {
      set({ drafts: {}, pane: null })
    },

    setField: (key, fieldId, text) => patchDraft(key, (d) => ({ form: withFieldText(d.form, fieldId, text), message: d.message?.tone === 'danger' ? null : d.message })),

    setForm: (key, patch) => patchDraft(key, (d) => ({ form: { ...d.form, ...patch }, message: d.message?.tone === 'danger' ? null : d.message })),

    setLength: (key, length) => patchDraft(key, (d) => ({ form: withLength(d.form, length), message: d.message?.tone === 'danger' ? null : d.message })),

    setSize: (key, size, text) => patchDraft(key, (d) => ({ form: withSizeText(d.form, size, text), message: d.message?.tone === 'danger' ? null : d.message })),

    resetSize: (key, size) => patchDraft(key, (d) => ({ form: useSizeDefault(d.form, size), message: d.message?.tone === 'danger' ? null : d.message })),

    setScenes: (key, part, text) => patchDraft(key, (d) => ({ form: withSceneText(d.form, part, text), message: d.message?.tone === 'danger' ? null : d.message })),

    resetScenes: (key) => patchDraft(key, (d) => ({ form: useSceneDefault(d.form), message: d.message?.tone === 'danger' ? null : d.message })),

    save: async (key) => {
      const folder = get().folder
      const d = get().drafts[key]
      if (!folder || !d || d.saving || d.loading || d.loadError || d.readOnly) return false
      if (!isDirty(d.template, d.form, d.saved)) return true
      if (needsName(d.template) && d.form.name.trim() === '') {
        patchDraft(key, { message: { tone: 'danger', text: 'Give it a name first.' } })
        return false
      }
      const refused = refusedValue(d.template, d.form, d.saved)
      if (refused) {
        patchDraft(key, { message: { tone: 'danger', text: refused } })
        return false
      }
      const req = buildSaveRequest({ folder, template: d.template, target: d.target, form: d.form, saved: d.saved, baseHash: d.baseHash, rev: get().story?.rev ?? null })
      const sent = cloneForm(d.form)
      const previous = cloneForm(d.saved)
      const e0 = epoch
      patchDraft(key, { saving: true, message: null, conflict: null })
      let res: GuidedSaveDocResult
      try {
        res = await invoke('guided:saveDoc', req)
      } catch (e) {
        // The answer was lost or the call was refused: the form and its request id stay as they are, so Save can be pressed again.
        if (e0 === epoch) patchDraft(key, { saving: false, message: { tone: 'danger', text: `Not saved: ${errorMessage(e)}` } })
        return false
      }
      if (e0 !== epoch || !get().drafts[key]) return false
      /** The file was written: the saved form is what was sent, and a new entry is now an existing one. Returns the form's key. */
      const wroteFile = (hash: string, entryId: string | null | undefined, notSaved: ('project' | 'setup')[]): string => {
        const cur = get().drafts[key]
        if (!cur) return key
        let target = cur.target
        if (target.kind === 'new' && entryId) target = { kind: 'entry', id: entryId, template: target.template }
        const savedForm = afterSave(cur.template, sent, previous, notSaved)
        // The style wizard's point of view also set project.povTense: that is now the saved value.
        if (cur.template === 'style' && !notSaved.includes('project') && req.projectPatch?.povTense !== undefined) savedForm.povTense = req.projectPatch.povTense
        const next: GuidedDraft = { ...cur, target, baseHash: hash, saved: savedForm, saving: false, savedAt: Date.now(), conflict: null }
        const newKey = keyOfTarget(target)
        if (newKey !== key && blockedBy(key, newKey)) {
          // The file is written. The other form for the same entry keeps its edits; this one stays under its own key
          // (still a new entry with the same request id, so nothing is written twice) and says so.
          set((s) => ({ drafts: { ...s.drafts, [key]: { ...next, target: cur.target, baseHash: '', message: { tone: 'warn', text: `Saved. ${OPEN_ELSEWHERE}` } } } }))
          void useNovel.getState().reloadState()
          return key
        }
        if (newKey !== key) rekey(key, { ...next, key: newKey })
        else set((s) => ({ drafts: { ...s.drafts, [key]: next } }))
        void useNovel.getState().reloadState()
        return newKey
      }
      if (res.ok) {
        wroteFile(res.hash, res.entryId, [])
        const rev = res.rev
        if (rev !== null) {
          set((s) =>
            s.story
              ? {
                  story: {
                    ...s.story,
                    rev,
                    // applySetupPatch keeps scenesPerChapter and sceneRange in step, as the main process does.
                    setup: applySetupPatch(
                      {
                        ...s.story.setup,
                        length: sent.length,
                        planning: sent.planning,
                        chapters: sizeValue(sent.size.chapters),
                        wordsPerScene: sizeValue(sent.size.wordsPerScene)
                      },
                      { sceneRange: scenesValue(sent) }
                    )
                  }
                }
              : s
          )
        }
        void get().refresh()
        return true
      }
      if (res.reason === 'conflict' && res.cause === 'project') {
        // Nothing was written: the title or point of view in project.json changed elsewhere. Take the new project
        // values as the saved ones; the author's own edits stay in the form.
        await useNovel.getState().reloadState()
        const bits = projectBits()
        patchDraft(key, (x) => ({
          saving: false,
          saved: { ...x.saved, title: bits.title, povTense: bits.povTense },
          message: { tone: 'warn', text: 'The title or the point of view and tense was changed on another screen. It has been reloaded; press Save to try again.' }
        }))
        return false
      }
      if (res.reason === 'conflict') {
        patchDraft(key, { saving: false, conflict: { diskHash: res.diskHash, diskText: res.diskText, entryId: res.entryId }, message: { tone: 'warn', text: 'This file was changed somewhere else (the Editor, another window or your phone) since you opened it.' } })
        return false
      }
      if (res.reason === 'stale') {
        patchDraft(key, { saving: false, message: { tone: 'warn', text: res.message || GUIDED_STALE_MESSAGE } })
        await get().refresh()
        const fresh = get().story
        if (fresh) patchDraft(key, (x) => ({ saved: { ...x.saved, length: fresh.setup.length, planning: fresh.setup.planning, size: sizeTextOf(fresh.setup), scenes: sceneTextOf(fresh.setup) } }))
        return false
      }
      // error: when the file was written first, the form keeps its values and Save retries the rest.
      if (res.hash !== undefined) {
        const k2 = wroteFile(res.hash, res.entryId, res.notSaved ?? [])
        if (res.notSaved?.includes('project')) {
          // The project keys may have changed elsewhere: the next Save is based on their current values.
          await useNovel.getState().reloadState()
          const bits = projectBits()
          patchDraft(k2, (x) => ({ saved: { ...x.saved, title: bits.title, povTense: bits.povTense } }))
        }
        patchDraft(k2, { message: { tone: 'danger', text: `${res.error} Press Save to try the rest again.` } })
        return false
      }
      patchDraft(key, { saving: false, message: { tone: 'danger', text: res.error } })
      return false
    },

    resolveConflict: async (key, how) => {
      const d = get().drafts[key]
      if (!d?.conflict) return
      const c = d.conflict
      if (how === 'reload') {
        // A new entry's conflict names the entry that now holds the file: move to it, then load it (not a blank form).
        if (d.target.kind === 'new' && c.entryId) {
          const target: GuidedSaveTarget = { kind: 'entry', id: c.entryId, template: d.template }
          const newKey = keyOfTarget(target)
          if (blockedBy(key, newKey)) {
            patchDraft(key, { message: { tone: 'warn', text: OPEN_ELSEWHERE } })
            return
          }
          rekey(key, { ...d, key: newKey, target })
          return get().reloadDraft(newKey)
        }
        return get().reloadDraft(key)
      }
      // A new entry's conflict names the entry that now holds the file; without it the form cannot be rebased.
      let target: GuidedSaveTarget = d.target
      if (d.target.kind === 'new') {
        if (!c.entryId) return
        target = { kind: 'entry', id: c.entryId, template: d.template }
        if (blockedBy(key, keyOfTarget(target))) {
          patchDraft(key, { message: { tone: 'warn', text: OPEN_ELSEWHERE } })
          return
        }
      }
      const id = target.kind === 'entry' ? target.id : ''
      const fresh = formFromFile({ template: d.template, id, fileText: c.diskText, project: projectBits(), setup: get().story?.setup ?? DEFAULT_GUIDED_SETUP })
      // Only the fields that differ from the new version are written over it.
      const next: GuidedDraft = {
        ...d,
        target,
        conflict: null,
        baseHash: c.diskHash,
        extra: fresh.extra,
        saved: { ...d.saved, name: fresh.form.name, values: fresh.form.values, endingChoice: fresh.form.endingChoice },
        message: { tone: 'info', text: 'Your changes will be written over the new version where they differ. Press Save.' }
      }
      const newKey = keyOfTarget(target)
      if (newKey !== key) rekey(key, { ...next, key: newKey })
      else set((st) => ({ drafts: { ...st.drafts, [key]: next } }))
    },

    // ---- AI help -------------------------------------------------------------------------------

    assist: async (key, kind, more) => {
      const folder = get().folder
      const d = get().drafts[key]
      if (!folder || !d) return
      const busy = aiBusyReason()
      if (busy) {
        patchDraft(key, { message: { tone: 'warn', text: `${busy} Try again when it has finished.` } })
        return
      }
      if (kind === 'fill' && emptyFieldIds(d.template, d.form, d.saved).length === 0) {
        patchDraft(key, { message: { tone: 'info', text: 'Every field already has text.' } })
        return
      }
      const req = assistRequest({ folder, kind, template: d.template, form: d.form, saved: d.saved, entryId: entryIdOf(d.target), extra: d.extra, more })
      patchDraft(key, { message: null, jobError: null, lastAssist: { kind, more } })
      try {
        const job = await invoke('guided:assist', req)
        if (get().folder !== folder) return
        const at = movedKeys.get(key) ?? key
        mine.set(job.id, { key: at, template: d.template })
        set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }))
        patchDraft(at, { jobId: job.id })
        // The job may already have ended when the answer arrives.
        const latest = get().jobs[job.id]
        if (latest && !isRunning(latest)) applyJob(latest)
        else if (!isRunning(job)) applyJob(job)
      } catch (e) {
        patchDraft(movedKeys.get(key) ?? key, { message: { tone: 'danger', text: errorMessage(e) } })
      }
    },

    retryAssist: async (key) => {
      const d = get().drafts[key]
      if (!d?.lastAssist) return
      get().dismissJobError(key)
      await get().assist(key, d.lastAssist.kind, d.lastAssist.more)
    },

    useSuggestion: (key, fieldId) =>
      patchDraft(key, (d) => {
        const text = d.aids.suggestions[fieldId]
        if (text === undefined) return {}
        const { [fieldId]: _used, ...rest } = d.aids.suggestions
        void _used
        return { form: withFieldText(d.form, fieldId, text), aids: { ...d.aids, suggestions: rest } }
      }),

    useAllSuggestions: (key) =>
      patchDraft(key, (d) => {
        let form = d.form
        for (const [id, text] of Object.entries(d.aids.suggestions)) form = withFieldText(form, id, text)
        return { form, aids: { ...d.aids, suggestions: {} } }
      }),

    dismissSuggestion: (key, fieldId) =>
      patchDraft(key, (d) => {
        const { [fieldId]: _gone, ...rest } = d.aids.suggestions
        void _gone
        return { aids: { ...d.aids, suggestions: rest } }
      }),

    useOption: (key, fieldId, text) =>
      patchDraft(key, (d) => {
        const { [fieldId]: _gone, ...rest } = d.aids.options
        void _gone
        return { form: withFieldText(d.form, fieldId, text), aids: { ...d.aids, options: rest } }
      }),

    dismissOptions: (key, fieldId) =>
      patchDraft(key, (d) => {
        const { [fieldId]: _gone, ...rest } = d.aids.options
        void _gone
        return { aids: { ...d.aids, options: rest } }
      }),

    setAnswer: (key, index, text) => patchDraft(key, (d) => ({ aids: { ...d.aids, answers: d.aids.answers.map((a, i) => (i === index ? text : a)) } })),

    useAnswerSuggestion: (key, index) =>
      patchDraft(key, (d) => {
        const s = d.aids.questions?.[index]?.suggestion ?? ''
        return { aids: { ...d.aids, answers: d.aids.answers.map((a, i) => (i === index ? s : a)) } }
      }),

    submitInterview: async (key) => {
      const d = get().drafts[key]
      const qs = d?.aids.questions
      if (!d || !qs) return
      if (d.aids.answers.every((a) => a.trim() === '')) {
        patchDraft(key, { message: { tone: 'warn', text: 'Answer at least one question first.' } })
        return
      }
      await get().assist(key, 'interviewFill', { questions: qs.map((q) => q.question), answers: d.aids.answers })
    },

    dismissInterview: (key) => patchDraft(key, (d) => ({ aids: { ...d.aids, questions: null, answers: [] } })),
    dismissSample: (key) => patchDraft(key, (d) => ({ aids: { ...d.aids, sample: null } })),

    dismissJobError: (key) => {
      const err = get().drafts[key]?.jobError
      if (!err) return
      patchDraft(key, { jobError: null })
      void invoke('guided:dismiss', err.id).catch(() => undefined)
    },

    suggestCards: async (template) => {
      const folder = get().folder
      if (!folder || !canSuggest(template)) return
      const busy = aiBusyReason()
      if (busy) {
        toast.message(`${busy} Try again when it has finished.`)
        return
      }
      get().dismissCards(template)
      try {
        const job = await invoke('guided:assist', { folder, kind: 'suggest', template, values: {}, before: {} })
        if (get().folder !== folder) return
        mine.set(job.id, { key: null, template })
        set((s) => ({ jobs: { ...s.jobs, [job.id]: job }, cardsJob: template }))
        const latest = get().jobs[job.id]
        if (latest && !isRunning(latest)) applyJob(latest)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    dismissCards: (template) => {
      const err = get().cardsError[template]
      if (err) void invoke('guided:dismiss', err.id).catch(() => undefined)
      set((s) => ({ cards: { ...s.cards, [template]: undefined }, cardsError: { ...s.cardsError, [template]: undefined } }))
    },

    abort: () => {
      const job = activeJobOf(get().jobs, get().folder) ?? activePlanJobOf(get().planJobs, get().folder)
      if (job) void invoke('guided:abort', job.id).catch((e) => toast.error(errorMessage(e)))
    }
  }
})

/** The checklist wizard that holds an entry: entries without the template key follow their kind. */
export function templateOfEntry(docs: GuidedDocRef[], entryId: string, kind: Parameters<typeof templateOfKind>[0]): GuidedTemplateId | null {
  return docs.find((d) => d.entryId === entryId)?.template ?? templateOfKind(kind)
}

