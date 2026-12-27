import { toast } from 'sonner'
import { create } from 'zustand'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE,
  GUIDED_OVERVIEW_ID,
  GUIDED_PHONE_UPDATE_MESSAGE,
  GUIDED_STALE_MESSAGE,
  isGuidedRefusal,
  type GuidedAssistRequest,
  type GuidedChange,
  type GuidedDocRef,
  type GuidedJob,
  type GuidedLength,
  type GuidedOpenTarget,
  type GuidedSetup,
  type GuidedSizeKey,
  type GuidedStory,
  type GuidedTemplateId,
  type GuidedValues
} from '@shared/guided'
import { errorMessage } from '../lib/format'
import {
  buildAssistRequest,
  buildSaveRequest,
  formEntryId,
  newRequestId,
  openForm,
  isFormDirty,
  pickLength,
  rebaseOnDisk,
  rebaseProjectFields,
  rebaseSetup,
  saveRefusal,
  setSceneText,
  setSizeText,
  styleProjectPov,
  suggestedValues,
  useDefaultScenes,
  useDefaultSize,
  type GuidedForm
} from '../lib/guidedForm'
import { canonDirty, canonPatch, canonProblem, canonSaved, canonWaiting, keepCanonMine, openCanon, rebaseCanon, takeCanonTheirs, type CanonForm } from '../lib/guidedCanon'
import { JOB_GONE_MESSAGE, routeFor, sameFolder } from '../lib/guidedPlan'
import { link } from '../lib/remote'
import { listenForGuidedPlanChanges, useGuidedPlan } from './guidedPlan'
import { listenForGuidedSceneChanges, setStoryAccess, useGuidedScene } from './guidedScene'
import { folderKey, guidedKept, keepGuided, onGuidedRead } from './guidedKeep'
import { useProject } from './project'

/** What the phone shows for a refusal: an older computer does not know the guided channels. */
export function guidedError(e: unknown): string {
  const message = errorMessage(e)
  return isGuidedRefusal(message) ? GUIDED_PHONE_UPDATE_MESSAGE : message
}

export const isJobRunning = (job: GuidedJob): boolean => ['queued', 'waiting', 'writing'].includes(job.status)

/**
 * The newest suggestions asked for from this wizard's list that are still worth showing: being written, with cards not
 * used yet, or failed. (A failed one only while it was the last job: Retry sends the last request.) Null when none.
 */
export function suggestionsJob(s: Pick<GuidedStore, 'jobs' | 'ownJobs' | 'jobForms' | 'used'>, template: GuidedTemplateId): string | null {
  for (const id of [...s.ownJobs].reverse()) {
    const job = s.jobs[id]
    if (job?.kind !== 'suggest' || job.template !== template || s.jobForms[id] !== null) continue
    if (isJobRunning(job)) return id
    if (job.status === 'error' && s.ownJobs[s.ownJobs.length - 1] === id) return id
    const cards = job.status === 'done' && job.result && 'cards' in job.result ? job.result.cards : []
    if (cards.some((c) => !s.used.includes(`${id}:card:${c.name}`))) return id
  }
  return null
}

/** guide = the chapter guide, ready = Ready to write (guided writing S2); canon and acts = Canon rules and the Act guide (0.59.0). */
export type GuidedScreen = 'checklist' | 'list' | 'form' | 'guide' | 'ready' | 'canon' | 'acts'

interface GuidedStore {
  folder: string | null
  loaded: boolean
  /** The computer is too old for guided writing. */
  unsupported: boolean
  error: string
  story: GuidedStory | null
  damaged: string | null
  docs: GuidedDocRef[]
  screen: GuidedScreen
  /** The wizard whose entries are listed (screen 'list'). */
  listTemplate: GuidedTemplateId | null
  /** Where Back goes when a form or list was opened from the chapter guide or Ready to write (Fix it, Add character). */
  returnScreen: 'guide' | 'ready' | null
  /** A field of the open form to scroll to (Fix it on "Premise written"). */
  focusField: string | null
  form: GuidedForm | null
  formLoading: boolean
  formError: string
  /** The Canon rules text area (screen 'canon'); null when it is not open. */
  canon: CanonForm | null
  saving: boolean
  /** The file changed on another screen while this form was open. */
  conflict: { diskHash: string; diskText: string; entryId: string | null } | null
  jobs: Record<string, GuidedJob>
  ownJobs: string[]
  /** The form (key) each own job was asked from; null for a job asked from a list. Its suggestions show only there. */
  jobForms: Record<string, string | null>
  /** Set while the author is asked whether to leave the project with unsaved wizard text. */
  leaveAsk: ((leave: boolean) => void) | null
  /** The job the AI help sheet shows. */
  shownJobId: string | null
  /** Suggestions already used: `${jobId}:${fieldId or card name}`. */
  used: string[]
  answers: string[]
  lastRequest: GuidedAssistRequest | null
  assistOpen: boolean
  starting: boolean
  /** Reads the guided state of a project (and starts over when the project is another one). */
  load: (folder: string) => Promise<void>
  refresh: () => Promise<void>
  /**
   * Starts over. Unsaved wizard text goes from the phone too (the author was asked, see askLeave), unless `keepTyped`:
   * then it is there again when the project is opened the next time.
   */
  reset: (keepTyped?: boolean) => void
  makeGuided: () => Promise<boolean>
  showChecklist: () => void
  showList: (template: GuidedTemplateId) => void
  /** Leaves a wizard's list: back to where it was opened from. */
  closeList: () => void
  showGuide: () => void
  showReady: () => void
  /** 0.59.0: the Act guide screen, and the Canon rules screen (its text starts as the saved rules). */
  showActs: () => void
  showCanon: () => void
  /** Leaves Canon rules: the typed text is dropped (the screen asks first when it holds changes). */
  closeCanon: () => void
  setCanonText: (text: string) => void
  /** Rules another screen saved while text was typed: take them (drops the text) or keep the text over them. */
  useCanonTheirs: () => void
  keepCanonMine: () => void
  /** Saves the rules through the setup path, with `canonRules` only; false when nothing was saved. */
  saveCanon: () => Promise<boolean>
  /** Fix it and Open: goes where the target says; Back returns to `from`. */
  openTarget: (target: GuidedOpenTarget, from: 'guide' | 'ready') => Promise<boolean>
  /** A scene list names someone who is not in the bible: opens a new character with that name; Back returns to the guide. */
  addCharacter: (name: string) => void
  clearFocus: () => void
  openOverview: () => Promise<boolean>
  openStyle: () => Promise<boolean>
  openEntry: (id: string, template: GuidedTemplateId) => Promise<boolean>
  openNew: (template: GuidedTemplateId, name?: string, summary?: string) => void
  closeForm: () => void
  setName: (name: string) => void
  setValue: (fieldId: string, text: string) => void
  setProject: (patch: Partial<GuidedForm['project']>) => void
  setSetup: (patch: Partial<NonNullable<GuidedForm['setup']>>) => void
  /** Story length: fills the three size numbers with the length's defaults (saved as null). */
  setLength: (length: GuidedLength) => void
  setSize: (key: GuidedSizeKey, text: string) => void
  useDefaultSize: (key: GuidedSizeKey) => void
  /** 0.58.0: the From / To of Scenes per chapter (only with a computer that has scene ranges). */
  setScene: (field: 'from' | 'to', text: string) => void
  useDefaultScenes: () => void
  save: () => Promise<boolean>
  keepMine: () => void
  useDisk: () => void
  setAssistOpen: (open: boolean) => void
  /** Resolves true when the project may be left: no unsaved wizard text, or the author chose to discard it. */
  askLeave: () => Promise<boolean>
  answerLeave: (leave: boolean) => void
  assist: (kind: GuidedAssistRequest['kind'], more?: Partial<Pick<GuidedAssistRequest, 'fieldId' | 'questions' | 'answers' | 'pasted'>>) => Promise<GuidedJob | null>
  suggestFor: (template: GuidedTemplateId) => Promise<GuidedJob | null>
  retry: () => Promise<GuidedJob | null>
  abort: () => Promise<void>
  use: (jobId: string, key: string, fieldId: string, text: string) => void
  useAll: () => void
  useCard: (jobId: string, name: string, line: string) => void
  /** Opens the AI help sheet again on the suggestions of a wizard's list (see suggestionsJob). */
  showSuggestions: (template: GuidedTemplateId) => void
  setAnswer: (index: number, text: string) => void
  fillFromAnswers: () => Promise<void>
  job: (job: GuidedJob) => void
  change: (change: GuidedChange) => void
  /** S4: take a story the computer saved (the book dialog's author and language) as the story now, if it is not older. */
  adopt: (story: GuidedStory) => void
  /** S4: false once the computer refused a new settings key (a 0.54.0 computer): only the S3 keys are sent then. */
  settingsS4: boolean
  settingsSaving: boolean
  /** Saves the story settings with the story's rev; a stale rev reloads the story. */
  saveSettings: (patch: Partial<GuidedSetup>) => Promise<boolean>
  /** 0.61.0: saves the story's Planning model (null = the Writing model) through the setup path, with `planModelId` only. */
  savePlanModel: (modelId: string | null) => Promise<boolean>
}

const FRESH = {
  loading: false,
  loaded: false,
  unsupported: false,
  error: '',
  story: null,
  damaged: null,
  docs: [],
  screen: 'checklist' as GuidedScreen,
  listTemplate: null,
  returnScreen: null as 'guide' | 'ready' | null,
  focusField: null as string | null,
  form: null,
  formLoading: false,
  formError: '',
  canon: null,
  saving: false,
  conflict: null,
  jobs: {},
  ownJobs: [],
  jobForms: {},
  leaveAsk: null,
  shownJobId: null,
  used: [],
  answers: [],
  lastRequest: null,
  assistOpen: false,
  starting: false,
  settingsS4: true,
  settingsSaving: false
}

/** The computer the form and the Canon rules on screen were typed for. */
let typedFor = ''

export const useGuided = create<GuidedStore>((set, get) => {
  let seq = 0
  let formSeq = 0
  /** Counts guided:changed events applied; a load compares it with the count when it was sent. */
  let storyEvents = 0
  let startSeq = 0
  const dismissed = new Set<string>()

  /** The computer knows scene ranges (0.58.0); an older one keeps the single scenes-per-chapter number. */
  const sceneRangesNow = (): boolean => useGuidedPlan.getState().sceneRanges
  const folderOf = (): string | null => get().folder ?? useProject.getState().state?.folder ?? null
  const projectFields = (): { title: string; povTense: string } => {
    const p = useProject.getState().state?.project
    return { title: p?.title ?? '', povTense: p?.povTense ?? '' }
  }
  const failed = (e: unknown): void => {
    const message = guidedError(e)
    if (message === GUIDED_PHONE_UPDATE_MESSAGE) set({ unsupported: true })
    toast.error(message)
  }
  const patchForm = (patch: (f: GuidedForm) => GuidedForm): void => {
    const f = get().form
    if (f) set({ form: patch(f), formError: '' })
  }

  /**
   * The form after the file was saved: what was sent is now what is saved (`before`); what was typed while the save
   * ran stays as it is. `notSaved` names the steps after the file that failed (they stay unsaved).
   */
  const afterSave = (sent: GuidedForm, current: GuidedForm, res: { hash?: string; entryId?: string | null; rev?: number | null }, notSaved: ('project' | 'setup')[]): GuidedForm => {
    const entryId = res.entryId ?? null
    const next: GuidedForm = {
      ...current,
      baseHash: res.hash || current.baseHash,
      before: { ...sent.values },
      nameBefore: sent.name,
      target: sent.target.kind === 'new' && entryId ? { kind: 'entry', id: entryId, template: sent.template } : current.target,
      requestId: sent.target.kind === 'new' && entryId ? null : current.requestId
    }
    // The writing style form does not edit the project's own fields: without a new point of view they are as they were.
    const pov = styleProjectPov(sent)
    next.povUnsaved = notSaved.includes('project') && pov !== null
    if (!notSaved.includes('project')) next.projectBefore = { title: sent.project.title, povTense: pov ?? (sent.template === 'style' ? sent.projectBefore : sent.project).povTense }
    if (!notSaved.includes('setup') && sent.setup) next.setupBefore = { ...sent.setup }
    if (typeof res.rev === 'number') next.rev = res.rev
    return next
  }

  /** Reads the project again and bases the form's title and point of view on what is saved now. */
  const rebaseProject = async (key: string): Promise<void> => {
    await useProject.getState().reopen()
    const p = projectFields()
    if (get().form?.key === key) patchForm((f) => rebaseProjectFields(f, p))
  }

  /** Another form opens: a finished job shown for the old one goes away. A running one is shown (again), so Stop is reachable. */
  const clearShown = (): void => {
    const id = get().shownJobId
    if (id && get().jobs[id] && isJobRunning(get().jobs[id])) return
    set({ shownJobId: get().ownJobs.find((x) => get().jobs[x] && isJobRunning(get().jobs[x])) ?? null })
  }

  const startJob = async (req: GuidedAssistRequest, formKey: string | null): Promise<GuidedJob | null> => {
    if (get().starting || get().ownJobs.some((id) => get().jobs[id] && isJobRunning(get().jobs[id]))) return null
    set({ starting: true })
    // Only this request clears the flag: an answer for an older project that settles late must not clear a newer one's.
    const token = ++startSeq
    try {
      const job = await link.invoke('guided:assist', req)
      if (get().folder !== req.folder) return null
      // Retry belongs to the job shown, so its request is kept only once the computer took it. A new interview starts
      // with empty answers: the old ones belong to other questions.
      set((s) => ({
        ownJobs: [...s.ownJobs, job.id],
        jobForms: { ...s.jobForms, [job.id]: formKey },
        shownJobId: job.id,
        assistOpen: true,
        lastRequest: req,
        ...(req.kind === 'interview' ? { answers: [] } : {})
      }))
      get().job(get().jobs[job.id] ?? job)
      return job
    } catch (e) {
      failed(e)
      return null
    } finally {
      if (token === startSeq) set({ starting: false })
    }
  }

  /** Android closed the app while a form or the Canon rules held unsaved text: they are opened again as they were. */
  const restoreTyped = (): void => {
    const { folder, story, form, canon, screen } = get()
    if (!folder || !story || form || canon || screen !== 'checklist') return
    const kept = guidedKept(typedFor)
    const last = Object.values(kept.forms).filter((k) => sameFolder(k.folder, folder)).sort((a, b) => b.at - a.at)[0]
    if (last) {
      const typed = last.form.rev !== null && story.rev > last.form.rev ? rebaseSetup(last.form, story) : last.form
      set({ form: typed, screen: 'form', listTemplate: last.listTemplate, returnScreen: last.returnScreen, formError: '', conflict: null })
    } else if (kept.canon[folderKey(folder)] && useGuidedPlan.getState().actsCanon) get().showCanon()
    else return
    toast.success('Your unsaved text is still here.')
  }
  onGuidedRead(() => {
    if (get().loaded) restoreTyped()
  })

  return {
    ...FRESH,
    folder: null,

    load: async (folder) => {
      if (get().folder !== null && !sameFolder(get().folder!, folder)) get().reset(true)
      if (get().folder === null) typedFor = link.computerId ?? ''
      const mine = ++seq
      const storyMark = storyEvents
      const planMark = useGuidedPlan.getState().planEventMark()
      // The own jobs that run now: one the computer does not list in its answer is gone (it was restarted).
      const running = get().ownJobs.filter((id) => get().jobs[id] && isJobRunning(get().jobs[id]))
      const planRunning = useGuidedPlan.getState().runningOwn()
      set({ folder })
      try {
        const [got, jobs, planJobs] = await Promise.all([
          link.invoke('guided:get', folder),
          link.invoke('guided:jobs', folder).catch(() => null),
          // An S1 computer refuses the channel: the chapter guide then says to update it.
          link.invoke('guided:planJobs', folder).catch(() => null)
        ])
        if (mine !== seq) return
        // The plan store (with the capability flags) is set first, so no screen shows "update the computer" before the answer is read.
        useGuidedPlan.getState().applyGet(folder, got, planMark)
        // A guided:changed event that came while the answer was on its way is newer than the answer: the older story is not
        // installed. Only then: without such an event the answer is the truth, even with a lower rev (the story was made anew).
        set((s) => {
          const story = storyEvents !== storyMark && s.story && got.story && got.story.rev < s.story.rev ? s.story : got.story
          // An open overview form follows settings changed while the connection was away (their guided:changed never came).
          // Only a newer story: an answer sent before the form's own save must not move the form back.
          const form = s.form && story && s.form.rev !== null && story.rev > s.form.rev ? rebaseSetup(s.form, story) : s.form
          return { story, form, damaged: got.damaged, docs: got.docs, loaded: true, unsupported: false, error: '', canon: s.canon ? rebaseCanon(s.canon, story) : null }
        })
        restoreTyped()
        if (planJobs) useGuidedPlan.getState().loadJobs(planJobs, planRunning)
        // S3: the scene rows (step marks, next scene) and the open scene after a reconnect. A 0.53.0 computer refuses the
        // channel; the scene store then says so and everything from S1 and S2 keeps working (11.8).
        const scenes = useGuidedScene.getState()
        void (scenes.openId && scenes.folder && sameFolder(scenes.folder, folder) ? scenes.catchUp() : scenes.loadList(folder))
        if (jobs) {
          for (const j of jobs) get().job(j)
          for (const id of running) {
            const had = get().jobs[id]
            if (had && isJobRunning(had) && !jobs.some((j) => j.id === id)) get().job({ ...had, status: 'error', error: JOB_GONE_MESSAGE, endedAt: Date.now() })
          }
        }
      } catch (e) {
        if (mine !== seq) return
        const message = guidedError(e)
        // A failed reload keeps the screen that is loaded (its open sheets hold typed text); the next reconnect loads again.
        const s = get()
        if (message !== GUIDED_PHONE_UPDATE_MESSAGE && s.loaded && s.story && !s.error && !s.unsupported) return
        set({ unsupported: message === GUIDED_PHONE_UPDATE_MESSAGE, error: message === GUIDED_PHONE_UPDATE_MESSAGE ? '' : message, loaded: true })
      }
    },

    refresh: async () => {
      const folder = folderOf()
      if (folder) await get().load(folder)
    },

    reset: (keepTyped = false) => {
      get().leaveAsk?.(true)
      if (!keepTyped) {
        set({ form: null, canon: null })
        useGuidedPlan.setState({ edits: {}, actDrafts: {} })
      }
      seq++
      formSeq++
      dismissed.clear()
      set({ ...FRESH, folder: null })
      useGuidedPlan.getState().reset()
      useGuidedScene.getState().reset()
    },

    makeGuided: async () => {
      const folder = folderOf()
      if (!folder) return false
      try {
        const story = await link.invoke('guided:start', folder, { ...DEFAULT_GUIDED_SETUP })
        if (folderOf() !== folder) return false
        set({ story, damaged: null })
        await get().refresh()
        return true
      } catch (e) {
        failed(e)
        return false
      }
    },

    showChecklist: () => set({ screen: 'checklist', listTemplate: null, returnScreen: null, canon: null }),
    showList: (template) => set({ screen: 'list', listTemplate: template }),
    closeList: () => set((s) => ({ screen: s.returnScreen ?? 'checklist', listTemplate: null, returnScreen: null })),
    showGuide: () => set({ screen: 'guide', listTemplate: null, returnScreen: null }),
    showReady: () => set({ screen: 'ready', listTemplate: null, returnScreen: null }),
    showActs: () => set({ screen: 'acts', listTemplate: null, returnScreen: null }),

    showCanon: () =>
      set((s) => {
        const kept = s.folder !== null ? guidedKept(typedFor).canon[folderKey(s.folder)] : undefined
        return { screen: 'canon', listTemplate: null, returnScreen: null, canon: kept ? rebaseCanon(kept, s.story) : openCanon(s.story) }
      }),
    closeCanon: () => set({ screen: 'checklist', canon: null }),
    setCanonText: (text) => set((s) => (s.canon ? { canon: { ...s.canon, text } } : {})),
    useCanonTheirs: () => set((s) => (s.canon ? { canon: takeCanonTheirs(s.canon) } : {})),
    keepCanonMine: () => set((s) => (s.canon ? { canon: keepCanonMine(s.canon) } : {})),

    saveCanon: async () => {
      const c = get().canon
      if (!c) return false
      // Checked when it is sent: a screen opened before the flag changed must not send `canonRules` to an older computer.
      if (!useGuidedPlan.getState().actsCanon) {
        toast.error(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
        return false
      }
      // Rules saved on another screen wait for Use these or Keep mine: no silent overwrite.
      if (canonWaiting(c) || canonProblem(c)) return false
      const patch = canonPatch(c)
      if (!patch) return false
      const ok = await get().saveSettings(patch)
      if (!ok) return false
      // What was typed while the save ran stays; the rules sent are the new "before".
      const now = get().canon
      if (now) set({ canon: canonSaved(now, patch.canonRules ?? []) })
      toast.success('Saved.')
      return true
    },

    openTarget: async (target, from) => {
      const route = routeFor(target)
      set({ returnScreen: from, listTemplate: null })
      let ok = true
      if (route.screen === 'overview') ok = await get().openOverview()
      else if (route.screen === 'style') ok = await get().openStyle()
      else if (route.screen === 'entry') ok = await get().openEntry(route.entryId, route.template)
      else if (route.screen === 'list') get().showList(route.template)
      else {
        useGuidedPlan.getState().setIntent({ chapterId: route.chapterId, sceneId: route.sceneId, action: route.action })
        set({ screen: 'guide', returnScreen: null })
        return true
      }
      if (!ok) set({ returnScreen: null })
      else if ('fieldId' in route && route.fieldId) set({ focusField: route.fieldId })
      return ok
    },

    addCharacter: (name) => {
      set({ returnScreen: 'guide', listTemplate: null })
      get().openNew('character', name)
    },

    clearFocus: () => set({ focusField: null }),

    openOverview: async () => {
      const exists = useProject.getState().state?.bible.some((e) => e.id === GUIDED_OVERVIEW_ID)
      if (exists) return get().openEntry(GUIDED_OVERVIEW_ID, 'overview')
      get().openNew('overview', 'Story overview')
      return true
    },

    openStyle: async () => {
      const folder = folderOf()
      if (!folder) return false
      const mine = ++formSeq
      clearShown()
      set({ formLoading: true, formError: '', screen: 'form', listTemplate: null })
      try {
        const file = await link.invoke('novel:readFile', folder, 'style.md')
        if (mine !== formSeq) return false
        set({ form: openForm({ template: 'style', target: { kind: 'style' }, name: '', file, project: projectFields(), story: get().story, sceneRanges: sceneRangesNow() }), conflict: null })
        return true
      } catch (e) {
        if (mine === formSeq) {
          set({ screen: get().returnScreen ?? 'checklist' })
          failed(e)
        }
        return false
      } finally {
        if (mine === formSeq) set({ formLoading: false })
      }
    },

    openEntry: async (id, template) => {
      const folder = folderOf()
      if (!folder) return false
      const mine = ++formSeq
      const keepList = get().listTemplate
      clearShown()
      set({ formLoading: true, formError: '', screen: 'form', listTemplate: template === 'overview' ? null : keepList })
      try {
        const file = await link.invoke('novel:readFile', folder, `bible/${id}.md`)
        if (mine !== formSeq) return false
        const entry = useProject.getState().state?.bible.find((e) => e.id === id)
        set({
          form: openForm({ template, target: { kind: 'entry', id, template }, name: entry?.name ?? id, file, project: projectFields(), story: get().story, sceneRanges: sceneRangesNow() }),
          conflict: null
        })
        return true
      } catch (e) {
        if (mine === formSeq) {
          set({ screen: keepList ? 'list' : (get().returnScreen ?? 'checklist') })
          failed(e)
        }
        return false
      } finally {
        if (mine === formSeq) set({ formLoading: false })
      }
    },

    openNew: (template, name = '', summary = '') => {
      formSeq++
      clearShown()
      const form = openForm({ template, target: { kind: 'new', template, requestId: newRequestId() }, name, file: null, project: projectFields(), story: get().story, sceneRanges: sceneRangesNow() })
      if (summary) form.values = { ...form.values, summary }
      set({ form, screen: 'form', formLoading: false, formError: '', conflict: null, listTemplate: template === 'overview' ? null : get().listTemplate })
    },

    closeForm: () => {
      formSeq++
      const list = get().listTemplate
      const back = get().returnScreen
      set({ form: null, formError: '', conflict: null, focusField: null, screen: list ? 'list' : (back ?? 'checklist'), returnScreen: list ? back : null })
    },

    setName: (name) => patchForm((f) => ({ ...f, name })),
    setValue: (fieldId, text) => patchForm((f) => ({ ...f, values: { ...f.values, [fieldId]: text } })),
    setProject: (patch) => patchForm((f) => ({ ...f, project: { ...f.project, ...patch } })),
    setSetup: (patch) => patchForm((f) => (f.setup ? { ...f, setup: { ...f.setup, ...patch } } : f)),
    setLength: (length) => patchForm((f) => pickLength(f, length)),
    setSize: (key, text) => patchForm((f) => setSizeText(f, key, text)),
    useDefaultSize: (key) => patchForm((f) => useDefaultSize(f, key)),
    setScene: (field, text) => patchForm((f) => setSceneText(f, field, text)),
    useDefaultScenes: () => patchForm((f) => useDefaultScenes(f)),

    save: async () => {
      const form = get().form
      const folder = folderOf()
      if (!form || !folder || get().saving) return false
      // The form chose range mode when it opened; if the link now goes to an older computer, nothing new is sent to it.
      const refusal = form.sceneRanges && !sceneRangesNow() ? GUIDED_PHONE_UPDATE_MESSAGE : saveRefusal(form)
      if (refusal) {
        set({ formError: refusal })
        toast.error(refusal)
        return false
      }
      // The answer belongs to the form it was sent for: if the author left it meanwhile, nothing lands in another form.
      const open = (): boolean => get().form?.key === form.key && get().folder === folder
      set({ saving: true, formError: '' })
      try {
        const res = await link.invoke('guided:saveDoc', buildSaveRequest(folder, form))
        const current = open() ? get().form : null
        if (res.ok) {
          if (current) set({ form: afterSave(form, current, res, []) })
          toast.success('Saved.')
          void useProject.getState().reopen()
          void get().refresh()
          return true
        }
        if (res.reason === 'conflict' && res.cause === 'project') {
          // project.json changed on another screen (not the file): read the project again and base the form on it.
          await rebaseProject(form.key)
          const msg = 'The title or point of view was changed on another screen. It has been reloaded; check it and press Save again.'
          if (open()) set({ formError: msg })
          toast.error(msg)
          return false
        }
        if (res.reason === 'conflict') {
          if (open()) set({ conflict: { diskHash: res.diskHash, diskText: res.diskText, entryId: res.entryId } })
          return false
        }
        if (res.reason === 'stale') {
          toast.error(res.message || GUIDED_STALE_MESSAGE)
          const story = (await link.invoke('guided:get', folder).catch(() => null))?.story ?? null
          if (story && get().folder === folder) {
            set({ story })
            if (open()) patchForm((f) => rebaseSetup(f, story))
          }
          if (open()) set({ formError: res.message || GUIDED_STALE_MESSAGE })
          return false
        }
        // The file may have been written before a later step failed: the form keeps the author's values.
        if (res.hash) {
          const notSaved = res.notSaved ?? ['project', 'setup']
          if (current) set({ form: afterSave(form, current, res, notSaved) })
          // project.json changed meanwhile: the next Save must send fresh before values, the author's edits stay.
          if (notSaved.includes('project')) await rebaseProject(form.key)
          void get().refresh()
        }
        if (open()) set({ formError: res.error })
        toast.error(res.error)
        return false
      } catch (e) {
        // A lost answer: the form is as it was, so the retry carries the same request id.
        const message = guidedError(e)
        if (message === GUIDED_PHONE_UPDATE_MESSAGE) set({ unsupported: true })
        if (open()) set({ formError: message })
        toast.error(message)
        return false
      } finally {
        set({ saving: false })
      }
    },

    keepMine: () => {
      const c = get().conflict
      const f = get().form
      if (!c || !f) return
      // The author's changes go onto the computer's version: the same save, based on the file as it is now. A new
      // entry whose file exists already becomes that entry (the engine refuses a new target with a base).
      if (f.target.kind === 'new') {
        if (!c.entryId) return
        const id = c.entryId
        patchForm((form) => ({ ...rebaseOnDisk(form, c.diskText, c.diskHash), target: { kind: 'entry', id, template: form.template }, requestId: null }))
      } else patchForm((form) => rebaseOnDisk(form, c.diskText, c.diskHash))
      set({ conflict: null })
    },

    useDisk: () => {
      const c = get().conflict
      const f = get().form
      set({ conflict: null })
      if (!f || !c) return
      if (f.target.kind === 'entry') void get().openEntry(f.target.id, f.template)
      else if (f.target.kind === 'style') void get().openStyle()
      else if (c.entryId) void get().openEntry(c.entryId, f.template)
    },

    setAssistOpen: (assistOpen) => set({ assistOpen }),

    askLeave: () => {
      const f = get().form
      // Edited proposal cards are unsaved text too (they only live on the phone until Accept).
      // The typed Canon rules and an edited act suggestion are unsaved text too.
      if ((!f || !isFormDirty(f)) && !(get().screen === 'canon' && canonDirty(get().canon)) && !useGuidedPlan.getState().hasEdits()) return Promise.resolve(true)
      return new Promise<boolean>((resolve) => set({ leaveAsk: resolve }))
    },

    answerLeave: (leave) => {
      const ask = get().leaveAsk
      set({ leaveAsk: null })
      ask?.(leave)
    },

    assist: async (kind, more) => {
      const form = get().form
      const folder = folderOf()
      if (!form || !folder) return null
      return startJob(buildAssistRequest(folder, form, formEntryId(form), kind, more), form.key)
    },

    suggestFor: async (template) => {
      const folder = folderOf()
      if (!folder) return null
      return startJob({ folder, kind: 'suggest', template, values: {}, before: {} }, null)
    },

    retry: async () => {
      const req = get().lastRequest
      const id = get().shownJobId
      return req ? startJob(req, id ? (get().jobForms[id] ?? null) : null) : null
    },

    abort: async () => {
      const id = get().shownJobId
      if (!id) return
      try {
        await link.invoke('guided:abort', id)
      } catch (e) {
        failed(e)
      }
    },

    use: (jobId, key, fieldId, text) => {
      if (fieldId) patchForm((f) => ({ ...f, values: { ...f.values, [fieldId]: text } }))
      set((s) => ({ used: [...s.used, `${jobId}:${key}`] }))
    },

    useAll: () => {
      const s = get()
      const job = s.shownJobId ? s.jobs[s.shownJobId] : null
      const form = s.form
      if (!job || !form || get().jobForms[job.id] !== form.key || job.status !== 'done' || !job.result || !('values' in job.result)) return
      const values: GuidedValues = suggestedValues(job.result.values, form, job.kind === 'describeStyle')
      const fresh = Object.fromEntries(Object.entries(values).filter(([id]) => !s.used.includes(`${job.id}:${id}`)))
      patchForm((f) => ({ ...f, values: { ...f.values, ...fresh } }))
      set((st) => ({ used: [...st.used, ...Object.keys(fresh).map((id) => `${job.id}:${id}`)] }))
    },

    useCard: (jobId, name, line) => {
      const template = get().jobs[jobId]?.template
      if (!template) return
      set((s) => ({ used: [...s.used, `${jobId}:card:${name}`], assistOpen: false }))
      get().openNew(template, name, line)
    },

    showSuggestions: (template) => {
      const id = suggestionsJob(get(), template)
      if (id) set({ shownJobId: id, assistOpen: true })
    },

    setAnswer: (index, text) => set((s) => ({ answers: s.answers.map((a, i) => (i === index ? text : a)) })),

    fillFromAnswers: async () => {
      const s = get()
      const job = s.shownJobId ? s.jobs[s.shownJobId] : null
      if (!job || !job.result || !('questions' in job.result)) return
      const questions = job.result.questions.map((q) => q.question)
      if (s.answers.every((a) => a.trim() === '')) {
        toast.error('Answer at least one question first.')
        return
      }
      await get().assist('interviewFill', { questions, answers: questions.map((_, i) => s.answers[i] ?? '') })
    },

    job: (job) => {
      const folder = get().folder
      if (!folder || !sameFolder(folder, job.folder)) return
      // An ended job stays ended: an older snapshot (guided:jobs, the answer of a start) must not make it run again.
      const had = get().jobs[job.id]
      if (had && !isJobRunning(had) && isJobRunning(job)) return
      set((s) => ({ jobs: { ...s.jobs, [job.id]: job } }))
      const own = get().ownJobs.includes(job.id)
      if (own && job.status === 'done' && job.result && 'questions' in job.result && get().shownJobId === job.id) {
        const count = job.result.questions.length
        if (get().answers.length !== count) set({ answers: Array.from({ length: count }, () => '') })
      }
      // Results that are shown under the fields: the sheet gets out of the way.
      if (own && get().shownJobId === job.id && job.status === 'done' && ['fill', 'options', 'interviewFill', 'describeStyle'].includes(job.kind)) set({ assistOpen: false })
      if (own && !isJobRunning(job) && !dismissed.has(job.id)) {
        dismissed.add(job.id)
        for (const w of new Set(job.warnings)) toast.warning(w)
        // The result stays on the phone; the computer can forget the job.
        void link.invoke('guided:dismiss', job.id).catch(() => undefined)
      }
    },

    adopt: (story) => {
      const have = get().story
      if (have && story.rev < have.rev) return
      set({ story })
    },

    saveSettings: async (patch) => {
      const folder = folderOf()
      const story = get().story
      if (!folder || !story || get().settingsSaving || Object.keys(patch).length === 0) return false
      set({ settingsSaving: true })
      try {
        const saved = await link.invoke('guided:setSetup', folder, story.rev, patch)
        // The answer belongs to the project it was sent for.
        if (get().folder === folder) set({ story: saved })
        return true
      } catch (e) {
        const message = guidedError(e)
        if (get().folder !== folder) return false
        if (message === GUIDED_PHONE_UPDATE_MESSAGE) {
          // A 0.54.0 computer does not know the new keys: say so, and send only the S3 keys from now on (12.10).
          set({ settingsS4: false })
        } else if (errorMessage(e).includes(GUIDED_STALE_MESSAGE) || /changed on another screen/i.test(errorMessage(e))) {
          await get().refresh()
        }
        toast.error(message)
        return false
      } finally {
        set({ settingsSaving: false })
      }
    },

    savePlanModel: async (modelId) => {
      // Checked when it is sent: an older computer refuses the unknown key.
      if (!useGuidedPlan.getState().twoModels) return false
      const story = get().story
      if (!story || (story.setup.planModelId ?? null) === modelId) return false
      const ok = await get().saveSettings({ planModelId: modelId })
      // The key is not part of the overview form, but the story's rev moved: an open overview form saves against the new one.
      const now = get().story
      if (ok && now) patchForm((f) => (f.rev === story.rev && now.rev > story.rev ? { ...f, rev: now.rev } : f))
      return ok
    },

    change: (change) => {
      const folder = get().folder
      if (!folder || !sameFolder(folder, change.folder)) return
      storyEvents++
      const story = change.story
      // Canon rules typed here stay the author's; the rules they did not change follow the other screen.
      set((s) => ({ story, canon: s.canon ? rebaseCanon(s.canon, story) : null }))
      // S3: a continuity Undo or Edit elsewhere changed saved details: read the scene list and the open scene again.
      if (change.kind === 'scenes') void useGuidedScene.getState().catchUp()
      if (!story) return
      patchForm((f) => rebaseSetup(f, story))
    }
  }
})

// Unsaved text goes to the phone with every change, and from it once it is saved or its screen is closed. Leaving the
// project without that question (another computer was chosen, for example) changes nothing: there is no folder then.
useGuided.subscribe((s, p) => {
  if (s.folder === null || (s.form === p.form && s.canon === p.canon)) return
  const kept = guidedKept(typedFor)
  const forms = { ...kept.forms }
  if (p.form) delete forms[p.form.key]
  if (s.form && isFormDirty(s.form)) forms[s.form.key] = { folder: s.folder, form: s.form, listTemplate: s.listTemplate, returnScreen: s.returnScreen, at: Date.now() }
  else if (s.form) delete forms[s.form.key]
  const canon = { ...kept.canon }
  const key = folderKey(s.folder)
  if (s.canon && canonDirty(s.canon)) canon[key] = s.canon
  else if (s.canon || p.canon) delete canon[key]
  const size = (o: object): number => Object.keys(o).length
  // (A form that is only read changes nothing on the phone.)
  if (size(forms) || size(canon) || size(kept.forms) || size(kept.canon)) keepGuided(typedFor, { forms, canon })
})

/** Events from the computer: a guided job moved, or the guided story changed. */
export function listenForGuidedChanges(): void {
  link.on('guided:job', (job) => useGuided.getState().job(job))
  link.on('guided:changed', (change) => useGuided.getState().change(change))
  // S2: a computer without the chapter guide never sends these.
  listenForGuidedPlanChanges()
  // S3: a computer without the scene loop never sends these (11.8).
  listenForGuidedSceneChanges()
}

// S4: the book channels save the author and language into the story; the scene store reads and replaces it through these.
setStoryAccess({ get: () => useGuided.getState().story, adopt: (story) => useGuided.getState().adopt(story) })
