import { create } from 'zustand'
import { toast } from 'sonner'
import type {
  AgentEvent,
  AgentStatus,
  ContextUsage,
  PendingNote,
  PendingPrompt,
  ProjectInfo,
  ProjectState,
  PromptAnswer,
  ReadOnlyMode,
  ReviewProgress,
  RunEvent,
  RunState,
  TaskRecord,
  TimelineItem,
  UndoInfo
} from '@shared/types'
import { isReadOnlyTask } from '@shared/history'
import type { PointedElement } from '@shared/pointed'
import { errorMessage, invoke, on } from '../lib/api'

const MAX_LIVE_OUTPUT = 40_000
/** Streamed text and command output are applied at most this often: each update re-renders the reply's Markdown. */
const FLUSH_MS = 80
/** A long reply takes longer to re-render than that, so its text comes in larger pieces, at most this far apart. */
const MAX_FLUSH_MS = 400

interface WorkspaceState {
  project: ProjectInfo | null
  timeline: TimelineItem[]
  tasks: TaskRecord[]
  running: boolean
  /** The second look going on (not a task: `running` stays false). */
  reviewing: ReviewProgress | null
  /** The undos that can still be brought back, newest last. */
  undos: UndoInfo[]
  /** True from the press on "Bring it back" until its work is back (or was refused). */
  bringingBack: boolean
  status: AgentStatus
  prompt: PendingPrompt | null
  /** Notes waiting for the running task's next step. */
  notes: PendingNote[]
  runCommand: string | null
  /** The owner's "Things to always remember". */
  memory: string
  context: ContextUsage | null
  run: RunState | null
  /** Counts the presses of "Run my app": each one shows the Run panel again, also when the result is the same as before. */
  runStarts: number
  /** Task whose steps and files the side panel shows; null = the latest. */
  selectedTaskId: string | null
  /** What Send starts ("Build", "Just ask", "Plan first"). Kept after sending, so a follow-up question doesn't start building. */
  mode: ReadOnlyMode | 'build'
  /** Plans the owner changed in "Review my plan", by task, kept while the project is open so closing the box loses nothing. */
  planEdits: Record<string, string>

  open: (path: string) => Promise<boolean>
  create: (name: string, parentDir: string | null) => Promise<boolean>
  close: () => Promise<void>
  /**
   * Starts a task, or answers my question when `promptId` (the question shown when the owner
   * pressed Send) is given. False when it didn't go through, so the typed text can stay.
   * `attachments` (ids of attached PDFs) go only with a message that starts a task; the text may then be empty.
   * `pointed`, the parts of the page in the preview, go with an answer, too.
   */
  send: (text: string, promptId?: string, attachments?: string[], readOnly?: ReadOnlyMode, pointed?: PointedElement[]) => Promise<boolean>
  setMode: (mode: ReadOnlyMode | 'build') => void
  setPlanEdit: (taskId: string, plan: string) => void
  /** "Build this": starts building the approved plan of the "Plan first" task `taskId`. */
  buildPlan: (taskId: string, plan: string) => Promise<boolean>
  stop: () => void
  /** A note for the running task: before its next step, or at once (cutting the model's reply short) with `interrupt`. */
  addNote: (text: string, interrupt: boolean) => Promise<boolean>
  cancelNote: (id: string) => void
  /** Cuts the model's current reply short so the waiting notes apply now. */
  interrupt: () => void
  answer: (answer: PromptAnswer) => void
  /** Undoes the last task, or with an id goes back to before that task (undoing every later one too). */
  undo: (taskId?: string) => Promise<void>
  /** "Bring it back" on the notice of the newest undo. */
  bringBack: (noticeId: string) => Promise<void>
  /** Deletes a message (a request takes its replies with it). */
  deleteItem: (itemId: string) => Promise<void>
  /** Runs the latest request again, edited when `text` is given, after undoing its file changes. */
  redo: (taskId: string, text?: string) => Promise<boolean>
  startRun: () => Promise<void>
  stopRun: () => Promise<void>
  askHowToRun: () => Promise<void>
  /** "Fix this": stops the app if needed and asks the agent to fix the error it showed. */
  fixRun: () => Promise<void>
  /** "Preview": shows the running app's page in the preview window. */
  openPreview: () => Promise<void>
  /** "Open in browser" for a plain page. */
  openInBrowser: () => Promise<void>
  /** "Fix this" for the problems of the page in the preview. */
  fixPage: () => Promise<void>
  /** "Share my app": asks the agent to package the app to give to other people. */
  share: () => Promise<void>
  /** "Check my app": a read-only task that tries the app out and reports what works and what doesn't. */
  check: () => Promise<void>
  /** "Fix these": a task that fixes the problems the check task `taskId` found. */
  fixCheck: (taskId: string) => Promise<void>
  /** "Second look": the model reads the task's changes again; the report is kept with the task. */
  secondLook: (taskId: string) => Promise<void>
  stopReview: () => void
  /** "Fix these" under a second look's report. */
  fixReview: (taskId: string) => Promise<void>
  /** "This changed on purpose" on a saved-checks notice: retires the checks it found broken. */
  changedOnPurpose: (taskId: string) => Promise<void>
  setMemory: (text: string) => Promise<boolean>
  setRunCommand: (command: string | null) => Promise<boolean>
  selectTask: (id: string | null) => void
}

const updateTask = (tasks: TaskRecord[], id: string, fn: (t: TaskRecord) => TaskRecord): TaskRecord[] =>
  tasks.map((t) => (t.id === id ? fn(t) : t))

const CLOSED = {
  project: null,
  timeline: [],
  tasks: [],
  running: false,
  reviewing: null,
  undos: [],
  prompt: null,
  notes: [],
  run: null,
  memory: '',
  context: null,
  status: { phase: 'idle' },
  mode: 'build',
  planEdits: {}
} satisfies Partial<WorkspaceState>

export const useWorkspace = create<WorkspaceState>((set, get) => {
  /** Shows a project's state; for the project already shown, `same` keeps the selected task and the live status. */
  const apply = (state: ProjectState, same = false): void => {
    dropPending()
    // Not `same`: Undo passes false for the project already shown, which must keep the chosen mode.
    const otherProject = !isMine(state.project.path)
    set({
      ...(otherProject ? { mode: 'build' as const, planEdits: {} } : {}),
      project: state.project,
      timeline: state.timeline,
      tasks: state.tasks,
      running: state.running,
      reviewing: state.reviewing ?? null,
      undos: state.undos ?? [],
      prompt: state.prompt,
      notes: state.notes ?? [],
      runCommand: state.runCommand,
      memory: state.memory,
      context: state.context,
      status: same && state.running ? get().status : ({ phase: state.running ? 'working' : 'idle', text: 'Working…' } as AgentStatus),
      selectedTaskId: same ? get().selectedTaskId : null,
      // Another project's Run panel (its output, Stop, Fix this) mustn't stay up for this one.
      ...(same ? {} : { run: null })
    })
    const path = state.project.path
    void askRun(path, () => invoke('run:state', path)).catch(() => undefined)
  }

  const isMine = (projectPath: string): boolean => get().project?.path.toLowerCase() === projectPath.toLowerCase()

  /**
   * Shows the answer of a call about the running app. Each change is told as an event too, and an app that ends at once
   * can tell so before the answer to its start is here: what was told in the meantime is newer than the answer.
   */
  let runTold = 0
  const askRun = async (projectPath: string, ask: () => Promise<RunState>): Promise<void> => {
    const before = runTold
    const run = await ask()
    // Another project may have been opened while this was on its way.
    if (runTold === before && isMine(projectPath)) set({ run })
  }

  // ---- Streamed text, thoughts and command output are batched, then applied in one update ----
  let pendingText = new Map<string, { text: string; reasoning: string }>()
  let pendingOutput = new Map<string, string>()
  let flushTimer: ReturnType<typeof setTimeout> | null = null
  const flush = (): void => {
    if (flushTimer) clearTimeout(flushTimer)
    flushTimer = null
    if (!pendingText.size && !pendingOutput.size) return
    const text = pendingText
    const output = pendingOutput
    pendingText = new Map()
    pendingOutput = new Map()
    set((s) => ({
      timeline: text.size
        ? s.timeline.map((x) => {
            const add = text.get(x.id)
            if (!add || x.kind !== 'assistant') return x
            return { ...x, text: x.text + add.text, ...(add.reasoning ? { reasoning: (x.reasoning ?? '') + add.reasoning } : {}) }
          })
        : s.timeline,
      tasks: output.size
        ? s.tasks.map((t) =>
            t.steps.some((x) => output.has(x.id))
              ? { ...t, steps: t.steps.map((x) => (output.has(x.id) ? { ...x, output: ((x.output ?? '') + output.get(x.id)).slice(-MAX_LIVE_OUTPUT) } : x)) }
              : t
          )
        : s.tasks
    }))
  }
  const later = (ms = FLUSH_MS): void => {
    flushTimer ??= setTimeout(flush, ms)
  }
  /** How long streamed text may wait: 80 ms up to 6,400 characters, 400 ms from 32,000. */
  const textDelay = (itemId: string): number => {
    const item = get().timeline.findLast((x) => x.id === itemId)
    return item?.kind === 'assistant' ? Math.min(MAX_FLUSH_MS, Math.max(FLUSH_MS, item.text.length / 80)) : FLUSH_MS
  }
  /** Drops what was batched for a project that is no longer shown. */
  const dropPending = (): void => {
    if (flushTimer) clearTimeout(flushTimer)
    flushTimer = null
    pendingText = new Map()
    pendingOutput = new Map()
    // Run output isn't replaced by the project's state, so it is applied rather than dropped
    // (another project's panel is cleared right after).
    flushRun()
  }

  // "Run my app" output too: a busy dev server can send many small pieces a second.
  let pendingRun = ''
  let runTimer: ReturnType<typeof setTimeout> | null = null
  const flushRun = (): void => {
    if (runTimer) clearTimeout(runTimer)
    runTimer = null
    if (!pendingRun) return
    const chunk = pendingRun
    pendingRun = ''
    set((s) => (s.run ? { run: { ...s.run, output: (s.run.output + chunk).slice(-100_000) } } : {}))
  }

  on('agent:event', (e: AgentEvent) => {
    if (!isMine(e.projectPath)) return
    if (e.type === 'delta' || e.type === 'reasoning') {
      const p = pendingText.get(e.itemId) ?? { text: '', reasoning: '' }
      if (e.type === 'delta') p.text += e.text
      else p.reasoning += e.text
      pendingText.set(e.itemId, p)
      // Thoughts are plain text, shown in pieces (see lib/conversation.ts), so only the last piece is laid out again.
      if (!flushTimer) later(e.type === 'delta' ? textDelay(e.itemId) : FLUSH_MS)
      return
    }
    if (e.type === 'output') {
      pendingOutput.set(e.stepId, (pendingOutput.get(e.stepId) ?? '') + e.chunk)
      return later()
    }
    // Everything else applies after the text that came before it.
    flush()
    switch (e.type) {
      case 'task-start':
        set((s) => ({ tasks: [...s.tasks, e.task], timeline: [...s.timeline, e.item], running: true, selectedTaskId: null }))
        break
      case 'status':
        set({ status: e.status })
        break
      case 'item':
        set((s) => {
          const i = s.timeline.findIndex((x) => x.id === e.item.id)
          if (i < 0) return { timeline: [...s.timeline, e.item] }
          if (e.item.kind === 'assistant' && !e.item.text && !e.item.reasoning) return { timeline: s.timeline.filter((x) => x.id !== e.item.id) }
          const timeline = s.timeline.slice()
          timeline[i] = e.item
          return { timeline }
        })
        break
      case 'step':
        set((s) => ({
          tasks: updateTask(s.tasks, e.step.taskId, (t) => {
            const i = t.steps.findIndex((x) => x.id === e.step.id)
            const steps = t.steps.slice()
            if (i < 0) steps.push(e.step)
            else steps[i] = { ...e.step, output: e.step.output ?? steps[i].output }
            return { ...t, steps }
          })
        }))
        break
      case 'files':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, files: e.files })) }))
        break
      case 'prompt':
        set({ prompt: e.prompt })
        break
      case 'task-end':
        set((s) => ({ tasks: updateTask(s.tasks, e.task.id, () => e.task), running: false, prompt: null, notes: [], status: { phase: 'idle' } }))
        // The event carries the way to run the app (a "how do I run this?" task may have found it);
        // an older main process didn't send it, so the project is read again then.
        if (e.runCommand !== undefined) set({ runCommand: e.runCommand })
        else void invoke('projects:open', e.projectPath).then((st) => set({ runCommand: st.runCommand }), () => undefined)
        break
      case 'tasks':
        set({ tasks: e.tasks })
        break
      case 'context':
        set({ context: e.context })
        break
      case 'draft':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, draft: e.draft })) }))
        break
      case 'cost':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, cost: e.cost })) }))
        break
      case 'notes':
        set({ notes: e.notes })
        break
      case 'review':
        set({ reviewing: e.review })
        break
      case 'undos':
        set({ undos: e.undos })
        break
      case 'plan':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, plan: e.plan })) }))
        break
    }
  })

  on('run:event', (e: RunEvent) => {
    if (!isMine(e.projectPath)) return
    if (e.type === 'state') {
      // The output that came before a new state belongs to it.
      flushRun()
      runTold++
      set({ run: e.state })
    } else {
      pendingRun += e.chunk
      runTimer ??= setTimeout(flushRun, FLUSH_MS)
    }
  })

  // The open project can change from the phone app (or after Undo); every screen follows it.
  on('project:changed', (state) => {
    if (state) apply(state, isMine(state.project.path))
    else if (get().project) set(CLOSED)
  })

  // A project may be open already when the window starts (reopened after a coding practice run was cut off by a crash).
  setTimeout(() => {
    void Promise.resolve()
      .then(() => invoke('projects:current'))
      .then((state) => {
        if (state && !get().project) apply(state)
      })
      .catch(() => undefined)
  }, 0)

  return {
    project: null,
    timeline: [],
    tasks: [],
    running: false,
    reviewing: null,
    undos: [],
    bringingBack: false,
    status: { phase: 'idle' },
    prompt: null,
    notes: [],
    runCommand: null,
    memory: '',
    context: null,
    run: null,
    runStarts: 0,
    selectedTaskId: null,
    mode: 'build',
    planEdits: {},

    open: async (path) => {
      try {
        apply(await invoke('projects:open', path))
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    create: async (name, parentDir) => {
      try {
        apply(await invoke('projects:create', name, parentDir))
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    close: async () => {
      try {
        await invoke('projects:close')
        set(CLOSED)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    send: async (text, promptId, attachments, readOnly, pointed) => {
      const project = get().project
      if (!project || (!text.trim() && !(attachments?.length && promptId === undefined))) return false
      const prompt = get().prompt
      if (promptId !== undefined || prompt?.kind === 'question') {
        if (!text.trim()) return false
        // Only the question the owner was answering: it may have been answered on the phone, and
        // another one may be waiting now.
        if (!prompt || prompt.kind !== 'question' || prompt.id !== promptId) {
          toast.error(promptId ? 'That question was already answered (from your phone?). What you typed is still in the box.' : 'I asked you something meanwhile: read my question first.')
          return false
        }
        get().answer({ kind: 'question', text: text.trim(), ...(pointed?.length ? { pointed } : {}) })
        return true
      }
      try {
        if (pointed?.length) await invoke('task:start', project.path, text, attachments?.length ? attachments : undefined, readOnly, pointed)
        else if (readOnly) await invoke('task:start', project.path, text, attachments?.length ? attachments : undefined, readOnly)
        else if (attachments?.length) await invoke('task:start', project.path, text, attachments)
        else await invoke('task:start', project.path, text)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    setMode: (mode) => set({ mode }),

    setPlanEdit: (taskId, plan) => set((s) => ({ planEdits: { ...s.planEdits, [taskId]: plan } })),

    buildPlan: async (taskId, plan) => {
      const project = get().project
      if (!project) return false
      try {
        await invoke('task:buildPlan', project.path, taskId, plan)
        set({ mode: 'build' })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    stop: () => {
      const project = get().project
      if (project) void invoke('task:stop', project.path).catch((e) => toast.error(errorMessage(e)))
    },

    addNote: async (text, interrupt) => {
      const project = get().project
      if (!project || !text.trim()) return false
      try {
        await invoke('task:note', project.path, text, interrupt)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    cancelNote: (id) => {
      const project = get().project
      if (project) void invoke('task:cancelNote', project.path, id).catch((e) => toast.error(errorMessage(e)))
    },

    interrupt: () => {
      const project = get().project
      if (project) void invoke('task:interrupt', project.path).catch((e) => toast.error(errorMessage(e)))
    },

    answer: (answer) => {
      const { project, prompt } = get()
      if (!project || !prompt) return
      set({ prompt: null })
      invoke('task:answer', project.path, prompt.id, answer).catch((e) => {
        // The agent is still waiting: show the question again so it can be answered.
        // Only in the same project: the owner may have switched meanwhile.
        if (!get().prompt && get().project?.path === project.path) set({ prompt })
        toast.error(errorMessage(e))
      })
    },

    deleteItem: async (itemId) => {
      const project = get().project
      if (!project) return
      try {
        apply(await invoke('task:deleteItem', project.path, itemId), true)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    redo: async (taskId, text) => {
      const project = get().project
      if (!project) return false
      try {
        apply(await invoke('task:redo', project.path, taskId, text), true)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    undo: async (taskId) => {
      const project = get().project
      if (!project) return
      try {
        apply(await invoke('task:undo', project.path, taskId))
        toast.success('Undone. Your project is back to how it was.')
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    bringBack: async (noticeId) => {
      const project = get().project
      // Checked here too: a second click can come before the button is drawn as busy.
      if (!project || get().bringingBack) return
      set({ bringingBack: true })
      try {
        apply(await invoke('task:bringBack', project.path, noticeId))
        toast.success('It is back. Your project is as it was before you undid it.')
      } catch (e) {
        toast.error(errorMessage(e), { duration: 12_000 })
      } finally {
        set({ bringingBack: false })
      }
    },

    startRun: async () => {
      const project = get().project
      if (!project) return
      try {
        await askRun(project.path, () => invoke('run:start', project.path))
      } catch (e) {
        toast.error(errorMessage(e))
      } finally {
        // Also after a refused start: its message tells the owner to type the right command in the panel.
        set((s) => ({ runStarts: s.runStarts + 1 }))
      }
    },

    stopRun: async () => {
      const project = get().project
      if (!project) return
      try {
        await askRun(project.path, () => invoke('run:stop', project.path))
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    askHowToRun: async () => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:askAgent', project.path)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    fixRun: async () => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:fix', project.path)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    openPreview: async () => {
      const project = get().project
      if (!project) return
      try {
        await askRun(project.path, () => invoke('run:preview', project.path))
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    openInBrowser: async () => {
      const project = get().project
      if (!project) return
      try {
        await askRun(project.path, () => invoke('run:openInBrowser', project.path))
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    fixPage: async () => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:fixPage', project.path)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    share: async () => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:share', project.path)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    check: async () => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:check', project.path)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    fixCheck: async (taskId) => {
      const project = get().project
      if (!project) return
      try {
        await invoke('run:fixCheck', project.path, taskId)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    secondLook: async (taskId) => {
      const project = get().project
      if (!project) return
      try {
        await invoke('review:start', project.path, taskId)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    stopReview: () => {
      const project = get().project
      if (project) void invoke('review:stop', project.path).catch((e) => toast.error(errorMessage(e)))
    },

    fixReview: async (taskId) => {
      const project = get().project
      if (!project) return
      try {
        await invoke('review:fix', project.path, taskId)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    changedOnPurpose: async (taskId) => {
      const project = get().project
      if (!project) return
      try {
        await invoke('checks:changedOnPurpose', project.path, taskId)
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },

    setMemory: async (text) => {
      const project = get().project
      if (!project) return false
      try {
        await invoke('project:setMemory', project.path, text)
        set({ memory: text.trim() })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    setRunCommand: async (command) => {
      const project = get().project
      if (!project) return false
      try {
        await askRun(project.path, () => invoke('run:setCommand', project.path, command))
        if (isMine(project.path)) set({ runCommand: command?.trim() || null })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    selectTask: (selectedTaskId) => set({ selectedTaskId })
  }
})

/** Why a button that needs an idle project is off during a second look. */
export const REVIEW_WAIT = 'Wait for the second look to finish, or press its Stop button.'

/** True while a task or a second look runs: nothing else can start in the project. */
export const useBusy = (): boolean => useWorkspace((s) => s.running || !!s.reviewing)

/** The task the side panel shows. */
export function shownTask(tasks: TaskRecord[], selectedId: string | null): TaskRecord | undefined {
  return (selectedId && tasks.find((t) => t.id === selectedId)) || tasks[tasks.length - 1]
}

/** The task "Undo last task" would undo. */
export function undoableTask(tasks: TaskRecord[]): TaskRecord | undefined {
  // The newest task that changed something: if it has no restore point there is nothing to undo here.
  // "Just ask" and "Plan first" tasks can't change anything, so they are passed over.
  const last = [...tasks].reverse().find((t) => !t.undone && !t.unchanged && !isReadOnlyTask(t) && t.outcome !== 'running')
  return last?.snapshot ? last : undefined
}

/** The tasks going back to before `task` would undo: it and every later task not undone yet. */
export function tasksUndoneBy(tasks: TaskRecord[], task: TaskRecord): TaskRecord[] {
  // By id: the list is replaced with fresh copies whenever the project changes (from the phone, say).
  const i = tasks.findIndex((t) => t.id === task.id)
  // Read-only tasks added nothing, so there is nothing of theirs to remove.
  return i < 0 ? [] : tasks.slice(i).filter((t) => !t.undone && !isReadOnlyTask(t) && t.outcome !== 'running')
}
