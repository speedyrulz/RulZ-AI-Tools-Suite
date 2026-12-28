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
  RunEvent,
  RunState,
  Step,
  TaskRecord,
  TimelineItem
} from '@shared/types'
import { errorMessage, invoke, on } from '../lib/api'
import { notesAfterEvent } from '../lib/composerLogic'
import { keepShownOutputs } from '../lib/projectState'
import { link, UnconfirmedError } from '../lib/remote'
import { taskClocks } from '../lib/taskProgress'
import { keepTail } from '../lib/textBlocks'
import { useUi } from './ui'

// The same state and event handling as the computer's workspace, fed over the connection.

const MAX_LIVE_OUTPUT = 40_000
const MAX_RUN_OUTPUT = 100_000

/** How often streamed text is shown: every 50 ms, less often when showing it takes long, so taps and scrolling still get their turn. */
const FLUSH_MS = 50
const MAX_FLUSH_MS = 250

/** Resyncs whose answer is still on its way (see resyncPending). */
let resyncs = 0
/** A resync has not been answered yet: a big project over a slow connection takes a while, and asking again would only add to it. */
export const resyncPending = (): boolean => resyncs > 0

/** A message the computer may or may not have got. */
export interface UnsureMessage {
  computerId: string | undefined
  projectPath: string
  text: string
  /** The messages in the chat before it was sent: the same request sent earlier is not this one. */
  before: ReadonlySet<string>
}

interface WorkspaceState {
  /** The project open on the computer right now. */
  project: ProjectInfo | null
  timeline: TimelineItem[]
  tasks: TaskRecord[]
  running: boolean
  status: AgentStatus
  prompt: PendingPrompt | null
  /** Notes written while the task runs, waiting for the agent's next step (RulZ Coding Agent 0.11.0 or later sends them). */
  notes: PendingNote[]
  runCommand: string | null
  memory: string
  context: ContextUsage | null
  run: RunState | null
  /** Task whose steps and files are shown; null = the latest. */
  selectedTaskId: string | null
  /** Counts finished resyncs: the notifications (stores/alerts.ts) trust this store only after one following a change of computer. */
  synced: number
  /** The last text-only message that went out without an answer coming back: stores/pdf.ts takes it out of the message box if it shows up in the chat. */
  unsure: UnsureMessage | null

  /** Picks up the project open on the computer (after connecting). */
  resync: () => Promise<void>
  open: (path: string) => Promise<boolean>
  create: (name: string, parentDir: string | null) => Promise<boolean>
  /** Closes the project on the computer too. */
  close: () => Promise<void>
  send: (text: string, promptId?: string, attachments?: string[]) => Promise<boolean>
  stop: () => void
  /** A note for the running task: before its next step, or at once (cutting the model's reply short) with `interrupt`. Needs RulZ Coding Agent 0.11.0. */
  addNote: (text: string, interrupt: boolean) => Promise<boolean>
  cancelNote: (id: string) => void
  /** Cuts the model's current reply short so the waiting notes apply now. */
  interrupt: () => void
  /** Delete a message (a request takes its replies with it) and run the latest request again, edited when `text` is given. Need RulZ Coding Agent 0.12.0. */
  deleteItem: (itemId: string) => Promise<boolean>
  redo: (taskId: string, text?: string) => Promise<boolean>
  /** `onError` gets the reason when the computer didn't take the answer (a notification button shows it). `unconfirmed`: it went out, so the computer may have taken it. */
  answer: (promptId: string, answer: PromptAnswer, onError?: (message: string, unconfirmed: boolean) => void) => Promise<boolean>
  undo: (taskId?: string) => Promise<void>
  startRun: () => Promise<void>
  stopRun: () => Promise<void>
  askHowToRun: () => Promise<void>
  fixRun: () => Promise<void>
  share: () => Promise<void>
  check: () => Promise<void>
  fixCheck: (taskId: string) => Promise<void>
  /** "This changed on purpose" on a saved-checks notice: retires the checks it found broken. */
  changedOnPurpose: (taskId: string) => Promise<void>
  /** `projectPath`: the project the notes were typed for. With another one open now nothing is saved, and it says so. */
  setMemory: (text: string, projectPath?: string) => Promise<boolean>
  setRunCommand: (command: string | null) => Promise<void>
  selectTask: (id: string | null) => void
  /** Gets the output of an older task's step, which the computer leaves out until the step is opened (Step.outputLeft). Throws when it can't be had. */
  loadOutput: (step: Step) => Promise<void>
}

const updateTask = (tasks: TaskRecord[], id: string, fn: (t: TaskRecord) => TaskRecord): TaskRecord[] =>
  tasks.map((t) => (t.id === id ? fn(t) : t))

const CLOSED = {
  project: null,
  timeline: [],
  tasks: [],
  running: false,
  prompt: null,
  notes: [],
  run: null,
  memory: '',
  context: null,
  status: { phase: 'idle' }
} satisfies Partial<WorkspaceState>

const runningTaskId = (tasks: TaskRecord[]): string | undefined => tasks.find((t) => t.outcome === 'running')?.id

/** The status line for a full state from the computer, which carries none. `old` is what this phone showed for the same project, if it did. */
function statusFor(state: ProjectState, old: { status: AgentStatus; tasks: TaskRecord[] } | null): AgentStatus {
  if (!state.running) return { phase: 'idle' }
  // The computer's own words for a waiting task.
  if (state.prompt) return { phase: 'waiting', text: state.prompt.kind === 'question' ? 'Waiting for your answer' : 'Waiting for you' }
  // The last status still holds only for the same task, and only if it says the agent is busy: after a time without
  // connection it can be from before the task started, or from a question answered elsewhere.
  const holds = old && old.status.phase !== 'idle' && old.status.phase !== 'waiting' && runningTaskId(old.tasks) === runningTaskId(state.tasks)
  return holds ? old.status : { phase: 'working', text: 'Working…' }
}

export const useWorkspace = create<WorkspaceState>((set, get) => {
  // Streamed text, thoughts and command output are batched, then applied in one update.
  const chunks = new Map<string, { text: string; reasoning: string }>()
  const outputs = new Map<string, string>()
  /** The run's output chunks, by project path (lower case). */
  const runOutputs = new Map<string, string>()
  /** Bumped by every project:changed (a full, newer state): older snapshots still on their way are dropped. */
  let changeSeq = 0
  let chunkTimer: ReturnType<typeof setTimeout> | null = null
  let flushDelay = FLUSH_MS
  const scheduleFlush = (): void => {
    if (!chunkTimer) chunkTimer = setTimeout(flushChunks, flushDelay)
  }
  /** The state here is the computer's: a resync was answered on this connection, and its events keep it so. */
  let current = false
  /** This phone's requests to open, create or close a project still on their way: the computer may be leaving the one shown here. */
  let switching = 0
  link.onState((s) => {
    if (s.kind !== 'connected') current = false
  })
  const flushChunks = (): void => {
    if (chunkTimer) clearTimeout(chunkTimer)
    chunkTimer = null
    if (!chunks.size && !outputs.size && !runOutputs.size) return
    const pending = new Map(chunks)
    const output = new Map(outputs)
    const runText = runOutputs.get(get().project?.path.toLowerCase() ?? '')
    chunks.clear()
    outputs.clear()
    runOutputs.clear()
    const from = performance.now()
    set((s) => ({
      run: runText && s.run ? { ...s.run, output: keepTail(s.run.output + runText, MAX_RUN_OUTPUT) } : s.run,
      timeline: pending.size
        ? s.timeline.map((x) => {
            const chunk = pending.get(x.id)
            return chunk && x.kind === 'assistant' ? { ...x, text: x.text + chunk.text, reasoning: (x.reasoning ?? '') + chunk.reasoning } : x
          })
        : s.timeline,
      tasks: output.size
        ? s.tasks.map((t) =>
            t.steps.some((x) => output.has(x.id))
              ? { ...t, steps: t.steps.map((x) => (output.has(x.id) ? { ...x, output: keepTail((x.output ?? '') + output.get(x.id), MAX_LIVE_OUTPUT) } : x)) }
              : t
          )
        : s.tasks
    }))
    // React shows the update in a microtask it queued during set, so this one runs right after it.
    queueMicrotask(() => {
      flushDelay = Math.min(MAX_FLUSH_MS, Math.max(FLUSH_MS, 3 * (performance.now() - from)))
    })
  }
  const apply = (state: ProjectState, same = false): void => {
    flushChunks()
    set({
      project: state.project,
      timeline: state.timeline,
      tasks: same ? keepShownOutputs(state.tasks, get().tasks, get().selectedTaskId) : state.tasks,
      running: state.running,
      prompt: state.prompt,
      notes: state.notes ?? [],
      runCommand: state.runCommand,
      memory: state.memory,
      context: state.context,
      status: statusFor(state, same ? get() : null),
      selectedTaskId: same ? get().selectedTaskId : null,
      // Another project: its run state is asked for below, the old one's output must not stay meanwhile.
      ...(same ? {} : { run: null })
    })
    const path = state.project.path
    void invoke('run:state', path).then((run) => { if (isMine(path)) setRun(run) }, () => undefined)
  }

  /** A run state from the computer already holds every output chunk it sent before answering: buffered chunks go on the old state first, so they are not added twice. */
  const setRun = (run: RunState, extra: Partial<WorkspaceState> = {}): void => {
    flushChunks()
    set({ run, ...extra })
  }

  const isMine = (projectPath: string): boolean => get().project?.path.toLowerCase() === projectPath.toLowerCase()

  const closed = (): void => {
    flushChunks()
    set(CLOSED)
    const ui = useUi.getState()
    if (ui.view === 'workspace') ui.go('projects')
    // Settings opened from the project stays open, but no longer goes back to it.
    else if (ui.previous === 'workspace') useUi.setState({ previous: 'projects' })
  }

  on('agent:event', (e: AgentEvent) => {
    if (!isMine(e.projectPath)) return
    if (e.type !== 'delta' && e.type !== 'reasoning' && e.type !== 'output') flushChunks()
    if (e.type === 'notes' || e.type === 'task-end') set((s) => ({ notes: notesAfterEvent(s.notes, e) }))
    switch (e.type) {
      case 'task-start':
        taskClocks.started(link.target?.id, e.task.startedAt)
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
      case 'delta':
      case 'reasoning': {
        const chunk = chunks.get(e.itemId) ?? { text: '', reasoning: '' }
        if (e.type === 'delta') chunk.text += e.text
        else chunk.reasoning += e.text
        chunks.set(e.itemId, chunk)
        scheduleFlush()
        break
      }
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
      case 'plan':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, plan: e.plan })) }))
        break
      case 'output':
        outputs.set(e.stepId, (outputs.get(e.stepId) ?? '') + e.chunk)
        scheduleFlush()
        break
      case 'files':
        set((s) => ({ tasks: updateTask(s.tasks, e.taskId, (t) => ({ ...t, files: e.files })) }))
        break
      case 'prompt':
        set({ prompt: e.prompt })
        break
      case 'task-end':
        set((s) => ({ tasks: updateTask(s.tasks, e.task.id, () => e.task), running: false, prompt: null, status: { phase: 'idle' } }))
        if ('runCommand' in e) set({ runCommand: e.runCommand ?? null })
        else void invoke('projects:open', e.projectPath).then((st) => { if (isMine(e.projectPath)) set({ runCommand: st.runCommand }) }, () => undefined)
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
    }
  })

  on('run:event', (e: RunEvent) => {
    if (!isMine(e.projectPath)) return
    if (e.type === 'state') {
      flushChunks()
      set({ run: e.state })
    } else {
      runOutputs.set(e.projectPath.toLowerCase(), (runOutputs.get(e.projectPath.toLowerCase()) ?? '') + e.chunk)
      scheduleFlush()
    }
  })

  // Opening, closing or undoing on the computer (or another phone) shows up here too.
  on('project:changed', (state) => {
    changeSeq++
    if (state) apply(state, isMine(state.project.path))
    else if (get().project) closed()
  })

  const withProject = async (fn: (path: string) => Promise<unknown>): Promise<void> => {
    const project = get().project
    if (!project) return
    try {
      await fn(project.path)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }

  return {
    ...CLOSED,
    runCommand: null,
    selectedTaskId: null,
    synced: 0,
    unsure: null,

    resync: async () => {
      const seq = changeSeq
      const computer = link.target?.id
      resyncs++
      try {
        const state = await invoke('projects:current', { outputs: 'last' })
        // A project:changed arrived while waiting: it is newer than this answer.
        if (seq === changeSeq) {
          if (state) apply(state, isMine(state.project.path))
          else if (get().project) closed()
        }
        current = true
        set((s) => ({ synced: s.synced + 1 }))
      } catch (e) {
        // Another computer was chosen meanwhile (or none): the app closed that connection itself.
        if (link.target?.id === computer) toast.error(errorMessage(e))
      } finally {
        resyncs--
      }
    },

    open: async (path) => {
      // Open on the computer already, and up to date here: its whole state need not come again first.
      if (current && !switching && isMine(path)) {
        useUi.getState().go('workspace')
        return true
      }
      const seq = changeSeq
      switching++
      try {
        const state = await invoke('projects:open', path)
        // The computer announces every open with project:changed before it answers: if one (or a later
        // switch) arrived while waiting, that is newer than this answer, so only the answer of a quiet open applies.
        // The computer answers with its own spelling of the path (resolved), so that is what is compared.
        if (seq === changeSeq) apply(state, isMine(state.project.path))
        if (isMine(state.project.path)) useUi.getState().go('workspace')
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      } finally {
        switching--
      }
    },

    create: async (name, parentDir) => {
      const seq = changeSeq
      switching++
      try {
        const state = await invoke('projects:create', name, parentDir)
        // As in open: the computer announced the new project already, and that state is as new as this one or newer.
        if (seq === changeSeq) apply(state, isMine(state.project.path))
        if (isMine(state.project.path)) useUi.getState().go('workspace')
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      } finally {
        switching--
      }
    },

    close: async () => {
      switching++
      try {
        await invoke('projects:close')
        closed()
      } catch (e) {
        toast.error(errorMessage(e))
      } finally {
        switching--
      }
    },

    send: async (text, promptId, attachments) => {
      const project = get().project
      // The text may be empty when PDFs are attached.
      if (!project || (!text.trim() && !attachments?.length)) return false
      if (promptId) return get().answer(promptId, { kind: 'question', text: text.trim() })
      if (get().prompt) return false
      const computerId = link.target?.id
      const before = new Set(get().timeline.map((i) => i.id))
      set({ unsure: null })
      try {
        await invoke('task:start', project.path, text, attachments?.length ? attachments : undefined)
        return true
      } catch (e) {
        // A message with files is known by its files.
        if (e instanceof UnconfirmedError && !attachments?.length) set({ unsure: { computerId, projectPath: project.path, text, before } })
        toast.error(errorMessage(e))
        return false
      }
    },

    stop: () => void withProject((p) => invoke('task:stop', p)),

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

    cancelNote: (id) => void withProject((p) => invoke('task:cancelNote', p, id)),

    interrupt: () => void withProject((p) => invoke('task:interrupt', p)),

    deleteItem: async (itemId) => {
      const project = get().project
      if (!project) return false
      const seq = changeSeq
      try {
        const state = await invoke('task:deleteItem', project.path, itemId)
        // The computer announces the change with project:changed before it answers: that state is as new as this one or newer.
        if (seq === changeSeq && isMine(project.path)) apply(state, true)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    redo: async (taskId, text) => {
      const project = get().project
      if (!project) return false
      const seq = changeSeq
      try {
        const state = await invoke('task:redo', project.path, taskId, text)
        // The new task's events (and project:changed) can arrive before this answer: never roll them back to it.
        if (seq === changeSeq && isMine(project.path)) apply(state, true)
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    answer: async (promptId, answer, onError) => {
      const { project, prompt } = get()
      if (!project || !prompt || prompt.id !== promptId) return false
      set({ prompt: null })
      try {
        await invoke('task:answer', project.path, promptId, answer)
        return true
      } catch (e) {
        if (!get().prompt && get().project?.path === project.path) set({ prompt })
        onError?.(errorMessage(e), e instanceof UnconfirmedError)
        toast.error(errorMessage(e))
        return false
      }
    },

    undo: (taskId) =>
      withProject(async (p) => {
        const seq = changeSeq
        const state = await invoke('task:undo', p, taskId)
        if (seq === changeSeq && isMine(p)) apply(state, true)
        toast.success('Undone. Your project is back to how it was.')
      }),

    startRun: () => withProject(async (p) => { const run = await invoke('run:start', p); if (isMine(p)) setRun(run) }),
    stopRun: () => withProject(async (p) => { const run = await invoke('run:stop', p); if (isMine(p)) setRun(run) }),
    askHowToRun: () => withProject((p) => invoke('run:askAgent', p)),
    fixRun: () => withProject((p) => invoke('run:fix', p)),
    share: () => withProject((p) => invoke('run:share', p)),
    check: () => withProject((p) => invoke('run:check', p)),
    fixCheck: (taskId) => withProject((p) => invoke('run:fixCheck', p, taskId)),
    changedOnPurpose: (taskId) => withProject((p) => invoke('checks:changedOnPurpose', p, taskId)),

    setMemory: async (text, projectPath) => {
      const project = get().project
      if (!project) return false
      if (projectPath !== undefined && !isMine(projectPath)) {
        toast.error('Another project was opened on the computer, so these notes were not saved. Copy them if you want to keep them.')
        return false
      }
      try {
        await invoke('project:setMemory', project.path, text)
        if (isMine(project.path)) set({ memory: text.trim() })
        return true
      } catch (e) {
        toast.error(errorMessage(e))
        return false
      }
    },

    setRunCommand: (command) =>
      withProject(async (p) => {
        const run = await invoke('run:setCommand', p, command)
        if (isMine(p)) setRun(run, { runCommand: command?.trim() || null })
      }),

    selectTask: (selectedTaskId) => set({ selectedTaskId }),

    loadOutput: async (step) => {
      const project = get().project
      if (!project) return
      const output = await invoke('task:stepOutput', project.path, step.taskId, step.id)
      // Only where it is still missing: a newer state may have brought it meanwhile.
      const filled = (x: Step): Step => (x.id === step.id && x.outputLeft ? { ...x, output, outputLeft: undefined } : x)
      set((s) => ({ tasks: updateTask(s.tasks, step.taskId, (t) => ({ ...t, steps: t.steps.map(filled) })) }))
    }
  }
})

/** The task whose steps and files are shown. */
export function shownTask(tasks: TaskRecord[], selectedId: string | null): TaskRecord | undefined {
  return (selectedId && tasks.find((t) => t.id === selectedId)) || tasks[tasks.length - 1]
}

/** A "Just ask" or "Plan first" task (started at the computer). */
const isReadOnlyTask = (task: TaskRecord): boolean => !!task.request?.readOnly

/** The task "Undo last task" would undo. */
export function undoableTask(tasks: TaskRecord[]): TaskRecord | undefined {
  // Same rule as the computer (ProjectSession.canUndo), which is asked without an id: only the newest task counts. If it
  // has no restore point there is nothing to undo. "Just ask" and "Plan first" can't change anything: passed over.
  const last = [...tasks].reverse().find((t) => !t.undone && t.outcome !== 'running' && !isReadOnlyTask(t))
  return last?.snapshot ? last : undefined
}

/** The tasks going back to before `task` would undo: it and every later task not undone yet. */
export function tasksUndoneBy(tasks: TaskRecord[], task: TaskRecord): TaskRecord[] {
  // By id: the list is replaced with fresh copies whenever the project changes.
  const i = tasks.findIndex((t) => t.id === task.id)
  // Read-only tasks added nothing, so there is nothing of theirs to remove.
  return i < 0 ? [] : tasks.slice(i).filter((t) => !t.undone && !isReadOnlyTask(t) && t.outcome !== 'running')
}
