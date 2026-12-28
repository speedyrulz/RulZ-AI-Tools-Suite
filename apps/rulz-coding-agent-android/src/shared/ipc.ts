// Single source of truth for IPC channels between the renderer and the main process.
import type { PdfAttachment } from './pdf'
import type { PointAnswer, PointedElement } from './pointed'
import type {
  AgentEvent,
  AgentMode,
  AppShot,
  AppShotView,
  AppSettings,
  BatchOptions,
  BatchState,
  CodingKit,
  CodingSelection,
  CodingState,
  ConnectionInfo,
  FileDiff,
  FolderListing,
  GithubPlan,
  GithubSaved,
  GithubStatus,
  ProjectFileContent,
  ProjectFileListing,
  LoadSettings,
  ModelActivity,
  ModelLoadInfo,
  ModelModes,
  ProjectInfo,
  ProjectState,
  PromptAnswer,
  ReadOnlyMode,
  QueueState,
  ReOverview,
  ReStartRequest,
  RemotePairing,
  RemoteStatus,
  RunEvent,
  RunState,
  SavedCheckInfo,
  ToolServersInfo
} from './types'

export interface AppInfo {
  version: string
  userData: string
  platform: string
  gitInstalled: boolean
}

/** Request/response channels (ipcRenderer.invoke ↔ ipcMain.handle). */
export interface IpcInvoke {
  'app:info': () => AppInfo
  'settings:get': () => AppSettings
  'settings:update': (patch: Partial<AppSettings>) => AppSettings
  /** The fixed part of the agent's system prompt (shown read-only in Settings). */
  'settings:builtInPrompt': () => string
  /** Tool servers set up in RulZ LLM Suite, and those running. */
  'tools:status': () => ToolServersInfo
  /** Starts the tool servers now (they otherwise start when the agent first needs one). */
  'tools:start': () => ToolServersInfo
  'dialog:pickFolder': (opts: { title?: string; defaultPath?: string }) => string | null
  'dialog:pickFile': (opts: { title?: string; defaultPath?: string }) => string | null
  /** The computer's file chooser for PDFs (several at once), and with `images` for pictures (PNG, JPEG, WebP) too; this computer only. */
  'dialog:pickPdfs': (opts: { title?: string; images?: boolean }) => string[]
  'shell:showItem': (path: string) => void
  'shell:openUrl': (url: string) => void
  /** Subfolders of a folder (the drives when `path` is empty), for choosing a folder from the phone. */
  'fs:listFolders': (path: string) => FolderListing

  /** Phone access over Tailscale (only from this computer, never from the phone). */
  'remote:status': () => RemoteStatus
  'remote:setEnabled': (enabled: boolean) => RemoteStatus
  'remote:pairing': () => RemotePairing
  /** Makes a new pairing code; phones using the old one are disconnected. */
  'remote:newToken': () => RemotePairing

  /** Finds RulZ LLM Suite (current address, then 1234 / 1235) and lists its models. */
  'server:connect': () => ConnectionInfo
  'server:status': () => ConnectionInfo
  /** A model's load settings (context length, GPU layers…) in RulZ LLM Suite; with `mode`, the ones that mode loads with (needs 0.35). */
  'models:loadSettings': (model: string, mode?: AgentMode) => ModelLoadInfo
  /** RulZ LLM Suite's memory estimate for changed settings, without saving them. */
  'models:previewLoadSettings': (model: string, config: Partial<LoadSettings>, mode?: AgentMode) => ModelLoadInfo
  /**
   * Changes them; a loaded model restarts in RulZ LLM Suite to use them. With `mode` they are that mode's
   * own settings and `null` removes them. Refused for a rental's model and while a task or batch run goes.
   * `reloadBlocked` in the answer says why a reload LLM Suite refused did not happen (the settings are saved).
   */
  'models:setLoadSettings': (model: string, config: Partial<LoadSettings> | null, mode?: AgentMode) => ModelLoadInfo
  /** A model's settings per mode (sampling, prompt, whether it runs with the mode's load settings); null = a RulZ LLM Suite older than 0.35. */
  'models:modes': (model: string) => ModelModes | null
  /** Loads the model again with a mode's load settings (never automatic). Refused while a task or batch run goes, and for a rental's model. */
  'models:reloadMode': (model: string, mode: AgentMode) => ModelModes

  'projects:recent': () => ProjectInfo[]
  /**
   * The project open right now, if any (the phone picks up where the computer is). `outputs` leaves out the output of steps,
   * most of a long project's size: 'last' keeps only the newest task's, 'none' keeps none. Step.outputLeft marks where one is
   * missing, and task:stepOutput gives it. Older computers ignore `outputs` and send everything.
   */
  'projects:current': (opts?: { outputs?: 'last' | 'none' }) => ProjectState | null
  'projects:create': (name: string, parentDir: string | null) => ProjectState
  'projects:open': (path: string) => ProjectState
  'projects:forget': (path: string) => ProjectInfo[]
  'projects:close': () => void

  /**
   * Starts a task. `attachments` are the ids of PDFs (at most 10) and pictures (at most 4, this computer only) attached to the open
   * project (pdf:attachPath or pdf:upload*); the text may be empty when there are some. Attachments only go with the message that
   * starts a task. A message with pictures is refused unless the model in use can see them. `pointed` (this computer only, the
   * phone's is ignored): parts of the page in the preview; their pictures never stand in the way of the start.
   */
  'task:start': (projectPath: string, text: string, attachments?: string[], readOnly?: ReadOnlyMode, pointed?: PointedElement[]) => void
  /** "Build this": starts a normal task with the request of the "Plan first" task `taskId`, its attachments and the plan as the owner approved it (this computer only). */
  'task:buildPlan': (projectPath: string, taskId: string, plan: string) => void
  /** Attaches a PDF or a picture (PNG, JPEG or WebP, told by its first bytes) from a path on this computer (this computer only); the open project only. A picture comes back scaled down (kind 'image'). */
  'pdf:attachPath': (projectPath: string, path: string) => PdfAttachment
  /** Starts an upload of a PDF (the phone, or a dropped file without a path): 512 KB chunks in order, base64, at most one per connection. Only this computer's window may upload a picture. */
  'pdf:uploadBegin': (projectPath: string, name: string, bytes: number) => { uploadId: string; chunkBytes: number }
  'pdf:uploadChunk': (uploadId: string, index: number, base64: string) => void
  'pdf:uploadEnd': (uploadId: string) => PdfAttachment
  /** Removes an attachment that was not sent yet; one a message uses is refused. */
  'pdf:remove': (projectPath: string, id: string) => void
  'task:stop': (projectPath: string) => void
  'task:answer': (projectPath: string, promptId: string, answer: PromptAnswer) => void
  /** A note for the running task, added before its next step; `interrupt` also cuts the model's current reply short. */
  'task:note': (projectPath: string, text: string, interrupt: boolean) => void
  'task:cancelNote': (projectPath: string, noteId: string) => void
  /** Cuts the model's current reply short so the waiting notes apply now (running commands go on). */
  'task:interrupt': (projectPath: string) => void
  /**
   * Restores the project to how it was before the last task that wasn't undone yet, or, with a
   * task id, to before that task (undoing it and every later task).
   */
  'task:undo': (projectPath: string, taskId?: string) => ProjectState
  /**
   * "Bring it back": returns what the newest Undo took away; `noticeId` is that Undo's notice (this computer only).
   * Refused with the reason, and nothing changed, whenever something newer could be lost.
   */
  'task:bringBack': (projectPath: string, noticeId: string) => ProjectState
  /** Deletes a message from the conversation (a request takes its replies with it; see shared/history). */
  'task:deleteItem': (projectPath: string, itemId: string) => ProjectState
  /** Runs the latest request again, edited when `text` is given, after undoing its file changes. */
  'task:redo': (projectPath: string, taskId: string, text?: string) => ProjectState
  /**
   * "Second look": the model reads the latest task's changes again, without the conversation and without tools, and the
   * report is kept with that task (this computer only). Answers when it has ended, with or without a report.
   */
  'review:start': (projectPath: string, taskId: string) => void
  /** Stops the second look going on; no report is kept (this computer only). */
  'review:stop': (projectPath: string) => void
  /** "Fix these" under a report: a normal task built from its problem lines (this computer only). */
  'review:fix': (projectPath: string, taskId: string) => void
  /** The output of a step that came without it (Step.outputLeft). */
  'task:stepOutput': (projectPath: string, taskId: string, stepId: string) => string
  'files:diff': (projectPath: string, taskId: string, path: string) => FileDiff
  /** The open project's files, read-only (phone Files tab). `dir` is relative to the project ("" = its folder). */
  'files:list': (projectPath: string, dir: string) => ProjectFileListing
  /** One file of the open project, read-only: its text, or why it can't be shown. `path` is relative to the project. */
  'files:read': (projectPath: string, path: string) => ProjectFileContent

  /** RulZ LLM Suite's RE sessions, practice tasks and templates (needs RulZ LLM Suite 0.15.0). */
  /** With `model`, the practice counts are for that model (`practice.model` is then set); an older RulZ LLM Suite counts all models together. */
  're:overview': (model?: string) => ReOverview
  /** Starts a reverse-engineering task (analyse, practice or clone) in the open project. */
  're:start': (projectPath: string, req: ReStartRequest) => void
  /** Changes RulZ LLM Suite's practice kit folder (needs RulZ LLM Suite 0.27.0) and returns the kit's tasks. */
  're:setKit': (kitDir: string) => ReOverview['practice']

  /** Practice batch runs: the saved runs and the one going now. */
  'batch:state': () => BatchState
  /**
   * Starts a batch run of practice tasks in the open project. Tools are approved automatically in its tasks.
   * `rentalOk`: the owner's yes to use a model on a rented computer; the main process refuses a rental's model without it.
   */
  'batch:start': (projectPath: string, label: string, options: BatchOptions, record: boolean, rentalOk?: boolean) => BatchState
  /** 'after' finishes the task in progress, then stops; 'now' stops that task too. */
  'batch:stop': (mode: 'after' | 'now') => BatchState
  /** Removes a saved run from the scoreboard (not the running one). */
  'batch:delete': (id: string) => BatchState
  /** The open project's task queue. */
  'queue:state': (projectPath: string) => QueueState
  /** Adds a request to the end of the queue (at most 30 items, 4,000 characters each); allowed while a task or the queue runs. `pointed`: as for task:start. */
  'queue:add': (projectPath: string, text: string, pointed?: PointedElement[]) => QueueState
  /** Removes a request that has not started yet. */
  'queue:remove': (projectPath: string, id: string) => QueueState
  /** Moves a request that has not started yet up (negative) or down among the others still waiting. */
  'queue:move': (projectPath: string, id: string, delta: number) => QueueState
  /**
   * Starts (or carries on with) the queue: its requests run one after another as ordinary tasks, each waiting for the
   * owner on approvals and questions. `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter;
   * the main process refuses such a model without it.
   */
  'queue:start': (projectPath: string, offMachineOk?: boolean) => QueueState
  /** Pauses the queue once the running task ends. */
  'queue:pause': (projectPath: string) => QueueState
  /** Stops the running task now and pauses the queue. */
  'queue:stop': (projectPath: string) => QueueState
  /** Removes the requests that are done, stopped or failed. */
  'queue:clearDone': (projectPath: string) => QueueState
  /** Saves the owner's "Things to always remember" for the project. */
  'project:setMemory': (projectPath: string, text: string) => void

  'run:state': (projectPath: string) => RunState
  'run:start': (projectPath: string) => RunState
  'run:stop': (projectPath: string) => RunState
  /** Shows the running app's own address in the preview window (this computer only). */
  'run:preview': (projectPath: string) => RunState
  /** Opens the plain web page "Run my app" shows in the default browser (this computer only). */
  'run:openInBrowser': (projectPath: string) => RunState
  /**
   * "Point": waits (two minutes at most) until the owner has clicked a part of the page in the preview, and gives it (this
   * computer only). Its picture is stored like an attached one: pdf:remove removes it. Called again, it starts anew.
   */
  'run:point': (projectPath: string) => PointAnswer
  /** Calls off the "Point" going on; run:point then answers. */
  'run:cancelPoint': (projectPath: string) => void
  /** The stored picture of a part the owner pointed at, as a data URL; null when it is gone (this computer only). */
  'run:pointPicture': (projectPath: string, id: string) => string | null
  'run:setCommand': (projectPath: string, command: string | null) => RunState
  /** Starts a task that asks the agent how to run the project and saves the answer. */
  'run:askAgent': (projectPath: string) => void
  /** Stops the app if it is still running and starts a task to fix the error it showed. */
  'run:fix': (projectPath: string) => void
  /** Starts a task that fixes the problems of the page in the preview, as it is now (this computer only). */
  'run:fixPage': (projectPath: string) => void
  /** Stops the app if it is running and starts a task that packages it to give to other people. */
  'run:share': (projectPath: string) => void
  /** Stops the app if it is running and starts a read-only task that tries it out and reports what works and what doesn't. */
  'run:check': (projectPath: string) => void
  /** Starts a normal task that fixes the problems a "Check my app" task (`taskId`) found; the text is rebuilt from that check's report. */
  'run:fixCheck': (projectPath: string, taskId: string) => void
  /**
   * A JPEG (at most 2 MB) of the page of the app "Run my app" runs or opened, for the phone. The caller can't choose the page.
   * Refused while the agent checks a page, and dropped when such a check starts meanwhile.
   */
  'run:screenshot': (projectPath: string, view: AppShotView) => AppShot

  /** The project's active saved checks, with their last results (this computer only). */
  'checks:list': (projectPath: string) => SavedCheckInfo[]
  /** Starts a small task that runs the saved checks now: the ones named, or all of them (this computer only). */
  'checks:run': (projectPath: string, ids?: string[]) => void
  /** Retires a saved check, so it no longer runs (this computer only). */
  'checks:delete': (projectPath: string, id: string) => void
  /** "This changed on purpose": retires the checks the saved-checks run of task `taskId` found broken. */
  'checks:changedOnPurpose': (projectPath: string, taskId: string) => void

  /** Save to GitHub (this computer only, never the phone): the project's private repository and the files left out. */
  'github:status': (projectPath: string) => GithubStatus
  /**
   * Gets a save ready without sending anything: signs in with the GitHub CLI, checks the repository (or asks for a name
   * the first time; `name` is the owner's choice), stages the project and checks it for secrets.
   */
  'github:prepare': (projectPath: string, name?: string) => GithubPlan
  /** Sends the save a 'ready' plan described (after the owner confirmed it): exactly what was checked. */
  'github:save': (projectPath: string, planId: string) => GithubSaved
  /** "Leave this file out" (`leave` true) or put it back (false): kept in the app's data, never in the project. */
  'github:leaveOut': (projectPath: string, file: string, leave: boolean) => GithubStatus

  /** The built-in coding practice kit (its tasks, prompts and checks); the phone may read it. */
  'coding:kit': () => CodingKit
  /** The saved coding practice runs and the one going now; the phone may read them. */
  'coding:state': () => CodingState
  /**
   * Starts a coding practice run (this computer only): the chosen tasks, each tried `attempts` times (1-3), each in a
   * fresh practice folder that is opened as the project, unattended, then graded by the app. The owner's project is
   * reopened at the end. `offMachineOk`: the owner's yes for a model on a rented computer or at OpenRouter.
   */
  'coding:start': (selection: CodingSelection, attempts: number, offMachineOk?: boolean) => CodingState
  /** 'after' finishes the task in progress, then stops; 'now' stops that task too (this computer only). */
  'coding:stop': (mode: 'after' | 'now') => CodingState
  /** Removes a run from the scoreboard with its practice folders (not the running one; this computer only). */
  'coding:delete': (id: string) => CodingState
}

/** Push channels (webContents.send → ipcRenderer.on). */
export interface IpcEvents {
  'server:changed': ConnectionInfo
  'model:activity': ModelActivity
  'agent:event': AgentEvent
  'run:event': RunEvent
  'tools:changed': ToolServersInfo
  /** The open project changed (opened, closed or undone, possibly from the phone), so every screen follows. */
  'project:changed': ProjectState | null
  'remote:changed': RemoteStatus
  /** Settings were saved, possibly from the phone, so this computer's window follows (never sent to the phone: they hold the API key). */
  'settings:changed': AppSettings
  /** A batch run started, moved on, stopped or was removed. */
  'batch:changed': BatchState
  /** The open project's task queue changed (a request added, started, finished; the queue paused…). */
  'queue:changed': QueueState
  /** A coding practice run started, moved on, stopped or was removed. */
  'coding:changed': CodingState
}

export type InvokeChannel = keyof IpcInvoke
export type EventChannel = keyof IpcEvents

export interface RulzApi {
  invoke<K extends InvokeChannel>(
    channel: K,
    ...args: Parameters<IpcInvoke[K]>
  ): Promise<Awaited<ReturnType<IpcInvoke[K]>>>
  on<K extends EventChannel>(channel: K, listener: (payload: IpcEvents[K]) => void): () => void
  /** The path of a file dropped on the window ('' when it has none); only this computer's window has it. */
  pathForFile(file: File): string
}
