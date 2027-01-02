// Single source of truth for IPC channels between the renderer and the main process.
import type { AllModelLabels, ModelLabel } from './modelLabels'
import type { AllModeDefaults, AppMode, ModeDefaults } from './modes'
import type { AdventureDesktopInvoke, AdventureIpcEvents, AdventureIpcInvoke } from './adventure'
import type { BatchOptions, BatchRun, BatchSplit } from './batch'
import type { BenchActive, BenchmarkRequest, BenchmarkRun, BenchSeriesRequest } from './benchmark'
import type { ChatSearchResult } from './chatSearch'
import type { BasaltIpcEvents, BasaltIpcInvoke } from './basalt'
import type { CloudIpcEvents, CloudIpcInvoke } from './cloud'
import type { EngineUpdateIpcEvents, EngineUpdateIpcInvoke } from './engineUpdate'
import type { DiscoverIpcEvents, DiscoverIpcInvoke } from './discover'
import type { GuidedIpcEvents, GuidedIpcInvoke } from './guided'
import type { NotifyIpcEvents, NotifyIpcInvoke } from './notify'
import type { NovelIpcEvents, NovelIpcInvoke } from './novel'
import type { OfficeAttachmentResult } from './office'
import type { PdfAttachmentResult } from './pdf'
import type { PhoneIpcEvents, PhoneIpcInvoke, WritingIpcEvents, WritingIpcInvoke } from './phone'
import type { PreviewIpcEvents, PreviewIpcInvoke } from './preview'
import type { BatchTarget, NinferStats, RemoteIpcEvents, RemoteIpcInvoke } from './remote'
import type { WritingBenchIpcInvoke } from './writingBench'
import type { CompareIpcInvoke } from './compare'
import type { PromptsIpcInvoke } from './prompts'
import type { DatasetIpcEvents, DatasetIpcInvoke } from './dataset'
import type { JudgeIpcEvents, JudgeIpcInvoke } from './judge'
import type { WebIpcInvoke } from './web'
import type { QuantizeIpcEvents, QuantizeIpcInvoke } from './quantize'
import type { RagIpcEvents, RagIpcInvoke } from './rag'
import type { VoiceIpcEvents, VoiceIpcInvoke } from './voice'
import type {
  AdapterConvertRequest,
  AdapterConvertResult,
  AdapterConverterStatus,
  AdapterEntry,
  ApiRequestLog,
  ApiServerStatus,
  AppSettings,
  ChatDocsExportRequest,
  ChatDocsExportResult,
  ChatRequest,
  ChatTrainingExportRequest,
  ChatTrainingExportResult,
  Conversation,
  ConversationSummary,
  EngineBuildChoice,
  EngineInfo,
  EngineOptionSupport,
  HardwareSnapshot,
  InstanceErrorEvent,
  LoadConfig,
  LoadedInstance,
  LoadNeedsUnload,
  LoadGuard,
  LoadUnloadChoice,
  McpConfigState,
  McpServerStatus,
  MemoryEstimate,
  MoeCacheResult,
  ModelEntry,
  Preset,
  PromptCacheStatus,
  ReExportOptions,
  ReOutcome,
  FileToolScope,
  FolderProject,
  FolderProjectEntry,
  ReExportResult,
  ReGenerateProgress,
  ReGenerateRequest,
  RePracticeInfo,
  RePracticeSource,
  ReSkillsInfo,
  RePracticeTask,
  ReTraceInfo,
  StreamEvent,
  ToolRequest,
  ToolResult,
  WireMessage
} from './types'

/** Who holds the model gate (its holder string, e.g. "adventure:<id>"), and the sentence a refused job gets; nulls = free. */
export interface GateStatus {
  heldBy: string | null
  reason: string | null
}

/** gate:take's answer: the token for the job's requests, or the sentence saying who holds the model. */
export type GateTakeResult = { token: string } | { refused: string }

export interface FileFilter {
  name: string
  extensions: string[]
}

export interface BatchStartRequest {
  tasks: RePracticeTask[]
  options: BatchOptions
  label: string
  kitDir: string
  modelId: string
  /** Tasks the model solved before (for `onlyUnsolved`). */
  solved: string[]
  target: BatchTarget
  /**
   * More models on this PC in the same run, besides `modelId` (each with the tasks it solved before, for
   * `onlyUnsolved`). Only with this PC as the run's only host. Absent or empty = a single-model run.
   */
  moreModels?: { modelId: string; solved: string[] }[]
  /** With `moreModels`: 'all' every model runs every task, 'share' one list for all. Default 'all'. */
  split?: BatchSplit
  /**
   * Set only by the API's batch route, never by the window (cleanStartRequest does not read it): a run for the task set
   * `setId` whose adapters are exactly `adapters` (a per-run override, [] = none; never saved to the model's settings).
   */
  api?: { setId: string; adapters: { name: string; scale: number }[] }
}

export interface AppInfo {
  version: string
  userData: string
  platform: string
  /** Where the fork's decensor keeps its refusal maps (LLAMA_DECENSOR_CACHE, else %LOCALAPPDATA%\llama-decensor). */
  decensorDir?: string
}

/** A JSON file of the app that could not be parsed. `keptAs` is where the old file is, null when no copy could be made. */
export interface DamagedFile {
  path: string
  keptAs: string | null
}

/** Request/response channels (ipcRenderer.invoke ↔ ipcMain.handle). */
export interface IpcInvoke extends NovelIpcInvoke, NotifyIpcInvoke, WritingBenchIpcInvoke, CompareIpcInvoke, PhoneIpcInvoke, WritingIpcInvoke, AdventureIpcInvoke, AdventureDesktopInvoke, RemoteIpcInvoke, CloudIpcInvoke, GuidedIpcInvoke, EngineUpdateIpcInvoke, BasaltIpcInvoke, DiscoverIpcInvoke, PromptsIpcInvoke, DatasetIpcInvoke, JudgeIpcInvoke, WebIpcInvoke, QuantizeIpcInvoke, RagIpcInvoke, VoiceIpcInvoke, PreviewIpcInvoke {
  'app:info': () => AppInfo
  /** The damaged files found since the app started, most of them before there was a window to tell. */
  'app:damagedFiles': () => DamagedFile[]
  /** The window's answer to 'chat:flush': the titles of the chats that could not be saved. */
  'chat:flushDone': (failed: string[]) => void
  'settings:get': () => AppSettings
  'settings:update': (patch: Partial<AppSettings>) => AppSettings
  /** Fast resume: what the saved chats take on disk, and whether the llama.cpp build can save any. */
  'promptCache:status': () => PromptCacheStatus
  /** Fast resume: deletes every saved chat file. */
  'promptCache:clear': () => void
  'dialog:pickFolder': (opts: { title?: string; defaultPath?: string }) => string | null
  'dialog:pickFile': (opts: { title?: string; filters?: FileFilter[] }) => string | null
  'shell:showItem': (path: string) => void
  'shell:openPath': (path: string) => void

  'engine:info': (refresh: boolean) => EngineInfo
  /** Which of the options only some llama.cpp builds have (automatic GPU cache, repeated-text speed-up) the build in use lists. */
  'engine:options': () => EngineOptionSupport
  /** The builds a model can be pinned to: the app's engine, the updater's ready builds and the previous one, each asked for its version. */
  'engine:builds': () => EngineBuildChoice[]
  /** Asks the llama-server in one folder (no fallback) for its version. */
  'engine:probeDir': (dir: string) => EngineInfo

  'models:list': () => ModelEntry[]
  'models:rescan': () => ModelEntry[]
  'models:trash': (modelId: string) => void
  'models:getDefaults': (modelId: string) => { config: LoadConfig; custom: boolean }
  'models:setDefaults': (modelId: string, config: LoadConfig | null) => void
  /** Every model's settings per mode (changes arrive as models:modeDefaults events). */
  'models:modeDefaults': () => AllModeDefaults
  /** Saves one model's settings for one mode; null (or an entry that sets nothing) forgets them. */
  'models:setModeDefaults': (modelId: string, mode: AppMode, defaults: ModeDefaults | null) => void
  'models:estimate': (modelId: string, config: LoadConfig) => MemoryEstimate
  /** Every model's label (changes arrive as models:labels events). */
  'models:labels': () => AllModelLabels
  /** Saves one model's label; null (or a label that sets nothing) forgets it. */
  'models:setLabel': (modelId: string, label: ModelLabel | null) => void

  /** LoRA adapter GGUFs in the models folder (filled by the same scan as models:list). */
  'adapters:list': () => AdapterEntry[]
  /** Sends an adapter file to the Recycle Bin. */
  'adapters:trash': (adapterId: string) => void
  'adapters:converterStatus': () => AdapterConverterStatus
  /** Runs one conversion (one at a time); output lines arrive as adapters:convertLog events. */
  'adapters:convert': (req: AdapterConvertRequest) => AdapterConvertResult
  'adapters:cancelConvert': () => void

  /** Saved benchmark runs, newest first (a running one included). */
  'bench:list': () => BenchmarkRun[]
  /**
   * Starts a load-settings benchmark (one at a time; refused while one runs). It unloads every loaded
   * model first. Returns the new run; progress arrives as bench:changed events.
   */
  'bench:start': (req: BenchmarkRequest) => BenchmarkRun
  /**
   * Benchmarks up to MAX_BENCH_SERIES models one after another, one ordinary run each (BenchmarkRun.series). Every request
   * is checked before anything is unloaded. Returns the first run.
   */
  'bench:startSeries': (req: BenchSeriesRequest) => BenchmarkRun
  /** The benchmark in progress, or null; changes arrive as bench:activeChanged. */
  'bench:active': () => BenchActive | null
  /** Stops the benchmark, a whole queue included: the current combination is ended and its model unloaded. */
  'bench:stop': () => void
  'bench:delete': (runId: string) => void

  // `gateToken` on the four below: the window job that holds the model gate (gate:take) loading its own model. Without it
  // they are refused while the gate is held (docs/guided-writing-design.md, section 3).
  'instances:list': () => LoadedInstance[]
  // `choice` (VRAM-aware auto-unload): with { mode: 'ask' } a load that would only fit after unloading idle models answers
  // LoadNeedsUnload and changes nothing; the window then loads again with { mode: 'unload', instanceIds } or 'anyway'.
  'instances:load': (modelId: string, config: LoadConfig | null, gateToken?: string, choice?: LoadUnloadChoice, guard?: LoadGuard) => LoadedInstance | LoadNeedsUnload
  /** The model's running or loading instance whatever its settings, or else a new one with its defaults for the mode. */
  'instances:ensure': (modelId: string, mode?: AppMode, gateToken?: string, choice?: LoadUnloadChoice, guard?: LoadGuard) => LoadedInstance | LoadNeedsUnload
  'instances:unload': (instanceId: string, gateToken?: string) => void
  'instances:unloadAll': (gateToken?: string) => void
  /** Gives the GPU cache of a loaded model back ('release') or takes it again ('restore'); rejects with the sentence when it cannot be tried. */
  'instances:moeCache': (instanceId: string, action: 'release' | 'restore', gateToken?: string) => MoeCacheResult
  'instances:log': (instanceId: string) => string[]
  'instances:ninferStats': (instanceId: string) => NinferStats | null

  'hardware:snapshot': () => HardwareSnapshot

  /**
   * The one model gate (src/main/modelGate.ts): a window job takes it for its whole job and gets a token, which its
   * requests to a model on this PC or a rental carry (ChatRequest.gateToken). `holder` starts with chat:, editor:, wbench: or
   * compare:. The window's tokens are released when it reloads, crashes or closes.
   */
  'gate:take': (holder: string) => GateTakeResult
  'gate:release': (token: string) => void
  'gate:status': () => GateStatus
  /** Refused (rejects with the sentence) for a model on this PC or a rental without the gate holder's token. */
  'chat:start': (req: ChatRequest) => void
  'chat:abort': (requestId: string) => void
  'chat:countTokens': (modelId: string, messages: WireMessage[], tools: ToolRequest | null) => number | null

  'conversations:list': () => ConversationSummary[]
  'conversations:get': (id: string) => Conversation | null
  'conversations:save': (conversation: Conversation) => ConversationSummary
  'conversations:delete': (id: string) => void
  /** Finds text inside the saved chats. null = a newer search took its place. */
  'conversations:search': (query: string) => ChatSearchResult | null
  /** Asks for a folder, then writes the chats as Markdown or JSON files into it. null = the user cancelled. */
  'chatExport:docs': (req: ChatDocsExportRequest) => ChatDocsExportResult | null
  /** Asks for a new folder, then writes train.jsonl, pairs.jsonl and manifest.json from rated, edited and regenerated replies. null = cancelled. */
  'chatExport:training': (req: ChatTrainingExportRequest) => ChatTrainingExportResult | null
  'folders:list': () => string[]
  'folders:save': (folders: string[]) => void
  /** The project settings of the chat folders that have any. Rejects when the file cannot be read; it is then never written until this succeeds. */
  'folders:settings': () => FolderProjectEntry[]
  /** Saves one folder's project settings; null, or settings that set nothing, forgets them. */
  'folders:saveSettings': (folder: string, project: FolderProject | null) => void

  'mcp:getConfig': () => McpConfigState
  'mcp:saveConfig': (text: string) => McpServerStatus[]
  'mcp:status': () => McpServerStatus[]
  'mcp:restart': (name: string | null) => void
  /** `callKey` lets `mcp:cancelTool` stop this call while it runs. */
  /** `files` lets the built-in write/read file tools work (clone sessions). */
  'mcp:callTool': (name: string, args: string, callKey?: string, files?: FileToolScope) => ToolResult
  'mcp:cancelTool': (callKey: string) => void
  /** The text of a PDF attached to a chat (read in a worker thread); `ok: false` says why there is none. */
  'attachments:readPdf': (name: string, bytes: Uint8Array, readKey: string) => PdfAttachmentResult
  /** The text of a Word, Excel or PowerPoint file, read the same way; 'attachments:cancelPdf' stops it too. */
  'attachments:readOffice': (name: string, bytes: Uint8Array, readKey: string) => OfficeAttachmentResult
  'attachments:cancelPdf': (readKey: string) => void
  /** The tool round asked for by `requestId` is over (next round started, or the turn ended). */
  'chat:releaseTurn': (requestId: string) => void

  'server:status': () => ApiServerStatus
  'server:start': () => ApiServerStatus
  'server:stop': () => ApiServerStatus
  'server:log': () => ApiRequestLog[]
  'server:clearLog': () => void

  /** Recorded training data of every RE session. */
  're:traces': () => ReTraceInfo[]
  're:deleteTrace': (conversationId: string) => void
  /** Grades a session another app ran through the API server (id as listed, with its api- prefix). */
  're:setApiOutcome': (id: string, outcome: ReOutcome) => void
  /** Writes graded RE sessions as train.jsonl. */
  're:export': (opts: ReExportOptions) => ReExportResult
  're:dataFolder': () => string
  /** Whether the built-in calc server can run (it needs Python 3). */
  're:calcStatus': () => { available: boolean; python: string | null }
  /** The skill library: the system prompt section and the counts. `reload` re-reads both folders. */
  're:skills': (reload?: boolean) => ReSkillsInfo
  're:practiceList': (kitDir: string) => RePracticeInfo
  /** Copies a practice task's binary into a fresh work folder. */
  're:practicePrepare': (kitDir: string, taskId: string) => { target: string; prompt: string; family: string; tier: string; source: RePracticeSource }
  /** Checks a practice session's final reply against the task's answer. */
  're:practiceGrade': (
    kitDir: string,
    taskId: string,
    target: string,
    finalText: string
  ) => { answer: string | null; passed: boolean; expected: string }
  /** Family names the saved kit folder's generator can make (python -m kit.generate --list-families). These three channels always use the kit folder saved in the settings, never one the window names, because the generator is code that runs from that folder. Throws with the reason when it cannot run. */
  're:kitFamilies': () => string[]
  /**
   * Generates a new task set in <kit>/sets/<id> (one at a time; progress arrives as re:generateProgress). Throws with
   * the reason on failure or cancel; the partial folder is removed. Replies with the refreshed list and the new id.
   */
  're:generateSet': (req: ReGenerateRequest) => { info: RePracticeInfo; setId: string }
  /** How far the running set generation is, whoever started it; null = none is running. */
  're:generateStatus': () => ReGenerateProgress | null
  /** Stops the running generation. */
  're:generateCancel': () => void
  /** Moves a generated set (never the original) to the Recycle Bin and replies with the refreshed list. */
  're:removeSet': (setId: string) => RePracticeInfo
  /** Saved practice batch runs, newest first. */
  're:batches': () => BatchRun[]
  /** Starts a batch run (one at a time); refused with a sentence. Progress arrives as re:batchChanged. */
  're:batchStart': (req: BatchStartRequest) => BatchRun
  /** Runs the tasks a stopped run has not tried yet, where `target` says. */
  're:batchResume': (runId: string, target: BatchTarget) => BatchRun
  /** 'after': let the tasks in progress finish. 'now': stop them too (they go back to pending). */
  're:batchStop': (mode: 'after' | 'now') => void
  /** Stops one session of the run; its task is marked stopped and the lane takes the next. */
  're:batchSkip': (conversationId: string) => void
  /** Streams a chat the pool runs to this window as re:chatLive; null = none. Replies with the chat as it is now. */
  're:watch': (conversationId: string | null) => Conversation | null
  /** Chats the pool owns now (read-only in the window). */
  're:poolChats': () => string[]
  're:deleteBatch': (id: string) => void

  'presets:list': () => Preset[]
  'presets:save': (preset: Preset) => Preset[]
  'presets:delete': (id: string) => Preset[]
}

/** Push channels (webContents.send → ipcRenderer.on). */
export interface IpcEvents extends NovelIpcEvents, NotifyIpcEvents, PhoneIpcEvents, WritingIpcEvents, AdventureIpcEvents, RemoteIpcEvents, CloudIpcEvents, GuidedIpcEvents, EngineUpdateIpcEvents, BasaltIpcEvents, DiscoverIpcEvents, DatasetIpcEvents, JudgeIpcEvents, QuantizeIpcEvents, RagIpcEvents, VoiceIpcEvents, PreviewIpcEvents {
  'models:changed': ModelEntry[]
  'models:modeDefaults': AllModeDefaults
  'models:labels': AllModelLabels
  'adapters:changed': AdapterEntry[]
  /** One output line of the running adapter conversion. */
  'adapters:convertLog': string
  /** A benchmark run changed (started, a combination finished or started, stopped, done). */
  'bench:changed': BenchmarkRun
  /** A benchmark started, went on to its next model, or ended (null). */
  'bench:activeChanged': BenchActive | null
  'instances:changed': LoadedInstance[]
  'instances:error': InstanceErrorEvent
  /** The model gate changed hands (any taker, main's own jobs included). */
  'gate:changed': GateStatus
  'hardware:update': HardwareSnapshot
  'chat:event': StreamEvent
  /** The window is closing: save every chat that is not on disk yet, then invoke 'chat:flushDone'. */
  'chat:flush': undefined
  'app:damagedFile': DamagedFile
  'mcp:changed': McpServerStatus[]
  'mcp:config': McpConfigState
  /** A practice lane opened a program in the REA the chats use. */
  'mcp:reaTaken': undefined
  'server:changed': ApiServerStatus
  'server:request': ApiRequestLog
  /** An app recorded or described an RE session through the API server. */
  're:changed': undefined
  /** A batch run changed; `active` = it is running. */
  're:batchChanged': { run: BatchRun; active: boolean; stopping: 'after' | 'now' | null }
  /** A set generation (the window's or another app's) started or finished a task (done of total); null = it ended. */
  're:generateProgress': ReGenerateProgress | null
  /** The kit's task sets changed: one was generated or removed. */
  're:setsChanged': undefined
  /** The chats the pool owns changed. */
  're:poolChats': string[]
  /** The chat being watched (re:watch), as it is now. */
  're:chatLive': Conversation
  /** The pool saved a chat: its list entry. */
  'conversations:saved': ConversationSummary
}

export type InvokeChannel = keyof IpcInvoke
export type EventChannel = keyof IpcEvents

export interface RulzApi {
  invoke<K extends InvokeChannel>(
    channel: K,
    ...args: Parameters<IpcInvoke[K]>
  ): Promise<Awaited<ReturnType<IpcInvoke[K]>>>
  on<K extends EventChannel>(channel: K, listener: (payload: IpcEvents[K]) => void): () => void
  /** Absolute path of a file dropped or picked in the renderer. */
  pathForFile(file: File): string
}
