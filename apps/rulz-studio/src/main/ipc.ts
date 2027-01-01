// Every StudioApi call as an ipcMain handler on 'studio:<group>.<name>'. Arguments come from the renderer, so each is
// checked here (types, ranges, ids) before it reaches a module; a path is never taken from the renderer.
import { DATASET_MAX, type DatasetsApi } from '@shared/datasetExport'
import type { WindowItem, WindowPage } from '@shared/ipc'
import type { BatchRequest, HandoffTargets, Job, LibraryItem, LoraInfo, ServerConfig, StudioSettings, TestStatus } from '@shared/types'
import type { Handoff, InputStore, Library, LoraCatalog, RecipeService, Scheduler, TestService } from './contracts'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import { extendProblem, isVideoFile, isVideoTask } from '@shared/video'
import { isAllowedExternal } from './trust'
import type { LikenessGate } from './likeness/service'
import type { ModelService } from './models'
import type { ModelsCheckApi } from '@shared/modelsCheck'
import type { PromptHelper } from './promptHelper'
import { isRentalServerId } from './rental/contract'
import type { ServerRegistry } from './servers'
import type { SettingsStore } from './settings'
import {
  expectedRender,
  id,
  inputKind,
  parseDatasetOptions,
  parseDatasetRequest,
  int,
  isRecord,
  modelFile,
  modelFolder,
  parseBatchRequest,
  parseGpu,
  parseLibraryQuery,
  parsePromptBatch,
  parsePromptHelperRequest,
  parsePromptHelperSettings,
  parsePromptSet,
  parseRetryRequest,
  parseTestSpec,
  pngBytes,
  scoresAt,
  serverId,
  stringList,
  text
} from './validate'

export type Handler = (...args: unknown[]) => unknown

export interface IpcDeps {
  servers: ServerRegistry
  scheduler: Scheduler
  recipes: RecipeService
  models: ModelService
  loras: LoraCatalog
  library: Library
  tests: TestService
  /** Likeness scores of a test: the person is checked before a test is queued, and the record attached after. Optional
   *  so older fakes may leave it out; a call that names a person then fails. */
  likeness?: LikenessGate
  handoff: Handoff
  /** M3: the input store (edit pictures and masks). */
  inputs: InputStore & { libraryChanged?: () => void }
  /** The library folder is another one now; the old folder is given. */
  libraryMoved?: (from: string) => void
  settings: SettingsStore
  /** The Models check. Optional so older fakes may leave it out; its calls then fail in plain words. */
  modelsCheck?: ModelsCheckApi
  /** Export for training. Optional so older fakes may leave it out. */
  datasets?: DatasetsApi
  /** M5: the prompt helper client (LLM Suite). */
  promptHelper: PromptHelper
  version: string
  /** Opens a folder dialog; null when cancelled. */
  chooseDirectory: () => Promise<string | null>
  /** Opens a picture file dialog (PNG or JPEG, one file); null when cancelled. */
  chooseInputFile: () => Promise<string | null>
  openExternal: (url: string) => Promise<void>
  /** Addresses of the configured servers (their pages may be opened). */
  serverUrls: () => string[]
  revealFile: (path: string) => void
  /** Called after the servers list changed, so the scheduler picks the change up. */
  serversChanged: () => void
}

function allowedUrl(v: unknown, serverUrls: string[]): string {
  const s = text(v, 'The address', 2000)
  if (!isAllowedExternal(s, serverUrls)) throw new Error('Only the pages of your ComfyUI servers, vast.ai, Hugging Face and the RulZ GitHub pages can be opened.')
  return s
}

function idList(v: unknown, what: string, max: number): string[] {
  if (!Array.isArray(v) || v.length === 0 || v.length > max) throw new Error(`${what} must be a list of 1 to ${max} items.`)
  return v.map((x) => id(x, 'A picture id'))
}

function parseSettingsPatch(v: unknown): Partial<StudioSettings> {
  if (!isRecord(v)) throw new Error('The settings change is missing.')
  const out: Partial<StudioSettings> = {}
  // clientId, libraryDir and the server lists are changed only by their own calls.
  for (const k of Object.keys(v)) {
    if (!['theme', 'ramMarginGiB', 'defaultGpu', 'last', 'disabledServerIds', 'promptHelper'].includes(k)) {
      throw new Error(`The setting "${k}" cannot be changed this way.`)
    }
  }
  if (v.theme !== undefined) {
    if (v.theme !== 'dark' && v.theme !== 'light') throw new Error('The theme must be dark or light.')
    out.theme = v.theme
  }
  if (v.ramMarginGiB !== undefined) out.ramMarginGiB = int(v.ramMarginGiB, 'The RAM margin', 0, 512)
  if (v.defaultGpu !== undefined) out.defaultGpu = parseGpu(v.defaultGpu)
  if (v.promptHelper !== undefined) out.promptHelper = parsePromptHelperSettings(v.promptHelper)
  if (v.disabledServerIds !== undefined) out.disabledServerIds = v.disabledServerIds === null ? [] : stringList(v.disabledServerIds, 'The list', 200, 400)
  if (v.last !== undefined && v.last !== null) {
    if (!isRecord(v.last)) throw new Error('The last settings are not valid.')
    const req: BatchRequest = parseBatchRequest({ ...v.last, gpu: v.last.gpu ?? 'both' })
    out.last = { recipeId: req.settings.recipeId, settings: req.settings, count: req.count, seedMode: req.seedMode, gpu: req.gpu }
  }
  return out
}

function needCheck(d: IpcDeps): ModelsCheckApi {
  if (!d.modelsCheck) throw new Error('The Models check is not available.')
  return d.modelsCheck
}

function needDatasets(d: IpcDeps): DatasetsApi {
  if (!d.datasets) throw new Error('The dataset export is not available.')
  return d.datasets
}

/** The item without what the window never reads (see WindowItem). */
export function forWindow({ apiPrompt: _graph, ...item }: LibraryItem): WindowItem {
  return item
}

export function createHandlers(d: IpcDeps): Record<string, Handler> {
  const needItem = (itemId: string): LibraryItem => {
    const item = d.library.get(itemId)
    if (!item) throw new Error('That picture is not in the library.')
    return item
  }
  const serversDone = (list: ServerConfig[]): ServerConfig[] => {
    d.serversChanged()
    return list
  }

  /** Checked before anything is queued. */
  const scorePerson = (v: unknown): string | undefined => {
    if (v === undefined || v === null) return undefined
    const personId = id(v, 'The person id')
    if (!d.likeness?.hasPerson(personId)) throw new Error('That person is not in the list. Add them under People first.')
    return personId
  }
  const scored = async (made: Promise<TestStatus>, personId: string | undefined): Promise<TestStatus> => {
    const status = await made
    if (personId === undefined || !d.likeness?.attach(status.run.id, personId)) return status
    // the scoring holds the grid back: the answer must not say that a test of finished pictures needs one now
    return d.tests.list().find((t) => t.run.id === status.run.id) ?? status
  }

  return {
    'servers.list': () => d.servers.list(),
    'servers.status': () => d.scheduler.status(),
    'servers.refresh': () => d.scheduler.refresh(),
    'servers.addManual': (name, url) => serversDone(d.servers.addManual(text(name, 'The server name', 80), text(url, 'The address', 300))),
    'servers.removeManual': (sid) => serversDone(d.servers.removeManual(serverId(sid))),
    'servers.setEnabled': (sid, enabled) => {
      if (typeof enabled !== 'boolean') throw new Error('Enabled must be true or false.')
      return serversDone(d.servers.setEnabled(serverId(sid), enabled))
    },
    'servers.setComfyFolder': async (sid, folder) => {
      if (folder !== null && typeof folder !== 'string') throw new Error('The folder must be text.')
      const r = await d.servers.setComfyFolder(serverId(sid), folder)
      if (r.saved) {
        d.models.forgetLoras() // sizes and headers were read from the old place
        d.serversChanged()
      }
      return r
    },
    'modelsCheck.run': () => needCheck(d).run(),
    'modelsCheck.openFolder': (sid) => needCheck(d).openFolder(serverId(sid)),
    'servers.openPage': async (sid) => {
      const c = d.servers.config(serverId(sid))
      if (!c) throw new Error('That server is not in the list.')
      await d.openExternal(c.url)
    },

    'recipes.list': () =>
      d.recipes.list().map((r) => ({
        id: r.id,
        version: r.version,
        family: r.family,
        label: r.label,
        task: r.task,
        ...(r.promptStyle ? { promptStyle: r.promptStyle } : {}),
        params: r.params,
        modelSlots: r.modelSlots,
        variants: r.variants,
        sizes: r.sizes
      })),
    'recipes.check': (recipeId, variantId, models) => {
      const m: Record<string, string> = {}
      if (!isRecord(models)) throw new Error('The model choices are not valid.')
      for (const [slot, file] of Object.entries(models)) m[text(slot, 'A model slot', 60)] = modelFile(file)
      return d.models.check(text(recipeId, 'The recipe id', 100), text(variantId, 'The variant id', 100), m)
    },

    'models.list': (folder, sid) => d.models.list(modelFolder(folder), sid === undefined ? undefined : serverId(sid)),
    'models.loras': (sid) => d.models.loras(sid === undefined ? undefined : serverId(sid)),
    'models.rescan': () => d.models.rescan(),
    'models.setTriggers': async (file, words): Promise<LoraInfo> => {
      const info = await d.loras.setTriggers(modelFile(file, 'The LoRA file'), stringList(words, 'The trigger words', 50, 80))
      d.models.forgetLoras()
      return info
    },

    'queue.submit': (req) => d.scheduler.submit(parseBatchRequest(req)),
    'queue.submitList': (req) => d.scheduler.submitJobs(parsePromptBatch(req)),
    'queue.list': (): Job[] => d.scheduler.list(),
    'queue.cancel': (jobId) => d.scheduler.cancel(id(jobId, 'The job id')),
    'queue.cancelBatch': (batchId) => d.scheduler.cancelBatch(id(batchId, 'The batch id')),
    'queue.cancelAll': () => d.scheduler.cancelAll(),
    'queue.retry': (req) => d.scheduler.retry(parseRetryRequest(req)),
    'queue.freeMemory': (jobId) => d.scheduler.freeMemory(id(jobId, 'The job id')),
    'queue.clearFinished': () => d.scheduler.clearFinished(),

    'library.query': (q): WindowPage => {
      const page = d.library.query(parseLibraryQuery(q))
      return { ...page, items: page.items.map(forWindow) }
    },
    'library.get': (itemId): WindowItem | null => {
      const item = d.library.get(id(itemId, 'The picture id'))
      return item && forWindow(item)
    },
    'library.setRating': (itemId, rating): Promise<WindowItem> =>
      d.library.setRating(id(itemId, 'The picture id'), int(rating, 'The rating', 0, 5)).then(forWindow),
    'library.setTags': (itemId, tags): Promise<WindowItem> =>
      d.library.setTags(id(itemId, 'The picture id'), stringList(tags, 'The tags', 100, 100)).then(forWindow),
    'library.trash': (ids) => d.library.trash(idList(ids, 'The pictures', 1000)),
    'library.reveal': (itemId) => {
      const p = d.library.filePath(id(itemId, 'The picture id'))
      if (!p) throw new Error('That picture is not in the library.')
      d.revealFile(p)
    },
    'library.tags': () => d.library.tags(),
    'library.rebuildIndex': () => d.library.rebuild(),

    'datasets.preview': (ids, options) => needDatasets(d).preview(idList(ids, 'The pictures', DATASET_MAX), parseDatasetOptions(options)),
    'datasets.chooseFolder': () => needDatasets(d).chooseFolder(),
    'datasets.run': (req) => needDatasets(d).run(parseDatasetRequest(req)),
    'datasets.openFolder': () => needDatasets(d).openFolder(),

    'inputs.fromItem': (itemId) => {
      const p = d.library.filePath(id(itemId, 'The picture id'))
      if (!p) throw new Error('That picture is not in the library.')
      if (isVideoFile(p)) throw new Error('A video cannot be used as a picture. Pick a picture.')
      return d.inputs.addFile(p, 'image')
    },
    // Only a clip Studio's own video recipes made can be extended: the model, the sound and the sizes are theirs.
    'inputs.clipFromItem': async (itemId) => {
      const item = d.library.get(id(itemId, 'The picture id'))
      if (!item) throw new Error('That clip is not in the library.')
      if (item.kind !== 'video') throw new Error('Only a clip can be extended.')
      if (item.upscaled) throw new Error('An upscaled clip cannot be extended. Extend its original, then upscale the longer clip.')
      if (item.settings.recipeId === WORKFLOW_RECIPE_ID || !isVideoTask(d.recipes.get(item.settings.recipeId)?.task)) {
        throw new Error("Only a clip made with RulZ Render's own MiniMax H3 video settings can be extended, not one made with a workflow or another model.")
      }
      const frames = item.video?.frames
      if (!frames) throw new Error('The length of this clip is not known, so it cannot be extended.')
      const problem = extendProblem(frames)
      if (problem) throw new Error(problem)
      const p = d.library.filePath(item.id)
      if (!p) throw new Error('That clip is not in the library.')
      const info = await d.inputs.addClip(p, item.clip?.joins ?? [])
      // the file's own length counts: the library's figure may be off
      const fileProblem = extendProblem(info.frames)
      if (fileProblem) throw new Error(fileProblem)
      return info
    },
    'inputs.clipInfo': (ref) => d.inputs.clipInfo(text(ref, 'The clip reference', 100)),
    'inputs.add': (png, kind) => d.inputs.add(pngBytes(png), inputKind(kind)),
    'inputs.pickFile': async () => {
      const file = await d.chooseInputFile()
      return file ? d.inputs.addFile(file, 'image') : null
    },
    'inputs.info': (ref) => d.inputs.info(text(ref, 'The input reference', 100)),

    'handoff.targets': (): HandoffTargets => d.handoff.targets(),
    'handoff.imageTournament': (ids) => d.handoff.imageTournament(idList(ids, 'The pictures', 500)),
    'handoff.tournamentFolder': () => d.handoff.tournamentFolder(),
    'handoff.openTournamentFolder': () => d.handoff.openTournamentFolder(),
    'handoff.imageGrid': (ids) => d.handoff.imageGrid(idList(ids, 'The pictures', 500)),
    'handoff.openInComfy': async (itemId) => {
      const item = needItem(id(itemId, 'The picture id'))
      const own = d.servers.config(item.server.id)
      // a rental only for its own pictures: its page is slow, and it bills by the hour
      const fallback = d.scheduler.status().find((s) => s.online && !isRentalServerId(s.id))
      const url = own?.url ?? d.servers.config(fallback?.id ?? '')?.url ?? (isRentalServerId(item.server.id) ? undefined : item.server.url)
      // the address of a rental that is gone was a port on this PC, which may be another program's by now
      if (!url) throw new Error('This picture was made on a rental that is gone. Start one of your own ComfyUI servers to open it there.')
      await d.handoff.openInComfy(item, url)
    },

    'tests.run': (spec, scorePersonId) => {
      const parsed = parseTestSpec(spec)
      const personId = scorePerson(scorePersonId)
      return scored(d.tests.run(parsed), personId)
    },
    'tests.preview': (spec) => d.tests.preview(parseTestSpec(spec)),
    'tests.previewExtend': (testId, spec) => d.tests.previewExtend(id(testId, 'The test id'), parseTestSpec(spec)),
    'tests.extend': (testId, spec, expectRender, scorePersonId) => {
      const tid = id(testId, 'The test id')
      const parsed = parseTestSpec(spec)
      const expected = expectedRender(expectRender)
      const personId = scorePerson(scorePersonId)
      return scored(d.tests.extend(tid, parsed, expected), personId)
    },
    'tests.list': () => d.tests.list(),
    'tests.saveGrid': (testId, png, scoresAtTime) => {
      const tid = id(testId, 'The test id')
      const at = scoresAt(scoresAtTime)
      return d.tests.saveGrid(tid, pngBytes(png)).then((itemId) => {
        if (at !== undefined) d.likeness?.gridSaved(tid, at)
        return itemId
      })
    },
    'tests.cancel': (testId) => d.tests.cancel(id(testId, 'The test id')),
    'tests.remove': (testId) => d.tests.remove(id(testId, 'The test id')),
    'tests.checkpointGroups': (sid) => d.tests.checkpointGroups(sid === undefined ? undefined : serverId(sid)),

    'promptSets.list': () => d.tests.promptSets(),
    'promptSets.save': (set) => d.tests.savePromptSet(parsePromptSet(set)),
    'promptSets.remove': (setId) => d.tests.removePromptSet(id(setId, 'The prompt set id')),

    'promptHelper.status': () => d.promptHelper.status(),
    'promptHelper.run': (req) => d.promptHelper.run(parsePromptHelperRequest(req)),
    'promptHelper.cancel': (requestId) => d.promptHelper.cancel(text(requestId, 'The request id', 60)),

    'settings.get': () => d.settings.get(),
    'settings.set': (patch) => {
      const next = d.settings.set(parseSettingsPatch(patch))
      d.serversChanged()
      return next
    },
    'settings.chooseLibraryDir': async () => {
      const dir = await d.chooseDirectory()
      if (!dir) return d.settings.get()
      const before = d.settings.get().libraryDir
      const next = d.settings.set({ libraryDir: text(dir, 'The folder', 1000) })
      d.inputs.libraryChanged?.() // starts copying the stored edit pictures to the new folder now
      try {
        await d.library.rebuild() // the index follows the folder
        d.libraryMoved?.(before)
      } catch (e) {
        d.settings.set({ libraryDir: before })
        d.inputs.libraryChanged?.()
        await d.library.rebuild().catch(() => undefined)
        throw new Error(`The folder could not be read, so the old one is kept: ${e instanceof Error ? e.message : String(e)}`)
      }
      return next
    },

    'app.version': () => d.version,
    'app.openExternal': (url) => d.openExternal(allowedUrl(url, d.serverUrls()))
  }
}

/** Minimal slice of Electron's ipcMain, so tests can pass a fake. */
export interface IpcMainLike {
  handle(channel: string, listener: (event: unknown, ...args: unknown[]) => unknown): void
}

/** `trusted(event)` must be true (the call comes from the main window's own page), else the call is refused. */
export function registerIpc(ipcMain: IpcMainLike, handlers: Record<string, Handler>, trusted: (event: unknown) => boolean): void {
  for (const [name, fn] of Object.entries(handlers)) {
    ipcMain.handle(`studio:${name}`, (event, ...args) => {
      if (!trusted(event)) throw new Error('This call did not come from the app window.')
      return fn(...args)
    })
  }
}
