import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { app, BrowserWindow, dialog, ipcMain, nativeTheme, powerMonitor, powerSaveBlocker, safeStorage, shell } from 'electron'
import type { CombineJob } from '@shared/combine'
import type { DiffJob } from '@shared/diffmap'
import type { ExtractJob } from '@shared/extract'
import type { GridJob, GridTwoGpuState } from '@shared/grid'
import type { ScoreJobState } from '@shared/scores'
import type { HistoryEntry } from '@shared/history'
import { PHOTO_EXTENSIONS, type LikenessJobState } from '@shared/likeness'
import type { LoraBlockTableProgress, LoraMergeJob, LoraRankTableProgress } from '@shared/loraMerge'
import type { MergeJob } from '@shared/merge'
import { QUANT_KEY_NAMES, type QuantJob, type QuantKeyName, type QuantKeysStatus, type QuantLogEvent, type QuantMeasureJob, type QuantRentals, type QuantVerifyJob } from '@shared/quant'
import type { ConnectionStatus, OwnServerSettings, PreflightReport, ServerState, Theme } from '@shared/types'
import { ComfyClient, probeServer } from './comfy/client'
import { CombineService } from './combine/service'
import combineWorkerPath from './combine/worker?modulePath'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { ObjectInfoCache } from './comfy/objectInfoCache'
import { normalizeServerUrl, parseCapabilities } from './comfy/parse'
import { clearDeadJobs } from './deadJobs'
import { DiffService } from './diffmap/service'
import { DiffStore } from './diffmap/store'
import { ExtractService } from './extract/service'
import { finalNoter } from './finalNote'
import { detectFreshInstall } from './freshInstall'
import { ownFoldersOf } from './grid/inputs'
import { keepAwake } from './keepAwake'
import { BlindStore } from './grid/blindStore'
import { LikenessService } from './likeness/service'
import { GridService } from './grid/service'
import { ScoreService } from './grid/scores'
import { HistoryStore } from './history/store'
import { broadcast, handle } from './ipc'
import { KeyStore } from './keys'
import { LoraMergeService } from './loras/service'
import { LpipsService, lpipsDirOf } from './lpips/lpips'
import loraWorkerPath from './loras/worker?modulePath'
import { listComputeCaps, listGpus } from './server/gpus'
import { MergeRunner } from './merge/runner'
import { QuantReportStore } from './quant/reports'
import { addFavorite, addIgnored, readMachines, removeFavorite, removeIgnored } from './quant/ignoredMachines'
import { QuantService } from './quant/service'
import { AppSshKeys } from './quant/sshKey'
import { UnloadSaves } from './quant/unloadSave'
import { quitGuard } from './quit'
import { OwnServer, type OwnServerDeps } from './server/ownServer'
import { SecondServer } from './server/secondServer'
import { buildAdapters } from './queue/adapters'
import { heavyBusyWhat } from './queue/busy-what'
import { freeOwnServerIfIdle } from './queue/free'
import { QueueService, type QueueHost } from './queue/service'
import { QueueStore } from './queue/store'
import { baseDirOf, pythonOf } from './server/launch'
import { isUsableFolderPath, runPreflight } from './server/preflight'
import { SettingsStore } from './settings'
import { TestSetService } from './testSets/service'
import { pythonEnv } from './win/env'
import { killProcessTree, sendCtrlC, startHostedProcess } from './win/processHost'
import { queryProcess } from './win/processInfo'

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

const isPrimaryInstance = app.requestSingleInstanceLock(backgroundLockData())
if (!isPrimaryInstance) app.quit()
/** Looked at now, before anything is written to the data folder (see freshInstall.ts). */
const freshInstall = isPrimaryInstance && detectFreshInstall(app.getPath('userData'))

let mainWindow: BrowserWindow | null = null

/** Keeps Windows from going to sleep by itself while a rental run, a sweep, the queue, scoring or likeness is going. */
const awake = keepAwake(
  () => powerSaveBlocker.start('prevent-app-suspension'),
  (id) => powerSaveBlocker.stop(id)
)
/** The engine folder (helpers and the quantizer), unpacked next to app.asar in a build. */
const engineDir = (): string => (app.isPackaged ? join(process.resourcesPath, 'engine') : join(app.getAppPath(), 'engine'))
/** winhost.py and ctrlc.py (engine/win). */
const helpersDir = (): string => join(engineDir(), 'win')
let settings!: SettingsStore
let ownServer!: OwnServer
/** The server on the other card, which only a sweep on two cards starts and stops. */
let secondServer!: SecondServer
let mergeRunner!: MergeRunner
let loraMerge!: LoraMergeService
let extract!: ExtractService
let combine!: CombineService
let diff!: DiffService
let quant!: QuantService
let grids!: GridService
let scores!: ScoreService
let blind!: BlindStore
let likeness!: LikenessService
let lpips!: LpipsService
let history!: HistoryStore
/** The job queue (queue.json): runs the jobs added with "Add to queue" one after another, through the services above. */
let queue!: QueueService
/** Cloud keys, encrypted with Electron safeStorage in <userData>/keys.json. Values never leave the main process. */
let keyStore!: KeyStore
/** The Sweep page's saved test sets (<userData>/test-sets.json). */
let testSets!: TestSetService
/** history.json writes still in progress (awaited before the app quits). */
const pendingHistoryWrites = new Set<Promise<void>>()
/** Mix saves handed over while a window unloaded (awaited before the app quits); a failed one is shown in a dialog. */
const unloadSaves = new UnloadSaves({
  save: (reportId, mixes) => quant.saveMixes(reportId, mixes),
  fail: (message) => dialog.showErrorBox('Quantization mixes not saved', message)
})
/** Servers the app did not start whose queue the user agreed to share, this session only. */
const acceptedSharedQueues = new Set<string>()
/** The server's node lists, shared by the pages' capabilities, the merges and the sweeps. */
const objectInfoCache = new ObjectInfoCache()

function windowBackground(theme: Theme): string {
  return theme === 'dark' ? '#050505' : '#ffffff'
}

function applyTheme(theme: Theme): void {
  // The native title bar follows the app's theme, not the system's.
  nativeTheme.themeSource = theme
  mainWindow?.setBackgroundColor(windowBackground(theme))
}

/** The URL jobs go to right now, or null when the own server is chosen but not running. */
function currentUrl(): { url: string | null; own: boolean } {
  const c = settings.get().connection
  if (c.mode === 'own') return { url: ownServer.state().status === 'running' ? ownServer.state().url : null, own: true }
  return { url: normalizeServerUrl(c.url), own: false }
}

async function connectionStatus(): Promise<ConnectionStatus> {
  let target: { url: string | null; own: boolean }
  try {
    target = currentUrl()
  } catch (e) {
    return emptyStatus(null, false, (e as Error).message)
  }
  if (!target.url) {
    return emptyStatus(null, true, 'The own server is not running. Start it on the Server page.')
  }
  try {
    const stats = await new ComfyClient(target.url, { timeoutMs: 5000 }).systemStats()
    return {
      url: target.url,
      reachable: true,
      own: target.own,
      version: stats.version,
      devices: stats.devices,
      sharedQueueAccepted: target.own || acceptedSharedQueues.has(target.url),
      error: null
    }
  } catch (e) {
    return emptyStatus(target.url, target.own, (e as Error).message)
  }
}

function emptyStatus(url: string | null, own: boolean, error: string): ConnectionStatus {
  return { url, reachable: false, own, version: null, devices: [], sharedQueueAccepted: false, error }
}

let statusGeneration = 0

/** Each refresh gets a number; only the newest finished refresh is stored and broadcast. */
async function refreshStatus(): Promise<ConnectionStatus> {
  const generation = ++statusGeneration
  const status = await connectionStatus()
  if (generation !== statusGeneration) return status
  broadcast('comfy:status', status)
  return status
}

async function preflight(snapshot: OwnServerSettings = settings.get().ownServer): Promise<PreflightReport> {
  // Not waited for here: the search for other servers goes on while nvidia-smi answers.
  const gpus = listGpus()
  const st = ownServer.state()
  return runPreflight({
    settings: snapshot,
    listGpus: () => gpus,
    probe: (url) => probeServer(url, gpus, { timeoutMs: 1000 }),
    ownRunning: st.status !== 'stopped' && st.status !== 'error',
    ownPort: st.port,
    reservedPorts: secondServer.reservedPorts()
  })
}

async function startOwnServer(confirmed: string[]): Promise<ServerState> {
  // The ticket is taken before the checks: a Stop or quit while they run cancels this start.
  const ticket = ownServer.beginStart()
  const checked = settings.get().ownServer
  const report = await preflight(checked)
  const blocks = report.issues.filter((i) => i.level === 'block')
  if (blocks.length) throw new Error(blocks.map((i) => i.message).join(' '))
  const unconfirmed = report.issues.filter((i) => i.level === 'confirm' && !confirmed.includes(i.code))
  if (unconfirmed.length) throw new Error(`Confirm first: ${unconfirmed.map((i) => i.message).join(' ')}`)
  if (report.port === null) throw new Error('No free port was found for the server.')
  return ownServer.start(report.port, ticket, checked)
}

async function setKey(name: QuantKeyName, value: string): Promise<QuantKeysStatus> {
  if (!QUANT_KEY_NAMES.includes(name)) throw new Error('Unknown key name.')
  if (typeof value !== 'string') throw new Error('The key must be text.')
  keyStore.set(name, value.trim())
  return quant.keysStatus()
}

/** Reads VAST_API_KEY / HF_TOKEN / CIVITAI_TOKEN lines from a .env file (a dialog when no path is given; null when
 *  it is cancelled). The file's text is never logged or returned. */
async function importEnvKeys(path?: string): Promise<QuantKeysStatus | null> {
  let file = path
  if (file === undefined || file === null || file === '') {
    const opts = { title: 'Choose a .env file with the keys', properties: ['openFile' as const, 'showHiddenFiles' as const] }
    const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
    if (r.canceled || r.filePaths.length === 0) return null
    file = r.filePaths[0]
  }
  if (typeof file !== 'string') throw new Error('Choose a .env file.')
  let size: number
  try {
    const st = await stat(file)
    if (!st.isFile()) throw new Error('not a file')
    size = st.size
  } catch {
    throw new Error('That file could not be read.')
  }
  if (size > 64 * 1024) throw new Error('That file is larger than 64 KB, so it is not read as a .env file.')
  const text = await readFile(file, 'utf8')
  const { found } = keyStore.importEnv(text.charCodeAt(0) === 0xfeff ? text.slice(1) : text)
  if (!found.length) throw new Error('No VAST_API_KEY, HF_TOKEN or CIVITAI_TOKEN line with a value was found in that file.')
  return quant.keysStatus()
}

/** Only the server this app started, and only when nothing is queued or running on it. Never any other server. */
function freeIdleOwnServer(): Promise<boolean> {
  return freeOwnServerIfIdle(
    () => ownServer.state(),
    (url) => new ComfyClient(url, { timeoutMs: 10_000 })
  )
}

/** What the queue needs from the app: what is busy, where jobs would go now, and /free for the own idle server. */
function queueHost(): QueueHost {
  return {
    busyWhat: () => heavyBusyWhat({ merge: mergeRunner, lora: loraMerge, extract, combine, diff, quant, grids, scores, likeness }),
    target: async () => {
      const c = await connectionStatus()
      if (!c.url || !c.reachable) return { ok: false, reason: c.error ?? 'No ComfyUI server is reachable. Start the own server or check the connection.' }
      if (!c.own && !c.sharedQueueAccepted) {
        return { ok: false, reason: 'This server was not started by the app. Accept its shared queue first (Server page).' }
      }
      return { ok: true, target: c.own ? { mode: 'own' } : { mode: 'url', url: c.url } }
    },
    place: () => {
      const c = settings.get().connection
      if (c.mode === 'own') return { mode: 'own' }
      try {
        return { mode: 'url', url: normalizeServerUrl(c.url) }
      } catch {
        return null
      }
    },
    wsl: () => {
      const o = settings.get().ownServer
      return { distro: o.distro, comfyDir: o.comfyDir, modelsDir: o.modelsDir }
    },
    freeOwnServer: async () => {
      await freeIdleOwnServer()
    }
  }
}

function registerIpc(): void {
  handle('app:version', () => app.getVersion())
  handle('settings:get', () => settings.get())
  handle('settings:set', async (patch) => {
    const before = settings.get()
    const next = await settings.set(patch)
    if (next.theme !== before.theme) applyTheme(next.theme)
    if (JSON.stringify(next.connection) !== JSON.stringify(before.connection)) void refreshStatus()
    return next
  })
  handle('gpu:list', () => listGpus())
  handle('server:preflight', () => preflight())
  handle('server:start', (confirmed) => startOwnServer(confirmed))
  handle('server:stop', () => ownServer.stop())
  handle('server:state', () => ownServer.state())
  handle('server:log', () => ownServer.logTail())
  handle('comfy:status', () => refreshStatus())
  handle('comfy:acceptSharedQueue', async (url) => {
    acceptedSharedQueues.add(normalizeServerUrl(url))
    return refreshStatus()
  })
  handle('comfy:capabilities', async () => {
    const { url } = currentUrl()
    if (!url) throw new Error('No ComfyUI server is connected.')
    // Always asked anew; the answer then also serves the merge check and a sweep.
    return parseCapabilities(await objectInfoCache.get(url, new ComfyClient(url), true))
  })
  handle('merge:inspect', (req) => mergeRunner.inspect(req))
  handle('merge:start', (recipe) => mergeRunner.start(recipe))
  handle('merge:cancel', (id) => mergeRunner.cancel(id))
  handle('merge:jobs', () => mergeRunner.jobs())
  handle('merge:moveToModels', (id) => mergeRunner.moveToModels(id))
  handle('loraMerge:inspect', (req) => loraMerge.inspect(req))
  handle('loraMerge:start', (recipe) => loraMerge.start(recipe))
  handle('loraMerge:cancel', (id) => loraMerge.cancel(id))
  handle('loraMerge:jobs', () => loraMerge.jobs())
  handle('loraMerge:rankTable', (req) => loraMerge.rankTable(req))
  handle('loraMerge:rankTableCancel', () => loraMerge.cancelRankTable())
  handle('loraMerge:blockTable', (req) => loraMerge.blockTable(req))
  handle('loraMerge:blockTableCancel', () => loraMerge.cancelBlockTable())
  handle('loraMerge:list', () => loraMerge.list())
  handle('extract:models', (kind) => extract.models(kind))
  handle('extract:inspect', (req) => extract.inspect(req))
  handle('extract:start', (recipe) => extract.start(recipe))
  handle('extract:cancel', (id) => extract.cancel(id))
  handle('extract:jobs', () => extract.jobs())
  handle('combine:inspect', (req) => combine.inspect(req))
  handle('combine:start', (recipe) => combine.start(recipe))
  handle('combine:cancel', (id) => combine.cancel(id))
  handle('combine:jobs', () => combine.jobs())
  handle('diff:inspect', (req) => diff.inspect(req))
  handle('diff:start', (recipe) => diff.start(recipe))
  handle('diff:cancel', (id) => diff.cancel(id))
  handle('diff:state', () => diff.state())
  handle('quant:probe', (fresh) => quant.probe(fresh === true))
  handle('quant:listModels', () => quant.list())
  handle('quant:inspect', (name) => quant.inspect(name))
  handle('quant:start', (recipe) => quant.start(recipe))
  handle('quant:cancel', (id) => quant.cancel(id))
  handle('quant:jobs', () => quant.jobs())
  handle('quant:log', (id) => quant.log(id))
  handle('quant:loadWorkflow', (path) => quant.loadWorkflow(path))
  handle('quant:checkMeasure', (req, fresh) => quant.checkMeasure(req, fresh === true))
  handle('quant:startMeasure', (req) => quant.startMeasure(req))
  handle('quant:cancelMeasure', (id) => quant.cancelMeasure(id))
  handle('quant:measureJobs', () => quant.measureJobs())
  handle('quant:deleteCaptures', (id) => quant.deleteCaptures(id))
  handle('quant:reports', () => quant.reports())
  handle('quant:report', (id) => quant.report(id))
  handle('quant:importReport', (path) => quant.importReport(path))
  handle('quant:setReportSource', (id, source) => quant.setReportSource(id, source))
  // Tracked so the quit waits for a save still being written when the last window closes.
  handle('quant:saveMixes', (id, mixes) =>
    unloadSaves.track(quant.saveMixes(id, mixes), () => BrowserWindow.getAllWindows().every((w) => w.isDestroyed()))
  )
  // Unsaved mix edits at unload (close or reload): answered at once, written in the background and waited for on quit. The
  // write goes through the report store's queue, after any save the renderer sent before. quant.dispose() does not stop
  // saveMixes (it is not guarded by `disposed`), so a hand-over during quit still lands.
  ipcMain.on('quant:saveMixesOnUnload', (event, reportId, mixes) => unloadSaves.handle(event, reportId, mixes))
  handle('quant:deleteReport', (id) => quant.deleteReport(id))
  handle('quant:exportRecipe', (reportId, mixId) => quant.exportRecipe(reportId, mixId))
  handle('quant:buildMix', (req) => quant.buildMix(req))
  handle('quant:verifiableFiles', () => quant.verifiableFiles())
  handle('quant:checkVerify', (req) => quant.checkVerify(req))
  handle('quant:startVerify', (req) => quant.startVerify(req))
  handle('quant:cancelVerify', (id) => quant.cancelVerify(id))
  handle('quant:verifications', () => quant.verifications())
  handle('quant:verifyImage', (id, file) => quant.verifyImage(id, file))
  handle('quant:deleteVerifyFiles', (id) => quant.deleteVerifyFiles(id))
  handle('quant:deleteVerification', (id) => quant.deleteVerification(id))
  handle('quant:lpipsStatus', () => quant.lpipsStatus())
  handle('quant:installLpips', () => quant.installLpips())
  handle('quant:vastDryRun', (req) => quant.vastDryRun(req))
  handle('quant:checkRental', (id) => quant.checkRental(id))
  handle('quant:rentals', () => quant.rentals())
  handle('quant:checkRentals', () => quant.checkRentals())
  handle('quant:destroyRental', (rentalId, instanceId) => quant.destroyRental(rentalId, instanceId))
  handle('quant:dismissRental', (rentalId) => quant.dismissRental(rentalId))
  handle('machines:list', () => readMachines())
  handle('machines:ignore', (id, note, gpu) => addIgnored({ machineId: id, note, gpu }))
  handle('machines:unignore', (id) => removeIgnored(id))
  handle('machines:favorite', (id, note, gpu, dph) => addFavorite({ machineId: id, note, gpu, dph }))
  handle('machines:unfavorite', (id) => removeFavorite(id))
  handle('keys:status', () => quant.keysStatus())
  handle('keys:set', (name, value) => setKey(name, value))
  handle('keys:importEnv', (path) => importEnvKeys(path))
  handle('keys:createSshKey', () => quant.createSshKey())
  handle('keys:addSshKeyToVast', () => quant.addSshKeyToVast())
  handle('grid:loadTemplate', (path) => grids.loadTemplate(path))
  handle('grid:start', (req) => grids.start(req))
  handle('grid:cancel', (id) => grids.cancel(id))
  handle('grid:finishPlan', (id) => grids.finishPlan(id))
  handle('grid:finish', (id, confirmed) => grids.finishMissing(id, confirmed))
  handle('grid:zoom', (id, changes) => grids.zoom(id, changes))
  handle('grid:addPlan', (id, changes) => grids.addPlan(id, changes))
  handle('grid:addTo', (id, changes, confirmed) => grids.addTo(id, changes, confirmed))
  handle('grid:filesChanged', (id) => grids.filesChanged(id))
  handle('grid:checkTwoGpus', (req, secondIndex) => grids.checkTwoGpus(req, secondIndex))
  handle('grid:cancelStart', () => grids.cancelStart())
  handle('grid:twoGpuState', () => grids.twoGpuState())
  handle('server2:state', () => secondServer.state())
  handle('server2:log', () => secondServer.logTail())
  handle('grid:list', () => grids.list())
  handle('grid:image', (id, file) => grids.image(id, file))
  handle('grid:clip', (id, file) => grids.clip(id, file))
  handle('grid:saveImage', (dataUrl, name) => grids.saveImage(dataUrl, name))
  handle('grid:openFolder', (id) => grids.openFolder(id))
  handle('grid:delete', (id) => grids.delete(id))
  handle('grid:setFavourites', (id, cells) => grids.setFavourites(id, cells))
  handle('grid:listModelFiles', () => grids.listModelFiles())
  handle('grid:blind', (id) => blind.load(id))
  handle('grid:blindVote', (id, vote) => blind.vote(id, vote))
  handle('grid:blindUndo', (id, left, right) => blind.undo(id, left, right))
  handle('grid:blindClear', (id) => blind.clear(id))
  handle('grid:scores', (id) => scores.scores(id))
  handle('grid:scoreStart', (id, reference, rerender) => scores.start(id, reference, rerender))
  handle('grid:scoreCancel', (id) => scores.cancel(id))
  handle('grid:scoreState', () => scores.state())
  handle('likeness:status', () => likeness.status())
  handle('likeness:pickPhotos', () => likeness.pickPhotos())
  handle('likeness:view', (id) => likeness.view(id))
  handle('likeness:download', () => likeness.download())
  handle('likeness:start', (id) => likeness.start(id))
  handle('likeness:cancel', () => likeness.cancel())
  handle('likeness:state', () => likeness.jobState())
  handle('lpips:status', () => lpips.status())
  handle('lpips:install', () => lpips.install())
  handle('queue:get', () => queue.get())
  handle('queue:add', (req) => queue.add(req))
  handle('queue:start', () => queue.start())
  handle('queue:pause', () => queue.pause())
  handle('queue:cancelCurrent', () => queue.cancelCurrent())
  handle('queue:remove', (id) => queue.remove(id))
  handle('queue:move', (id, dir) => queue.move(id, dir))
  handle('queue:retry', (id) => queue.retry(id))
  handle('queue:clearFinished', () => queue.clearFinished())
  handle('queue:setStopOnFailure', (value) => queue.setStopOnFailure(value))
  handle('testSets:list', () => testSets.list())
  handle('testSets:open', (id) => testSets.open(id))
  handle('testSets:save', (name, content) => testSets.save(name, content))
  handle('testSets:update', (id, content) => testSets.update(id, content))
  handle('testSets:rename', (id, name) => testSets.rename(id, name))
  handle('testSets:delete', (id) => testSets.delete(id))
  handle('history:list', async () => {
    const entries: HistoryEntry[] = [...(await history.list())]
    for (const job of await grids.list()) if (job.status !== 'running') entries.push({ kind: 'grid', job })
    return entries.sort((a, b) => b.job.createdAt - a.job.createdAt)
  })
  handle('history:remove', async (kind, id) => {
    if (kind !== 'merge' && kind !== 'loraMerge' && kind !== 'extract' && kind !== 'combine' && kind !== 'quantize' && kind !== 'quantMeasure' && kind !== 'quantVerify') {
      throw new Error('Only merges, LoRA merges, extracted LoRAs, merges of fine-tunes, quantize runs, measurements and verifications can be removed here.')
    }
    if (typeof id !== 'string' || id === '') throw new Error('That entry is not known.')
    await history.remove(kind, id)
    broadcast('history:changed', null)
  })
}

function createWindow(): void {
  const theme = settings.get().theme
  const win = new BrowserWindow({
    width: 1360,
    height: 880,
    minWidth: 960,
    minHeight: 620,
    show: false,
    title: 'RulZ Model Merger',
    backgroundColor: windowBackground(theme),
    autoHideMenuBar: true,
    // Packaged builds take the icon from the .exe; dev runs need it explicitly.
    ...(app.isPackaged ? {} : { icon: join(__dirname, '../../build/icon.png') }),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })
  mainWindow = win
  win.setMenuBarVisibility(false)
  // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
  win.once('ready-to-show', () => (isBackgroundMode() ? win.minimize() : win.show()))
  win.on('closed', () => {
    if (mainWindow === win) mainWindow = null
  })
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) void shell.openExternal(url)
    return { action: 'deny' }
  })
  win.webContents.on('will-navigate', (e, url) => {
    if (!isDev || !url.startsWith(process.env.ELECTRON_RENDERER_URL!)) e.preventDefault()
  })
  win.webContents.on('before-input-event', (e, input) => {
    if (input.type !== 'keyDown') return
    if (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i')) {
      win.webContents.toggleDevTools()
      e.preventDefault()
    } else if (isDev && input.control && input.key.toLowerCase() === 'r') {
      win.webContents.reload()
      e.preventDefault()
    }
  })

  // The page applies this before its first paint; the saved settings take over once they load.
  const query: Record<string, string> = freshInstall ? { theme, fresh: '1' } : { theme }
  if (isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL}?${new URLSearchParams(query)}`)
  else void win.loadFile(join(__dirname, '../renderer/index.html'), { query })
}

async function main(): Promise<void> {
  await app.whenReady()
  settings = new SettingsStore(join(app.getPath('userData'), 'settings.json'), { userData: app.getPath('userData') })
  await settings.load()
  const migrated = settings.migratedBackup()
  if (migrated) console.log(`Settings from the WSL version were reset to Windows paths; the old file is kept as ${migrated}.`)
  const newerSettings = settings.newerVersionNotice()
  if (newerSettings) console.warn(newerSettings)
  applyTheme(settings.get().theme)

  /** What both servers of the app are built with; only their settings and folders differ. */
  const serverDeps = (own: () => OwnServerSettings): OwnServerDeps => ({
    settings: own,
    probe: async (url) => {
      try {
        const stats = await new ComfyClient(url, { timeoutMs: 1500 }).systemStats()
        return { argv: stats.argv, devices: stats.devices }
      } catch {
        return null
      }
    },
    // ComfyUI runs inside winhost's job object (ended with the app, also on a crash), with no memory limit.
    startProcess: (launch) =>
      startHostedProcess({
        python: launch.python,
        helpersDir: helpersDir(),
        target: [launch.python, ...launch.args],
        cwd: launch.cwd,
        env: launch.env
      }),
    queryProcess: (pid) => queryProcess(pid),
    sendCtrlC: (pid, created) => sendCtrlC(pythonOf(settings.get().ownServer), helpersDir(), pid, pythonEnv(), created),
    killTree: (pid) => killProcessTree(pid),
    beforeStart: (baseDir) => grids.removeOldClips(baseDir)
  })
  ownServer = new OwnServer(serverDeps(() => settings.get().ownServer))
  ownServer.on('state', (st: ServerState) => {
    broadcast('server:state', st)
    if (st.status === 'running' || st.status === 'stopped') {
      // A restarted server can have other nodes and models, so the cached /object_info is stale.
      mergeRunner.clearObjectInfoCache()
      grids.clearObjectInfoCache()
    }
    if (st.status === 'running' || st.status === 'stopped' || st.status === 'error') void refreshStatus()
  })
  ownServer.on('log', (text: string) => broadcast('server:log', { text }))
  secondServer = new SecondServer({
    first: ownServer,
    make: (own, inputDirectory) => new OwnServer({ ...serverDeps(own), inputDirectory }),
    listGpus: () => listGpus(),
    computeCaps: () => listComputeCaps(),
    probe: (url, gpus, timeoutMs) => probeServer(url, gpus, { timeoutMs }),
    gpuHeldByApp: (index) => (quant.gpuInUse() === index ? 'A Quantize measurement or verification' : null)
  })
  secondServer.on('state', (st: ServerState) => broadcast('server2:state', st))
  secondServer.on('log', (text: string) => broadcast('server2:log', { text }))
  // One left behind by an earlier session (its job object ends it even after a crash, so this is only a safety net).
  void secondServer.cleanStale(settings.get().ownServer)
  ownServer.on('exited', (url: string) => mergeRunner.ownServerExited(url))

  const onOwnServerLog = (listener: (text: string) => void): (() => void) => {
    ownServer.on('log', listener)
    return () => {
      ownServer.off('log', listener)
    }
  }

  mergeRunner = new MergeRunner({
    client: (url) => new ComfyClient(url),
    getConnection: () => connectionStatus(),
    getOwnRecord: () => ownServer.record(),
    ownSettings: () => settings.get().ownServer,
    onServerLog: onOwnServerLog,
    appVersion: app.getVersion(),
    objectInfoCache
  })
  history = new HistoryStore({ dir: app.getPath('userData') })
  testSets = new TestSetService(join(app.getPath('userData'), 'test-sets.json'))
  const FINAL = ['done', 'error', 'cancelled']
  /** A note for the launcher when a job first reaches a final status (not for its later edits). */
  const noteFinal = finalNoter()
  /** Keeps history.json in step with a merge or LoRA merge in a final status (also later updates such as
   *  Move into models). The store ignores identical updates, so only real changes are broadcast. */
  const recordFinal = (
    entry:
      | { kind: 'merge'; job: MergeJob }
      | { kind: 'loraMerge'; job: LoraMergeJob }
      | { kind: 'extract'; job: ExtractJob }
      | { kind: 'combine'; job: CombineJob }
      | { kind: 'quantize'; job: QuantJob }
      | { kind: 'quantMeasure'; job: QuantMeasureJob }
      | { kind: 'quantVerify'; job: QuantVerifyJob }
  ): void => {
    if (!FINAL.includes(entry.job.status)) return
    noteFinal(entry)
    const write = history
      .record(entry)
      .then((changed) => {
        if (changed) broadcast('history:changed', null)
      })
      .catch((e) => console.error('Could not write the history entry:', e))
      .finally(() => pendingHistoryWrites.delete(write))
    pendingHistoryWrites.add(write)
  }
  mergeRunner.on('job', (job: MergeJob) => {
    broadcast('merge:job', job)
    recordFinal({ kind: 'merge', job })
  })

  loraMerge = new LoraMergeService({
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    workerPath: loraWorkerPath
  })
  loraMerge.on('job', (job: LoraMergeJob) => {
    broadcast('loraMerge:job', job)
    recordFinal({ kind: 'loraMerge', job })
  })
  loraMerge.on('tableProgress', (p: LoraRankTableProgress) => broadcast('loraMerge:tableProgress', p))
  loraMerge.on('blockTableProgress', (p: LoraBlockTableProgress) => broadcast('loraMerge:blockTableProgress', p))

  // Extract, Compare models and Combine each read whole models on the CPU: only one of the three runs at a time.
  extract = new ExtractService({
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    helpersDir: helpersDir(),
    otherRunning: () => diff.isBusy,
    combineRunning: () => combine.isBusy
  })
  diff = new DiffService({
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    helpersDir: helpersDir(),
    results: new DiffStore(join(app.getPath('userData'), 'diffs')),
    otherRunning: () => extract.isBusy,
    combineRunning: () => combine.isBusy
  })
  combine = new CombineService({
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    helpersDir: helpersDir(),
    workerPath: combineWorkerPath,
    otherRunning: () => (extract.isBusy ? 'An extract' : diff.isBusy ? 'A comparison' : null)
  })
  diff.on('job', (job: DiffJob) => broadcast('diff:job', job))
  extract.on('job', (job: ExtractJob) => {
    broadcast('extract:job', job)
    recordFinal({ kind: 'extract', job })
  })
  combine.on('job', (job: CombineJob) => {
    broadcast('combine:job', job)
    recordFinal({ kind: 'combine', job })
  })

  keyStore = new KeyStore(app.getPath('userData'), safeStorage)
  quant = new QuantService({
    keys: keyStore,
    // Records of rented machines, apart from the run folders: a machine can be found again whatever happened to its run.
    rentalsDir: join(app.getPath('userData'), 'quant', 'rentals'),
    sshKeys: new AppSshKeys(join(app.getPath('userData'), 'ssh')),
    keepAwake: (on) => awake.set('rental', on),
    historyJob: async (id) => {
      const entry = (await history.list()).find((e) => e.kind === 'quantMeasure' && e.job.id === id)
      return entry ? (entry.job as QuantMeasureJob) : null
    },
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    engineDir,
    reports: new QuantReportStore({ dir: join(app.getPath('userData'), 'quant', 'reports') }),
    verifyDir: join(app.getPath('userData'), 'quant', 'verify'),
    // lpips is built after quant: lazy closures. Its busy flag is not quant.isBusy() (installLpips sets that before it
    // installs, so the installer would refuse itself); the installer's own flag keeps a verification from starting.
    lpipsDir: lpipsDirOf(app.getPath('userData')),
    installLpips: () => lpips.install(),
    lpipsBusy: () => lpips.status().busy,
    listGpus: () => listGpus(),
    computeCaps: () => listComputeCaps(),
    ownServerGpu: () => {
      const st = ownServer.state()
      return (st.status === 'starting' || st.status === 'running') && st.device?.kind === 'gpu' ? st.device.index : null
    },
    secondServerGpu: () => secondServer.gpu(),
    freeOwnServer: () => freeIdleOwnServer(),
    pickOpen: async (what) => {
      const opts =
        what === 'workflow'
          ? { title: 'Choose a ComfyUI workflow (API format)', properties: ['openFile' as const], filters: [{ name: 'Workflow JSON', extensions: ['json'] }] }
          : { title: 'Choose an mqo report', properties: ['openFile' as const], filters: [{ name: 'Report JSON', extensions: ['json'] }] }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled || r.filePaths.length === 0 ? null : r.filePaths[0]
    },
    pickSave: async (defaultName) => {
      const opts = { title: 'Save the mqo recipe', defaultPath: defaultName, filters: [{ name: 'Recipe JSON', extensions: ['json'] }] }
      const r = mainWindow ? await dialog.showSaveDialog(mainWindow, opts) : await dialog.showSaveDialog(opts)
      return r.canceled || !r.filePath ? null : r.filePath
    }
  })
  quant.on('job', (job: QuantJob) => {
    broadcast('quant:job', job)
    recordFinal({ kind: 'quantize', job })
  })
  quant.on('measureJob', (job: QuantMeasureJob) => {
    broadcast('quant:measureJob', job)
    recordFinal({ kind: 'quantMeasure', job })
  })
  quant.on('verifyJob', (job: QuantVerifyJob) => {
    broadcast('quant:verifyJob', job)
    recordFinal({ kind: 'quantVerify', job })
  })
  quant.on('reportsChanged', () => broadcast('quant:reportsChanged', null))
  quant.on('rentals', (r: QuantRentals) => broadcast('quant:rentalsChanged', r))
  quant.on('log', (ev: QuantLogEvent) => broadcast('quant:log', ev))

  grids = new GridService({
    client: (url) => new ComfyClient(url),
    getConnection: () => connectionStatus(),
    appVersion: app.getVersion(),
    gridsDir: join(app.getPath('userData'), 'grids'),
    listModelFiles: () => quant.list(),
    objectInfoCache,
    pickFile: async () => {
      const opts = { title: 'Choose a ComfyUI workflow (API format)', properties: ['openFile' as const], filters: [{ name: 'Workflow JSON', extensions: ['json'] }] }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled || r.filePaths.length === 0 ? null : r.filePaths[0]
    },
    pickSavePath: async (suggestedName) => {
      const opts = { title: 'Save the grid image', defaultPath: suggestedName, filters: [{ name: 'PNG image', extensions: ['png'] }] }
      const r = mainWindow ? await dialog.showSaveDialog(mainWindow, opts) : await dialog.showSaveDialog(opts)
      return r.canceled || !r.filePath ? null : r.filePath
    },
    externalBusy: () => scores.renderingMessage() ?? likeness.busyMessage(),
    deleteBlocked: (id) => scores.deleteMessage(id) ?? likeness.deleteMessage(id),
    trashItem: (path) => shell.trashItem(path),
    openPath: async (path) => {
      const err = await shell.openPath(path)
      if (err) throw new Error(err)
    },
    second: secondServer,
    ownFolders: () => ownFoldersOf(ownServer.launchSettings()),
    onServerLog: onOwnServerLog
  })
  let quitting = false
  grids.on('job', (job: GridJob) => {
    broadcast('grid:job', job)
    // Only an ended sweep gets a note; it is not added to history.json (Results reads the grid folders).
    // Quitting stops the server under a running sweep, which then ends with an error nobody has to be told about.
    if (job.status !== 'running' && !quitting) noteFinal({ kind: 'grid', job })
  })
  grids.on('twoGpuState', (state: GridTwoGpuState | null) => broadcast('grid:twoGpuState', state))
  blind = new BlindStore(join(app.getPath('userData'), 'grids'), (id) => grids.getJob(id))
  scores = new ScoreService({
    settings: () => settings.get().ownServer,
    appVersion: app.getVersion(),
    gridsDir: join(app.getPath('userData'), 'grids'),
    grids,
    client: (url) => new ComfyClient(url),
    getConnection: () => connectionStatus(),
    engineDir,
    helpersDir: helpersDir(),
    lpipsDir: lpipsDirOf(app.getPath('userData')),
    ownFolders: () => ownFoldersOf(ownServer.launchSettings()),
    blocked: () => likeness.busyMessage()
  })
  scores.on('state', (state: ScoreJobState) => broadcast('grid:score', state))
  // How much the images of a sweep look like a person, with RulZ AI Trainer's scoring command on the CPU.
  likeness = new LikenessService({
    userDataDir: app.getPath('userData'),
    appData: app.getPath('appData'),
    gridsDir: join(app.getPath('userData'), 'grids'),
    appVersion: app.getVersion(),
    helpersDir: helpersDir(),
    grids,
    scores,
    pickPhotos: async () => {
      const opts = { title: 'Choose reference photos of one person', properties: ['openFile' as const, 'multiSelections' as const], filters: [{ name: 'Photos', extensions: PHOTO_EXTENSIONS }] }
      const r = mainWindow ? await dialog.showOpenDialog(mainWindow, opts) : await dialog.showOpenDialog(opts)
      return r.canceled ? null : r.filePaths
    }
  })
  likeness.on('state', (state: LikenessJobState) => broadcast('likeness:job', state))
  // LPIPS is installed on a button press into the app's own folder, never into ComfyUI's Python.
  lpips = new LpipsService({
    settings: () => settings.get().ownServer,
    dir: lpipsDirOf(app.getPath('userData')),
    helpersDir: helpersDir(),
    isBusy: () => scores.isBusy() || quant.usesLpipsFolder(),
    busyWhat: () => (scores.isBusy() ? 'Scores are being made' : quant.usesLpipsFolder() ? 'A Quantize verification is running' : null)
  })

  queue = new QueueService({
    store: new QueueStore(join(app.getPath('userData'), 'queue.json')),
    adapters: buildAdapters({
      merge: mergeRunner,
      lora: loraMerge,
      extract,
      combine,
      quant,
      grids,
      settings: () => settings.get().ownServer,
      ownRecord: () => ownServer.record()
    }),
    host: queueHost(),
    onState: (state) => broadcast('queue:state', state)
  })
  await queue.load()
  // The services say when they are busy; looking every few seconds is enough, Windows sleeps only after minutes.
  const awakeTimer = setInterval(() => {
    awake.set('sweep', grids.isBusy())
    awake.set('queue', queue.isRunning())
    awake.set('scores', scores.isBusy())
    awake.set('likeness', likeness.isActive())
  }, 5000)

  registerIpc()
  createWindow()
  // Rented machines whose destroy is not confirmed yet (an earlier session, or one the PC slept through): vast.ai is
  // asked, and the Quantize page shows what is still open. Asks nothing when no rental is open.
  const checkOpenRentals = (): void => {
    void quant.checkOpenRentals().catch((e) => console.error('Could not check the open vast.ai rentals:', (e as Error).message))
  }
  checkOpenRentals()
  powerMonitor.on('resume', checkOpenRentals)
  // Unfinished files of jobs that were killed with the app. Looked at again later: files that were touched a moment ago are
  // left alone the first time, because a process that did not end may still use them.
  const sessionStart = Date.now()
  const clearOldJobs = (): void => {
    const own = settings.get().ownServer
    // A copy an agent started leaves the user's folders alone: nobody would see the message about a finished model.
    if (isBackgroundMode() || !isUsableFolderPath(own.baseDir)) return
    void clearDeadJobs(baseDirOf(own), { before: sessionStart })
      .then(({ kept }) => {
        if (!kept.length) return
        return dialog.showMessageBox({
          type: 'info',
          title: 'RulZ Model Merger',
          message: 'The app closed before a finished model was moved into the models folder.',
          detail: `It is still here:\n${kept.join('\n')}\n\nMove it by hand to use it, or delete it.`,
          noLink: true
        })
      })
      .catch((e) => console.error('Could not clear old job folders:', (e as Error).message))
  }
  clearOldJobs()
  setTimeout(clearOldJobs, 65 * 60_000).unref()

  app.on('second-instance', (_e, _argv, _cwd, data) => {
    // A second copy started with RULZ_BACKGROUND (an agent testing the app) must not bring the window to the front.
    if (sentInBackground(data)) return
    // No window here means that the app is closing and still stopping its work: say so instead of doing nothing (the quit
    // guard answers a repeated quit with its question).
    if (!mainWindow) {
      app.quit()
      return
    }
    if (mainWindow.isMinimized()) mainWindow.restore()
    mainWindow.show()
    mainWindow.focus()
  })
  app.on('window-all-closed', () => app.quit())
  // Stop the own ComfyUI before exiting (Ctrl+C first, so it can finish cleanly; its job object ends it in any case).
  const onQuit = quitGuard({
    quit: () => app.quit(),
    askQuitNow: async (signal) => {
      const r = await dialog.showMessageBox({
        type: 'question',
        title: 'RulZ Model Merger',
        message: 'The app is still stopping its work.',
        detail: 'It closes by itself when partial files are removed, the history is saved and a rented machine is dealt with; you can start it again after that. Quitting now can leave these undone.',
        buttons: ['Keep waiting', 'Quit now'],
        defaultId: 0,
        cancelId: 0,
        noLink: true,
        signal
      })
      return r.response === 1
    }
  })
  app.on('before-quit', (e) =>
    onQuit(e, async () => {
      quitting = true
      // A run stopped by the quit records its final status; wait for those history writes before leaving.
      // A running LoRA merge, extract or combine is cancelled so its partial file in the staging folder is removed (a move is waited for).
      // The queue goes first: no new job starts after this (also not one that is being checked), and the job the quit stops is
      // saved as interrupted. Its last write is awaited with the history writes below.
      const queueSaved = queue.dispose()
      clearInterval(awakeTimer)
      // A merge or sweep whose checks are still running must not reach a server after this either.
      mergeRunner.close()
      grids.close()
      // Every service that runs a child process stops it through its host first (LPIPS too: a pip install is stopped, its staging folder removed).
      await Promise.all([ownServer.dispose(), secondServer.dispose(), quant.dispose(), loraMerge.dispose(), extract.dispose(), combine.dispose(), diff.dispose(), scores.dispose(), lpips.dispose(), likeness.dispose()]).catch(() => undefined)
      await Promise.all([...pendingHistoryWrites, unloadSaves.whenIdle(), queueSaved, testSets.whenIdle(), blind.whenIdle(), grids.clipsIdle()])
      // Last: a rented machine that is being stopped above still needs the PC awake.
      awake.release()
    })
  )
  // When the quit starts in the app (menu Exit), the windows close only after before-quit has run, so a hand-over made
  // while a window unloads starts after that wait. will-quit comes once every window is closed: hold it for those writes.
  app.on('will-quit', (e) => {
    if (unloadSaves.size === 0) return
    e.preventDefault()
    void unloadSaves.whenIdle().finally(() => app.quit())
  })
}

if (isPrimaryInstance) void main()
