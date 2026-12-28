import { promises as fs } from 'node:fs'
import { hostname, tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { app, BrowserWindow, dialog, nativeTheme, Notification, powerSaveBlocker, shell } from 'electron'
import { CANDIDATE_URLS } from '@shared/defaults'
import { chooseModel } from '@shared/modes'
import { REVIEW_BUSY } from '@shared/history'
import { pageHasProblems } from '@shared/runOutput'
import type { ConnectionInfo, FolderListing, ModelActivity, ProjectInfo, ProjectState, RunState, Theme, ToolServersInfo } from '@shared/types'
import { ToolServers } from './mcp/toolServers'
import { backgroundLockData, isBackgroundMode, sentInBackground } from './backgroundMode'
import { CHECK_SHOWN, CHECK_TASK, FIX_PAGE_SHOWN, FIX_RUN_SHOWN, fixPageTask, fixRunTask, SHARE_SHOWN, SHARE_TASK, systemPrompt } from './agent/prompt'
import { childPids } from './agent/childPids'
import { ProjectSession, readOnlyArgument } from './agent/session'
import { BatchRunner, BatchStore } from './agent/batch'
import { codingKitDir } from './agent/codingKit'
import { CODING_ACTIVE_MESSAGE, CODING_HANDS_OFF_CHANNELS, CODING_OWNER, CodingRunner, CodingStore, codingHoldsConnection, codingRefusesSettings, practiceKeys, readCodingIdentity } from './agent/codingRuns'
import { QueueRunner, queueRefusesSettings, type SleepBlocker } from './agent/queue'
import { reOverviewWithSkills } from './agent/reSkills'
import { buildReTask } from './agent/reTasks'
import { AttachmentStore } from './agent/attachments'
import { Attention } from './attention'
import { nativeDecoder } from './project/nativeImages'
import { answerArgument, pdfHandlers, pointedArgument, startArguments } from './agent/pdfHandlers'
import { PdfWorkerReader, pdfCmapDir } from './pdf/reader'
import { broadcast, currentCaller, handle, invokeHandler, onBroadcast, setGate, setOwnWindow, WINDOW_CALLER } from './ipc'
import { GithubSaver, type SaveTarget } from './github/save'
import { ProcessRunner } from './github/tools'
import { KeepAwake } from './keepAwake'
import { phoneDiff, projectFileHandlers } from './project/projectFiles'
import { appShotHandler } from './project/appShot'
import { createPageGate } from './project/pageGate'
import { checkDesktopApp, desktopCheckRunning, sweepCheckFolders } from './project/desktopDriver'
import { checkPageInWindow } from './project/pageWindow'
import { PreviewWindow, registerPreviewScheme } from './project/previewWindow'
import { AppRunner } from './project/runApp'
import { CopySnapshots, GitSnapshots, gitInstalled, gitUsable, type Snapshotter } from './project/snapshots'
import { cleanupPractice, insideRoot, removeRunFolders } from './project/practiceCleanup'
import { ProjectSwitcher } from './project/projectSwitch'
import { stepOutput, withoutOutputs } from './project/stepOutputs'
import { projectKey, ProjectStore } from './project/store'
import { PhoneAccess } from './remote/access'
import { findServer, normalizeUrl, RulzClient, withPlainErrors } from './rulz/client'
import { modelAdmin } from './rulz/modelAdmin'
import { ModelPoll } from './rulz/modelPoll'
import { cleanApiKey, SettingsStore } from './settings'

const isDev = !app.isPackaged && !!process.env.ELECTRON_RENDERER_URL

/** The longest quitting waits for the running task to stop and the project to be saved. */
const QUIT_WAIT_MS = 3000
/** The same while a desktop app is being tried out: it is ended first (the driver gives up after 18 seconds). Usually a second is enough. */
const APP_CHECK_QUIT_WAIT_MS = 20_000
/** Of that, how long quitting waits for a coding practice run to wind down before the session is closed. */
const CODING_QUIT_WAIT_MS = 1500

// Tests run with their own data folder.
if (process.env.RULZ_AGENT_USER_DATA) app.setPath('userData', resolve(process.env.RULZ_AGENT_USER_DATA))

// A second copy only quits (the first one gets 'second-instance'): it must not set up its own stores and shells.
const gotLock = app.requestSingleInstanceLock(backgroundLockData())
if (!gotLock) app.quit()

// Electron takes this only now, before it is ready. Without it "Run my app" opens pages in the browser.
if (gotLock) {
  try {
    registerPreviewScheme()
  } catch (e) {
    console.error('[preview]', e)
  }
}

let mainWindow: BrowserWindow | null = null
setOwnWindow(() => mainWindow?.webContents ?? null)

function isDarkTheme(theme: Theme): boolean {
  return theme === 'dark' || (theme === 'system' && nativeTheme.shouldUseDarkColors)
}
const windowBackground = (theme: Theme): string => (isDarkTheme(theme) ? '#050505' : '#ffffff')

/** The window's page is loaded again after this many crashes within a minute at most; then the owner is asked. */
const MAX_CRASHES = 2
const CRASH_WINDOW_MS = 60_000

/** A window whose page crashed shows its page again; the task, the queue and the commands ran on meanwhile. */
function recoverFromCrashes(win: BrowserWindow, quitting: () => boolean): void {
  let crashes: number[] = []
  const usable = (): boolean => !win.isDestroyed() && !quitting()
  win.webContents.on('render-process-gone', (_e, details) => {
    if (details.reason === 'clean-exit' || !usable()) return
    const now = Date.now()
    crashes = [...crashes.filter((t) => now - t < CRASH_WINDOW_MS), now]
    if (crashes.length <= MAX_CRASHES) {
      win.webContents.reload()
      return
    }
    // Something on the page crashes it each time. Not showErrorBox: that would hold up this process, and the running task.
    void dialog
      .showMessageBox(win, {
        type: 'error',
        title: 'RulZ Coding Agent',
        message: 'The window keeps crashing.',
        detail: 'A running task goes on in the background. Show the window again, or close the app and start it again.',
        buttons: ['Show the window again', 'Not now'],
        defaultId: 0,
        cancelId: 1
      })
      .then(({ response }) => {
        crashes = []
        if (response === 0 && usable()) win.webContents.reload()
      })
      .catch(() => undefined)
  })
}

function createWindow(theme: Theme, quitting: () => boolean): BrowserWindow {
  const win = new BrowserWindow({
    width: 1360,
    height: 880,
    minWidth: 960,
    minHeight: 620,
    show: false,
    title: 'RulZ Coding Agent',
    backgroundColor: windowBackground(theme),
    autoHideMenuBar: true,
    ...(app.isPackaged ? {} : { icon: join(__dirname, '../../build/icon.png') }),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  })
  win.setMenuBarVisibility(false)
  recoverFromCrashes(win, quitting)
  // RULZ_BACKGROUND (an agent testing the app): on the taskbar, minimized, not in front of the user's work.
  win.once('ready-to-show', () => (isBackgroundMode() ? win.minimize() : win.show()))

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

  const look = isDarkTheme(theme) ? 'dark' : 'light'
  if (isDev) void win.loadURL(`${process.env.ELECTRON_RENDERER_URL!}?theme=${look}`)
  else void win.loadFile(join(__dirname, '../renderer/index.html'), { query: { theme: look } })
  return win
}

/** Subfolders of a folder, or the drives for an empty path, for choosing a folder from the phone. */
async function listFolders(path: string): Promise<FolderListing> {
  if (!path.trim()) {
    const letters = 'CDEFGHIJKLMNOPQRSTUVWXYZ'.split('')
    const drives = await Promise.all(letters.map(async (l) => ((await fs.stat(`${l}:\\`).catch(() => null))?.isDirectory() ? `${l}:\\` : null)))
    return { path: '', parent: null, folders: drives.filter((d): d is string => !!d) }
  }
  const abs = resolve(path)
  const entries = await fs.readdir(abs, { withFileTypes: true }).catch(() => {
    throw new Error(`Can't open the folder "${abs}".`)
  })
  const folders = entries
    .filter((e) => e.isDirectory() && !e.name.startsWith('$') && !e.name.startsWith('.') && e.name !== 'node_modules' && e.name !== 'System Volume Information')
    .map((e) => e.name)
    .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: 'base' }))
  const up = dirname(abs)
  return { path: abs, parent: up === abs ? '' : up, folders }
}

/** Folder names Windows doesn't allow. */
function safeFolderName(name: string): string {
  const clean = name
    .trim()
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '')
    .replace(/[. ]+$/, '')
  if (!clean) throw new Error('Give the project a name, like "Video Upscaler".')
  if (/^(con|prn|aux|nul|com\d|lpt\d)$/i.test(clean)) throw new Error(`"${clean}" can't be used as a folder name on Windows. Try another name.`)
  return clean
}

async function main(): Promise<void> {
  await app.whenReady()
  app.setAppUserModelId('com.rulz.codingagent')
  const userData = app.getPath('userData')

  const settings = new SettingsStore(userData)
  await settings.init()
  const store = new ProjectStore(userData)
  // PDFs are read in worker threads (out/main/pdfWorker.js, next to index.js), never in this process. The attached
  // ones are kept under the app's data folder, per project.
  const pdfReader = new PdfWorkerReader({
    workerPath: join(__dirname, 'pdfWorker.js'),
    cmapDir: () => pdfCmapDir(app.isPackaged, process.resourcesPath, __dirname)
  })
  const attachments = new AttachmentStore(userData, pdfReader, { images: nativeDecoder })
  // Not waited for here: starting git takes a moment, and the window must not wait for it. Await it where it is used.
  const hasGit = gitInstalled()
  // Shells left running by a crash are stopped now. Not waited for: finding them after a crash
  // can take PowerShell a few seconds, and shells started meanwhile are recorded all the same.
  // Apps that were being tried out are ended first; then the temporary folders such a crash left are deleted (old ones only).
  void childPids
    .init(join(userData, 'child-pids.json'))
    .catch(() => undefined)
    .then(async () => sweepCheckFolders(await fs.realpath(tmpdir())))
    .catch(() => undefined)

  // ---- Connection to RulZ LLM Suite ----
  let connection: ConnectionInfo = { status: 'checking', url: '', models: [] }
  const client = new RulzClient(() => ({ url: connection.url, apiKey: settings.get().apiKey }))
  const candidates = (): string[] => {
    const s = settings.get()
    const extra = process.env.RULZ_AGENT_CANDIDATES?.split(',').map((u) => u.trim()) ?? CANDIDATE_URLS
    return [s.serverUrl, s.lastServerUrl, ...extra].filter(Boolean).map(normalizeUrl)
  }
  /** The addresses the owner chose or that worked before: the only ones that get the API key before they say they are RulZ. */
  const ownAddresses = (): string[] => {
    const s = settings.get()
    return [s.serverUrl, s.lastServerUrl].filter(Boolean).map(normalizeUrl)
  }
  /** Set once the coding runner exists (below). */
  let codingRunning = (): boolean => false
  const setConnection = (next: ConnectionInfo): void => {
    if (next.url !== connection.url) client.reset()
    const changed = JSON.stringify(next) !== JSON.stringify(connection)
    connection = next
    if (changed) broadcast('server:changed', connection)
    if (next.status === 'connected' && next.url !== settings.get().lastServerUrl) void settings.update({ lastServerUrl: next.url }).catch(() => undefined)
  }
  // A change of the address or key bumps the generation: an attempt started before it is dropped and made again.
  let generation = 0
  let failedAttempts = 0
  let connecting: { gen: number; promise: Promise<ConnectionInfo> } | null = null
  const connect = (): Promise<ConnectionInfo> => {
    if (connecting && connecting.gen === generation) return connecting.promise
    const gen = generation
    const promise: Promise<ConnectionInfo> = findServer(candidates(), settings.get().apiKey, ownAddresses())
      .then((info) => {
        if (gen !== generation) return connect()
        // A coding practice run measures one server: its address never changes under it (see codingHoldsConnection).
        if (codingHoldsConnection(codingRunning(), connection, info)) return connection
        if (info.status === 'connected') failedAttempts = 0
        else if (connection.status === 'connected') {
          // One slow answer while a task runs (the server busy reading a long prompt, say) must not
          // blank the address and reset the client under the task, whose next request would then
          // fail. The last working address stays; the next model poll tries again. The same when
          // idle: only a second failed attempt in a row replaces the screen the owner is typing on.
          // Failures while a task runs don't count, or the first failed poll after the task would drop it.
          if (session?.isRunning || session?.busyWith === REVIEW_BUSY) return connection
          failedAttempts++
          if (failedAttempts < 2) return connection
        }
        setConnection(info)
        return info
      })
      .finally(() => {
        if (connecting?.promise === promise) connecting = null
      })
    connecting = { gen, promise }
    return promise
  }
  const refreshModels = async (): Promise<void> => {
    if (connection.status !== 'connected') {
      await connect()
      return
    }
    try {
      const url = connection.url
      const gen = generation
      const models = await client.listModels()
      // The address or key changed while the list was coming in: it belongs to the old server.
      if (connection.url !== url || gen !== generation) return
      failedAttempts = 0
      setConnection({ ...connection, models })
    } catch {
      await connect()
    }
  }
  let activity: ModelActivity = 'idle'
  const setActivity = (a: ModelActivity): void => {
    if (a === activity) return
    activity = a
    broadcast('model:activity', a)
  }
  // The model list is polled often only while someone may be looking or a task runs. (Evaluated
  // only when the timer fires, after everything below exists.)
  const watched = (): boolean =>
    !!session?.isRunning ||
    session?.busyWith === REVIEW_BUSY ||
    phone.status().clients.length > 0 ||
    (!!mainWindow && mainWindow.isVisible() && !mainWindow.isMinimized() && mainWindow.isFocused())
  const modelPoll = new ModelPoll(refreshModels, () => (watched() ? 5000 : 30000))
  modelPoll.start(5000)

  // ---- Tool servers (set up in RulZ LLM Suite) ----
  const toolServers = new ToolServers(
    process.env.RULZ_AGENT_MCP_CONFIG ? resolve(process.env.RULZ_AGENT_MCP_CONFIG) : join(app.getPath('appData'), 'RulZ LLM Suite', 'mcp.json'),
    () => void toolsInfo().then((info) => broadcast('tools:changed', info))
  )
  const toolsInfo = async (): Promise<ToolServersInfo> => {
    const configured = await toolServers.configured()
    return { ...toolServers.status(), configured }
  }

  // ---- Projects ----
  const trash = (abs: string): Promise<void> => shell.trashItem(abs)
  let session: ProjectSession | null = null
  let runner: AppRunner | null = null
  let current: ProjectInfo | null = null

  // ---- Practice batch runs (the loop lives here, so it outlasts the window and the phone) ----
  const batch = new BatchRunner({
    client,
    store: new BatchStore(join(userData, 'batch-runs.json')),
    session: () => session,
    // Never a rental's model unless the owner chose it (and then only with the run's yes).
    modelName: () => {
      const c = chooseModel(settings.get().model, settings.get().modelRental, connection.models, settings.get().modelCloud)
      return c.ok ? c.model : settings.get().model
    },
    model: () => chooseModel(settings.get().model, settings.get().modelRental, connection.models, settings.get().modelCloud),
    // Checked again right where the run takes the lock (the overview read before it takes a moment).
    othersIdle: () => {
      queue.assertIdle()
      coding.assertIdle()
      github.assertIdle()
    },
    closePreview: async () => {
      await runner?.closePreview()
    },
    broadcast: (state) => broadcast('batch:changed', state)
  })

  /** Keeps Windows from going to sleep by itself; the display may still turn off. */
  const sleep: SleepBlocker = { start: () => powerSaveBlocker.start('prevent-app-suspension'), stop: (id) => powerSaveBlocker.stop(id) }

  // ---- The task queue (attended: approvals and questions wait for the owner; the loop lives here too) ----
  const queue = new QueueRunner({
    session: () => session,
    model: () => chooseModel(settings.get().model, settings.get().modelRental, connection.models, settings.get().modelCloud),
    batchActive: () => batch.active,
    otherActive: () => {
      if (coding.active) return CODING_ACTIVE_MESSAGE
      try {
        github.assertIdle()
        return null
      } catch (e) {
        return e instanceof Error ? e.message : String(e)
      }
    },
    broadcast: (state) => broadcast('queue:changed', state),
    sleep
  })
  // ---- Save to GitHub (this computer only; the model is never involved) ----
  const githubRunner = new ProcessRunner()
  const github = new GithubSaver({ dir: join(userData, 'github'), run: githubRunner.run, userData })

  // Every visit to a page in the hidden check window goes through here: the agent's checks, practice grading and the phone's pictures.
  const pageGate = createPageGate(checkPageInWindow)

  // ---- Coding practice (the loop lives here; it opens each practice folder as the project, and the owner's project after) ----
  const practiceRoot = join(userData, 'coding-practice')
  const codingStore = new CodingStore(join(userData, 'coding-runs.json'))
  const coding = new CodingRunner({
    store: codingStore,
    kitDir: codingKitDir(app.isPackaged, process.resourcesPath, __dirname),
    practiceRoot,
    returnFile: join(userData, 'coding-return.json'),
    openProject: async (path) => void (await openProject(path, { owner: CODING_OWNER })),
    closeProject: async () => {
      await switcher.close(CODING_OWNER).catch(afterFailedSwitch)
      projectChanged()
    },
    currentProject: () => session?.root ?? null,
    switching: () => switcher.switching,
    session: () => session,
    model: () => chooseModel(settings.get().model, settings.get().modelRental, connection.models, settings.get().modelCloud),
    identity: (choice, offMachineOk, signal) =>
      readCodingIdentity(client, choice, settings.get().modelSampling[choice.model], offMachineOk, { instructions: settings.get().instructions, signal }),
    checkPage: pageGate.check,
    // The address requests really go to (the client's), which a reconnect can move as well as the settings.
    serverUrl: () => connection.url,
    // The open project is the practice folder while a task is graded: its app (Run my app) is stopped first.
    stopApp: async () => {
      await runner?.stop()
    },
    // A coding run, an RE batch run, the queue and a save to GitHub never run together.
    othersIdle: () => {
      batch.assertIdle()
      queue.assertIdle()
      github.assertIdle()
    },
    appVersion: app.getVersion(),
    broadcast: (state) => broadcast('coding:changed', state)
  })
  codingRunning = () => coding.active
  // While a coding practice run is going, nothing (this window or the phone) may change its task, project or app:
  // the run is stopped in Coding practice. The runner's own switches go through the switcher, not these handlers.
  setGate((channel, args) => {
    if (CODING_HANDS_OFF_CHANNELS.has(channel)) coding.assertHandsOff()
    // Settings the run depends on (server, model, sampling, reply length, instructions, ...) wait too; the theme does not.
    if (channel === 'settings:update' && codingRefusesSettings(args[0])) coding.assertHandsOff()
  })

  /** Refuses while a batch run, the queue, a coding practice run or a save to GitHub runs: the handlers that start a task, change the project or its history. */
  const assertIdle = (): void => {
    batch.assertIdle()
    queue.assertIdle()
    coding.assertIdle()
    github.assertIdle()
  }

  // Built from the root the calling session passes, never from whichever project is open now: an Undo that was still
  // running when the project was switched must not restore the old project's files into the new one.
  const snapshotter = async (kind: 'git' | 'copy' | 'auto', root: string): Promise<Snapshotter> => {
    const useGit = kind === 'git' || (kind === 'auto' && (await gitUsable(root)))
    return useGit ? new GitSnapshots(store.snapshotDir(root), root) : new CopySnapshots(store.backupDir(root), root, trash)
  }

  const requireSession = (path: string): ProjectSession => {
    if (!session || resolve(session.root).toLowerCase() !== resolve(path).toLowerCase()) throw new Error('That project is not open.')
    return session
  }
  const currentState = (): ProjectState | null => (session && current ? session.state(current.name, current.lastOpened) : null)
  /** Every screen (this window and connected phones) follows the open project. */
  const projectChanged = (): void => broadcast('project:changed', currentState())

  const requireRunner = (path: string): AppRunner => {
    requireSession(path)
    return runner!
  }

  /** The state of a session (the open one or one that was just closed: then without a recent-list entry). */
  const stateOf = (s: ProjectSession): ProjectState => (s === session && current ? s.state(current.name, current.lastOpened) : s.state(basename(s.root), Date.now()))

  let shuttingDown = false

  // Opening and closing run one at a time (a double click, or the desktop and the phone together).
  /** The clean-up of old practice folders at the start. */
  let startCleanup: Promise<unknown> = Promise.resolve()
  const switcher = new ProjectSwitcher<ProjectSession, AppRunner, ProjectState>({
    current: () => ({ session, runner }),
    release: () => {
      session = null
      runner = null
      current = null
    },
    // A coding practice run switches projects itself (with its own token); nothing else may while it runs.
    guard: (owner) => {
      batch.assertIdle()
      queue.assertIdle()
      github.assertIdle()
      // An open that waited (see settled) while the owner quit must not close the project a second time.
      if (owner !== CODING_OWNER && shuttingDown) throw new Error('The app is closing.')
      if (owner !== CODING_OWNER) coding.assertIdle()
    },
    settled: () => startCleanup,
    // Uploads under way for this project are cancelled (a phone's half-sent file), and PDFs and pictures a phone uploaded but never sent are removed.
    dropUploads: (s) => void attachments.dropProject(s.root).catch(() => undefined),
    already: (abs) => (session && current && resolve(session.root).toLowerCase() === abs.toLowerCase() ? session.state(current.name, current.lastOpened) : null),
    create: (abs) => createProject(abs)
  })
  /** A switch that failed after the old project was let go: the screens (here and on the phone) are told it is gone. */
  const afterFailedSwitch = (e: unknown): never => {
    if (!session) projectChanged()
    throw e
  }
  const closeProject = (): Promise<void> => switcher.close().catch(afterFailedSwitch)

  /**
   * Opens by this computer's window under way, per folder (lower case). The open that creates the session writes the
   * recent-list entry with `openedHere` before it announces the project, so a phone that hears of it can browse at once.
   */
  const windowOpens = new Map<string, number>()

  /**
   * `openedHere`: this computer's window asked (only such projects can be browsed from the phone); false for anyone else.
   * `owner`: the coding practice runner's own switches (its token lets them past the run's guard).
   */
  const openProject = async (path: string, opts: { openedHere?: boolean; owner?: string } = {}): Promise<ProjectState> => {
    const abs = resolve(path)
    const st = await fs.stat(abs).catch(() => null)
    if (!st?.isDirectory()) throw new Error(`The folder "${abs}" doesn't exist any more.`)
    const key = abs.toLowerCase()
    const here = opts.openedHere === true
    if (here) windowOpens.set(key, (windowOpens.get(key) ?? 0) + 1)
    try {
      const state = await switcher.open(abs, opts.owner).catch(afterFailedSwitch)
      // Already open (opened from the phone first, or its entry forgotten since): the entry is written again, with the flag.
      if (here && !(await store.openedHere(abs).catch(() => false))) {
        const info = current && resolve(current.path).toLowerCase() === key ? current : { path: abs, name: basename(abs), lastOpened: Date.now() }
        await store.touch(info, true).catch(() => undefined)
      }
      return state
    } finally {
      if (here) {
        const left = (windowOpens.get(key) ?? 1) - 1
        if (left > 0) windowOpens.set(key, left)
        else windowOpens.delete(key)
      }
    }
  }

  /** Builds the session for `abs` and makes it the open one. Runs inside the switcher's queue, after the old one closed. */
  const createProject = async (abs: string): Promise<ProjectState> => {
    if (shuttingDown) throw new Error('The app is closing.')
    const data = await store.load(abs)
    if (shuttingDown) throw new Error('The app is closing.')
    const created = new ProjectSession(data, {
      client,
      settings: () => settings.get(),
      store,
      emit: (e) => {
        // Each listener on its own: a screen (or a phone connection) that throws must not keep task-end from a batch run or
        // the queue, which would then wait for ever. The screens still hear it first: the queue starts the next request
        // inside its task-end, and that task-start must reach them after this task-end, not before.
        try {
          broadcast('agent:event', e)
        } catch (err) {
          console.error('[agent:event] broadcast:', err)
        }
        try {
          queue.onAgentEvent(e)
        } catch (err) {
          console.error('[queue] task-end:', err)
        }
        try {
          batch.onAgentEvent(e)
        } catch (err) {
          console.error('[batch] task-end:', err)
        }
        try {
          coding.onAgentEvent(e)
        } catch (err) {
          console.error('[coding] task-end:', err)
        }
        // The page in the preview is shown as the task left it.
        if (e.type === 'task-end' && e.task.files.length && session === created) void runner?.filesChanged()
      },
      activity: setActivity,
      models: () => connection.models,
      refreshModels: () => void refreshModels(),
      snapshotter,
      trash,
      checkPage: pageGate.check,
      checkApp: checkDesktopApp,
      // The saved checks use the app "Run my app" runs, when it is this project's.
      appRun: (): RunState | null => (session === created && runner ? runner.get() : null),
      toolServers,
      pdf: { reader: pdfReader, attachments }
    })
    // PDFs no message uses (never sent, or older than a day) and half-sent uploads are cleared away.
    void created.sweepPdfs()
    void created.checkUndos()
    created.packLater()
    const info = { path: abs, name: basename(abs), lastOpened: Date.now() }
    session = created
    runner = new AppRunner(
      abs,
      (e) => broadcast('run:event', e),
      async (file) => {
        const err = await shell.openPath(file)
        if (err) throw new Error(err)
      },
      {
        make: (changed) =>
          new PreviewWindow({
            root: abs,
            projectName: basename(abs),
            projectKey: projectKey(abs),
            openExternal: (url) => shell.openExternal(url),
            onState: changed,
            background: () => isBackgroundMode()
          }),
        openUrl: (url) => shell.openExternal(url)
      }
    )
    current = info
    // The recent list is a convenience: failing to write it must not leave this (already open) project unannounced.
    // Written before the announcement, with the flag when the window asked for this project. Coding practice folders
    // never go on it.
    if (!insideRoot(practiceRoot, abs)) await store.touch(info, (windowOpens.get(abs.toLowerCase()) ?? 0) > 0).catch(() => undefined)
    projectChanged()
    // The state of the session this call created, whatever the globals say by now.
    return created.state(info.name, info.lastOpened)
  }

  // ---- IPC ----
  handle('app:info', async () => ({ version: app.getVersion(), userData, platform: process.platform, gitInstalled: await hasGit }))
  handle('settings:get', () => settings.get())
  handle('settings:builtInPrompt', () =>
    systemPrompt({ projectPath: 'C:\\…\\your project', projectName: 'your project', date: new Date().toDateString() })
  )
  handle('tools:status', () => toolsInfo())
  handle('tools:start', async () => {
    await toolServers.start()
    return toolsInfo()
  })
  handle('settings:update', async (rawPatch) => {
    const before = settings.get()
    // Whether the chosen model is a rental's is worked out here, from the model list, never taken from the caller.
    const { modelRental: _ignored, modelCloud: _ignoredCloud, ...patch } = rawPatch
    // As it will be saved, so the key compared below is the one kept.
    if (typeof patch.apiKey === 'string') patch.apiKey = cleanApiKey(patch.apiKey)
    // The queue's yes was given for the model and server it started with: those wait until it is paused.
    const refused = queueRefusesSettings(queue.running, before, patch)
    if (refused) throw new Error(refused)
    // Before the save: settings.update() takes the new address or key at once and then waits for the disk, and a
    // poll finishing meanwhile must not publish what the old address said.
    const addressChange = (patch.serverUrl !== undefined && patch.serverUrl !== before.serverUrl) || (patch.apiKey !== undefined && patch.apiKey !== before.apiKey)
    if (addressChange) generation++
    const next = await settings.update(
      patch.model !== undefined ? { ...patch, modelRental: !!connection.models.find((m) => m.id === patch.model)?.rental, modelCloud: !!connection.models.find((m) => m.id === patch.model)?.cloud } : patch
    )
    if (next.theme !== before.theme) mainWindow?.setBackgroundColor(windowBackground(next.theme))
    if (next.serverUrl !== before.serverUrl || next.apiKey !== before.apiKey) {
      if (!addressChange) generation++
      // The new address is tried at once: its first failure shows (the old one is no longer the one that worked).
      failedAttempts = 1
      void connect()
    }
    if (next.model !== before.model) client.reset()
    // The window follows a change made from the phone, and so does keeping the computer awake ("Stay awake").
    broadcast('settings:changed', next)
    return next
  })
  handle('dialog:pickFolder', async ({ title, defaultPath }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, defaultPath, properties: ['openDirectory', 'createDirectory'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  handle('dialog:pickFile', async ({ title, defaultPath }) => {
    const r = await dialog.showOpenDialog(mainWindow!, { title, defaultPath, properties: ['openFile'] })
    return r.canceled ? null : (r.filePaths[0] ?? null)
  })
  handle('dialog:pickPdfs', async ({ title, images } = {}) => {
    const r = await dialog.showOpenDialog(mainWindow!, {
      title: typeof title === 'string' ? title.slice(0, 200) : images ? 'Attach files' : 'Attach PDFs',
      filters: images
        ? [{ name: 'PDFs and pictures', extensions: ['pdf', 'png', 'jpg', 'jpeg', 'webp'] }, { name: 'PDF files', extensions: ['pdf'] }, { name: 'Pictures', extensions: ['png', 'jpg', 'jpeg', 'webp'] }]
        : [{ name: 'PDF files', extensions: ['pdf'] }],
      properties: ['openFile', 'multiSelections']
    })
    return r.canceled ? [] : r.filePaths
  })
  handle('shell:showItem', (path) => shell.showItemInFolder(path))
  handle('shell:openUrl', async (url) => {
    if (!/^https?:\/\//i.test(url)) throw new Error('Only web addresses can be opened.')
    await shell.openExternal(url)
  })
  handle('fs:listFolders', (path) => listFolders(path))

  // ---- Phone access (the RulZ Coding Agent phone app, over Tailscale) ----
  const testHost = process.env.RULZ_AGENT_REMOTE_HOST
  const phone = new PhoneAccess({
    settings,
    host: {
      invoke: invokeHandler,
      // A phone that goes away takes its half-sent PDF uploads with it.
      disconnected: (caller) => void attachments.cancelOwner(caller).catch(() => undefined),
      subscribe: onBroadcast,
      version: app.getVersion(),
      name: hostname()
    },
    emit: (status) => broadcast('remote:changed', status),
    ...(testHost ? { addresses: () => [testHost], dnsName: async () => undefined } : {})
  })
  // Awake while a task runs (also one that waits for the owner's answer: the phone must still reach this computer to give
  // it), during a batch or coding practice run, and all the time phone access is on when the owner chose that. All of
  // these change with a broadcast, so that is when it is looked at again.
  const awake = new KeepAwake(sleep, () => {
    const s = settings.get()
    return !!session?.isRunning || !!session?.isReviewing || batch.active || coding.active || (s.remoteEnabled && s.remoteStayAwake)
  })
  onBroadcast(() => awake.sync())
  handle('remote:status', () => phone.status())
  handle('remote:setEnabled', (enabled) => phone.setEnabled(enabled))
  handle('remote:pairing', () => phone.pairing())
  handle('remote:newToken', () => phone.newToken())

  handle('server:connect', () => connect())
  handle('server:status', () => connection)
  const admin = modelAdmin({
    client,
    models: () => connection.models,
    assertIdle: (what) => {
      assertIdle()
      if (session?.isRunning) throw new Error(`A task is running. Wait for it to finish or press Stop, then ${what}.`)
      // Loading the model again would end the second look.
      if (session?.busyWith === REVIEW_BUSY) throw new Error(`I am taking a second look at the last task. Wait for it to finish or press Stop, then ${what}.`)
    },
    refreshModels: () => void refreshModels()
  })
  handle('models:loadSettings', (model, mode) => withPlainErrors(() => admin.loadSettings(model, mode)))
  handle('models:previewLoadSettings', (model, config, mode) => withPlainErrors(() => admin.previewLoadSettings(model, config, mode)))
  handle('models:setLoadSettings', (model, config, mode) => withPlainErrors(() => admin.setLoadSettings(model, config, mode)))
  handle('models:modes', (model) => withPlainErrors(() => admin.modes(model)))
  handle('models:reloadMode', (model, mode) => withPlainErrors(() => admin.reloadMode(model, mode)))

  handle('projects:recent', async () => (await store.recent()).filter((p) => !insideRoot(practiceRoot, p.path)))
  handle('projects:current', (opts) => withoutOutputs(currentState(), opts))
  handle('projects:create', async (name, parentDir) => {
    const openedHere = currentCaller() === WINDOW_CALLER
    const folder = safeFolderName(name)
    const parent = resolve(parentDir ?? settings.get().projectsDir)
    const path = join(parent, folder)
    const existing = await fs.readdir(path).catch(() => null)
    if (existing && existing.length) {
      throw new Error(`A folder named "${folder}" already exists in ${parent} and has files in it. Choose another name, or use "Open existing folder".`)
    }
    await fs.mkdir(path, { recursive: true })
    return openProject(path, { openedHere })
  })
  handle('projects:open', (path) => openProject(path, { openedHere: currentCaller() === WINDOW_CALLER }))
  handle('projects:forget', (path) => store.forget(path))
  handle('projects:close', async () => {
    await closeProject()
    projectChanged()
  })

  handle('task:start', async (path, text, ids, mode, parts) => {
    assertIdle()
    const pointed = pointedArgument(parts, currentCaller())
    const readOnly = readOnlyArgument(mode)
    const s = requireSession(path)
    // Checked before anything starts: a message with a PDF that is not known here does not start at all.
    const args = await startArguments(s, text, ids)
    assertIdle()
    if (s !== session) throw new Error('That project is not open.')
    s.start(args.text, { attachments: args.attachments, readOnly, pointed })
  })
  handle('task:buildPlan', async (path, taskId, plan) => {
    assertIdle()
    const s = requireSession(path)
    // The session waits for the model's answer about pictures: other work may have started, or the project changed, meanwhile.
    await s.buildPlan(taskId, plan, () => {
      assertIdle()
      if (s !== session) throw new Error('That project is not open.')
    })
  })
  const pdf = pdfHandlers({ store: attachments, session: requireSession, caller: currentCaller })
  handle('pdf:attachPath', (path, file) => pdf.attachPath(path, file))
  handle('pdf:uploadBegin', (path, name, bytes) => pdf.uploadBegin(path, name, bytes))
  handle('pdf:uploadChunk', (uploadId, index, base64) => pdf.uploadChunk(uploadId, index, base64))
  handle('pdf:uploadEnd', (uploadId) => pdf.uploadEnd(uploadId))
  handle('pdf:remove', (path, id) => pdf.remove(path, id))
  const projectFiles = projectFileHandlers({ session: requireSession, openedHere: (root) => store.openedHere(root) })
  handle('files:list', (path, dir) => projectFiles.list(path, dir))
  handle('files:read', (path, rel) => projectFiles.read(path, rel))
  handle('task:stop', (path) => requireSession(path).stop())
  // The skills are read next to the overview, and a failed read never fails the overview: it is said in `skills.reason`.
  handle('re:overview', (model) => withPlainErrors(() => reOverviewWithSkills(client, typeof model === 'string' && model ? model : undefined)))
  handle('re:setKit', (kitDir) => {
    // A run's tasks were planned from the kit it started with (and nothing changes under the queue either).
    assertIdle()
    return withPlainErrors(() => client.setReKit(kitDir))
  })
  handle('batch:state', () => batch.state())
  handle('batch:start', (path, label, options, record, rentalOk) => {
    // A batch run and the queue never run together, nor with a coding practice run or a save to GitHub.
    queue.assertIdle()
    coding.assertIdle()
    github.assertIdle()
    return batch.start(path, label, options, record, typeof rentalOk === 'boolean' ? rentalOk : undefined)
  })
  handle('batch:stop', (mode) => batch.stop(mode))
  handle('queue:state', (path) => queue.state(path))
  handle('queue:add', (path, text, parts) => queue.add(path, text, pointedArgument(parts, currentCaller())))
  handle('queue:remove', (path, id) => queue.remove(path, id))
  handle('queue:move', (path, id, delta) => queue.move(path, id, delta))
  // A client that sends no yes is too old to ask for one: a model off this computer is then refused (see QueueRunner.start).
  handle('queue:start', (path, offMachineOk) => {
    coding.assertIdle()
    github.assertIdle()
    return queue.start(path, typeof offMachineOk === 'boolean' ? offMachineOk : undefined)
  })
  handle('queue:pause', (path) => queue.pause(path))
  handle('queue:stop', (path) => queue.stop(path))
  handle('queue:clearDone', (path) => queue.clearDone(path))
  handle('batch:delete', (id) => batch.delete(id))
  handle('re:start', async (path, req) => {
    assertIdle()
    const s = requireSession(path)
    if (s.isRunning) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    // Decides whether the task gets skills, too (a practice task that asks for them and cannot have them is refused here).
    const t = await withPlainErrors(() => buildReTask(req, s.root, client))
    // Preparing the copy takes a moment: a batch run or another task may have started meanwhile.
    assertIdle()
    if (s !== session) throw new Error('The project was closed.')
    s.start(t.text, { shown: t.shown, re: t.info })
  })
  handle('task:answer', (path, id, answer) => requireSession(path).answer(id, answerArgument(answer, currentCaller())))
  handle('task:note', (path, text, interrupt) => requireSession(path).addNote(text, interrupt))
  handle('task:cancelNote', (path, id) => requireSession(path).cancelNote(id))
  handle('task:interrupt', (path) => requireSession(path).interrupt())
  handle('task:undo', async (path, taskId) => {
    assertIdle()
    const s = requireSession(path)
    const r = runner
    // The app is stopped inside the session's reservation (see ProjectSession.undo): a project switch while it stops is refused.
    await s.undo(taskId, async () => void (await r?.stop()))
    if (s === session) projectChanged()
    return stateOf(s)
  })
  handle('task:bringBack', async (path, noticeId) => {
    assertIdle()
    const s = requireSession(path)
    const r = runner
    await s.bringBack(noticeId, async () => void (await r?.stop()))
    if (s === session) projectChanged()
    return stateOf(s)
  })
  handle('task:deleteItem', async (path, itemId) => {
    assertIdle()
    const s = requireSession(path)
    await s.deleteItem(itemId, currentCaller() !== WINDOW_CALLER)
    if (s === session) projectChanged()
    return stateOf(s)
  })
  handle('task:redo', async (path, taskId, text) => {
    assertIdle()
    const s = requireSession(path)
    const r = runner
    await s.redo(taskId, text, async () => {
      if (s.data.tasks.at(-1)?.files.length && !s.data.tasks.at(-1)?.undone) await r?.stop()
      else await r?.closePreview()
    })
    if (s === session) projectChanged()
    return stateOf(s)
  })
  handle('review:start', (path, taskId) => {
    assertIdle()
    return requireSession(path).secondLook(String(taskId))
  })
  handle('review:stop', (path) => {
    assertIdle()
    requireSession(path).stopReview()
  })
  handle('review:fix', (path, taskId) => {
    assertIdle()
    requireSession(path).fixReview(String(taskId))
  })
  handle('task:stepOutput', (path, taskId, stepId) => stepOutput(requireSession(path).data.tasks, taskId, stepId))
  handle('files:diff', async (path, taskId, rel) => {
    // Read before any await. The phone sees only files the task changed, and never a sensitive one; the window as before.
    // Errors to the phone are plain sentences, and the answer is dropped when the project was closed or switched meanwhile.
    const fromPhone = currentCaller() !== WINDOW_CALLER
    if (fromPhone) return phoneDiff(requireSession, path, taskId, rel)
    return requireSession(path).diff(taskId, rel)
  })
  handle('project:setMemory', async (path, text) => {
    await requireSession(path).setMemory(text)
    projectChanged()
  })

  const computerOnly = (): void => {
    if (currentCaller() !== WINDOW_CALLER) throw new Error('That can only be done on the computer.')
  }
  /**
   * Gets the project ready for a task that needs it to itself: stops the owner's app (it holds its files and port) and
   * closes the preview. `check` sees the app as it was, and may still refuse before anything is stopped.
   */
  const stopAppFor = async (path: string, check?: (before: RunState) => void): Promise<{ s: ProjectSession; before: RunState }> => {
    assertIdle()
    const s = requireSession(path)
    if (s.isRunning) throw new Error('A task is already running. Wait for it to finish or press Stop.')
    // Before the app is stopped for a task that could not start anyway (a second look goes on for minutes).
    if (s.busyWith) throw new Error(`Wait for ${s.busyWith} to finish first.`)
    const r = requireRunner(path)
    const before = r.get()
    check?.(before)
    await r.stop()
    // The project may have been switched while the app stopped, or other work (a save to GitHub) started.
    if (s !== session || s.isClosed) throw new Error('The project was closed.')
    assertIdle()
    return { s, before }
  }
  /** Undo, "Run again" and "Bring it back" replace the files the app would run from. A second look only reads them. */
  const assertFilesStay = (path: string): void => {
    const s = requireSession(path)
    if (s.busyWith && s.busyWith !== REVIEW_BUSY) throw new Error(`Wait for ${s.busyWith} to finish first.`)
  }
  handle('run:state', (path) => requireRunner(path).get())
  handle('run:start', (path) => {
    if (shuttingDown) throw new Error('The app is closing.')
    github.assertIdle()
    assertFilesStay(path)
    // Two copies on the screen would get in each other's way, and the owner could not tell which one is being clicked in.
    if (desktopCheckRunning()) throw new Error("I'm trying out your app right now. Wait until its window has closed, or press Stop, then run it.")
    const s = requireSession(path)
    if (s.buildingApp) throw new Error("I'm building your app right now, to try it out. Wait until that is done, or press Stop, then run it.")
    const { runCommand, runCommandByOwner } = s.data
    // The preview is for whoever sits at this computer. From the phone a page opens in the computer's browser, which is
    // also what the phone then says; and a batch run has the project to itself.
    const inPreview = currentCaller() === WINDOW_CALLER && !batch.active
    return requireRunner(path).start(runCommand, runCommandByOwner === true, inPreview)
  })
  handle('run:preview', (path) => {
    computerOnly()
    if (shuttingDown) throw new Error('The app is closing.')
    github.assertIdle()
    batch.assertIdle()
    assertFilesStay(path)
    return requireRunner(path).openPreview()
  })
  handle('run:openInBrowser', (path) => {
    computerOnly()
    return requireRunner(path).openInBrowser()
  })
  handle('run:point', async (path) => {
    computerOnly()
    if (shuttingDown) throw new Error('The app is closing.')
    const s = requireSession(path)
    const comeForward = (): void => {
      if (!mainWindow || isBackgroundMode()) return
      if (mainWindow.isMinimized()) mainWindow.restore()
      mainWindow.show()
      mainWindow.focus()
    }
    const part = await requireRunner(path).point()
    // Another project was opened: nothing here is about that one.
    if (s !== session || s.isClosed) return { message: null }
    if ('message' in part) {
      // It is said in the main window, and the owner may still be looking at the page. In another program they are left alone.
      const at = BrowserWindow.getFocusedWindow()
      if (part.message && at && at !== mainWindow) comeForward()
      return part
    }
    const { element, picture } = part
    // Without its picture the part is still told in words.
    const stored = picture && (await attachments.addScreenshot(s.root, { ...picture, bytes: picture.data, ext: picture.mime === 'image/png' ? 'png' : 'jpg' }, 'Part of your page').catch(() => null))
    if (s !== session || s.isClosed) return { message: null }
    // The owner goes on in the message box.
    comeForward()
    return { element: stored ? { ...element, picture: stored.id } : element }
  })
  handle('run:cancelPoint', (path) => {
    computerOnly()
    requireRunner(path).cancelPoint()
  })
  handle('run:pointPicture', async (path, id) => {
    computerOnly()
    const found = typeof id === 'string' ? await attachments.readImage(requireSession(path).root, id) : null
    return found && `data:${found.mime};base64,${found.data.toString('base64')}`
  })
  handle('run:stop', (path) => requireRunner(path).stop())
  handle('run:setCommand', async (path, command) => {
    const s = requireSession(path)
    s.data.runCommand = command?.trim() || null
    s.data.runCommandByOwner = !!s.data.runCommand
    await s.saveNow()
    if (!s.data.runCommand) requireRunner(path).forgetCommand()
    projectChanged()
    return requireRunner(path).get()
  })
  handle('run:askAgent', (path) => {
    assertIdle()
    return requireSession(path).start('How do I run this app?', { howToRun: true })
  })
  handle('run:fix', async (path) => {
    const { s, before } = await stopAppFor(path)
    // The page in the preview often shows what the error in the output did: one task gets both.
    s.start(pageHasProblems(before.preview) ? fixPageTask({ ...before, ...before.preview }) : fixRunTask(before), { shown: FIX_RUN_SHOWN })
  })
  handle('run:fixPage', async (path) => {
    computerOnly()
    const { s, before } = await stopAppFor(path, ({ preview }) => {
      if (!preview?.open) throw new Error('The preview is closed. Open your page again, then press Fix this.')
      if (!pageHasProblems(preview)) throw new Error('The page shows no problems any more.')
    })
    s.start(fixPageTask({ ...before, ...before.preview! }), { shown: FIX_PAGE_SHOWN })
  })
  handle('run:share', async (path) => {
    const { s } = await stopAppFor(path)
    s.start(SHARE_TASK, { shown: SHARE_SHOWN, share: true })
  })
  handle('run:check', async (path) => {
    const { s } = await stopAppFor(path)
    s.start(CHECK_TASK, { shown: CHECK_SHOWN, check: true })
  })
  handle('run:fixCheck', (path, taskId) => {
    assertIdle()
    requireSession(path).startFixCheck(String(taskId))
  })
  // Fine while a task runs (the owner looks at how it is coming along): only the check window itself is taken in turns.
  const appShot = appShotHandler({ files: projectFiles, runState: (path) => requireRunner(path).get(), previewPage: (path) => requireRunner(path).previewPage(), shot: pageGate.shot })
  handle('run:screenshot', (path, view) => {
    coding.assertIdle()
    return appShot(path, view)
  })

  // ---- Saved checks (the list and Run/Delete are on this computer only; see remote/server.ts) ----
  handle('checks:list', (path) => requireSession(path).listChecks())
  handle('checks:run', (path, ids) => {
    assertIdle()
    requireSession(path).runChecksNow(ids)
  })
  handle('checks:delete', (path, id) => requireSession(path).deleteCheck(id))
  handle('checks:changedOnPurpose', (path, taskId) => requireSession(path).changedOnPurpose(taskId))

  // ---- Save to GitHub: this computer's window only (also refused for the phone in remote/server.ts) ----
  const githubTarget = (path: string): SaveTarget => {
    if (currentCaller() !== WINDOW_CALLER) throw new Error('That can only be done on the computer.')
    const s = requireSession(path)
    return { root: s.root, data: s.data, persist: () => s.saveNow() }
  }
  /** A save starts (or is sent) only when nothing else runs: no task, batch run, queue, Undo/Redo/Delete or check. */
  const githubIdle = (path: string): ProjectSession => {
    assertIdle()
    const s = requireSession(path)
    if (s.isRunning) throw new Error('A task is running. Wait for it to finish or press Stop, then save to GitHub.')
    if (s.busyWith) throw new Error(`Wait for ${s.busyWith} to finish first.`)
    return s
  }
  handle('github:status', (path) => github.status(githubTarget(path)))
  handle('github:prepare', (path, name) => {
    const target = githubTarget(path)
    githubIdle(path)
    return github.prepare(target, name)
  })
  handle('github:save', async (path, planId) => {
    const target = githubTarget(path)
    const s = githubIdle(path)
    const saved = await github.save(target, planId)
    const link = `[${saved.fullName}](${saved.url})`
    s.postNotice(`Saved to GitHub: ${link} (private).${saved.warning ? ` ${saved.warning}` : ''}`, saved.warning ? 'warn' : 'ok')
    return saved
  })
  handle('github:leaveOut', (path, file, leave) => github.setLeftOut(githubTarget(path), file, leave))

  // ---- Coding practice: the phone reads the kit and the runs; starting, stopping and deleting is this computer's only ----
  handle('coding:kit', () => coding.readKit())
  handle('coding:state', () => coding.state())
  handle('coding:start', (selection, attempts, offMachineOk) => {
    computerOnly()
    return coding.start(selection, attempts, typeof offMachineOk === 'boolean' ? offMachineOk : undefined)
  })
  handle('coding:stop', (mode) => {
    computerOnly()
    return coding.stop(mode === 'now' ? 'now' : 'after')
  })
  handle('coding:delete', (id) => {
    computerOnly()
    return coding.delete(String(id), (runId, keys) => removeRunFolders(userData, practiceRoot, runId, { keys }))
  })

  // ---- Lifecycle ----
  // A run cut off by a crash: the owner's project is opened again (before the window, which then shows it).
  await codingStore.load().catch((e) => console.error('[coding] could not read the runs:', e))
  await coding.recover().catch((e) => console.error('[coding] could not reopen the project after a cut-off run:', e))
  // Practice folders older than 30 days go, with their project data and Undo snapshots. Project switches wait
  // (whileRemoving), and the open project's folder is never one of them.
  startCleanup = coding.whileRemoving(() => cleanupPractice({
    userData,
    practiceRoot,
    now: Date.now(),
    openProject: () => session?.root ?? null,
    startedAt: (id) => codingStore.get(id)?.createdAt,
    keysOf: (id) => {
      const run = codingStore.get(id)
      return run ? practiceKeys(practiceRoot, run) : []
    },
    runs: () =>
      codingStore.list().map((r) => ({
        id: r.id,
        startedAt: r.createdAt,
        keys: practiceKeys(practiceRoot, r),
        done: r.items.every((i) => !i.folder || i.folderGone)
      }))
  }))
    .then((gone) => codingStore.markFoldersGone(gone))
    .catch((e) => console.error('[coding] clean-up:', e))
  // ---- "Tell me when you need me" (a notification and a flashing taskbar button) ----
  const attention = new Attention({
    window: () => mainWindow,
    supported: () => Notification.isSupported(),
    create: (options) => new Notification(options),
    enabled: () => settings.get().notifyWhenNeeded,
    background: () => isBackgroundMode(),
    closing: () => shuttingDown
  })
  onBroadcast((channel, payload) => {
    // broadcast() calls its listeners one after another: a throw here must not reach the others or the agent.
    try {
      attention.onBroadcast(channel, payload)
    } catch (err) {
      console.error('[attention]', err)
    }
  })

  mainWindow = createWindow(settings.get().theme, () => shuttingDown)
  mainWindow.on('focus', () => attention.dismiss())
  // Back from RulZ LLM Suite, where the owner may just have started the server or loaded a model: shown at once.
  mainWindow.on('focus', () => modelPoll.now())
  // Quitting can take a few seconds after the window is gone (see before-quit): nothing may use it then.
  // Closing the main window quits, even while a hidden page-check window (check_page) is still open: that window
  // would otherwise keep the app alive, so window-all-closed would not fire. Quitting goes through before-quit.
  mainWindow.on('closed', () => {
    mainWindow = null
    app.quit()
  })
  void connect()
  void phone.start()
  awake.sync()

  app.on('second-instance', (_e, _argv, _cwd, data) => {
    // A second copy started with RULZ_BACKGROUND (an agent testing the app) must not bring the window to the front.
    if (!mainWindow || sentInBackground(data)) return
    if (mainWindow.isMinimized()) mainWindow.restore()
    mainWindow.focus()
  })
  app.on('window-all-closed', () => app.quit())

  // Quitting waits (up to QUIT_WAIT_MS) for the running task to stop and the project to be saved,
  // so its final state (the task marked stopped, its last steps) isn't lost. The first before-quit
  // is held back while that happens; the quit that follows goes through.
  let readyToQuit = false
  const shutDown = async (): Promise<void> => {
    // An app that is being tried out is ended first, with everything it started: that can take longer than the rest.
    const deadline = Date.now() + (desktopCheckRunning() ? APP_CHECK_QUIT_WAIT_MS : QUIT_WAIT_MS)
    // At once, not after the waits below: the owner closed the app. The runner's stop() waits for it (a second at most).
    void runner?.closePreview()
    // A run going now is left as stopped, its task in progress as not tried (see BatchRunner.stop).
    batch.stop('now')
    // The same for a coding practice run: it reopens nothing now (the project to go back to stays on disk for the next
    // start), and it is waited for (a while) before the session is closed, so it never works on a closed session.
    coding.appClosing()
    let codingTimer: NodeJS.Timeout | undefined
    await Promise.race([coding.idle(), new Promise((r) => (codingTimer = setTimeout(r, Math.min(CODING_QUIT_WAIT_MS, Math.max(0, deadline - Date.now() - 1000)))))])
    clearTimeout(codingTimer)
    const s = session
    // Before the task is stopped: the queue is left paused as "the app was closed", and the computer may sleep again.
    queue.dispose()
    const closeSession = async (): Promise<void> => {
      if (!s) return
      s.stop()
      // The task's own clean-up marks it stopped and saves; wait for that (leaving time for the
      // last save) before closing the session, which stops background commands and saves again.
      // An undo, or bringing one back, is waited for too: its files are changed before the project is saved with it.
      while ((s.isRunning || s.restoring) && Date.now() < deadline - 500) {
        // Again: "Run again" starts its task once the files are back.
        s.stop()
        await new Promise((r) => setTimeout(r, 50))
      }
      await s.close()
    }
    // switcher.cleanupDone(): a project closed just before (a switch still stopping its app or saving) is waited for too.
    const work = Promise.allSettled([githubRunner.dispose(), runner?.stop(), closeSession(), switcher.cleanupDone(), toolServers.dispose(), phone.dispose(), attachments.cancelAll(), batch.idle().then(() => batch.flush()), coding.idle().then(() => coding.flush())])
    let timer: NodeJS.Timeout | undefined
    await Promise.race([work, new Promise((r) => (timer = setTimeout(r, Math.max(0, deadline - Date.now()))))])
    clearTimeout(timer)
  }
  app.on('before-quit', (e) => {
    if (readyToQuit) return
    e.preventDefault()
    if (shuttingDown) return
    shuttingDown = true
    void shutDown()
      .catch(() => undefined)
      .finally(() => {
        readyToQuit = true
        app.quit()
      })
  })
}

if (gotLock) void main()
