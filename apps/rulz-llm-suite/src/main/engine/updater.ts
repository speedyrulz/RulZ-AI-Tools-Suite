// The llama.cpp updater (Settings, Engine). It fast-forwards the user's llama.cpp checkout to the newest b<N> build
// release, builds llama-server into a new folder with the CMake options of the build in use, tests it, and switches
// the app to it on request; the previous build is kept, so Switch back is one click. The build in use is never
// touched, and the engine setting only changes once the new build has started and reported itself.
// Everything that runs a program, reads the disk or the network is injected, so the tests fake git, cmake and the exe.
import { spawn as nodeSpawn } from 'node:child_process'
import { existsSync, promises as fsp } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import type {
  EngineBuildRecord,
  EngineCleanupItem,
  EngineSwitchResult,
  EngineSwitchTarget,
  EngineUpdateCheck,
  EngineUpdateStartRequest,
  EngineUpdateStatus
} from '@shared/engineUpdate'
import type { AppSettings, EngineInfo } from '@shared/types'
import type { ModelGateLike } from '../modelGate'
import type { CheckoutLock } from './checkoutLock'
import { parseDevices, parseVersion } from './engine'
import { killTree as nodeKillTree, runCapture, type CaptureResult } from './process'

const EXE_NAME = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
const RELEASES_URL = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30'
const UPSTREAM_URL = 'https://github.com/ggml-org/llama.cpp.git'
const GITHUB_HEADERS = { Accept: 'application/vnd.github+json', 'User-Agent': 'rulz-llm-suite', 'X-GitHub-Api-Version': '2022-11-28' }
/** Log lines kept for the window (the build prints thousands). */
const LOG_MAX = 3000
/** Output kept per process for error messages. */
const OUTPUT_MAX = 64 * 1024
const MIN = 60_000

// ---------- Pure helpers ----------

/** The highest b<N> release in a GitHub releases list; drafts and other tag series (v1.1.1) are skipped. */
export function pickNewestBuildRelease(list: unknown): { tag: string; build: number } | null {
  if (!Array.isArray(list)) return null
  let best: { tag: string; build: number } | null = null
  for (const r of list) {
    const rel = r as { tag_name?: unknown; draft?: unknown } | null
    if (!rel || rel.draft === true || typeof rel.tag_name !== 'string') continue
    const m = /^b(\d+)$/.exec(rel.tag_name)
    if (!m) continue
    const build = Number(m[1])
    if (Number.isSafeInteger(build) && (!best || build > best.build)) best = { tag: rel.tag_name, build }
  }
  return best
}

/** Build number and commit from llama-server's version text ("1.0.0-dev (build 12681, commit d141011c2)" or "12681 (d141011c2)"). */
export function parseBuild(version: string | undefined | null): { build: number | null; commit: string | null } {
  const v = version ?? ''
  const m = /\bbuild:?\s+(\d+)(?:,\s*commit\s+([0-9a-f]+))?/i.exec(v) ?? /^\s*(\d+)\s*\(([0-9a-f]+)\)/i.exec(v)
  return { build: m ? Number(m[1]) : null, commit: m?.[2] ?? null }
}

/** `<checkout>\build-cuda-b<N>`, or with -2, -3… when that folder exists. */
export function nextBuildFolder(checkout: string, build: number, exists: (p: string) => boolean): string {
  const base = join(checkout, `build-cuda-b${build}`)
  if (!exists(base)) return base
  for (let i = 2; ; i++) {
    const dir = `${base}-${i}`
    if (!exists(dir)) return dir
  }
}

export interface CacheEntry {
  name: string
  type: string
  value: string
}

/** The entries of a CMakeCache.txt, in file order. */
export function parseCMakeCache(text: string): CacheEntry[] {
  const out: CacheEntry[] = []
  for (const line of text.split(/\r?\n/)) {
    if (!line || line.startsWith('//') || line.startsWith('#')) continue
    const m = /^([A-Za-z_][\w.+-]*):([A-Z_]+)=(.*)$/.exec(line)
    if (m) out.push({ name: m[1], type: m[2], value: m[3] })
  }
  return out
}

const COPIED_TYPES = new Set(['BOOL', 'STRING', 'UNINITIALIZED'])
/** Entries that would pin the old build's number or commit into the new one. */
const VERSION_LIKE = /(^|_)(BUILD_NUMBER|BUILD_COMMIT|COMMIT|VERSION)(_|$)/

/**
 * The cmake configure arguments for a new build folder, from the build in use's CMakeCache.txt: GGML_* and LLAMA_*
 * entries of type BOOL, STRING or UNINITIALIZED, CMAKE_CUDA_ARCHITECTURES, and the generator, platform and toolset.
 * Each value is one argument (no shell), so "q4_0-q4_0;q8_0-q8_0" stays whole. Only Visual Studio generators: cmake is
 * started directly, without the Developer Command Prompt that Ninja or NMake would need.
 */
export function cmakeArgsFromCache(text: string, sourceDir: string, buildDir: string): { args: string[]; cmake: string | null } | { error: string } {
  const entries = parseCMakeCache(text)
  const get = (name: string): string => entries.find((e) => e.name === name)?.value ?? ''
  const generator = get('CMAKE_GENERATOR')
  if (!generator) return { error: 'The CMakeCache.txt of the build in use names no generator, so its options cannot be copied.' }
  if (!/^Visual Studio \d+/.test(generator)) {
    return { error: `The build in use was made with the "${generator}" generator. The updater only builds with a Visual Studio generator, because it starts cmake without a Developer Command Prompt.` }
  }
  const args = ['-S', sourceDir, '-B', buildDir, '-G', generator]
  const platform = get('CMAKE_GENERATOR_PLATFORM')
  if (platform) args.push('-A', platform)
  const toolset = get('CMAKE_GENERATOR_TOOLSET')
  if (toolset) args.push('-T', toolset)
  for (const e of entries) {
    const wanted = (/^(GGML|LLAMA)_/.test(e.name) && !VERSION_LIKE.test(e.name)) || e.name === 'CMAKE_CUDA_ARCHITECTURES'
    if (!wanted || !COPIED_TYPES.has(e.type)) continue
    args.push(e.type === 'UNINITIALIZED' ? `-D${e.name}=${e.value}` : `-D${e.name}:${e.type}=${e.value}`)
  }
  return { args, cmake: get('CMAKE_COMMAND') || null }
}

/** True for github.com/ggml-org/llama.cpp in its https and ssh forms, with or without .git. */
export function isUpstreamUrl(url: string): boolean {
  return /^(?:https?:\/\/(?:[^@/]+@)?github\.com\/|git@github\.com:|ssh:\/\/git@github\.com\/)ggml-org\/llama\.cpp(?:\.git)?\/?$/i.test(url.trim())
}

/** Remote name → fetch URL, from `git remote -v`. */
export function parseRemotes(output: string): Map<string, string> {
  const out = new Map<string, string>()
  for (const line of output.split(/\r?\n/)) {
    const m = /^(\S+)\s+(\S+)\s+\(fetch\)\s*$/.exec(line.trim())
    if (m) out.set(m[1], m[2])
  }
  return out
}

/** The folder with CMakeCache.txt above the exe (the build folder) and the one with .git and CMakeLists.txt above that. */
export function locateCheckout(exePath: string, exists: (p: string) => boolean): { checkout: string; buildDir: string } | null {
  let dir = dirname(exePath)
  let buildDir: string | null = null
  for (let level = 0; level < 10; level++) {
    if (!buildDir) {
      if (exists(join(dir, 'CMakeCache.txt'))) buildDir = dir
    } else if (exists(join(dir, '.git')) && exists(join(dir, 'CMakeLists.txt'))) {
      return { checkout: dir, buildDir }
    }
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return null
}

/** Same folder or file, Windows-style (case and slashes ignored). */
export function samePath(a: string, b: string): boolean {
  const n = (p: string): string => resolve(p).replace(/[\\/]+$/, '').toLowerCase()
  return n(a) === n(b)
}

/** `child` is `parent` or inside it. */
function isInside(child: string, parent: string): boolean {
  const rel = relative(resolve(parent).toLowerCase(), resolve(child).toLowerCase())
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

// ---------- Processes ----------

export interface ProcResult {
  code: number | null
  /** Combined stdout and stderr (the last OUTPUT_MAX characters), for the log and error messages. */
  output: string
  /** stdout alone, for parsing (a git warning on stderr must not change a count or a yes/no). */
  stdout: string
}

export interface ProcHandle {
  pid: number | undefined
  done: Promise<ProcResult>
}

export type SpawnProc = (
  command: string,
  args: string[],
  opts: { cwd: string; env?: NodeJS.ProcessEnv; onLine?: (line: string) => void; timeoutMs?: number }
) => ProcHandle

/** Starts a program directly (argument array, no shell) and streams its output by lines. */
export const spawnProc: SpawnProc = (command, args, opts) => {
  let output = ''
  let stdout = ''
  let partial = ''
  const child = nodeSpawn(command, args, { cwd: opts.cwd, env: opts.env ?? process.env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
  const take = (d: Buffer): void => {
    const text = d.toString()
    output = (output + text).slice(-OUTPUT_MAX)
    if (!opts.onLine) return
    const lines = (partial + text).split(/\r?\n/)
    partial = lines.pop() ?? ''
    for (const l of lines) if (l.trim()) opts.onLine(l)
  }
  child.stdout.on('data', (d: Buffer) => {
    stdout = (stdout + d.toString()).slice(-OUTPUT_MAX)
    take(d)
  })
  child.stderr.on('data', take)
  const done = new Promise<ProcResult>((res) => {
    let settled = false
    const finish = (code: number | null, extra = ''): void => {
      if (settled) return
      settled = true
      if (timer) clearTimeout(timer)
      if (partial.trim()) opts.onLine?.(partial)
      res({ code, output: output + extra, stdout })
    }
    const timer = opts.timeoutMs
      ? setTimeout(() => {
          nodeKillTree(child.pid)
          finish(null, '\n[timed out]')
        }, opts.timeoutMs)
      : null
    child.on('error', (err) => finish(null, `\n${err.message}`))
    child.on('close', (code) => finish(code))
  })
  return { pid: child.pid, done }
}

async function dirSizeOf(dir: string): Promise<number> {
  let total = 0
  const walk = async (d: string): Promise<void> => {
    let entries: import('node:fs').Dirent[]
    try {
      entries = await fsp.readdir(d, { withFileTypes: true })
    } catch {
      return
    }
    for (const e of entries) {
      const p = join(d, e.name)
      if (e.isDirectory()) await walk(p)
      else if (e.isFile()) total += await fsp.stat(p).then((s) => s.size, () => 0)
    }
  }
  await walk(dir)
  return total
}

// ---------- The updater ----------

export interface UpdaterFs {
  exists: (p: string) => boolean
  readText: (p: string) => Promise<string>
  dirSize: (p: string) => Promise<number>
}

export interface UpdaterDeps {
  engine: { getInfo: (refresh?: boolean) => Promise<EngineInfo>; setSwitching: (on: boolean) => void }
  settings: { get: () => AppSettings; update: (patch: Partial<AppSettings>) => Promise<AppSettings> }
  gate: ModelGateLike
  instances: { localActivity: () => string[]; unloadAllLocal: () => Promise<void> }
  checkoutLock: CheckoutLock
  /** Sends a folder to the Recycle Bin (Electron's shell.trashItem). */
  trash: (path: string) => Promise<void>
  onStatus: (status: EngineUpdateStatus) => void
  onLog: (line: string) => void
  /** After a switch (or its undo) changed the engine in use. */
  onEngineChanged?: (info: EngineInfo) => void
  spawn?: SpawnProc
  /** Runs the new llama-server briefly (--version, --list-devices). */
  runExe?: (exe: string, args: string[], cwd: string) => Promise<CaptureResult>
  killTree?: (pid: number | undefined, sync?: boolean) => void
  fetch?: typeof fetch
  fs?: UpdaterFs
  env?: () => NodeJS.ProcessEnv
  now?: () => number
}

/** A refusal before anything was changed: its message is shown as it is. */
class Refusal extends Error {}

interface Inspection {
  info: EngineInfo
  check: EngineUpdateCheck
  /** Set when `check.checkout` is. */
  cacheText: string
  remotes: Map<string, string>
}

export class EngineUpdater {
  private running = false
  private switching = false
  private step = ''
  private cancelable = false
  /** The cmake process of the running update. */
  private proc: { pid: number | undefined; cancelled: boolean } | null = null
  private cancelled = false
  private outcome: EngineUpdateStatus['outcome'] = null
  private check: EngineUpdateCheck | null = null
  private log: string[] = []
  private currentExeDir: string | null = null
  private readonly fs: UpdaterFs
  private readonly spawn: SpawnProc
  private readonly runExe: (exe: string, args: string[], cwd: string) => Promise<CaptureResult>
  private readonly killTree: (pid: number | undefined, sync?: boolean) => void

  constructor(private readonly deps: UpdaterDeps) {
    this.fs = deps.fs ?? { exists: existsSync, readText: (p) => fsp.readFile(p, 'utf8'), dirSize: dirSizeOf }
    this.spawn = deps.spawn ?? spawnProc
    this.runExe = deps.runExe ?? ((exe, args, cwd) => runCapture(exe, args, cwd, 30_000))
    this.killTree = deps.killTree ?? nodeKillTree
  }

  /** At app start: a build left in `building` (the app closed or crashed meanwhile) becomes failed. */
  async init(): Promise<void> {
    const builds = this.deps.settings.get().engineBuilds
    if (!builds.some((b) => b.state === 'building')) return
    await this.deps.settings.update({
      engineBuilds: builds.map((b) => (b.state === 'building' ? { ...b, state: 'failed' as const, note: 'Interrupted: the app closed while this build was being made.' } : b))
    })
  }

  isBusy(): boolean {
    return this.running || this.switching
  }

  isSwitching(): boolean {
    return this.switching
  }

  status(): EngineUpdateStatus {
    const s = this.deps.settings.get()
    return {
      running: this.running,
      switching: this.switching,
      step: this.step,
      cancelable: this.cancelable,
      outcome: this.outcome,
      check: this.check,
      builds: s.engineBuilds,
      previousEngineDir: s.previousEngineDir,
      currentExeDir: this.currentExeDir
    }
  }

  /** The status with the engine in use read first. */
  async freshStatus(): Promise<EngineUpdateStatus> {
    await this.readEngine()
    return this.status()
  }

  logLines(): string[] {
    return this.log.slice()
  }

  private emit(): void {
    this.deps.onStatus(this.status())
  }

  private addLog(line: string): void {
    this.log.push(line)
    if (this.log.length > LOG_MAX) this.log.splice(0, this.log.length - LOG_MAX)
    this.deps.onLog(line)
  }

  private setStep(step: string): void {
    this.step = step
    this.addLog(`== ${step}`)
    this.emit()
  }

  private async readEngine(refresh = false): Promise<EngineInfo> {
    const info = await this.deps.engine.getInfo(refresh)
    this.currentExeDir = info.ok && info.exePath ? dirname(info.exePath) : null
    return info
  }

  private env(): NodeJS.ProcessEnv {
    // A credential prompt would hang a git step that cannot be cancelled.
    return { ...(this.deps.env?.() ?? process.env), GIT_TERMINAL_PROMPT: '0', GCM_INTERACTIVE: 'never' }
  }

  /** Runs git in the checkout; `logged` steps show their command and output in the log. */
  private async git(cwd: string, args: string[], opts: { logged?: boolean; timeoutMs?: number } = {}): Promise<ProcResult> {
    if (opts.logged) this.addLog(`> git ${args.join(' ')}`)
    const h = this.spawn('git', args, { cwd, env: this.env(), timeoutMs: opts.timeoutMs ?? 2 * MIN, onLine: opts.logged ? (l) => this.addLog(l) : undefined })
    return h.done
  }

  private async gitOk(cwd: string, args: string[], what: string, opts: { logged?: boolean; timeoutMs?: number } = {}): Promise<string> {
    const r = await this.git(cwd, args, opts)
    if (r.code !== 0) throw new Error(`${what} failed (git ${args[0]}): ${r.output.trim().slice(-600) || `exit code ${r.code}`}`)
    return r.stdout.trim()
  }

  /** `git rev-list --count HEAD`, refused unless it is a plain number. */
  private async commitCount(cwd: string): Promise<number> {
    const text = await this.gitOk(cwd, ['rev-list', '--count', 'HEAD'], 'Counting the commits')
    const n = /^\d+$/.test(text) ? Number(text) : NaN
    if (!Number.isSafeInteger(n)) throw new Error(`git rev-list --count HEAD answered "${text.slice(0, 80)}", not a number.`)
    return n
  }

  private async newestRelease(): Promise<{ tag: string; build: number }> {
    const f = this.deps.fetch ?? fetch
    let res: Response
    try {
      res = await f(RELEASES_URL, { headers: GITHUB_HEADERS })
    } catch (err) {
      throw new Error(`Could not reach GitHub to look up the newest llama.cpp release: ${(err as Error).message}`)
    }
    if (res.status === 403 || res.status === 429) throw new Error('GitHub refused the lookup of the llama.cpp releases (rate limit). Try again in a few minutes.')
    if (!res.ok) throw new Error(`GitHub answered ${res.status} for the llama.cpp releases.`)
    const pick = pickNewestBuildRelease(await res.json())
    if (!pick) throw new Error('None of the newest llama.cpp releases is a b<number> build release.')
    return pick
  }

  /** Read-only: what the update would do. */
  private async inspect(): Promise<Inspection> {
    const info = await this.readEngine()
    const installed = { ...parseBuild(info.version), exePath: info.exePath }
    const check: EngineUpdateCheck = {
      installed,
      checkout: null,
      newest: null,
      newestError: null,
      upstreamRemote: null,
      cmakeArgs: null,
      problem: null,
      updateAvailable: false
    }
    let cacheText = ''
    let remotes = new Map<string, string>()
    try {
      check.newest = await this.newestRelease()
    } catch (err) {
      check.newestError = (err as Error).message
    }
    const problem = async (): Promise<string | null> => {
      if (!info.ok || !info.exePath) return 'llama-server is not working now, so the build to update from is not known. Fix the engine folder first.'
      const loc = locateCheckout(info.exePath, this.fs.exists)
      if (!loc) return 'The llama-server in use was not built from a llama.cpp checkout (no CMakeCache.txt, .git and CMakeLists.txt above it), so it cannot be updated here.'
      const exeRel = relative(loc.buildDir, dirname(info.exePath))
      if (exeRel.startsWith('..') || isAbsolute(exeRel)) return 'The llama-server in use is not inside its build folder.'
      const shallow = await this.git(loc.checkout, ['rev-parse', '--is-shallow-repository'])
      if (shallow.code !== 0) return `git could not read the llama.cpp checkout: ${shallow.output.trim().slice(-300)}`
      if (shallow.stdout.trim() === 'true') return 'The llama.cpp checkout is a shallow clone, so its build numbers are wrong. Clone it in full (git fetch --unshallow) first.'
      const head = await this.commitCount(loc.checkout)
      const branchRun = await this.git(loc.checkout, ['symbolic-ref', '--short', '-q', 'HEAD'])
      const branch = branchRun.code === 0 ? branchRun.stdout.trim() || null : null
      check.checkout = { dir: loc.checkout, buildDir: loc.buildDir, head, branch }
      remotes = parseRemotes(await this.gitOk(loc.checkout, ['remote', '-v'], 'Listing the remotes'))
      check.upstreamRemote = [...remotes].find(([, url]) => isUpstreamUrl(url))?.[0] ?? null
      try {
        cacheText = await this.fs.readText(join(loc.buildDir, 'CMakeCache.txt'))
      } catch (err) {
        return `The CMakeCache.txt of the build in use could not be read: ${(err as Error).message}`
      }
      const folder = nextBuildFolder(loc.checkout, check.newest?.build ?? head, this.fs.exists)
      const cm = cmakeArgsFromCache(cacheText, loc.checkout, folder)
      if ('error' in cm) return cm.error
      check.cmakeArgs = cm.args
      return null
    }
    try {
      check.problem = await problem()
    } catch (err) {
      check.problem = (err as Error).message
    }
    check.updateAvailable = !!check.newest && (installed.build === null || check.newest.build > installed.build)
    return { info, check, cacheText, remotes }
  }

  async checkNow(): Promise<EngineUpdateStatus> {
    this.check = (await this.inspect()).check
    this.emit()
    return this.status()
  }

  /**
   * Starts an update. Everything that can refuse before a change is checked here and thrown as a sentence; the rest
   * runs in the background and ends in `outcome`.
   */
  async start(req: EngineUpdateStartRequest): Promise<EngineUpdateStatus> {
    if (this.running) throw new Error('An update is already running.')
    if (this.switching) throw new Error('The engine is being switched. Try again when it has finished.')
    this.running = true
    this.cancelled = false
    this.outcome = null
    this.log = []
    this.step = 'Checking'
    this.emit()
    let plan: Plan
    try {
      plan = await this.prepare(req)
    } catch (err) {
      this.running = false
      this.step = ''
      this.emit()
      throw err instanceof Error ? new Error(err.message) : err
    }
    void this.run(plan)
    return this.status()
  }

  private async prepare(req: EngineUpdateStartRequest): Promise<Plan> {
    const held = this.deps.checkoutLock.heldBy()
    if (held === 'convert') throw new Refusal('A LoRA conversion is running from the llama.cpp folder. Update when it has finished.')
    const { check, cacheText, remotes } = await this.inspect()
    this.check = check
    if (check.problem) throw new Refusal(check.problem)
    if (!check.newest) throw new Refusal(check.newestError ?? 'The newest llama.cpp release could not be looked up.')
    const co = check.checkout!
    if (check.newest.build !== req.build) throw new Refusal(`The newest release is now ${check.newest.tag}, not b${req.build}. Check again and confirm the new one.`)
    if (!check.updateAvailable) throw new Refusal(`The build in use (b${check.installed.build}) is already the newest release.`)
    if (!co.branch) throw new Refusal('The llama.cpp checkout is not on a branch (detached HEAD). Check out your branch first. Nothing was changed.')
    const dirty = await this.git(co.dir, ['status', '--porcelain', '--untracked-files=no'])
    if (dirty.code !== 0) throw new Refusal(`git could not read the state of the llama.cpp checkout: ${dirty.output.trim().slice(-300)}`)
    if (dirty.stdout.trim()) throw new Refusal('The llama.cpp checkout has uncommitted changes. Commit or stash them first. Nothing was changed.')
    let remote = check.upstreamRemote
    if (!remote) {
      if (!req.addUpstream) throw new Refusal('The llama.cpp checkout has no remote for github.com/ggml-org/llama.cpp. Agree to add it as "upstream" to update.')
      const taken = remotes.get('upstream')
      if (taken) throw new Refusal(`The checkout already has a remote named "upstream" that points at ${taken}, not at ggml-org/llama.cpp. Nothing was changed.`)
      remote = null
    }
    const cm = cmakeArgsFromCache(cacheText, co.dir, '')
    if ('error' in cm) throw new Refusal(cm.error)
    const cmake = cm.cmake && this.fs.exists(cm.cmake) ? cm.cmake : 'cmake'
    return {
      target: check.newest.build,
      tag: check.newest.tag,
      checkout: co.dir,
      exeRel: relative(co.buildDir, dirname(check.installed.exePath!)),
      cacheText,
      remote,
      cmake,
      oldDevices: (await this.readEngine()).devices.length
    }
  }

  private async run(plan: Plan): Promise<void> {
    const warnings: string[] = []
    let record: EngineBuildRecord | null = null
    try {
      // ---- git (not cancelable: a killed merge leaves index.lock behind) ----
      const unlock = this.deps.checkoutLock.take('git')
      if (typeof unlock === 'string') throw new Refusal(unlock)
      let buildNo = plan.target
      let commit = ''
      try {
        let remote = plan.remote
        if (!remote) {
          this.setStep('Adding the upstream remote')
          await this.gitOk(plan.checkout, ['remote', 'add', 'upstream', UPSTREAM_URL], 'Adding the upstream remote', { logged: true })
          remote = 'upstream'
        }
        this.setStep(`Fetching ${plan.tag}`)
        await this.gitOk(plan.checkout, ['fetch', '--no-tags', remote, `refs/tags/${plan.tag}:refs/tags/${plan.tag}`], `Fetching ${plan.tag}`, { logged: true, timeoutMs: 20 * MIN })
        this.setStep(`Moving the checkout to ${plan.tag}`)
        const headIn = await this.git(plan.checkout, ['merge-base', '--is-ancestor', 'HEAD', plan.tag], { logged: true })
        if (headIn.code !== 0 && headIn.code !== 1) throw new Error(`git could not compare HEAD with ${plan.tag}: ${headIn.output.trim().slice(-300)}`)
        if (headIn.code === 1) {
          const tagIn = await this.git(plan.checkout, ['merge-base', '--is-ancestor', plan.tag, 'HEAD'], { logged: true })
          if (tagIn.code === 1) {
            throw new Refusal(`Your llama.cpp branch has its own commits that ${plan.tag} does not have, so it cannot be fast-forwarded. Your branch and files were not changed.`)
          }
          if (tagIn.code !== 0) throw new Error(`git could not compare ${plan.tag} with HEAD: ${tagIn.output.trim().slice(-300)}`)
          buildNo = await this.commitCount(plan.checkout)
          warnings.push(
            `The checkout is already past ${plan.tag}, so it is built as it is (build ${buildNo}). Rentals install the release b${buildNo}, which may not exist; set the rental build on the vast.ai page if a rental fails.`
          )
          this.addLog(`! ${warnings[warnings.length - 1]}`)
        } else {
          await this.gitOk(plan.checkout, ['merge', '--ff-only', plan.tag], `Fast-forwarding to ${plan.tag}`, { logged: true, timeoutMs: 10 * MIN })
          const count = await this.commitCount(plan.checkout)
          if (count !== plan.target) {
            warnings.push(`After the fast-forward the checkout counts ${count} commits, not ${plan.target}, so the new build reports build ${count}, not the release number.`)
            this.addLog(`! ${warnings[warnings.length - 1]}`)
            buildNo = count
          }
        }
        commit = await this.gitOk(plan.checkout, ['rev-parse', '--short=9', 'HEAD'], 'Reading the commit')
      } finally {
        unlock()
      }

      // ---- cmake ----
      const dir = nextBuildFolder(plan.checkout, buildNo, this.fs.exists)
      const cm = cmakeArgsFromCache(plan.cacheText, plan.checkout, dir)
      if ('error' in cm) throw new Refusal(cm.error)
      record = { dir, exeDir: join(dir, plan.exeRel), build: buildNo, commit, createdAt: (this.deps.now ?? Date.now)(), state: 'building', cmakeArgs: cm.args, note: '' }
      // Written before configuring, so a crash leaves a record Clean up finds.
      await this.saveRecord(record)
      const env = { ...(this.deps.env?.() ?? process.env), MSBUILDDISABLENODEREUSE: '1' }
      this.cancelable = true
      this.setStep('Configuring (cmake)')
      this.addLog(`> ${plan.cmake} ${cm.args.map(quoteForLog).join(' ')}`)
      const configured = await this.runCmake(plan.cmake, cm.args, plan.checkout, env, 30 * MIN)
      if (configured === 'cancelled') return await this.endCancelled(record, warnings)
      if (configured.code !== 0) throw new Error(`cmake could not configure the build (${configured.code === null ? 'stopped' : `exit code ${configured.code}`}). See the log.`)
      this.setStep('Building llama-server (cmake --build)')
      const buildArgs = ['--build', dir, '--config', 'Release', '--target', 'llama-server', '-j']
      this.addLog(`> ${plan.cmake} ${buildArgs.map(quoteForLog).join(' ')}`)
      const built = await this.runCmake(plan.cmake, buildArgs, plan.checkout, env, 4 * 60 * MIN)
      if (built === 'cancelled') return await this.endCancelled(record, warnings)
      if (built.code !== 0) throw new Error(`The build failed (${built.code === null ? 'stopped' : `exit code ${built.code}`}). See the log.`)
      this.cancelable = false

      // ---- smoke test ----
      this.setStep('Testing the new build')
      const why = await this.smokeTest(record.exeDir, buildNo, plan.oldDevices)
      if (why) throw new Error(why)
      record = { ...record, state: 'ready', note: warnings.join(' ') }
      await this.saveRecord(record)
      this.outcome = { ok: true, message: `Build ${buildNo} is ready in ${dir}. Switch to it when you like; the build in use stays until then.`, warnings, build: record }
      this.addLog(`== ${this.outcome.message}`)
    } catch (err) {
      const message = (err as Error).message
      if (record) {
        record = { ...record, state: 'failed', note: message }
        await this.saveRecord(record).catch(() => undefined)
      }
      this.outcome = { ok: false, message: record ? `${message} The app keeps using the build it had.` : message, warnings, build: record }
      this.addLog(`!! ${this.outcome.message}`)
    } finally {
      this.running = false
      this.cancelable = false
      this.proc = null
      this.step = ''
      this.emit()
    }
  }

  private async runCmake(cmake: string, args: string[], cwd: string, env: NodeJS.ProcessEnv, timeoutMs: number): Promise<ProcResult | 'cancelled'> {
    if (this.cancelled) return 'cancelled'
    const h = this.spawn(cmake, args, { cwd, env, timeoutMs, onLine: (l) => this.addLog(l) })
    this.proc = { pid: h.pid, cancelled: false }
    const r = await h.done
    this.proc = null
    return this.cancelled ? 'cancelled' : r
  }

  /** Kills the cmake tree (it has closed by now) and sends the half-built folder to the Recycle Bin. */
  private async endCancelled(record: EngineBuildRecord, warnings: string[]): Promise<void> {
    this.cancelable = false
    this.setStep('Removing the half-built folder')
    let trashed = true
    if (this.fs.exists(record.dir)) {
      try {
        await this.deps.trash(record.dir)
      } catch (err) {
        trashed = false
        warnings.push(`The half-built folder ${record.dir} could not be moved to the Recycle Bin (${(err as Error).message}). Clean up offers it later.`)
      }
    }
    if (trashed) await this.removeRecord(record.dir)
    else await this.saveRecord({ ...record, state: 'cancelled', note: 'Cancelled.' })
    this.outcome = { ok: false, message: 'The update was cancelled. The app keeps using the build it had.', warnings, build: null }
    this.addLog(`!! ${this.outcome.message}`)
  }

  /** null when the new exe reports the expected build and at least the devices the build in use sees; else why not. */
  private async smokeTest(exeDir: string, build: number, oldDevices: number): Promise<string | null> {
    const exe = join(exeDir, EXE_NAME)
    if (!this.fs.exists(exe)) return `The build finished but ${exe} is not there.`
    const ver = await this.runExe(exe, ['--version'], exeDir)
    this.addLog(ver.output.trim())
    const got = parseBuild(parseVersion(ver.output)).build
    if (got !== build) return `The new llama-server reports ${got === null ? 'no build number' : `build ${got}`}, not build ${build}.`
    const dev = await this.runExe(exe, ['--list-devices'], exeDir)
    this.addLog(dev.output.trim())
    const n = parseDevices(dev.output).length
    if (n < oldDevices) return `The new llama-server sees ${n} GPU device${n === 1 ? '' : 's'}; the build in use sees ${oldDevices}.`
    return null
  }

  /** Stops the running cmake; refused (false) outside cmake, because the git steps must not be cut short. */
  cancel(): boolean {
    if (!this.running || !this.cancelable) return false
    this.cancelled = true
    if (this.proc) {
      this.proc.cancelled = true
      this.killTree(this.proc.pid)
    }
    this.addLog('!! Cancelling…')
    return true
  }

  /** At app quit: the cmake tree must not outlive the app. The record stays `building` and is marked failed at the next start. */
  disposeSync(): void {
    this.cancelled = true
    if (this.proc) this.killTree(this.proc.pid, true)
  }

  private async saveRecord(record: EngineBuildRecord): Promise<void> {
    const list = this.deps.settings.get().engineBuilds.filter((b) => !samePath(b.dir, record.dir))
    await this.deps.settings.update({ engineBuilds: [...list, record] })
    this.emit()
  }

  private async removeRecord(dir: string): Promise<void> {
    await this.deps.settings.update({ engineBuilds: this.deps.settings.get().engineBuilds.filter((b) => !samePath(b.dir, dir)) })
  }

  // ---------- Switch ----------

  /**
   * Switches the engine to a ready build or back to the previous one. Holds the model gate for the whole switch, and
   * refuses while a model on this PC is loaded or loading unless `unloadFirst`. The setting only stays changed when the
   * new exe answers from the expected folder; otherwise the old value comes back.
   */
  async switchTo(target: EngineSwitchTarget, unloadFirst: boolean): Promise<EngineSwitchResult> {
    const fail = (error: string): EngineSwitchResult => ({ ok: false, error })
    if (this.running) return fail('An update is running. Switch when it has finished.')
    if (this.switching) return fail('A switch is already running.')
    const s = this.deps.settings.get()
    let exeDir: string
    if (target.kind === 'build') {
      const rec = s.engineBuilds.find((b) => typeof target.dir === 'string' && samePath(b.dir, target.dir))
      if (!rec || rec.state !== 'ready') return fail('That build is not a finished, tested build.')
      exeDir = rec.exeDir
    } else {
      if (!s.previousEngineDir) return fail('There is no previous build to switch back to.')
      exeDir = s.previousEngineDir
    }
    const expected = join(exeDir, EXE_NAME)
    if (!this.fs.exists(expected)) return fail(`${expected} is not there any more.`)
    const release = this.deps.gate.take('engine:switch')
    if (typeof release === 'string') return fail(release)
    this.switching = true
    this.emit()
    try {
      let busy = this.deps.instances.localActivity()
      if (busy.length) {
        if (!unloadFirst) return { ok: false, needsUnload: busy }
        await this.deps.instances.unloadAllLocal()
        busy = this.deps.instances.localActivity()
        if (busy.length) return fail(`Still loaded or loading on this PC: ${busy.join(', ')}. Nothing was switched.`)
      }
      this.deps.engine.setSwitching(true)
      const before = await this.readEngine()
      const prevSetting = this.deps.settings.get().enginePath
      const prevPrevious = this.deps.settings.get().previousEngineDir
      const prevDir = before.ok && before.exePath ? dirname(before.exePath) : ''
      if (prevDir && samePath(prevDir, exeDir)) return fail('That build is already in use.')
      // One write: the folder that was actually in use (not the possibly empty setting) becomes the previous one.
      const settings = await this.deps.settings.update({ enginePath: exeDir, previousEngineDir: prevDir || prevPrevious })
      const info = await this.readEngine(true).catch((err: Error): EngineInfo => ({ ok: false, exePath: null, devices: [], searched: [], error: err.message }))
      if (!info.ok || !info.exePath || !samePath(info.exePath, expected)) {
        // A missing or broken exe would let auto-detect report the old build as fine; either way the old setting comes back.
        const why = !info.ok ? (info.error ?? 'it did not start') : `the engine answered from ${info.exePath} instead`
        await this.deps.settings.update({ enginePath: prevSetting, previousEngineDir: prevPrevious }).catch(() => undefined)
        const back = await this.readEngine(true).catch(() => null)
        if (back) this.deps.onEngineChanged?.(back)
        return fail(`The build in ${exeDir} could not be used: ${why}. The app keeps the engine it had.`)
      }
      this.deps.onEngineChanged?.(info)
      return { ok: true, info, settings }
    } catch (err) {
      return fail((err as Error).message)
    } finally {
      this.deps.engine.setSwitching(false)
      this.switching = false
      release()
      this.emit()
    }
  }

  // ---------- Clean up ----------

  /** Updater-made folders that are neither in use nor the previous build; the original build is never a record. */
  async cleanupList(): Promise<EngineCleanupItem[]> {
    await this.readEngine()
    const s = this.deps.settings.get()
    const keep = [this.currentExeDir, s.previousEngineDir].filter((d): d is string => !!d)
    const items: EngineCleanupItem[] = []
    for (const b of s.engineBuilds) {
      if (b.state === 'building') continue
      if (keep.some((k) => isInside(k, b.dir))) continue
      // Only folders the updater makes: build-* directly inside a llama.cpp checkout.
      const parent = dirname(b.dir)
      if (!/^build-/i.test(basename(b.dir)) || !this.fs.exists(join(parent, 'CMakeLists.txt')) || !this.fs.exists(join(parent, '.git'))) continue
      const exists = this.fs.exists(b.dir)
      items.push({ dir: b.dir, build: b.build, state: b.state, exists, bytes: exists ? await this.fs.dirSize(b.dir) : 0 })
    }
    return items
  }

  /** Sends the named folders to the Recycle Bin (only ones cleanupList offers) and drops their records. */
  async cleanup(dirs: string[]): Promise<{ removed: string[]; failed: { dir: string; error: string }[] }> {
    if (this.isBusy()) throw new Error('An update or a switch is running. Clean up when it has finished.')
    const offered = await this.cleanupList()
    const removed: string[] = []
    const failed: { dir: string; error: string }[] = []
    for (const d of Array.isArray(dirs) ? dirs : []) {
      const item = typeof d === 'string' ? offered.find((o) => samePath(o.dir, d)) : undefined
      if (!item) {
        failed.push({ dir: String(d), error: 'Not a folder Clean up offers.' })
        continue
      }
      try {
        if (item.exists) await this.deps.trash(item.dir)
        await this.removeRecord(item.dir)
        removed.push(item.dir)
      } catch (err) {
        failed.push({ dir: item.dir, error: (err as Error).message })
      }
    }
    this.emit()
    return { removed, failed }
  }
}

interface Plan {
  target: number
  tag: string
  checkout: string
  /** Where llama-server.exe sits inside a build folder (bin\Release). */
  exeRel: string
  cacheText: string
  /** The remote to fetch from; null = add `upstream` first. */
  remote: string | null
  cmake: string
  oldDevices: number
}

function quoteForLog(a: string): string {
  return /[\s;"]/.test(a) ? `"${a.replace(/"/g, '\\"')}"` : a
}
