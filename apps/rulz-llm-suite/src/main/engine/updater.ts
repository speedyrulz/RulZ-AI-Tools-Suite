// The llama.cpp updater (Settings, Engine). It fast-forwards the user's llama.cpp checkout to the newest b<N> build
// release, builds llama-server into a new folder with the CMake options of the build in use, tests it, and switches
// the app to it on request; the previous build is kept, so Switch back is one click. The build in use is never
// touched, and the engine setting only changes once the new build has started and reported itself.
// Everything that runs a program, reads the disk or the network is injected, so the tests fake git, cmake and the exe.
import { spawn as nodeSpawn, spawnSync } from 'node:child_process'
import { existsSync, promises as fsp, realpathSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import type {
  EngineBuildRecord,
  EngineCleanupItem,
  EngineLogLine,
  EngineLogSnapshot,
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
import { runCapture, type CaptureResult } from './process'

const EXE_NAME = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
/** The tools Quantize looks for next to llama-server. An update builds the ones the build in use has. */
const OPTIONAL_TOOLS = ['llama-quantize', 'llama-imatrix', 'llama-perplexity']
const RELEASES_URL = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=100'
/** Pages of releases looked at (the b<N> releases are among the newest, but other series can push them back). */
const RELEASE_PAGES = 3
const GITHUB_TIMEOUT_MS = 20_000
const UPSTREAM_URL = 'https://github.com/ggml-org/llama.cpp.git'
const GITHUB_HEADERS = { Accept: 'application/vnd.github+json', 'User-Agent': 'rulz-llm-suite', 'X-GitHub-Api-Version': '2022-11-28' }
/** Log lines kept for the window (the build prints thousands). */
const LOG_MAX = 3000
/** Output kept per process for error messages. */
const OUTPUT_MAX = 64 * 1024
const MIN = 60_000
/** Tries (and the wait between them) to move a cancelled build folder to the Recycle Bin. */
const TRASH_TRIES = 3
const TRASH_WAIT_MS = 2000

// ---------- Pure helpers ----------

/**
 * Creates `<parent>\build-cuda-b<N>` (or -2, -3… when taken) with a non-recursive mkdir, so the folder is new and
 * the updater's own: a folder that is already there (EEXIST) is never used.
 */
export async function reserveBuildFolder(parent: string, build: number, mkdir: (p: string) => Promise<void>): Promise<string> {
  const base = join(parent, `build-cuda-b${build}`)
  for (let i = 1; i <= 100; i++) {
    const dir = i === 1 ? base : `${base}-${i}`
    try {
      await mkdir(dir)
      return dir
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw new Error(`The new build folder ${dir} could not be created: ${(err as Error).message}`)
    }
  }
  throw new Error(`No free build-cuda-b${build} folder name was found in ${parent}.`)
}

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

/**
 * `<parent>\build-cuda-b<N>`, or with -2, -3… when that folder exists. `parent` is the folder that holds the build
 * folder in use (the checkout for an in-tree build), so the new build sits beside it.
 */
export function nextBuildFolder(parent: string, build: number, exists: (p: string) => boolean): string {
  const base = join(parent, `build-cuda-b${build}`)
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
/** Options outside GGML_/LLAMA_ that the build in use may depend on; copied whatever their type. */
const COMPANIONS = new Set(['CMAKE_TOOLCHAIN_FILE', 'CMAKE_PREFIX_PATH', 'BUILD_SHARED_LIBS', 'CMAKE_CUDA_COMPILER', 'CUDAToolkit_ROOT', 'OPENSSL_ROOT_DIR', 'CURL_DIR'])
/**
 * Copied for generators other than Visual Studio only (a Visual Studio generator picks its own tools and configuration):
 * the build type and the tools the build in use ran with.
 */
const SINGLE_TOOL_COMPANIONS = new Set(['CMAKE_BUILD_TYPE', 'CMAKE_MAKE_PROGRAM', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_LINKER'])
/** Tool paths that must still exist for a build with a generator other than Visual Studio. */
const TOOL_PATHS = ['CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER', 'CMAKE_LINKER', 'CMAKE_MAKE_PROGRAM']
/** Results of find_program/find_package (GGML_CCACHE_FOUND…): found again by the new configure, never copied. */
const FOUND = /_FOUND$/
/** Types passed without a type on the command line (cmake would otherwise store an INTERNAL or STATIC entry). */
const UNTYPED = new Set(['UNINITIALIZED', 'INTERNAL', 'STATIC'])
/** Entries that would pin the old build's number or commit into the new one. */
const VERSION_LIKE = /(^|_)(BUILD_NUMBER|BUILD_COMMIT|COMMIT|VERSION)(_|$)/

/** A generator the updater can run, and how: multi-config ones put the exe in bin\<Config>. */
export interface GeneratorInfo {
  name: string
  visualStudio: boolean
  multiConfig: boolean
}

/** Visual Studio, Ninja (Multi-Config), NMake and Makefiles generators; null for any other. */
export function generatorInfo(name: string): GeneratorInfo | null {
  if (/^Visual Studio \d+/.test(name)) return { name, visualStudio: true, multiConfig: true }
  if (name === 'Ninja Multi-Config') return { name, visualStudio: false, multiConfig: true }
  if (/^(Ninja|NMake Makefiles|NMake Makefiles JOM|Unix Makefiles|MinGW Makefiles|MSYS Makefiles)$/.test(name)) return { name, visualStudio: false, multiConfig: false }
  return null
}

export interface CMakeArgs {
  args: string[]
  cmake: string | null
  generator: GeneratorInfo
  /** CMAKE_BUILD_TYPE of the build in use ('' = none). */
  buildType: string
  /** CMAKE_CXX_COMPILER (or CMAKE_C_COMPILER) of the build in use ('' = none). */
  compiler: string
  /** True when cmake must run in the MSVC environment (vcvars64.bat): a generator other than Visual Studio with cl.exe. */
  needsMsvcEnv: boolean
  /** The copied tool paths (compilers, linker, make program) that must still exist; empty for Visual Studio. */
  toolPaths: { name: string; path: string }[]
}

/**
 * The cmake configure arguments for a new build folder, from the build in use's CMakeCache.txt: GGML_* and LLAMA_*
 * entries of type BOOL, STRING or UNINITIALIZED, CMAKE_CUDA_ARCHITECTURES, the companion options above (any type; build
 * type, make program and compilers included), and the generator (plus platform and toolset for Visual Studio).
 * Empty values and *_FOUND entries are skipped.
 * Each value is one argument (no shell), so "q4_0-q4_0;q8_0-q8_0" stays whole. Ninja and NMake builds made with cl.exe
 * need the MSVC environment (`needsMsvcEnv`), which the updater captures from vcvars64.bat.
 */
export function cmakeArgsFromCache(text: string, sourceDir: string, buildDir: string): CMakeArgs | { error: string } {
  const entries = parseCMakeCache(text)
  const get = (name: string): string => entries.find((e) => e.name === name)?.value ?? ''
  const name = get('CMAKE_GENERATOR')
  if (!name) return { error: 'The CMakeCache.txt of the build in use names no generator, so its options cannot be copied.' }
  const generator = generatorInfo(name)
  if (!generator) {
    return { error: `The build in use was made with the "${name}" generator, which the updater cannot run. It builds with Visual Studio, Ninja, NMake and Makefiles generators.` }
  }
  const args = ['-S', sourceDir, '-B', buildDir, '-G', name]
  if (generator.visualStudio) {
    const platform = get('CMAKE_GENERATOR_PLATFORM')
    if (platform) args.push('-A', platform)
    const toolset = get('CMAKE_GENERATOR_TOOLSET')
    if (toolset) args.push('-T', toolset)
  }
  for (const e of entries) {
    if (e.value === '' || FOUND.test(e.name)) continue
    const companion = COMPANIONS.has(e.name) || (!generator.visualStudio && SINGLE_TOOL_COMPANIONS.has(e.name))
    const wanted = companion || (((/^(GGML|LLAMA)_/.test(e.name) && !VERSION_LIKE.test(e.name)) || e.name === 'CMAKE_CUDA_ARCHITECTURES') && COPIED_TYPES.has(e.type))
    if (!wanted) continue
    args.push(UNTYPED.has(e.type) ? `-D${e.name}=${e.value}` : `-D${e.name}:${e.type}=${e.value}`)
  }
  const compiler = get('CMAKE_CXX_COMPILER') || get('CMAKE_C_COMPILER')
  const needsMsvcEnv = !generator.visualStudio && (compiler ? /(^|[\\/])(clang-)?cl\.exe$/i.test(compiler) : /^(Ninja|NMake)/.test(name))
  const toolPaths = generator.visualStudio ? [] : TOOL_PATHS.map((n) => ({ name: n, path: get(n) })).filter((t) => t.path !== '')
  return { args, cmake: get('CMAKE_COMMAND') || null, generator, buildType: get('CMAKE_BUILD_TYPE'), compiler, needsMsvcEnv, toolPaths }
}

/**
 * vcvars64.bat of the Visual Studio a compiler belongs to (the folder above it that holds VC\Auxiliary\Build), and the
 * full toolset version folder it sits in (-vcvars_ver=14.44.35207). The compiler path is first expanded to its long
 * form (a cached 8.3 path such as C:/PROGRA~1/... would hide both), so `realpath` must be given the path as it is.
 */
export function findVcvars(compiler: string, exists: (p: string) => boolean, realpath: (p: string) => string): { bat: string; version: string } | { error: string } {
  let long: string
  try {
    long = realpath(compiler)
  } catch {
    return { error: `The compiler the build in use was made with (${compiler}) is no longer installed.` }
  }
  const m = /[\\/]MSVC[\\/](\d+\.\d+\.\d+)[\\/]/i.exec(long)
  if (!m) return { error: `The MSVC version of the compiler the build in use was made with could not be read from ${long}.` }
  let dir = dirname(long)
  for (let level = 0; level < 12; level++) {
    const bat = join(dir, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat')
    if (exists(bat)) return { bat, version: m[1] }
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return { error: `No vcvars64.bat was found above the compiler the build in use was made with (${long}).` }
}

/** KEY=VALUE lines of cmd's `set` (cmd's own "=C:=C:\..." entries are skipped). */
export function parseSetOutput(text: string): Record<string, string> {
  const env: Record<string, string> = {}
  for (const line of text.split(/\r?\n/)) {
    const m = /^([^=\s][^=]*)=(.*)$/.exec(line)
    if (m) env[m[1]] = m[2]
  }
  return env
}

/** `base` with `extra` laid over it; keys match without case, as Windows does (Path and PATH are one). */
export function mergeEnv(base: NodeJS.ProcessEnv, extra: Record<string, string>): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = { ...base }
  for (const [k, v] of Object.entries(extra)) {
    for (const key of Object.keys(out)) if (key.toUpperCase() === k.toUpperCase()) delete out[key]
    out[k] = v
  }
  return out
}

/**
 * Runs cmd.exe with one command line passed as it is (no quoting by node) and `env` added to its environment, for
 * vcvars; stdout comes back as raw bytes.
 */
export type RunCmd = (commandLine: string, env: Record<string, string>, timeoutMs: number) => Promise<{ code: number | null; stdout: Buffer }>

export const runCmdVerbatim: RunCmd = (commandLine, env, timeoutMs) =>
  new Promise((res) => {
    const chunks: Buffer[] = []
    const child = nodeSpawn('cmd.exe', [commandLine], { env: { ...process.env, ...env }, windowsHide: true, windowsVerbatimArguments: true, stdio: ['ignore', 'pipe', 'ignore'] })
    const timer = setTimeout(() => void killTreeAsync(child.pid), timeoutMs)
    child.stdout.on('data', (d: Buffer) => chunks.push(d))
    child.on('error', () => {
      clearTimeout(timer)
      res({ code: null, stdout: Buffer.concat(chunks) })
    })
    child.on('close', (code) => {
      clearTimeout(timer)
      res({ code, stdout: Buffer.concat(chunks) })
    })
  })

/** The command line for vcvars: the bat and the version come from the environment, never from the line itself. */
export const VCVARS_COMMAND_LINE = '/d /u /s /c ""%__RZ_VCVARS%" -vcvars_ver=%__RZ_VCVER% >nul && set"'

const hasKey = (env: Record<string, string>, name: string): boolean => Object.keys(env).some((k) => k.toUpperCase() === name.toUpperCase() && !!env[k])

/**
 * The environment vcvars64.bat sets up, or a sentence saying why it could not be had. The bat and the version reach
 * cmd as variables (__RZ_VCVARS, __RZ_VCVER), and `cmd /u` makes `set` write UTF-16, so values with any characters
 * come back whole. Read-only: vcvars only sets variables in its own cmd.
 */
export async function captureMsvcEnv(bat: string, version: string, run: RunCmd = runCmdVerbatim): Promise<{ env: Record<string, string> } | { error: string }> {
  if (bat.includes('"') || version.includes('"') || !/^\d+\.\d+(\.\d+)?$/.test(version)) {
    return { error: `The Visual Studio build tools cannot be set up from ${bat} with version ${version}.` }
  }
  const r = await run(VCVARS_COMMAND_LINE, { __RZ_VCVARS: bat, __RZ_VCVER: version }, 2 * MIN)
  const what = `${bat} -vcvars_ver=${version}`
  if (r.code !== 0) {
    return { error: `Setting up the Visual Studio build tools failed (${what}, ${r.code === null ? 'did not finish' : `exit code ${r.code}`}). Install the MSVC ${version} build tools the build in use was made with, or reconfigure the build once by hand.` }
  }
  const env = parseSetOutput(r.stdout.toString('utf16le').replace(/^\uFEFF/, ''))
  for (const k of Object.keys(env)) if (k.toUpperCase().startsWith('__RZ_')) delete env[k]
  if (!hasKey(env, 'VCToolsInstallDir') || !hasKey(env, 'PATH')) {
    return { error: `Setting up the Visual Studio build tools (${what}) gave no MSVC environment. Check that the C++ build tools are installed.` }
  }
  return { env }
}

/** True for github.com/ggml-org/llama.cpp (or its old name ggerganov/llama.cpp) in https and ssh forms, with or without .git. */
export function isUpstreamUrl(url: string): boolean {
  return /^(?:https?:\/\/(?:[^@/]+@)?github\.com\/|git@github\.com:|ssh:\/\/git@github\.com\/)(?:ggml-org|ggerganov)\/llama\.cpp(?:\.git)?\/?$/i.test(url.trim())
}

/** Remote name → fetch URL, from `git remote -v` ("name<TAB>url (fetch)"; the URL may contain spaces). */
export function parseRemotes(output: string): Map<string, string> {
  const out = new Map<string, string>()
  for (const line of output.split(/\r?\n/)) {
    const m = /^([^\t]+)\t(.+?)\s+\(fetch\)\s*$/.exec(line)
    if (m) out.set(m[1].trim(), m[2].trim())
  }
  return out
}

/**
 * The build configuration and where the exe goes in a new build folder. Multi-config generators put it in
 * bin\<Config>; single-config ones (Ninja, NMake, Makefiles) keep the folder of the build in use (bin) and build
 * CMAKE_BUILD_TYPE.
 */
export function buildConfigOf(exeRel: string, multiConfig = true, buildType = ''): { config: string; exeRel: string } {
  if (!multiConfig) return { config: buildType || 'Release', exeRel }
  const m = /^bin[\\/]([A-Za-z][\w]*)$/.exec(exeRel)
  const config = m ? m[1] : 'Release'
  return { config, exeRel: join('bin', config) }
}

/** The folder with CMakeCache.txt at or above `startDir` (the build folder), or null. */
export function findBuildDir(startDir: string, exists: (p: string) => boolean): string | null {
  let dir = startDir
  for (let level = 0; level < 10; level++) {
    if (exists(join(dir, 'CMakeCache.txt'))) return dir
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return null
}

const isCheckout = (dir: string, exists: (p: string) => boolean): boolean => exists(join(dir, '.git')) && exists(join(dir, 'CMakeLists.txt'))

/** A llama.cpp source tree: a checkout with include/llama.h and ggml/CMakeLists.txt (true of every llama.cpp release). */
export function isLlamaCheckout(dir: string, exists: (p: string) => boolean): boolean {
  return isCheckout(dir, exists) && exists(join(dir, 'include', 'llama.h')) && exists(join(dir, 'ggml', 'CMakeLists.txt'))
}

/** A path on a local drive (C:\...), not a share (\\host\...) or a rooted path without a drive (\foo). */
export function isLocalDrivePath(p: string): boolean {
  return process.platform === 'win32' ? /^[A-Za-z]:[\\/]/.test(p) : p.startsWith('/') && !p.startsWith('//')
}

/**
 * The build folder above the exe (with CMakeCache.txt) and its llama.cpp checkout. The CMAKE_HOME_DIRECTORY the
 * CMakeCache.txt names is the source the build was made from, so it decides when it is there (it must be a llama.cpp
 * checkout on a local drive); only a cache without one falls back to the checkout above the build folder.
 */
export function locateCheckout(exePath: string, exists: (p: string) => boolean, cacheText = ''): { checkout: string; buildDir: string } | { error: string } {
  const buildDir = findBuildDir(dirname(exePath), exists)
  if (!buildDir) return { error: 'The llama-server in use has no build folder (no CMakeCache.txt above it), so it cannot be updated here.' }
  const home = parseCMakeCache(cacheText).find((e) => e.name === 'CMAKE_HOME_DIRECTORY')?.value ?? ''
  if (home) {
    if (!isLocalDrivePath(home)) return { error: `The build in use was made from ${home}, which is not a folder on a local drive, so it cannot be updated here.` }
    const checkout = resolve(home)
    if (!isLlamaCheckout(checkout, exists)) {
      return { error: `The build in use was made from ${checkout}, which is not a llama.cpp git checkout (.git, CMakeLists.txt, include/llama.h and ggml), so it cannot be updated here.` }
    }
    return { checkout, buildDir }
  }
  let dir = dirname(buildDir)
  for (let level = 0; level < 10; level++) {
    if (isLlamaCheckout(dir, exists)) return { checkout: dir, buildDir }
    const up = dirname(dir)
    if (up === dir) break
    dir = up
  }
  return { error: 'The llama-server in use was not built from a llama.cpp checkout (no .git and CMakeLists.txt above its build folder), so it cannot be updated here.' }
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
  /**
   * Set when a timed-out process was killed but did not report that it ended (or taskkill never finished) within the
   * fallback time: it may still be running.
   */
  orphaned?: boolean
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

/** Kills a process tree and resolves once taskkill has finished (Windows), so the next step never races the kill. */
export function killTreeAsync(pid: number | undefined | null): Promise<void> {
  if (!pid) return Promise.resolve()
  if (process.platform !== 'win32') {
    try {
      process.kill(pid, 'SIGKILL')
    } catch {
      // already gone
    }
    return Promise.resolve()
  }
  return new Promise((res) => {
    const p = nodeSpawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    p.on('error', () => res())
    p.on('exit', () => res())
  })
}

/** How long a killed process may take to report that it closed before the step goes on regardless. */
const CLOSE_AFTER_KILL_MS = 60_000

/**
 * Makes a SpawnProc. It starts a program directly (argument array, no shell) and streams its output by lines. On a
 * timeout the tree is killed, and the result comes only once both the kill has finished and the process has closed;
 * if that has not happened `fallbackMs` after the kill started, the result comes anyway, marked `orphaned`.
 */
export function makeSpawnProc(kill: (pid: number | undefined) => Promise<void> = killTreeAsync, fallbackMs = CLOSE_AFTER_KILL_MS): SpawnProc {
  return (command, args, opts) => spawnWith(kill, fallbackMs, command, args, opts)
}

export const spawnProc: SpawnProc = makeSpawnProc()

function spawnWith(
  kill: (pid: number | undefined) => Promise<void>,
  fallbackMs: number,
  command: string,
  args: string[],
  opts: Parameters<SpawnProc>[2]
): ProcHandle {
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
    let fallback: ReturnType<typeof setTimeout> | null = null
    const finish = (code: number | null, extra = '', orphaned = false): void => {
      if (settled) return
      settled = true
      if (timer) clearTimeout(timer)
      if (fallback) clearTimeout(fallback)
      if (partial.trim()) opts.onLine?.(partial)
      res({ code, output: output + extra, stdout, ...(orphaned ? { orphaned: true } : {}) })
    }
    let timedOut = false
    let killed = false
    let closed = false
    let closeCode: number | null = null
    const settleAfterKill = (): void => {
      if (killed && closed) finish(null, '\n[timed out]')
    }
    const timer = opts.timeoutMs
      ? setTimeout(() => {
          timedOut = true
          // Started with the kill: a taskkill or a process that never reports must not block forever.
          fallback = setTimeout(() => finish(null, '\n[timed out; the process may still be running]', true), fallbackMs)
          void kill(child.pid)
            .catch(() => undefined)
            .then(() => {
              killed = true
              settleAfterKill()
            })
        }, opts.timeoutMs)
      : null
    child.on('error', (err) => {
      if (!timedOut) finish(null, `\n${err.message}`)
    })
    child.on('close', (code) => {
      closed = true
      closeCode = code
      if (!timedOut) finish(closeCode)
      else settleAfterKill()
    })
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
  /** The canonical long path (8.3 names and junctions resolved); throws when the path does not exist. */
  realpath: (p: string) => string
  /** Creates one folder, not its parents; rejects with code EEXIST when it is there already. */
  mkdir: (p: string) => Promise<void>
}

export interface UpdaterDeps {
  engine: { getInfo: (refresh?: boolean) => Promise<EngineInfo>; setSwitching: (on: boolean) => void }
  settings: { get: () => AppSettings; update: (patch: Partial<AppSettings>) => Promise<AppSettings> }
  gate: ModelGateLike
  instances: { localActivity: () => string[]; unloadAllLocal: () => Promise<void> }
  checkoutLock: CheckoutLock
  /** Sends a folder to the Recycle Bin (Electron's shell.trashItem). */
  trash: (path: string) => Promise<void>
  /** Build folders that models are pinned to (0.73.0): Clean up never offers them. */
  pinnedDirs?: () => string[]
  onStatus: (status: EngineUpdateStatus) => void
  onLog: (entry: EngineLogLine) => void
  /** After a switch (or its undo) changed the engine in use. */
  onEngineChanged?: (info: EngineInfo) => void
  spawn?: SpawnProc
  /** Runs the new llama-server briefly (--version, --list-devices). */
  runExe?: (exe: string, args: string[], cwd: string) => Promise<CaptureResult>
  /** Kills a process tree; the promise ends when the kill has finished. */
  killTree?: (pid: number | undefined) => Promise<void>
  /** Kills a process tree at app quit, synchronously. */
  killTreeSync?: (pid: number | undefined) => void
  /** Waits between tries to move a folder to the Recycle Bin; injectable for tests. */
  sleep?: (ms: number) => Promise<void>
  fetch?: typeof fetch
  fs?: UpdaterFs
  env?: () => NodeJS.ProcessEnv
  now?: () => number
  /** Runs cmd.exe with a verbatim command line (vcvars64.bat); injectable for tests. */
  runCmd?: RunCmd
}

/** Words for the tool paths in sentences. */
const TOOL_NAMES: Record<string, string> = {
  CMAKE_C_COMPILER: 'C compiler',
  CMAKE_CXX_COMPILER: 'C++ compiler',
  CMAKE_CUDA_COMPILER: 'CUDA compiler',
  CMAKE_LINKER: 'linker',
  CMAKE_MAKE_PROGRAM: 'make program'
}

/** A refusal before anything was changed: its message is shown as it is. */
class Refusal extends Error {}

/** A killed git did not report that it ended; it may still run. */
class GitOrphaned extends Error {}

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
  /** A clean-up is listing or trashing folders. */
  private cleaning = false
  /** Counts status snapshots, so the window can drop one older than what it already has. */
  private seq = 0
  /** Counts accepted updates; a new one means a new log. */
  private runId = 0
  /** Index of the last log line of this run (lines are numbered from 1 per run). */
  private logIndex = 0
  /** A killed git step did not report that it ended; no update runs until the app restarts. */
  private gitOrphaned = false
  /** Grows when the engine in use changes (switch, Settings); a check begun before is stale. */
  private engineGen = 0
  /** engine-setting writes from the window that are in flight (guardEnginePathWrite). */
  private enginePathWrites = new Set<Promise<unknown>>()
  /** Record writes, one after another, each reading the list as it is then. */
  private recordChain: Promise<unknown> = Promise.resolve()
  private step = ''
  private cancelable = false
  /** The cmake process of the running update. */
  private proc: { pid: number | undefined; cancelled: boolean } | null = null
  /** The kill of the cmake tree that Cancel started; awaited before the folder is trashed. */
  private killing: Promise<void> | null = null
  private cancelled = false
  private outcome: EngineUpdateStatus['outcome'] = null
  private check: EngineUpdateCheck | null = null
  private log: string[] = []
  private currentExeDir: string | null = null
  private readonly fs: UpdaterFs
  private readonly spawn: SpawnProc
  private readonly runExe: (exe: string, args: string[], cwd: string) => Promise<CaptureResult>
  private readonly killTree: (pid: number | undefined) => Promise<void>
  private readonly sleep: (ms: number) => Promise<void>

  constructor(private readonly deps: UpdaterDeps) {
    this.fs = deps.fs ?? {
      exists: existsSync,
      readText: (p) => fsp.readFile(p, 'utf8'),
      dirSize: dirSizeOf,
      realpath: (p) => realpathSync.native(p),
      mkdir: (p) => fsp.mkdir(p).then(() => undefined)
    }
    this.spawn = deps.spawn ?? spawnProc
    this.runExe = deps.runExe ?? ((exe, args, cwd) => runCapture(exe, args, cwd, 30_000))
    this.killTree = deps.killTree ?? killTreeAsync
    this.sleep = deps.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)))
  }

  /** At app start: a build left in `building` (the app closed or crashed meanwhile) becomes failed. */
  async init(): Promise<void> {
    if (!this.deps.settings.get().engineBuilds.some((b) => b.state === 'building')) return
    await this.editRecords((builds) =>
      builds.map((b) => (b.state === 'building' ? { ...b, state: 'failed' as const, note: 'Interrupted: the app closed while this build was being made.' } : b))
    )
  }

  isBusy(): boolean {
    return this.running || this.switching || this.cleaning
  }

  isSwitching(): boolean {
    return this.switching
  }

  /**
   * Runs a write of the engine setting from the window, refused while a switch or a clean-up runs. A clean-up waits
   * for writes already in flight before it decides what is protected, so no write can land between its check and its
   * trash.
   */
  async guardEnginePathWrite<T>(write: () => Promise<T>): Promise<T> {
    if (this.switching) throw new Error('The llama.cpp engine is being switched. Try again in a moment.')
    if (this.cleaning) throw new Error('Clean up is removing old llama.cpp builds. Change the engine folder when it has finished.')
    // Before the write: a check or an update preparing now is stale from this moment.
    this.engineGen++
    const p = write()
    this.enginePathWrites.add(p)
    try {
      return await p
    } finally {
      this.enginePathWrites.delete(p)
    }
  }

  private async settleEnginePathWrites(): Promise<void> {
    while (this.enginePathWrites.size) await Promise.allSettled([...this.enginePathWrites])
  }

  status(): EngineUpdateStatus {
    const s = this.deps.settings.get()
    return {
      seq: ++this.seq,
      runId: this.runId,
      running: this.running,
      switching: this.switching,
      cleaning: this.cleaning,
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

  /** The log of the running or last update, with the run it belongs to and the index of its last line. */
  logLines(): EngineLogSnapshot {
    return { runId: this.runId, lines: this.log.slice(), lastIndex: this.logIndex }
  }

  private emit(): void {
    try {
      this.deps.onStatus(this.status())
    } catch {
      // A listener's failure must not leave the gate, a switch or an update marked as held.
    }
  }

  /**
   * The engine setting changed outside the updater (Settings): the folder in use and the installed build are read again.
   */
  async engineChanged(): Promise<void> {
    this.engineGen++
    const info = await this.readEngine().catch(() => null)
    if (info) this.noteInstalled(info)
    this.emit()
  }

  /** Keeps the last check's installed build in step with the engine in use. */
  private noteInstalled(info: EngineInfo): void {
    if (!this.check) return
    const installed = { ...parseBuild(info.version), exePath: info.exePath }
    const newest = this.check.newest
    this.check = { ...this.check, installed, updateAvailable: !!newest && (installed.build === null || newest.build > installed.build) }
  }

  private addLog(line: string): void {
    this.log.push(line)
    if (this.log.length > LOG_MAX) this.log.splice(0, this.log.length - LOG_MAX)
    this.deps.onLog({ runId: this.runId, index: ++this.logIndex, line })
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

  /** Runs git in the checkout; `logged` steps show their command and output in the log. `timeoutMs: null` = never killed. */
  private async git(cwd: string, args: string[], opts: { logged?: boolean; timeoutMs?: number | null } = {}): Promise<ProcResult> {
    if (opts.logged) this.addLog(`> git ${args.join(' ')}`)
    const timeoutMs = opts.timeoutMs === null ? undefined : (opts.timeoutMs ?? 2 * MIN)
    const h = this.spawn('git', args, { cwd, env: this.env(), timeoutMs, onLine: opts.logged ? (l) => this.addLog(l) : undefined })
    const r = await h.done
    if (r.orphaned) {
      // The killed git may still be changing the checkout (this includes the read-only checks before run() takes the
      // lock): the lock refuses everyone until the app restarts.
      this.gitOrphaned = true
      this.deps.checkoutLock.markOrphaned()
      throw new GitOrphaned(`git ${args[0]} timed out and may still be running in the llama.cpp folder. Restart the app before you update again or convert a LoRA.`)
    }
    return r
  }

  private async gitOk(cwd: string, args: string[], what: string, opts: { logged?: boolean; timeoutMs?: number | null } = {}): Promise<string> {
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

  /** The highest b<N> release over the first RELEASE_PAGES pages. A failure on page 1 is an error; on later pages, the pages read count. */
  private async newestRelease(): Promise<{ tag: string; build: number }> {
    const f = this.deps.fetch ?? fetch
    let best: { tag: string; build: number } | null = null
    for (let page = 1; page <= RELEASE_PAGES; page++) {
      let list: unknown
      try {
        let res: Response
        try {
          res = await f(`${RELEASES_URL}&page=${page}`, { headers: GITHUB_HEADERS, signal: AbortSignal.timeout(GITHUB_TIMEOUT_MS) })
        } catch (err) {
          throw new Error(`Could not reach GitHub to look up the newest llama.cpp release: ${(err as Error).message}`)
        }
        if (res.status === 403 || res.status === 429) throw new Error('GitHub refused the lookup of the llama.cpp releases (rate limit). Try again in a few minutes.')
        if (!res.ok) throw new Error(`GitHub answered ${res.status} for the llama.cpp releases.`)
        list = await res.json()
      } catch (err) {
        if (page === 1) throw err
        break
      }
      const pick = pickNewestBuildRelease(list)
      if (pick && (!best || pick.build > best.build)) best = pick
      if (!Array.isArray(list) || list.length < 100) break
    }
    if (!best) throw new Error('None of the newest llama.cpp releases is a b<number> build release.')
    return best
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
      generator: null,
      newFolder: null,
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
      const buildDir = findBuildDir(dirname(info.exePath), this.fs.exists)
      if (!buildDir) return 'The llama-server in use has no build folder (no CMakeCache.txt above it), so it cannot be updated here.'
      try {
        cacheText = await this.fs.readText(join(buildDir, 'CMakeCache.txt'))
      } catch (err) {
        return `The CMakeCache.txt of the build in use could not be read: ${(err as Error).message}`
      }
      const loc = locateCheckout(info.exePath, this.fs.exists, cacheText)
      if ('error' in loc) return loc.error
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
      const folder = nextBuildFolder(dirname(loc.buildDir), check.newest?.build ?? head, this.fs.exists)
      const cm = cmakeArgsFromCache(cacheText, loc.checkout, folder)
      if ('error' in cm) return cm.error
      // A Ninja or NMake build runs the exact tools it was configured with; a Visual Studio update can remove them.
      const gone = cm.toolPaths.find((t) => !this.fs.exists(t.path))
      if (gone) {
        return `The ${TOOL_NAMES[gone.name] ?? gone.name} the build in use was made with (${gone.path}) is no longer installed (Visual Studio or CUDA was probably updated). Reconfigure the build once by hand with cmake, then update here.`
      }
      check.cmakeArgs = cm.args
      check.generator = cm.generator.name
      check.newFolder = folder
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

  /**
   * A check that began before the engine in use changed (a switch, Settings) describes the old engine: it is run again
   * (a few times at most), and if the engine keeps changing its installed build is read afresh.
   */
  async checkNow(): Promise<EngineUpdateStatus> {
    for (let attempt = 0; ; attempt++) {
      const gen = this.engineGen
      const { check } = await this.inspect()
      if (gen === this.engineGen) {
        this.check = check
        break
      }
      if (attempt >= 2) {
        // Never the stale inspection: only what does not depend on the engine (the newest release) is kept.
        const info = await this.readEngine().catch(() => null)
        this.check = {
          installed: { ...parseBuild(info?.version), exePath: info?.exePath ?? null },
          checkout: null,
          newest: check.newest,
          newestError: check.newestError,
          upstreamRemote: null,
          cmakeArgs: null,
          generator: null,
          newFolder: null,
          problem: 'The engine in use changed during the check. Press Check again.',
          updateAvailable: false
        }
        break
      }
    }
    this.emit()
    return this.status()
  }

  /**
   * Starts an update. Everything that can refuse before a change is checked here and thrown as a sentence; the rest
   * runs in the background and ends in `outcome`.
   */
  async start(raw: unknown): Promise<EngineUpdateStatus> {
    const r = raw as Partial<EngineUpdateStartRequest> | null
    if (!r || typeof r !== 'object' || !Number.isSafeInteger(r.build) || (r.build as number) <= 0 || typeof r.addUpstream !== 'boolean') {
      throw new Error('That update request is not valid.')
    }
    const req: EngineUpdateStartRequest = { build: r.build as number, addUpstream: r.addUpstream }
    if (this.running) throw new Error('An update is already running.')
    if (this.switching) throw new Error('The engine is being switched. Try again when it has finished.')
    if (this.cleaning) throw new Error('Clean up is running. Try again when it has finished.')
    if (this.gitOrphaned) throw new Error('An earlier git step may still be running in the llama.cpp folder. Restart the app before you update again.')
    this.running = true
    let plan: Plan
    try {
      this.cancelled = false
      this.step = 'Checking'
      this.emit()
      plan = await this.prepare(req)
    } catch (err) {
      this.running = false
      this.step = ''
      this.emit()
      throw err instanceof Error ? new Error(err.message) : err
    }
    // Accepted: a new log (the window clears its copy when it sees the new runId).
    this.runId++
    this.outcome = null
    this.log = []
    this.logIndex = 0
    this.emit()
    void this.run(plan)
    return this.status()
  }

  private async prepare(req: EngineUpdateStartRequest): Promise<Plan> {
    const held = this.deps.checkoutLock.heldBy()
    if (held === 'convert') throw new Refusal('A LoRA conversion is running from the llama.cpp folder. Update when it has finished.')
    // An engine-folder write that started earlier must land first, or the inspection below could read the old engine.
    await this.settleEnginePathWrites()
    const gen = this.engineGen
    const { check, cacheText, remotes } = await this.inspect()
    if (gen !== this.engineGen) throw new Refusal('The engine in use changed while the update was being checked. Check again.')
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
    const { config, exeRel } = buildConfigOf(relative(co.buildDir, dirname(check.installed.exePath!)), cm.generator.multiConfig, cm.buildType)
    // Ninja and NMake with cl.exe need the MSVC environment; without it nothing is changed.
    const msvcEnv = cm.needsMsvcEnv ? await this.msvcEnv(cm.compiler) : null
    const oldDevices = (await this.readEngine()).devices.length
    // Tested again after the last wait: the engine must not have changed at any point of the preparation.
    if (gen !== this.engineGen) throw new Refusal('The engine in use changed while the update was being checked. Check again.')
    return {
      target: check.newest.build,
      tag: check.newest.tag,
      checkout: co.dir,
      parent: dirname(co.buildDir),
      exeRel,
      config,
      msvcEnv,
      cacheText,
      remote,
      cmake,
      oldDevices,
      tools: OPTIONAL_TOOLS.filter((t) => this.fs.exists(join(dirname(check.installed.exePath!), EXE_NAME.replace('llama-server', t))))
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
      const tagRef = `refs/tags/${plan.tag}`
      const changed: string[] = []
      let merged = false
      const unchanged = (): string =>
        merged
          ? `The checkout was fast-forwarded to ${plan.tag}; nothing was built.`
          : `Your branch and files were not changed${changed.length ? `; only ${changed.join(' and ')}` : ''}.`
      try {
        // Untracked files are not refused, but one in the way of the fast-forward makes git stop; say which there are.
        const untracked = await this.git(plan.checkout, ['ls-files', '--others', '--exclude-standard'])
        const files = untracked.code === 0 ? untracked.stdout.split(/\r?\n/).filter((l) => l.trim()) : []
        if (files.length) {
          const shown = files.slice(0, 20).join(', ') + (files.length > 20 ? ` and ${files.length - 20} more` : '')
          warnings.push(`The llama.cpp checkout has untracked files (${shown}). If one is in the way, git stops the update.`)
          this.addLog(`! ${warnings[warnings.length - 1]}`)
        }
        let remote = plan.remote
        if (!remote) {
          this.setStep('Adding the upstream remote')
          await this.gitOk(plan.checkout, ['remote', 'add', 'upstream', UPSTREAM_URL], 'Adding the upstream remote', { logged: true })
          remote = 'upstream'
          changed.push('the "upstream" remote was added')
        }
        this.setStep(`Fetching ${plan.tag}`)
        // A fetch that times out is killed; spawnProc only answers once the killed tree has closed, so the lock is released after.
        await this.gitOk(plan.checkout, ['fetch', '--no-tags', '--', remote, `${tagRef}:${tagRef}`], `Fetching ${plan.tag}`, { logged: true, timeoutMs: 20 * MIN })
        changed.push(`the tag ${plan.tag} was fetched`)
        this.setStep(`Moving the checkout to ${plan.tag}`)
        const headIn = await this.git(plan.checkout, ['merge-base', '--is-ancestor', 'HEAD', tagRef], { logged: true })
        if (headIn.code !== 0 && headIn.code !== 1) throw new Error(`git could not compare HEAD with ${plan.tag}: ${headIn.output.trim().slice(-300)}`)
        if (headIn.code === 1) {
          const tagIn = await this.git(plan.checkout, ['merge-base', '--is-ancestor', tagRef, 'HEAD'], { logged: true })
          if (tagIn.code === 1) {
            throw new Refusal(`Your llama.cpp branch has its own commits that ${plan.tag} does not have, so it cannot be fast-forwarded. ${unchanged()}`)
          }
          if (tagIn.code !== 0) throw new Error(`git could not compare ${plan.tag} with HEAD: ${tagIn.output.trim().slice(-300)}`)
          buildNo = await this.commitCount(plan.checkout)
          warnings.push(
            `The checkout is already past ${plan.tag}, so it is built as it is (build ${buildNo}). Rentals install the release b${buildNo}, which may not exist; set the rental build on the vast.ai page if a rental fails.`
          )
          this.addLog(`! ${warnings[warnings.length - 1]}`)
        } else {
          // Never killed: a merge cut short leaves index.lock and a half-updated tree behind.
          const mergedRun = await this.git(plan.checkout, ['merge', '--ff-only', tagRef], { logged: true, timeoutMs: null })
          if (mergedRun.code !== 0) {
            throw new Refusal(`git refused to fast-forward to ${plan.tag} (an untracked file in the way, or another git process): ${mergedRun.output.trim().slice(-400)} ${unchanged()}`)
          }
          merged = true
          const count = await this.commitCount(plan.checkout)
          if (count !== plan.target) {
            warnings.push(`After the fast-forward the checkout counts ${count} commits, not ${plan.target}, so the new build reports build ${count}, not the release number.`)
            this.addLog(`! ${warnings[warnings.length - 1]}`)
            buildNo = count
          }
        }
        commit = await this.gitOk(plan.checkout, ['rev-parse', '--short=9', 'HEAD'], 'Reading the commit')
      } catch (err) {
        if (err instanceof Refusal || err instanceof GitOrphaned) throw err
        throw new Refusal(`${(err as Error).message} ${unchanged()}`)
      } finally {
        // Never released while a killed git may still be alive: the checkout stays locked until the app restarts.
        if (!this.gitOrphaned) unlock()
      }

      // ---- cmake ----
      // Created here, atomically: only a folder the updater made itself is recorded, built into and trashed on cancel.
      const dir = await reserveBuildFolder(plan.parent, buildNo, this.fs.mkdir)
      const cm = cmakeArgsFromCache(plan.cacheText, plan.checkout, dir)
      if ('error' in cm) throw new Refusal(cm.error)
      record = { dir, exeDir: join(dir, plan.exeRel), build: buildNo, commit, createdAt: (this.deps.now ?? Date.now)(), state: 'building', cmakeArgs: cm.args, note: '' }
      // Written before configuring, so a crash leaves a record Clean up finds.
      await this.saveRecord(record)
      const base = this.deps.env?.() ?? process.env
      const env = { ...(plan.msvcEnv ? mergeEnv(base, plan.msvcEnv) : base), MSBUILDDISABLENODEREUSE: '1' }
      this.cancelable = true
      this.setStep('Configuring (cmake)')
      this.addLog(`> ${plan.cmake} ${cm.args.map(quoteForLog).join(' ')}`)
      const configured = await this.runCmake(plan.cmake, cm.args, plan.checkout, env, 30 * MIN)
      if (configured === 'cancelled') return await this.endCancelled(record, warnings)
      if (configured.code !== 0) throw new Error(`cmake could not configure the build (${configured.code === null ? 'stopped' : `exit code ${configured.code}`}). See the log.`)
      this.setStep('Building llama-server (cmake --build)')
      const buildArgs = ['--build', dir, '--config', plan.config, '--target', 'llama-server', '-j']
      this.addLog(`> ${plan.cmake} ${buildArgs.map(quoteForLog).join(' ')}`)
      const built = await this.runCmake(plan.cmake, buildArgs, plan.checkout, env, 4 * 60 * MIN)
      if (built === 'cancelled') return await this.endCancelled(record, warnings)
      if (built.code !== 0) throw new Error(`The build failed (${built.code === null ? 'stopped' : `exit code ${built.code}`}). See the log.`)
      // One at a time, so that one that fails costs neither the update nor the others.
      for (const tool of plan.tools) {
        this.setStep(`Building ${tool} (cmake --build)`)
        const toolArgs = ['--build', dir, '--config', plan.config, '--target', tool, '-j']
        this.addLog(`> ${plan.cmake} ${toolArgs.map(quoteForLog).join(' ')}`)
        const made = await this.runCmake(plan.cmake, toolArgs, plan.checkout, env, 60 * MIN)
        if (made === 'cancelled') return await this.endCancelled(record, warnings)
        if (made.code !== 0) {
          warnings.push(`${tool} could not be built (${made.code === null ? 'stopped' : `exit code ${made.code}`}), so the parts of Quantize that need it do not work with the new build.`)
          this.addLog(`! ${warnings[warnings.length - 1]}`)
        }
      }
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
      // Also when the clean-up after Cancel failed.
      this.outcome = { ok: false, message: record ? `${message} The app keeps using the build it had.` : message, warnings, build: record, ...(this.cancelled ? { cancelled: true as const } : {}) }
      this.addLog(`!! ${this.outcome.message}`)
    } finally {
      this.running = false
      this.cancelable = false
      this.proc = null
      this.step = ''
      this.emit()
    }
  }

  /**
   * The MSVC environment for a Ninja or NMake build: vcvars64.bat of the Visual Studio the cached compiler belongs to,
   * with that compiler's full toolset version. Never another Visual Studio: a gone compiler was refused by the check.
   * Refuses with a sentence when it cannot be had.
   */
  private async msvcEnv(compiler: string): Promise<Record<string, string>> {
    const found = findVcvars(compiler, this.fs.exists, this.fs.realpath)
    if ('error' in found) throw new Refusal(`${found.error} Reconfigure the build once by hand with cmake, then update here. Nothing was changed.`)
    const r = await captureMsvcEnv(found.bat, found.version, this.deps.runCmd)
    if ('error' in r) throw new Refusal(`${r.error} Nothing was changed.`)
    return r.env
  }

  private async runCmake(cmake: string, args: string[], cwd: string, env: NodeJS.ProcessEnv, timeoutMs: number): Promise<ProcResult | 'cancelled'> {
    if (this.cancelled) return 'cancelled'
    const h = this.spawn(cmake, args, { cwd, env, timeoutMs, onLine: (l) => this.addLog(l) })
    this.proc = { pid: h.pid, cancelled: false }
    const r = await h.done
    this.proc = null
    return this.cancelled ? 'cancelled' : r
  }

  /** Waits for the kill of the cmake tree, then sends the half-built folder to the Recycle Bin (a few tries: files can stay locked a moment). */
  private async endCancelled(record: EngineBuildRecord, warnings: string[]): Promise<void> {
    this.cancelable = false
    this.setStep('Removing the half-built folder')
    await this.killing?.catch(() => undefined)
    this.killing = null
    let trashed = true
    if (this.fs.exists(record.dir)) {
      let lastError = ''
      trashed = false
      for (let attempt = 1; attempt <= TRASH_TRIES; attempt++) {
        try {
          await this.deps.trash(record.dir)
          trashed = true
          break
        } catch (err) {
          lastError = (err as Error).message
          if (attempt < TRASH_TRIES) await this.sleep(TRASH_WAIT_MS)
        }
      }
      if (!trashed) warnings.push(`The half-built folder ${record.dir} could not be moved to the Recycle Bin (${lastError}). Clean up offers it later.`)
    }
    if (trashed) await this.removeRecord(record.dir)
    else await this.saveRecord({ ...record, state: 'cancelled', note: 'Cancelled.' })
    this.outcome = { ok: false, message: 'The update was cancelled. The app keeps using the build it had.', warnings, build: null, cancelled: true }
    this.addLog(`!! ${this.outcome.message}`)
  }

  /** null when the new exe reports the expected build and at least the devices the build in use sees; else why not. */
  private async smokeTest(exeDir: string, build: number, oldDevices: number): Promise<string | null> {
    const exe = join(exeDir, EXE_NAME)
    if (!this.fs.exists(exe)) return `The build finished but ${exe} is not there.`
    const ver = await this.runExe(exe, ['--version'], exeDir)
    this.addLog(ver.output.trim())
    if (ver.code !== 0) return `The new llama-server --version ended with ${ver.code === null ? 'no exit code (it did not finish)' : `exit code ${ver.code}`}.`
    const got = parseBuild(parseVersion(ver.output)).build
    if (got !== build) return `The new llama-server reports ${got === null ? 'no build number' : `build ${got}`}, not build ${build}.`
    const dev = await this.runExe(exe, ['--list-devices'], exeDir)
    this.addLog(dev.output.trim())
    if (dev.code !== 0) return `The new llama-server --list-devices ended with ${dev.code === null ? 'no exit code (it did not finish)' : `exit code ${dev.code}`}.`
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
      this.killing = this.killTree(this.proc.pid)
    }
    this.addLog('!! Cancelling…')
    return true
  }

  /** At app quit: the cmake tree must not outlive the app. The record stays `building` and is marked failed at the next start. */
  disposeSync(): void {
    this.cancelled = true
    if (this.proc) (this.deps.killTreeSync ?? killTreeSyncDefault)(this.proc.pid)
  }

  /** Changes the record list in turn: each edit reads the list as the edit before it left it. */
  private editRecords(edit: (list: EngineBuildRecord[]) => EngineBuildRecord[]): Promise<void> {
    const run = this.recordChain.then(async () => {
      await this.deps.settings.update({ engineBuilds: edit(this.deps.settings.get().engineBuilds) })
    })
    this.recordChain = run.catch(() => undefined)
    return run
  }

  private async saveRecord(record: EngineBuildRecord): Promise<void> {
    await this.editRecords((list) => [...list.filter((b) => !samePath(b.dir, record.dir)), record])
    this.emit()
  }

  private async removeRecord(dir: string): Promise<void> {
    await this.editRecords((list) => list.filter((b) => !samePath(b.dir, dir)))
  }

  // ---------- Switch ----------

  /**
   * Switches the engine to a ready build or back to the previous one. Holds the model gate for the whole switch, and
   * refuses while a model on this PC is loaded or loading unless `unloadFirst`. The target exe is tested before the
   * setting changes, and the setting only stays changed when the engine answers from the expected folder.
   */
  async switchTo(rawTarget: unknown, rawUnloadFirst: unknown): Promise<EngineSwitchResult> {
    const fail = (error: string): EngineSwitchResult => ({ ok: false, error })
    const target = validTarget(rawTarget)
    if (!target) return fail('That switch request is not valid.')
    const unloadFirst = rawUnloadFirst === true
    if (this.running) return fail('An update is running. Switch when it has finished.')
    if (this.switching) return fail('A switch is already running.')
    if (this.cleaning) return fail('Clean up is running. Switch when it has finished.')
    const s = this.deps.settings.get()
    let exeDir: string
    let wantBuild: number | null = null
    if (target.kind === 'build') {
      const rec = s.engineBuilds.find((b) => samePath(b.dir, target.dir))
      if (!rec || rec.state !== 'ready') return fail('That build is not a finished, tested build.')
      exeDir = rec.exeDir
      wantBuild = rec.build
    } else {
      if (!s.previousEngineDir) return fail('There is no previous build to switch back to.')
      exeDir = s.previousEngineDir
    }
    const expected = join(exeDir, EXE_NAME)
    if (!this.fs.exists(expected)) return fail(`${expected} is not there any more.`)
    const release = this.deps.gate.take('engine:switch')
    if (typeof release === 'string') return fail(release)
    this.switching = true
    try {
      // Before the first wait: no load may resolve the old exe while models are unloaded or the build is tested.
      this.deps.engine.setSwitching(true)
      this.emit()
      // A window write of the engine folder already in flight lands first (new ones are refused while switching).
      await this.settleEnginePathWrites()
      let busy = this.deps.instances.localActivity()
      if (busy.length) {
        if (!unloadFirst) return { ok: false, needsUnload: busy }
        await this.deps.instances.unloadAllLocal()
        busy = this.deps.instances.localActivity()
        if (busy.length) return fail(`Still loaded or loading on this PC: ${busy.join(', ')}. Nothing was switched.`)
      }
      const before = await this.readEngine()
      const prevSetting = this.deps.settings.get().enginePath
      const prevPrevious = this.deps.settings.get().previousEngineDir
      // The folder actually in use; when the probe failed, the configured folder (an exe path counts as its folder).
      const configured = prevSetting.trim()
      const prevDir = before.ok && before.exePath ? dirname(before.exePath) : configured ? (/\.exe$/i.test(configured) ? dirname(configured) : configured) : ''
      if (prevDir && samePath(prevDir, exeDir)) return fail('That build is already in use.')
      // The target itself first: nothing is written unless it starts and reports itself.
      this.addLog(`== Testing ${expected} before switching`)
      const why = await this.exeWorks(exeDir, wantBuild)
      if (why) return fail(`The build in ${exeDir} was not switched to: ${why} The app keeps the engine it had.`)
      // One write: the folder that was actually in use (not the possibly empty setting) becomes the previous one.
      const settings = await this.deps.settings.update({ enginePath: exeDir, previousEngineDir: prevDir || prevPrevious })
      this.engineGen++
      const info = await this.readEngine(true).catch((err: Error): EngineInfo => ({ ok: false, exePath: null, devices: [], searched: [], error: err.message }))
      if (!info.ok || !info.exePath || !samePath(info.exePath, expected)) {
        // Auto-detect would otherwise report the old build as fine; either way the old setting comes back.
        const problem = !info.ok ? (info.error ?? 'it did not start') : `the engine answered from ${info.exePath} instead`
        let restored = true
        await this.deps.settings.update({ enginePath: prevSetting, previousEngineDir: prevPrevious }).catch(() => (restored = false))
        const back = await this.readEngine(true).catch(() => null)
        if (back) {
          this.deps.onEngineChanged?.(back)
          this.noteInstalled(back)
        }
        if (!restored) {
          return fail(
            `The build in ${exeDir} could not be used: ${problem}. Putting the old engine folder back in the settings failed too, so the setting may still point at the new build. Set the llama.cpp folder above to ${prevSetting || (prevDir ? prevDir : 'empty (auto-detect)')} and press Test.`
          )
        }
        return fail(`The build in ${exeDir} could not be used: ${problem}. The app keeps the engine it had.`)
      }
      this.deps.onEngineChanged?.(info)
      this.noteInstalled(info)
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

  /** null when the exe in `exeDir` runs --version and --list-devices with exit code 0 (and reports `build` when given). */
  private async exeWorks(exeDir: string, build: number | null): Promise<string | null> {
    const exe = join(exeDir, EXE_NAME)
    const ver = await this.runExe(exe, ['--version'], exeDir)
    if (ver.code !== 0) return `llama-server --version ended with ${ver.code === null ? 'no exit code' : `exit code ${ver.code}`}.`
    const got = parseBuild(parseVersion(ver.output)).build
    if (!parseVersion(ver.output)) return 'llama-server --version printed no version.'
    if (build !== null && got !== build) return `it reports ${got === null ? 'no build number' : `build ${got}`}, not build ${build}.`
    const dev = await this.runExe(exe, ['--list-devices'], exeDir)
    if (dev.code !== 0) return `llama-server --list-devices ended with ${dev.code === null ? 'no exit code' : `exit code ${dev.code}`}.`
    return null
  }

  // ---------- Clean up ----------

  /** The folders that must never be trashed: the engine setting's, the one in use and the previous one. */
  private protectedDirs(): string[] {
    const s = this.deps.settings.get()
    const out = [this.currentExeDir, s.previousEngineDir, s.enginePath.trim(), ...(this.deps.pinnedDirs?.() ?? [])].filter((d): d is string => !!d)
    // A setting naming the exe itself protects its folder.
    return out.map((d) => (/\.exe$/i.test(d) ? dirname(d) : d))
  }

  /** Whether a record may be trashed now (checked when listing and again right before each trash). */
  private eligible(b: EngineBuildRecord): boolean {
    if (b.state === 'building') return false
    // Compared as canonical paths, so an 8.3 alias or a junction cannot hide a protected folder.
    const dir = this.canon(b.dir)
    const kept = this.protectedDirs().map((d) => this.canon(d))
    if (kept.some((k) => isInside(k, dir) || isInside(dir, k))) return false
    // Only folders the updater makes: build-* directly inside a llama.cpp checkout, or build-cuda-b<N> beside a build
    // folder outside the checkout (in the folder that holds the build in use, the previous one or the configured one).
    const parent = dirname(dir)
    if (/^build-/i.test(basename(dir)) && isCheckout(parent, this.fs.exists)) return true
    return /^build-cuda-b\d+(-\d+)?$/i.test(basename(dir)) && this.buildParents(kept).some((p) => samePath(p, parent))
  }

  /** A path in its canonical long form; as given (resolved) when it does not exist. */
  private canon(p: string): string {
    try {
      return this.fs.realpath(p)
    } catch {
      return resolve(p)
    }
  }

  /** The folders holding the build folders of the protected exe folders (see eligible). */
  private buildParents(kept: string[]): string[] {
    const out: string[] = []
    for (const d of kept) {
      const build = findBuildDir(d, this.fs.exists)
      if (build) out.push(dirname(build))
    }
    return out
  }

  /** The records Clean up offers. */
  private async cleanable(): Promise<EngineBuildRecord[]> {
    await this.readEngine()
    return this.deps.settings.get().engineBuilds.filter((b) => this.eligible(b))
  }

  /** The same with their sizes, for the window; a build folder is large, so measuring takes a while. */
  private async listCleanable(): Promise<EngineCleanupItem[]> {
    const items: EngineCleanupItem[] = []
    for (const b of await this.cleanable()) {
      const exists = this.fs.exists(b.dir)
      items.push({ dir: b.dir, build: b.build, state: b.state, exists, bytes: exists ? await this.fs.dirSize(b.dir) : 0 })
    }
    return items
  }

  /** Updater-made folders that are not protected; the original build is never a record. */
  async cleanupList(): Promise<EngineCleanupItem[]> {
    if (this.isBusy()) throw new Error('An update, a switch or a clean-up is running. Try again when it has finished.')
    this.cleaning = true
    try {
      this.emit()
      await this.settleEnginePathWrites()
      return await this.listCleanable()
    } finally {
      this.cleaning = false
      this.emit()
    }
  }

  /**
   * Sends the named folders to the Recycle Bin (only ones the list offers) and drops their records. Holds the updater
   * busy for the whole run, so no switch or update starts meanwhile, and checks each folder again right before it goes.
   */
  async cleanup(rawDirs: unknown): Promise<{ removed: string[]; failed: { dir: string; error: string }[] }> {
    if (!Array.isArray(rawDirs) || rawDirs.some((d) => typeof d !== 'string')) throw new Error('That clean-up request is not valid.')
    if (this.isBusy()) throw new Error('An update, a switch or a clean-up is running. Clean up when it has finished.')
    this.cleaning = true
    const removed: string[] = []
    const failed: { dir: string; error: string }[] = []
    try {
      this.emit()
      // From here on no engine-setting write starts (guardEnginePathWrite); the ones already running land first.
      await this.settleEnginePathWrites()
      const dirs: string[] = []
      for (const d of rawDirs as string[]) if (!dirs.some((x) => samePath(x, d))) dirs.push(d)
      const offered = await this.cleanable()
      for (const d of dirs) {
        const item = offered.find((o) => samePath(o.dir, d))
        if (!item) {
          failed.push({ dir: d, error: 'Not a folder Clean up offers.' })
          continue
        }
        try {
          await this.readEngine()
          const rec = this.deps.settings.get().engineBuilds.find((b) => samePath(b.dir, item.dir))
          if (!rec || !this.eligible(rec)) {
            failed.push({ dir: item.dir, error: 'It is in use or protected now, so it was kept.' })
            continue
          }
          if (this.fs.exists(item.dir)) await this.deps.trash(item.dir)
          await this.removeRecord(item.dir)
          removed.push(item.dir)
        } catch (err) {
          failed.push({ dir: item.dir, error: (err as Error).message })
        }
      }
    } finally {
      this.cleaning = false
      this.emit()
    }
    return { removed, failed }
  }
}

/** A switch target from the window: { kind: 'build', dir: string } or { kind: 'previous' }; anything else is null. */
function validTarget(raw: unknown): EngineSwitchTarget | null {
  if (!raw || typeof raw !== 'object') return null
  const t = raw as { kind?: unknown; dir?: unknown }
  if (t.kind === 'build' && typeof t.dir === 'string' && t.dir.trim()) return { kind: 'build', dir: t.dir }
  if (t.kind === 'previous') return { kind: 'previous' }
  return null
}

interface Plan {
  target: number
  tag: string
  checkout: string
  /** The folder the new build folder goes in: the one holding the build folder in use. */
  parent: string
  /** Where llama-server.exe sits inside a build folder (bin\<config>, or bin for single-config generators). */
  exeRel: string
  /** The MSVC environment (vcvars64.bat) for Ninja and NMake builds; null for Visual Studio generators. */
  msvcEnv: Record<string, string> | null
  /** The build configuration of the build in use (the <Config> of bin\<Config>), passed to cmake --build. */
  config: string
  cacheText: string
  /** The remote to fetch from; null = add `upstream` first. */
  remote: string | null
  cmake: string
  oldDevices: number
  /** Which of OPTIONAL_TOOLS the build in use has. */
  tools: string[]
}

function killTreeSyncDefault(pid: number | undefined): void {
  if (!pid) return
  if (process.platform === 'win32') spawnSync('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
  else {
    try {
      process.kill(pid, 'SIGKILL')
    } catch {
      // already gone
    }
  }
}

function quoteForLog(a: string): string {
  return /[\s;"]/.test(a) ? `"${a.replace(/"/g, '\\"')}"` : a
}
