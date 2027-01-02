// The llama.cpp updater (src/main/engine/updater.ts). git, cmake, the exe, GitHub and the disk are all faked: no test
// runs a real program or touches a real llama.cpp checkout.
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { applyLogLine, applyLogSnapshot, type EngineBuildRecord, type EngineLogLine } from '@shared/engineUpdate'
import type { AppSettings, EngineInfo } from '@shared/types'
import { CheckoutLock } from '../src/main/engine/checkoutLock'
import { JobNotifier } from '../src/main/notify'
import { EngineService } from '../src/main/engine/engine'
import { parseVersion } from '../src/main/engine/engine'
import {
  buildConfigOf,
  captureMsvcEnv,
  cmakeArgsFromCache,
  EngineUpdater,
  findVcvars,
  isLlamaCheckout,
  locateCheckout,
  mergeEnv,
  parseSetOutput,
  isUpstreamUrl,
  makeSpawnProc,
  parseRemotes,
  spawnProc,
  nextBuildFolder,
  parseBuild,
  pickNewestBuildRelease,
  reserveBuildFolder,
  VCVARS_COMMAND_LINE,
  type ProcResult,
  type RunCmd,
  type SpawnProc,
  type UpdaterDeps
} from '../src/main/engine/updater'
import { ModelGate } from '../src/main/modelGate'
import { AdapterConverter } from '../src/main/models/convert'
import { parseSettings } from '../src/main/settings/schema'

const CO = 'C:\\ll'
const OLD_BUILD = join(CO, 'build-cuda')
const OLD_EXE_DIR = join(OLD_BUILD, 'bin', 'Release')
const OLD_EXE = join(OLD_EXE_DIR, 'llama-server.exe')
/** A Ninja build outside the checkout, made with MSVC 14.44 of VS 2022 (the user's real layout, shortened). */
const WORK = 'C:\\work'
const NINJA_BUILD = join(WORK, 'build-release')
const NINJA_EXE = join(NINJA_BUILD, 'bin', 'llama-server.exe')
const VS2022 = 'C:\\Program Files\\Microsoft Visual Studio\\2022\\Community'
const CL = join(VS2022, 'VC', 'Tools', 'MSVC', '14.44.35207', 'bin', 'Hostx64', 'x64', 'cl.exe')
const VCVARS = join(VS2022, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat')
const NINJA_PROGRAM = 'C:/PROGRA~1/MICROS~1/2022/COMMUN~1/Common7/IDE/COMMON~1/MICROS~1/CMake/Ninja/ninja.exe'
const LINK = 'C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/link.exe'
const NVCC = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe'
const NINJA_CACHE = [
  'CMAKE_HOME_DIRECTORY:INTERNAL=C:/ll',
  'CMAKE_GENERATOR:INTERNAL=Ninja',
  'CMAKE_GENERATOR_PLATFORM:INTERNAL=',
  'CMAKE_GENERATOR_TOOLSET:INTERNAL=',
  'CMAKE_BUILD_TYPE:STRING=Release',
  `CMAKE_MAKE_PROGRAM:FILEPATH=${NINJA_PROGRAM}`,
  `CMAKE_C_COMPILER:FILEPATH=${CL.split('\\').join('/')}`,
  `CMAKE_CXX_COMPILER:FILEPATH=${CL.split('\\').join('/')}`,
  `CMAKE_LINKER:FILEPATH=${LINK}`,
  `CMAKE_CUDA_COMPILER:FILEPATH=${NVCC}`,
  'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=89;120',
  'GGML_CCACHE:BOOL=ON',
  'GGML_CCACHE_FOUND:FILEPATH=C:/tools/ccache.exe',
  'BUILD_SHARED_LIBS:BOOL=ON',
  'LLAMA_OPENSSL:BOOL=ON',
  'LLAMA_CURL:UNINITIALIZED=OFF',
  'GGML_CUDA:BOOL=ON',
  ''
].join('\r\n')
/** What `cmd /c "vcvars64.bat >nul && set"` prints. */
const SET_OUTPUT = ['=C:=C:\\work', 'Path=C:\\msvc\\bin;C:\\ninja', 'INCLUDE=C:\\msvc\\include', 'VCToolsInstallDir=C:\\msvc\\', 'VCToolsVersion=14.44.35207', ''].join('\r\n')
const CACHE = [
  '# This is the CMakeCache file.',
  '//Flag',
  'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=89;120',
  'LLAMA_CURL:UNINITIALIZED=OFF',
  'GGML_CUDA:BOOL=ON',
  'GGML_CUDA_FA_ALL_QUANTS:BOOL=ON',
  'GGML_NATIVE:BOOL=ON',
  'GGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16',
  'LLAMA_BUILD_SERVER:BOOL=ON',
  'LLAMA_BUILD_NUMBER:STRING=12681',
  'GGML_CCACHE_PROGRAM:FILEPATH=C:/ccache.exe',
  'GGML_SOME_DIR:PATH=C:/x',
  'GGML_STATIC_THING:STATIC=1',
  'GGML_INTERNAL_THING:INTERNAL=1',
  'CMAKE_BUILD_TYPE:STRING=Release',
  'CMAKE_COMMAND:INTERNAL=C:/Program Files/CMake/bin/cmake.exe',
  'CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022',
  'CMAKE_GENERATOR_PLATFORM:INTERNAL=x64',
  'CMAKE_GENERATOR_TOOLSET:INTERNAL=',
  ''
].join('\r\n')

const DEVICES = 'Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 22000 MiB free)\n  CUDA1: NVIDIA RTX 5090 (32607 MiB, 30000 MiB free)\n'
const versionText = (build: number): string => `version: 1.0.0-dev (build ${build}, commit abc123def)\nbuilt with MSVC`

const key = (p: string): string => resolve(p).toLowerCase()

/** A fake disk: paths that exist, and the files that can be read. `alias` makes realpath answer another path (8.3, junction). */
function fakeFs(paths: string[], files: Record<string, string> = {}) {
  const set = new Set(paths.map(key))
  const aliases = new Map<string, string>()
  const made: string[] = []
  return {
    set,
    made,
    add: (p: string) => set.add(key(p)),
    alias: (from: string, to: string) => aliases.set(key(from), to),
    fs: {
      realpath: (p: string): string => {
        const a = aliases.get(key(p))
        if (a) return a
        if (!set.has(key(p))) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' })
        return resolve(p)
      },
      mkdir: async (p: string): Promise<void> => {
        if (set.has(key(p))) throw Object.assign(new Error('EEXIST'), { code: 'EEXIST' })
        set.add(key(p))
        made.push(p)
      },
      exists: (p: string) => set.has(key(p)),
      readText: async (p: string) => {
        const f = Object.entries(files).find(([k]) => key(k) === key(p))
        if (!f) throw new Error('ENOENT')
        return f[1]
      },
      dirSize: async () => 1234
    }
  }
}

function fakeSettings(patch: Partial<AppSettings> = {}) {
  let s: AppSettings = { ...DEFAULT_SETTINGS, ...patch }
  const writes: Partial<AppSettings>[] = []
  return {
    writes,
    get: () => s,
    update: vi.fn(async (p: Partial<AppSettings>) => {
      writes.push(p)
      s = parseSettings({ ...s, ...p })
      return s
    })
  }
}

interface Deferred<T> {
  promise: Promise<T>
  resolve: (v: T) => void
}
function deferred<T>(): Deferred<T> {
  let res!: (v: T) => void
  const promise = new Promise<T>((r) => (res = r))
  return { promise, resolve: res }
}

interface GitWorld {
  head: number
  remotes: string
  dirty: string
  shallow: string
  branch: string | null
  /** Exit codes of `merge-base --is-ancestor HEAD <tag>` and `<tag> HEAD`. */
  headInTag: number
  tagInHead: number
  /** When set, `git fetch` waits for it. */
  fetchGate?: Promise<void>
  /** A warning git prints on stderr for every command. */
  stderrNoise?: string
  /** What rev-list --count prints instead of the number. */
  countText?: string
  /** Untracked, non-ignored files (ls-files --others --exclude-standard). */
  untracked?: string
  /** git merge --ff-only refuses (an untracked file in the way). */
  mergeFails?: boolean
}

const ORIGIN = 'origin\thttps://github.com/speedyrulz/llama.cpp (fetch)\norigin\thttps://github.com/speedyrulz/llama.cpp (push)\n'
const WITH_UPSTREAM = ORIGIN + 'upstream\tgit@github.com:ggml-org/llama.cpp.git (fetch)\nupstream\tgit@github.com:ggml-org/llama.cpp.git (push)\n'

/** The whole fake world of one update: the checkout, git, cmake, the new exe and GitHub. */
function world(
  opts: Partial<GitWorld> & {
    smokeBuild?: number
    devices?: string
    versionCode?: number
    cmakeGate?: Promise<ProcResult>
    settings?: Partial<AppSettings>
    releases?: unknown[][]
    exeRel?: string[]
    /** The Ninja build outside the checkout (NINJA_BUILD) instead of the Visual Studio one inside it. */
    ninja?: boolean
    runCmd?: RunCmd
  } = {}
) {
  const git: GitWorld = { head: 12990, remotes: WITH_UPSTREAM, dirty: '', shallow: 'false', branch: 'master', headInTag: 0, tagInHead: 1, ...opts }
  const buildDir = opts.ninja ? NINJA_BUILD : OLD_BUILD
  const oldExe = opts.ninja ? NINJA_EXE : opts.exeRel ? join(OLD_BUILD, ...opts.exeRel, 'llama-server.exe') : OLD_EXE
  const disk = fakeFs(
    [join(CO, '.git'), join(CO, 'CMakeLists.txt'), join(CO, 'include', 'llama.h'), join(CO, 'ggml', 'CMakeLists.txt'), join(buildDir, 'CMakeCache.txt'), oldExe, 'C:/Program Files/CMake/bin/cmake.exe', ...(opts.ninja ? [CL, VCVARS, NINJA_PROGRAM, LINK, NVCC] : [])],
    { [join(buildDir, 'CMakeCache.txt')]: opts.ninja ? NINJA_CACHE : CACHE }
  )
  const cmdLines: { line: string; env: Record<string, string> }[] = []
  const calls: { cmd: string; args: string[]; env?: NodeJS.ProcessEnv; timeoutMs?: number }[] = []
  const settings = fakeSettings(opts.settings)
  /** Settings as they were when cmake configure started. */
  let atConfigure: AppSettings | null = null
  let pid = 1000
  const ok = (output = ''): ProcResult => ({ code: 0, output, stdout: output })
  const spawn: SpawnProc = (cmd, args, o) => {
    calls.push({ cmd, args, env: o.env, timeoutMs: o.timeoutMs })
    const run = async (): Promise<ProcResult> => {
      if (cmd === 'git') {
        const a = args.join(' ')
        if (a === 'rev-parse --is-shallow-repository') return ok(git.shallow)
        if (a === 'rev-list --count HEAD') return ok(git.countText ?? String(git.head))
        if (a === 'symbolic-ref --short -q HEAD') return git.branch ? ok(git.branch) : { code: 1, output: '', stdout: '' }
        if (a === 'remote -v') return ok(git.remotes)
        if (a.startsWith('status --porcelain')) return ok(git.dirty)
        if (a.startsWith('remote add upstream')) {
          git.remotes += 'upstream\thttps://github.com/ggml-org/llama.cpp.git (fetch)\n'
          return ok()
        }
        if (args[0] === 'fetch') {
          await git.fetchGate
          return ok()
        }
        if (a.startsWith('merge-base --is-ancestor HEAD')) return { code: git.headInTag, output: '', stdout: '' }
        if (a.startsWith('merge-base --is-ancestor refs/tags/')) return { code: git.tagInHead, output: '', stdout: '' }
        if (args[0] === 'merge') {
          if (git.mergeFails) return { code: 128, output: 'error: The following untracked working tree files would be overwritten by merge:\n\tfoo.txt', stdout: '' }
          git.head = Number(args[2].replace('refs/tags/b', ''))
          return ok('Fast-forward')
        }
        if (a === 'ls-files --others --exclude-standard') return ok(git.untracked ?? '')
        if (a === 'rev-parse --short=9 HEAD') return ok('abc123def')
        return { code: 1, output: `unexpected git ${a}`, stdout: '' }
      }
      // cmake
      if (args[0] === '-S') {
        atConfigure = settings.get()
        return ok('-- Configuring done')
      }
      if (args[0] === '--build') {
        const r = opts.cmakeGate ? await opts.cmakeGate : ok('Build succeeded.')
        if (r.code === 0) disk.add(opts.ninja ? join(args[1], 'bin', 'llama-server.exe') : join(args[1], 'bin', args[args.indexOf('--config') + 1], 'llama-server.exe'))
        return r
      }
      return { code: 1, output: 'unexpected cmake', stdout: '' }
    }
    const done = run().then((r) => (cmd === 'git' && git.stderrNoise ? { ...r, output: `${git.stderrNoise}\n${r.output}` } : r)).then((r) => {
      for (const l of r.output.split('\n')) if (l) o.onLine?.(l)
      return r
    })
    return { pid: ++pid, done }
  }
  const info: EngineInfo = { ok: true, exePath: oldExe, version: opts.ninja ? '1.1.1-dev (build 12990, commit 15dd330d5)' : '1.0.0-dev (build 12681, commit d141011c2)', devices: [{ id: 'CUDA0', name: 'a' }, { id: 'CUDA1', name: 'b' }] as EngineInfo['devices'], searched: [] }
  const engine = { getInfo: vi.fn(async (_refresh?: boolean): Promise<EngineInfo> => info), setSwitching: vi.fn() }
  const killTree = vi.fn(async (_pid: number | undefined) => undefined)
  const trash = vi.fn(async (_p: string) => undefined)
  const lock = new CheckoutLock()
  const pages = opts.releases ?? [[{ tag_name: 'v1.1.1' }, { tag_name: 'b13171' }, { tag_name: 'b13999', draft: true }, { tag_name: 'b13170' }, { tag_name: 'nightly' }]]
  const fetched: { url: string; signal: unknown }[] = []
  const deps: UpdaterDeps = {
    engine,
    settings,
    gate: new ModelGate(),
    instances: { localActivity: () => [], unloadAllLocal: async () => undefined },
    checkoutLock: lock,
    trash,
    onStatus: () => undefined,
    onLog: () => undefined,
    spawn,
    runExe: async (_exe, args) => (args[0] === '--version' ? { code: opts.versionCode ?? 0, output: versionText(opts.smokeBuild ?? git.head) } : { code: 0, output: opts.devices ?? DEVICES }),
    killTree,
    sleep: async () => undefined,
    fetch: (async (url: string, init: { signal?: unknown }) => {
      fetched.push({ url, signal: init?.signal })
      const page = Number(/[?&]page=(\d+)/.exec(url)?.[1] ?? 1)
      return { ok: true, status: 200, json: async () => pages[page - 1] ?? [] }
    }) as unknown as typeof fetch,
    fs: disk.fs,
    env: () => ({ PATH: 'x', Foo: '1' }),
    runCmd:
      opts.runCmd ??
      (async (line, env) => {
        cmdLines.push({ line, env })
        return { code: 0, stdout: Buffer.from(SET_OUTPUT, 'utf16le') }
      })
  }
  const updater = new EngineUpdater(deps)
  const gitCalls = (): string[] => calls.filter((c) => c.cmd === 'git').map((c) => c.args.join(' '))
  const cmakeCalls = () => calls.filter((c) => c.cmd !== 'git')
  const finished = () => vi.waitFor(() => expect(updater.status().running).toBe(false))
  return { git, disk, calls, gitCalls, cmakeCalls, settings, engine, killTree, trash, lock, updater, deps, finished, fetched, cmdLines, atConfigure: () => atConfigure }
}

describe('pure helpers', () => {
  it('picks the highest b<N> release and ignores v1.1.1, drafts and other tags', () => {
    expect(pickNewestBuildRelease([{ tag_name: 'v1.1.1' }, { tag_name: 'b13171' }, { tag_name: 'b13999', draft: true }, { tag_name: 'b9999' }, { tag_name: 'b13170x' }, null])).toEqual({
      tag: 'b13171',
      build: 13171
    })
    expect(pickNewestBuildRelease([{ tag_name: 'v1.1.1' }])).toBeNull()
    expect(pickNewestBuildRelease({})).toBeNull()
  })

  it('reads the build number from both version formats', () => {
    expect(parseBuild('1.0.0-dev (build 12681, commit d141011c2)')).toEqual({ build: 12681, commit: 'd141011c2' })
    expect(parseBuild('12681 (d141011c2)')).toEqual({ build: 12681, commit: 'd141011c2' })
    expect(parseBuild(undefined)).toEqual({ build: null, commit: null })
  })

  it('names the new folder build-cuda-b<N>, then -2, -3 when taken', () => {
    const taken = new Set<string>()
    const exists = (p: string): boolean => taken.has(key(p))
    expect(nextBuildFolder(CO, 13171, exists)).toBe(join(CO, 'build-cuda-b13171'))
    taken.add(key(join(CO, 'build-cuda-b13171')))
    expect(nextBuildFolder(CO, 13171, exists)).toBe(join(CO, 'build-cuda-b13171-2'))
    taken.add(key(join(CO, 'build-cuda-b13171-2')))
    expect(nextBuildFolder(CO, 13171, exists)).toBe(join(CO, 'build-cuda-b13171-3'))
  })

  it('copies GGML/LLAMA options of the right types, keeps ; values whole and maps the generator', () => {
    const r = cmakeArgsFromCache(CACHE, CO, 'C:\\ll\\build-cuda-b13171')
    if ('error' in r) throw new Error(r.error)
    expect(r.args.slice(0, 8)).toEqual(['-S', CO, '-B', 'C:\\ll\\build-cuda-b13171', '-G', 'Visual Studio 17 2022', '-A', 'x64'])
    expect(r.args).not.toContain('-T') // empty toolset
    expect(r.args).toContain('-DCMAKE_CUDA_ARCHITECTURES=89;120')
    expect(r.args).toContain('-DLLAMA_CURL=OFF')
    expect(r.args).toContain('-DGGML_CUDA:BOOL=ON')
    expect(r.args).toContain('-DGGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16')
    expect(r.args).toContain('-DLLAMA_BUILD_SERVER:BOOL=ON')
    const joined = r.args.join(' ')
    for (const skipped of ['GGML_CCACHE_PROGRAM', 'GGML_SOME_DIR', 'GGML_STATIC_THING', 'GGML_INTERNAL_THING', 'CMAKE_BUILD_TYPE', 'LLAMA_BUILD_NUMBER', 'CMAKE_COMMAND']) {
      expect(joined).not.toContain(skipped)
    }
    expect(r.cmake).toBe('C:/Program Files/CMake/bin/cmake.exe')
  })

  it('refuses a build made with a generator it cannot run', () => {
    const r = cmakeArgsFromCache(CACHE.replace('Visual Studio 17 2022', 'Xcode'), CO, 'x')
    expect('error' in r && r.error).toMatch(/"Xcode" generator/)
    expect('error' in cmakeArgsFromCache(CACHE.replace('Visual Studio 17 2022', 'Ninja'), CO, 'x')).toBe(false)
    expect('error' in cmakeArgsFromCache('GGML_CUDA:BOOL=ON', CO, 'x')).toBe(true)
  })

  it('recognises the upstream remote in its https and ssh forms', () => {
    for (const u of [
      'https://github.com/ggml-org/llama.cpp',
      'https://github.com/ggml-org/llama.cpp.git',
      'https://github.com/ggml-org/llama.cpp/',
      'git@github.com:ggml-org/llama.cpp.git',
      'git@github.com:ggml-org/llama.cpp',
      'ssh://git@github.com/ggml-org/llama.cpp.git',
      'HTTPS://GitHub.com/GGML-org/llama.cpp.git'
    ]) {
      expect(isUpstreamUrl(u), u).toBe(true)
    }
    for (const u of ['https://github.com/speedyrulz/llama.cpp', 'https://github.com/ggml-org/llama.cpp-fork', 'https://gitlab.com/ggml-org/llama.cpp', 'https://github.com/ggml-org/whisper.cpp']) {
      expect(isUpstreamUrl(u), u).toBe(false)
    }
  })
})

describe('check', () => {
  it('shows the installed build, the checkout and the newest release', async () => {
    const w = world()
    const s = await w.updater.checkNow()
    expect(s.check).toMatchObject({
      installed: { build: 12681, commit: 'd141011c2' },
      checkout: { dir: CO, buildDir: OLD_BUILD, head: 12990, branch: 'master' },
      newest: { tag: 'b13171', build: 13171 },
      upstreamRemote: 'upstream',
      problem: null,
      updateAvailable: true
    })
    expect(s.check?.cmakeArgs).toContain(join(CO, 'build-cuda-b13171'))
    // Read-only: nothing that changes the checkout ran.
    expect(w.gitCalls().some((c) => /^(fetch|merge |remote add)/.test(c))).toBe(false)
  })

  it('refuses a shallow clone', async () => {
    const w = world({ shallow: 'true' })
    expect((await w.updater.checkNow()).check?.problem).toMatch(/shallow/)
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/shallow/)
  })

  it('says so when the exe was not built from a checkout', async () => {
    const w = world()
    w.disk.set.delete(key(join(CO, '.git')))
    expect((await w.updater.checkNow()).check?.problem).toMatch(/not built from a llama.cpp checkout/)
  })
})

describe('update', () => {
  it('fast-forwards, builds into a new folder with the copied options, tests it and records it ready', async () => {
    const w = world()
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.ok).toBe(true)
    expect(w.gitCalls()).toContain('fetch --no-tags -- upstream refs/tags/b13171:refs/tags/b13171')
    expect(w.gitCalls()).toContain('merge --ff-only refs/tags/b13171')
    expect(w.gitCalls().some((c) => /rebase|reset|push|--force/.test(c))).toBe(false)
    const [configure, build] = w.cmakeCalls()
    expect(configure.cmd).toBe('C:/Program Files/CMake/bin/cmake.exe')
    expect(configure.args).toContain('-DGGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16')
    expect(configure.env?.MSBUILDDISABLENODEREUSE).toBe('1')
    expect(build.args).toEqual(['--build', join(CO, 'build-cuda-b13171'), '--config', 'Release', '--target', 'llama-server', '-j'])
    // The record was written (state building) before cmake configured.
    expect(w.atConfigure()?.engineBuilds).toMatchObject([{ dir: join(CO, 'build-cuda-b13171'), state: 'building' }])
    expect(s.builds).toMatchObject([{ dir: join(CO, 'build-cuda-b13171'), exeDir: join(CO, 'build-cuda-b13171', 'bin', 'Release'), build: 13171, state: 'ready', commit: 'abc123def' }])
    // Not switched: the engine setting is untouched until the user switches.
    expect(w.settings.get().enginePath).toBe('')
  })

  it('builds the Quantize tools the build in use has, and only warns when one of them fails', async () => {
    const w = world()
    const tool = (name: string): string => join(OLD_EXE_DIR, process.platform === 'win32' ? `${name}.exe` : name)
    w.disk.add(tool('llama-quantize'))
    w.disk.add(tool('llama-imatrix'))
    const spawn = w.deps.spawn!
    w.deps.spawn = (cmd, args, o) => {
      const p = spawn(cmd, args, o)
      return args.includes('llama-imatrix') ? { ...p, done: p.done.then(() => ({ code: 1, output: 'error', stdout: '' })) } : p
    }
    const updater = new EngineUpdater(w.deps)
    await updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(updater.status().running).toBe(false))
    expect(w.cmakeCalls().slice(1).map((c) => c.args[c.args.indexOf('--target') + 1])).toEqual(['llama-server', 'llama-quantize', 'llama-imatrix'])
    const outcome = updater.status().outcome
    expect(outcome?.warnings).toEqual([expect.stringMatching(/^llama-imatrix could not be built/)])
    // The fake disk has Windows names only, so the test of the new build can pass only there.
    if (process.platform === 'win32') expect(outcome?.ok).toBe(true)
  })

  it('parses git stdout only, so a warning on stderr changes no count and no yes/no', async () => {
    const w = world({ stderrNoise: 'warning: unable to access some config file' })
    const s = await w.updater.checkNow()
    expect(s.check?.problem).toBeNull()
    expect(s.check?.checkout).toMatchObject({ head: 12990, branch: 'master' })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome?.ok).toBe(true)
    expect(w.updater.status().builds).toMatchObject([{ dir: join(CO, 'build-cuda-b13171'), build: 13171 }])
  })

  it('refuses a commit count that is not a number', async () => {
    const w = world({ countText: 'fatal: something' })
    expect((await w.updater.checkNow()).check?.problem).toMatch(/not a number/)
  })

  it('stops on a dirty working tree before changing anything', async () => {
    const w = world({ dirty: ' M ggml/src/ggml.c' })
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/uncommitted changes/)
    expect(w.gitCalls().some((c) => /^(fetch|merge |remote add)/.test(c))).toBe(false)
    expect(w.cmakeCalls()).toHaveLength(0)
    expect(w.updater.status().running).toBe(false)
  })

  it('stops on a detached HEAD', async () => {
    const w = world({ branch: null })
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/detached HEAD/)
  })

  it('stops on a diverged fork and changes nothing', async () => {
    const w = world({ headInTag: 1, tagInHead: 1 })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.ok).toBe(false)
    expect(s.outcome?.message).toMatch(/own commits.*not changed/)
    expect(w.gitCalls().some((c) => c.startsWith('merge '))).toBe(false)
    expect(w.cmakeCalls()).toHaveLength(0)
    expect(s.builds).toEqual([])
    expect(w.git.head).toBe(12990)
  })

  it('builds HEAD as it is with a warning when the checkout is already past the newest release', async () => {
    const w = world({ head: 13200, headInTag: 1, tagInHead: 0 })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.ok).toBe(true)
    expect(s.outcome?.warnings.join(' ')).toMatch(/already past b13171/)
    expect(w.gitCalls().some((c) => c.startsWith('merge '))).toBe(false)
    expect(s.builds).toMatchObject([{ dir: join(CO, 'build-cuda-b13200'), build: 13200, state: 'ready' }])
  })

  it('asks before adding the upstream remote, then adds it and fetches from it', async () => {
    const w = world({ remotes: ORIGIN })
    expect((await w.updater.checkNow()).check?.upstreamRemote).toBeNull()
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/upstream/)
    expect(w.gitCalls().some((c) => c.startsWith('remote add'))).toBe(false)
    await w.updater.start({ build: 13171, addUpstream: true })
    await w.finished()
    expect(w.gitCalls()).toContain('remote add upstream https://github.com/ggml-org/llama.cpp.git')
    expect(w.gitCalls()).toContain('fetch --no-tags -- upstream refs/tags/b13171:refs/tags/b13171')
    expect(w.updater.status().outcome?.ok).toBe(true)
  })

  it('refuses when a remote named upstream points somewhere else', async () => {
    const w = world({ remotes: ORIGIN + 'upstream\thttps://github.com/someone/llama.cpp (fetch)\n' })
    await expect(w.updater.start({ build: 13171, addUpstream: true })).rejects.toThrow(/already has a remote named "upstream"/)
  })

  it('refuses a confirmed build that is no longer the newest', async () => {
    const w = world()
    await expect(w.updater.start({ build: 13100, addUpstream: false })).rejects.toThrow(/b13171/)
  })

  it('keeps the old engine when the smoke test fails', async () => {
    const w = world({ smokeBuild: 12681 })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.ok).toBe(false)
    expect(s.outcome?.message).toMatch(/reports build 12681, not build 13171.*keeps using/)
    expect(s.builds).toMatchObject([{ state: 'failed' }])
    expect(w.settings.get().enginePath).toBe('')
    expect(w.engine.setSwitching).not.toHaveBeenCalled()
  })

  it('fails the smoke test when the new build sees fewer GPUs', async () => {
    const w = world({ devices: 'Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 22000 MiB free)\n' })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome?.message).toMatch(/sees 1 GPU device; the build in use sees 2/)
  })

  it('cancel during cmake kills the process tree and sends the half folder to the Recycle Bin', async () => {
    const gate = deferred<ProcResult>()
    const w = world({ cmakeGate: gate.promise })
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.disk.add(join(CO, 'build-cuda-b13171'))
    expect(w.updater.status().cancelable).toBe(true)
    expect(w.updater.cancel()).toBe(true)
    expect(w.killTree).toHaveBeenCalledTimes(1)
    expect(w.trash).not.toHaveBeenCalled() // only once the process has closed
    gate.resolve({ code: 1, output: 'killed', stdout: '' })
    await w.finished()
    expect(w.trash).toHaveBeenCalledWith(join(CO, 'build-cuda-b13171'))
    const s = w.updater.status()
    expect(s.outcome?.message).toMatch(/cancelled/)
    expect(s.outcome).toMatchObject({ ok: false, build: null, cancelled: true })
    expect(s.builds).toEqual([])
  })

  it('gives no notification for a cancelled update, and one for a failed one', async () => {
    const shown: string[] = []
    const watched = (w: ReturnType<typeof world>): ReturnType<typeof world> => {
      const n = new JobNotifier({ enabled: () => true, windowFocused: () => false, quitting: () => false, background: false, show: (title) => void shown.push(title), open: () => undefined })
      w.deps.onStatus = (s) => n.engineUpdate(s)
      return w
    }
    const gate = deferred<ProcResult>()
    const w = watched(world({ cmakeGate: gate.promise }))
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.updater.cancel()
    gate.resolve({ code: 1, output: 'killed', stdout: '' })
    await w.finished()
    expect(shown).toEqual([])
    const bad = watched(world({ cmakeGate: Promise.resolve({ code: 1, output: 'error', stdout: '' }) }))
    await bad.updater.start({ build: 13171, addUpstream: false })
    await bad.finished()
    await vi.waitFor(() => expect(shown).toEqual(['llama.cpp build failed']))
    expect(bad.updater.status().outcome).not.toHaveProperty('cancelled')
  })

  it('retries the trash after cancel while files are still locked', async () => {
    const gate = deferred<ProcResult>()
    const w = world({ cmakeGate: gate.promise })
    w.trash.mockRejectedValueOnce(new Error('in use')).mockRejectedValueOnce(new Error('in use'))
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.disk.add(join(CO, 'build-cuda-b13171'))
    w.updater.cancel()
    gate.resolve({ code: 1, output: '', stdout: '' })
    await w.finished()
    expect(w.trash).toHaveBeenCalledTimes(3)
    expect(w.updater.status().builds).toEqual([])
    expect(w.updater.status().outcome?.warnings).toEqual([])
  })

  it('a failed trash after cancel is not fatal and leaves a cancelled record for Clean up', async () => {
    const gate = deferred<ProcResult>()
    const w = world({ cmakeGate: gate.promise })
    w.trash.mockRejectedValue(new Error('in use'))
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.disk.add(join(CO, 'build-cuda-b13171'))
    w.updater.cancel()
    gate.resolve({ code: 1, output: '', stdout: '' })
    await w.finished()
    const s = w.updater.status()
    expect(w.trash).toHaveBeenCalledTimes(3)
    expect(s.outcome?.warnings.join(' ')).toMatch(/could not be moved to the Recycle Bin/)
    expect(s.builds).toMatchObject([{ state: 'cancelled' }])
  })

  it('cannot cancel during the git steps', async () => {
    const fetchGate = deferred<void>()
    const w = world({ fetchGate: fetchGate.promise })
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Fetching/))
    expect(w.updater.status().cancelable).toBe(false)
    expect(w.updater.cancel()).toBe(false)
    fetchGate.resolve()
    await w.finished()
    expect(w.updater.status().outcome?.ok).toBe(true)
  })

  it('refuses a conversion during the git steps, and an update during a conversion', async () => {
    const fetchGate = deferred<void>()
    const w = world({ fetchGate: fetchGate.promise })
    const converter = new AdapterConverter({
      checkoutLock: w.lock,
      resolveExe: async () => OLD_EXE,
      getModelsDir: () => 'C:\\LLM',
      findPython: async () => null,
      onLog: () => undefined,
      onConverted: () => undefined
    })
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.lock.heldBy()).toBe('git'))
    const r = await converter.convert({ sourceDir: 'C:\\peft', outName: 'x.gguf' } as never)
    expect(r).toMatchObject({ ok: false })
    expect((r as { error: string }).error).toMatch(/updater is changing the llama.cpp folder/)
    fetchGate.resolve()
    await w.finished()
    expect(w.lock.heldBy()).toBeNull()

    // The other way round.
    const w2 = world()
    const release = w2.lock.take('convert')
    expect(typeof release).toBe('function')
    await expect(w2.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/LoRA conversion/)
    expect(w2.gitCalls().some((c) => c.startsWith('fetch'))).toBe(false)
  })

  it('marks a build left in building at start as failed (interrupted)', async () => {
    const rec: EngineBuildRecord = { dir: join(CO, 'build-cuda-b13000'), exeDir: join(CO, 'build-cuda-b13000', 'bin', 'Release'), build: 13000, commit: '', createdAt: 1, state: 'building', cmakeArgs: [], note: '' }
    const w = world({ settings: { engineBuilds: [rec, { ...rec, dir: 'C:\\ll\\build-cuda-b12000', state: 'ready' }] } })
    await w.updater.init()
    expect(w.settings.get().engineBuilds).toMatchObject([
      { build: 13000, state: 'failed', note: expect.stringMatching(/Interrupted/) },
      { state: 'ready' }
    ])
  })
})

// ---------- switch ----------

function readyRecord(dir: string, exeDir: string): EngineBuildRecord {
  return { dir, exeDir, build: 13171, commit: 'abc', createdAt: 1, state: 'ready', cmakeArgs: [], note: '' }
}

/** A switch world with a fake engine that answers from the configured folder, or the old exe (auto-detect). */
function switchWorld(opts: { fallbackOnly?: boolean; newBroken?: boolean; enginePath?: string; targetBroken?: number } = {}) {
  const NEW_DIR = join(CO, 'build-cuda-b13171')
  const NEW_EXE_DIR = join(NEW_DIR, 'bin', 'Release')
  const disk = fakeFs([OLD_EXE, NEW_DIR, join(NEW_EXE_DIR, 'llama-server.exe'), join(CO, '.git'), join(CO, 'CMakeLists.txt')])
  const settings = fakeSettings({ enginePath: opts.enginePath ?? '', engineBuilds: [readyRecord(NEW_DIR, NEW_EXE_DIR)] })
  const engine = {
    getInfo: vi.fn(async (): Promise<EngineInfo> => {
      const p = settings.get().enginePath
      const exe = p && !opts.fallbackOnly ? join(p, 'llama-server.exe') : OLD_EXE
      if (opts.newBroken && p && key(p) === key(NEW_EXE_DIR)) return { ok: false, exePath: exe, devices: [], searched: [], error: 'crashed' }
      return { ok: true, exePath: exe, version: 'x', devices: [], searched: [] }
    }),
    setSwitching: vi.fn()
  }
  let loaded = ['Qwen 3']
  const instances = { localActivity: () => loaded, unloadAllLocal: vi.fn(async () => void (loaded = [])) }
  const gate = new ModelGate()
  const ran: string[] = []
  const runExe = vi.fn(async (exe: string, args: string[]) => {
    ran.push(`${exe} ${args[0]}`)
    // The engine block must already be on while the target is tested.
    expect(engine.setSwitching).toHaveBeenLastCalledWith(true)
    if (opts.targetBroken && key(exe).includes('b13171')) return { code: opts.targetBroken, output: 'crash' }
    return args[0] === '--version' ? { code: 0, output: versionText(key(exe).includes('b13171') ? 13171 : 12681) } : { code: 0, output: DEVICES }
  })
  const updater = new EngineUpdater({
    engine,
    settings,
    gate,
    instances,
    checkoutLock: new CheckoutLock(),
    trash: async () => undefined,
    onStatus: () => undefined,
    onLog: () => undefined,
    runExe,
    fs: disk.fs
  })
  return { ran, runExe, NEW_DIR, NEW_EXE_DIR, disk, settings, engine, instances, gate, updater, unloadAll: () => (loaded = []) }
}

describe('switch', () => {
  it('is refused while the model gate is held', async () => {
    const w = switchWorld()
    w.unloadAll()
    const release = w.gate.take('chat:1')
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, true)
    expect(r).toEqual({ ok: false, error: 'LLM Suite is already writing a chat reply on the computer.' })
    expect(w.settings.get().enginePath).toBe('')
    if (typeof release === 'function') release()
  })

  it('holds the gate with its own sentence while switching', async () => {
    const w = switchWorld()
    w.unloadAll()
    let seen: string | null = null
    w.settings.update.mockImplementationOnce(async (p) => {
      seen = w.gate.busyReason()
      return { ...w.settings.get(), ...p }
    })
    await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(seen).toBe('LLM Suite is switching the llama.cpp engine.')
    expect(w.gate.heldBy()).toBeNull()
  })

  it('is refused while a model on this PC is loaded or loading, and unloads first when asked', async () => {
    const w = switchWorld()
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r).toEqual({ ok: false, needsUnload: ['Qwen 3'] })
    expect(w.settings.get().enginePath).toBe('')
    expect(w.gate.heldBy()).toBeNull()
    const r2 = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, true)
    expect(w.instances.unloadAllLocal).toHaveBeenCalledTimes(1)
    expect(r2.ok).toBe(true)
    expect(w.settings.get().enginePath).toBe(w.NEW_EXE_DIR)
    expect(w.gate.heldBy()).toBeNull()
  })

  it('refuses a build that is not ready', async () => {
    const w = switchWorld()
    w.unloadAll()
    const r = await w.updater.switchTo({ kind: 'build', dir: 'C:\\elsewhere' }, false)
    expect(r).toMatchObject({ ok: false, error: expect.stringMatching(/not a finished/) })
  })

  it('restores the previous setting when the probe answers from another exe (auto-detect fallback)', async () => {
    const w = switchWorld({ fallbackOnly: true, enginePath: '' })
    w.unloadAll()
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r).toMatchObject({ ok: false, error: expect.stringMatching(/answered from .*build-cuda\\bin\\Release/) })
    expect(w.settings.get().enginePath).toBe('')
    expect(w.settings.get().previousEngineDir).toBe('')
    expect(w.engine.setSwitching).toHaveBeenLastCalledWith(false)
  })

  it('restores the previous setting when the new build does not start', async () => {
    const w = switchWorld({ newBroken: true, enginePath: OLD_EXE_DIR })
    w.unloadAll()
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r).toMatchObject({ ok: false, error: expect.stringMatching(/crashed/) })
    expect(w.settings.get().enginePath).toBe(OLD_EXE_DIR)
    expect(w.settings.get().previousEngineDir).toBe('')
  })

  it('records the resolved folder in use as previous, and Switch back returns to it', async () => {
    const w = switchWorld({ enginePath: '' })
    w.unloadAll()
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r.ok).toBe(true)
    // The setting was empty (auto-detect); the folder that was actually used is recorded, in the same write.
    expect(w.settings.get().previousEngineDir).toBe(OLD_EXE_DIR)
    expect(w.settings.writes).toContainEqual({ enginePath: w.NEW_EXE_DIR, previousEngineDir: OLD_EXE_DIR })
    expect(w.settings.get().enginePath).toBe(w.NEW_EXE_DIR)
    const back = await w.updater.switchTo({ kind: 'previous' }, false)
    expect(back.ok).toBe(true)
    expect(w.settings.get().enginePath).toBe(OLD_EXE_DIR)
    expect(w.settings.get().previousEngineDir).toBe(w.NEW_EXE_DIR)
  })
})

describe('resolveExe during a switch', () => {
  const dirs: string[] = []
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
  })

  it('rejects while the engine is being switched, and works again after', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-updater-'))
    dirs.push(root)
    const oldDir = join(root, 'old')
    const newDir = join(root, 'new')
    for (const d of [oldDir, newDir]) {
      rmSync(d, { recursive: true, force: true })
      mkdirSync(d, { recursive: true })
      writeFileSync(join(d, 'llama-server.exe'), '')
    }
    const settings = fakeSettings({ enginePath: oldDir, engineBuilds: [readyRecord(dirname(newDir) + '\\build-x', newDir)] })
    // Only the versions are faked; the exe files are empty.
    const engine = new EngineService(
      () => settings.get().enginePath,
      async (exe, args) => (args[0] === '--version' ? { code: 0, output: versionText(exe.includes('new') ? 13171 : 12681) } : { code: 0, output: DEVICES })
    )
    const hold = deferred<void>()
    const realUpdate = settings.update.getMockImplementation()!
    settings.update.mockImplementationOnce(async (p) => {
      await hold.promise
      return realUpdate(p)
    })
    const updater = new EngineUpdater({
      engine,
      settings,
      gate: new ModelGate(),
      instances: { localActivity: () => [], unloadAllLocal: async () => undefined },
      checkoutLock: new CheckoutLock(),
      trash: async () => undefined,
      onStatus: () => undefined,
      onLog: () => undefined,
      runExe: async (exe, args) => (args[0] === '--version' ? { code: 0, output: versionText(exe.includes('new') ? 13171 : 12681) } : { code: 0, output: DEVICES }),
      fs: { exists: (p) => existsSync(p), readText: async () => '', dirSize: async () => 0, realpath: (p) => realpathSync.native(p), mkdir: async () => undefined }
    })
    const switching = updater.switchTo({ kind: 'build', dir: dirname(newDir) + '\\build-x' }, false)
    await vi.waitFor(() => expect(updater.isSwitching()).toBe(true))
    await vi.waitFor(() => expect(settings.update).toHaveBeenCalled())
    await expect(engine.resolveExe()).rejects.toThrow(/being switched/)
    hold.resolve()
    const r = await switching
    expect(r.ok).toBe(true)
    expect(await engine.resolveExe()).toBe(join(newDir, 'llama-server.exe'))
  })
})

describe('clean up', () => {
  it('offers only updater-made folders that are neither in use nor the previous build', async () => {
    const w = switchWorld({ enginePath: '' })
    const extra = (n: number, state: EngineBuildRecord['state']): EngineBuildRecord => ({
      ...readyRecord(join(CO, `build-cuda-b${n}`), join(CO, `build-cuda-b${n}`, 'bin', 'Release')),
      build: n,
      state
    })
    const prev = extra(12000, 'ready')
    await w.settings.update({ engineBuilds: [...w.settings.get().engineBuilds, prev, extra(11000, 'failed'), extra(10000, 'ready')], previousEngineDir: prev.exeDir })
    // In use: the original build-cuda (auto-detect), so the b13171 build is offered too.
    const list = await w.updater.cleanupList()
    expect(list.map((i) => i.build).sort()).toEqual([10000, 11000, 13171])
    expect(list.find((i) => i.build === 13171)).toMatchObject({ exists: true, bytes: 1234 })
    w.disk.add(join(CO, 'build-cuda-b10000'))
    const trash = vi.fn(async (_p: string) => undefined)
    ;(w.updater as unknown as { deps: UpdaterDeps }).deps.trash = trash
    const r = await w.updater.cleanup([join(CO, 'build-cuda-b10000'), join(CO, 'build-cuda-b12000'), OLD_BUILD])
    expect(r.removed).toEqual([join(CO, 'build-cuda-b10000')])
    expect(r.failed.map((f) => f.dir)).toEqual([join(CO, 'build-cuda-b12000'), OLD_BUILD])
    expect(trash).toHaveBeenCalledTimes(1)
    expect(trash).toHaveBeenCalledWith(join(CO, 'build-cuda-b10000'))
    expect(w.settings.get().engineBuilds.map((b) => b.build)).not.toContain(10000)
  })
})

describe('settings', () => {
  it('drops a bad build record on its own and keeps the others', () => {
    const good = readyRecord('C:\\ll\\build-cuda-b1', 'C:\\ll\\build-cuda-b1\\bin\\Release')
    const s = parseSettings({ engineBuilds: [good, { dir: 'x' }, 'junk'], previousEngineDir: 5 })
    expect(s.engineBuilds).toEqual([good])
    expect(s.previousEngineDir).toBe('')
  })
})

// ---------- review fixes ----------

describe('review fixes: helpers', () => {
  it('reads the build configuration from the folder the exe sits in', () => {
    expect(buildConfigOf(join('bin', 'Release'))).toEqual({ config: 'Release', exeRel: join('bin', 'Release') })
    expect(buildConfigOf(join('bin', 'RelWithDebInfo'))).toEqual({ config: 'RelWithDebInfo', exeRel: join('bin', 'RelWithDebInfo') })
    expect(buildConfigOf('bin')).toEqual({ config: 'Release', exeRel: join('bin', 'Release') })
  })

  it('anchors the version line, so a backend line that mentions "version:" does not shadow it', () => {
    const out = 'ggml_vulkan: driver version: 1.3.280\nload_backend: loaded CUDA backend\nversion: 12681 (d141011c2)\nbuilt with MSVC'
    expect(parseVersion(out)).toBe('12681 (d141011c2)')
    expect(parseVersion('  version: 1.0.0-dev (build 1, commit a)')).toBe('1.0.0-dev (build 1, commit a)')
  })

  it('copies the companion options whatever their type and skips empty values', () => {
    const cache = [
      'CMAKE_GENERATOR:INTERNAL=Visual Studio 17 2022',
      'CMAKE_TOOLCHAIN_FILE:FILEPATH=C:/vcpkg/scripts/buildsystems/vcpkg.cmake',
      'BUILD_SHARED_LIBS:BOOL=ON',
      'OPENSSL_ROOT_DIR:PATH=C:/OpenSSL-Win64',
      'CUDAToolkit_ROOT:PATH=',
      'CURL_DIR:INTERNAL=C:/curl/lib/cmake',
      'CMAKE_CUDA_ARCHITECTURES:STRING=',
      'GGML_CUDA_FA_QUANTS:STRING=',
      'GGML_CUDA:BOOL=ON',
      'OTHER_THING:PATH=C:/x'
    ].join('\n')
    const r = cmakeArgsFromCache(cache, CO, 'x')
    if ('error' in r) throw new Error(r.error)
    expect(r.args).toContain('-DCMAKE_TOOLCHAIN_FILE:FILEPATH=C:/vcpkg/scripts/buildsystems/vcpkg.cmake')
    expect(r.args).toContain('-DBUILD_SHARED_LIBS:BOOL=ON')
    expect(r.args).toContain('-DOPENSSL_ROOT_DIR:PATH=C:/OpenSSL-Win64')
    expect(r.args).toContain('-DCURL_DIR=C:/curl/lib/cmake')
    const joined = r.args.join(' ')
    for (const skipped of ['CUDAToolkit_ROOT', 'CMAKE_CUDA_ARCHITECTURES', 'GGML_CUDA_FA_QUANTS', 'OTHER_THING']) expect(joined).not.toContain(skipped)
  })

  it('reads remote URLs with spaces and accepts the old ggerganov name', () => {
    const remotes = parseRemotes('origin\tC:/my repos/llama.cpp (fetch)\norigin\tC:/my repos/llama.cpp (push)\nup\thttps://github.com/ggerganov/llama.cpp.git (fetch)\n')
    expect(remotes.get('origin')).toBe('C:/my repos/llama.cpp')
    expect(isUpstreamUrl(remotes.get('up')!)).toBe(true)
  })

  it('a timed-out process is answered only after it has closed', async () => {
    const started = Date.now()
    const h = spawnProc(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { cwd: tmpdir(), timeoutMs: 300 })
    const r = await h.done
    expect(r.code).toBeNull()
    expect(r.output).toMatch(/timed out/)
    expect(Date.now() - started).toBeLessThan(30_000)
    let alive = true
    try {
      process.kill(h.pid!, 0)
    } catch {
      alive = false
    }
    expect(alive).toBe(false)
  }, 40_000)
})

describe('review fixes: update', () => {
  it('builds with the configuration of the build in use and expects the exe there', async () => {
    const w = world({ exeRel: ['bin', 'RelWithDebInfo'] })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.ok, s.outcome?.message).toBe(true)
    const build = w.cmakeCalls()[1]
    expect(build.args.slice(0, 4)).toEqual(['--build', join(CO, 'build-cuda-b13171'), '--config', 'RelWithDebInfo'])
    expect(s.builds[0].exeDir).toBe(join(CO, 'build-cuda-b13171', 'bin', 'RelWithDebInfo'))
  })

  it('fails the smoke test on a non-zero exit code', async () => {
    const w = world({ versionCode: 3 })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome?.message).toMatch(/--version ended with exit code 3/)
  })

  it('looks at several pages of releases, with a timeout on each request', async () => {
    const filler = Array.from({ length: 100 }, (_, i) => ({ tag_name: `v1.${i}.0` }))
    const w = world({ releases: [filler, [{ tag_name: 'b13171' }, { tag_name: 'b13170' }]] })
    const s = await w.updater.checkNow()
    expect(s.check?.newest).toEqual({ tag: 'b13171', build: 13171 })
    expect(w.fetched).toHaveLength(2)
    expect(w.fetched[0].url).toMatch(/per_page=100&page=1$/)
    expect(w.fetched[0].signal).toBeInstanceOf(AbortSignal)
  })

  it('never puts a timeout on the merge, and separates the remote from options in the fetch', async () => {
    const w = world()
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const merge = w.calls.find((c) => c.cmd === 'git' && c.args[0] === 'merge')!
    expect(merge.timeoutMs).toBeUndefined()
    expect(w.gitCalls()).toContain('merge-base --is-ancestor HEAD refs/tags/b13171')
  })

  it('lists untracked files as a warning, and a merge they block fails saying what did and did not change', async () => {
    const w = world({ untracked: 'notes.txt\nscratch/a.py\n', mergeFails: true, remotes: ORIGIN })
    await w.updater.start({ build: 13171, addUpstream: true })
    await w.finished()
    const s = w.updater.status()
    expect(s.outcome?.warnings.join(' ')).toMatch(/untracked files \(notes\.txt, scratch\/a\.py\)/)
    expect(s.outcome?.message).toMatch(/refused to fast-forward/)
    expect(s.outcome?.message).toMatch(/Your branch and files were not changed; only the "upstream" remote was added and the tag b13171 was fetched\./)
    expect(w.updater.logLines().lines.join('\n')).toMatch(/untracked files/)
    expect(w.cmakeCalls()).toHaveLength(0)
  })

  it('cancel waits for the kill of the cmake tree before the folder is trashed', async () => {
    const gate = deferred<ProcResult>()
    const killed = deferred<undefined>()
    const w = world({ cmakeGate: gate.promise })
    w.killTree.mockImplementation(() => killed.promise)
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.disk.add(join(CO, 'build-cuda-b13171'))
    w.updater.cancel()
    gate.resolve({ code: 1, output: '', stdout: '' })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Removing/))
    await new Promise((r) => setTimeout(r, 20))
    expect(w.trash).not.toHaveBeenCalled()
    killed.resolve(undefined)
    await w.finished()
    expect(w.trash).toHaveBeenCalledTimes(1)
  })

  it('rejects malformed start requests', async () => {
    const w = world()
    for (const bad of [null, 'x', { build: '13171', addUpstream: false }, { build: 13171 }, { build: -1, addUpstream: false }]) {
      await expect(w.updater.start(bad)).rejects.toThrow(/not valid/)
    }
    expect(w.updater.status().running).toBe(false)
  })

  it('a throwing status listener leaves nothing marked as running, and a refused start keeps the log', async () => {
    const w = world({ dirty: ' M x' })
    ;(w.deps as { onStatus: UpdaterDeps['onStatus'] }).onStatus = () => {
      throw new Error('listener broke')
    }
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/uncommitted/)
    expect(w.updater.status().running).toBe(false)
    expect(w.updater.status().runId).toBe(0)
  })

  it('numbers status snapshots and counts only accepted updates as new runs', async () => {
    const w = world()
    const a = w.updater.status().seq
    expect(w.updater.status().seq).toBeGreaterThan(a)
    await w.updater.start({ build: 13171, addUpstream: false })
    expect(w.updater.status().runId).toBe(1)
    await w.finished()
  })

  it('updates the installed build after the engine changed', async () => {
    const w = world()
    await w.updater.checkNow()
    w.engine.getInfo.mockResolvedValue({ ok: true, exePath: join(CO, 'build-cuda-b13171', 'bin', 'Release', 'llama-server.exe'), version: '1.0.0-dev (build 13171, commit abc)', devices: [], searched: [] })
    await w.updater.engineChanged()
    const s = w.updater.status()
    expect(s.check?.installed.build).toBe(13171)
    expect(s.check?.updateAvailable).toBe(false)
    expect(s.currentExeDir).toBe(join(CO, 'build-cuda-b13171', 'bin', 'Release'))
  })
})

describe('review fixes: switch', () => {
  it('tests the target before writing anything, and writes nothing when it fails', async () => {
    const w = switchWorld({ targetBroken: 1 })
    w.unloadAll()
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r).toMatchObject({ ok: false, error: expect.stringMatching(/--version ended with exit code 1.*keeps the engine it had/) })
    expect(w.settings.update).not.toHaveBeenCalled()
    expect(w.engine.setSwitching).toHaveBeenLastCalledWith(false)
  })

  it('says plainly when putting the old setting back failed', async () => {
    const w = switchWorld({ newBroken: true, enginePath: OLD_EXE_DIR })
    w.unloadAll()
    const real = w.settings.update.getMockImplementation()!
    w.settings.update.mockImplementationOnce(real).mockImplementationOnce(async () => {
      throw new Error('disk full')
    })
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r).toMatchObject({ ok: false, error: expect.stringMatching(/setting may still point at the new build/) })
    expect((r as { error: string }).error).not.toMatch(/keeps the engine it had/)
  })

  it('blocks resolveExe before unloading, so no load can pick the old exe meanwhile', async () => {
    const w = switchWorld()
    let blockedDuringUnload = false
    w.instances.unloadAllLocal.mockImplementationOnce(async () => {
      blockedDuringUnload = w.engine.setSwitching.mock.calls.at(-1)?.[0] === true
      w.unloadAll()
    })
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, true)
    expect(r.ok).toBe(true)
    expect(blockedDuringUnload).toBe(true)
    expect(w.engine.setSwitching).toHaveBeenLastCalledWith(false)
  })

  it('rejects malformed targets', async () => {
    const w = switchWorld()
    w.unloadAll()
    for (const bad of [null, 'build', { kind: 'build' }, { kind: 'build', dir: 5 }, { kind: 'other' }]) {
      expect(await w.updater.switchTo(bad, false)).toEqual({ ok: false, error: 'That switch request is not valid.' })
    }
    expect(w.gate.heldBy()).toBeNull()
  })

  it('a throwing status listener cannot leak the gate or the switching flag', async () => {
    const w = switchWorld()
    w.unloadAll()
    const u = new EngineUpdater({
      ...(w.updater as unknown as { deps: UpdaterDeps }).deps,
      onStatus: () => {
        throw new Error('listener broke')
      }
    })
    const r = await u.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r.ok).toBe(true)
    expect(w.gate.heldBy()).toBeNull()
    expect(u.isSwitching()).toBe(false)
  })
})

describe('review fixes: clean up', () => {
  function cleanWorld() {
    const w = switchWorld({ enginePath: '' })
    w.unloadAll()
    const rec = (n: number): EngineBuildRecord => ({ ...readyRecord(join(CO, `build-cuda-b${n}`), join(CO, `build-cuda-b${n}`, 'bin', 'Release')), build: n })
    return { w, rec }
  }

  it('holds the updater busy while it deletes, so a switch or update cannot start', async () => {
    const { w, rec } = cleanWorld()
    await w.settings.update({ engineBuilds: [...w.settings.get().engineBuilds, rec(10000)] })
    w.disk.add(join(CO, 'build-cuda-b10000'))
    const trashing = deferred<void>()
    ;(w.updater as unknown as { deps: UpdaterDeps }).deps.trash = () => trashing.promise
    const cleaning = w.updater.cleanup([join(CO, 'build-cuda-b10000')])
    await vi.waitFor(() => expect(w.updater.isBusy()).toBe(true))
    expect(await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)).toMatchObject({ ok: false, error: expect.stringMatching(/Clean up is running/) })
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/Clean up is running/)
    await expect(w.updater.cleanupList()).rejects.toThrow(/running/)
    trashing.resolve()
    expect((await cleaning).removed).toEqual([join(CO, 'build-cuda-b10000')])
    expect(w.updater.isBusy()).toBe(false)
  })

  it("protects the engine setting's folder even when the engine probe failed", async () => {
    const { w } = cleanWorld()
    await w.settings.update({ enginePath: w.NEW_EXE_DIR })
    w.engine.getInfo.mockResolvedValue({ ok: false, exePath: null, devices: [], searched: [], error: 'x' })
    expect((await w.updater.cleanupList()).map((i) => i.dir)).not.toContain(w.NEW_DIR)
  })

  it('dedupes the folders and checks each again right before it goes', async () => {
    const { w, rec } = cleanWorld()
    await w.settings.update({ engineBuilds: [...w.settings.get().engineBuilds, rec(10000), rec(11000)] })
    w.disk.add(join(CO, 'build-cuda-b10000'))
    w.disk.add(join(CO, 'build-cuda-b11000'))
    const trashed: string[] = []
    ;(w.updater as unknown as { deps: UpdaterDeps }).deps.trash = async (p) => {
      trashed.push(p)
      // Meanwhile the setting comes to point at b11000 (the setting is protected even without a switch).
      await w.settings.update({ enginePath: join(CO, 'build-cuda-b11000', 'bin', 'Release') })
    }
    const d10 = join(CO, 'build-cuda-b10000')
    const r = await w.updater.cleanup([d10, d10.toUpperCase(), join(CO, 'build-cuda-b11000')])
    expect(trashed).toEqual([d10])
    expect(r.removed).toEqual([d10])
    expect(r.failed).toEqual([{ dir: join(CO, 'build-cuda-b11000'), error: expect.stringMatching(/in use or protected now/) }])
  })

  it('rejects malformed clean-up requests', async () => {
    const { w } = cleanWorld()
    await expect(w.updater.cleanup('C:\\ll\\build-cuda-b1')).rejects.toThrow(/not valid/)
    await expect(w.updater.cleanup([1])).rejects.toThrow(/not valid/)
  })
})

describe('EngineService cache', () => {
  it('returns the cached probe only for the folder configured now', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rulz-engine-cache-'))
    try {
      const a = join(root, 'a')
      const b = join(root, 'b')
      for (const d of [a, b]) {
        mkdirSync(d, { recursive: true })
        writeFileSync(join(d, 'llama-server.exe'), '')
      }
      let configured = a
      const engine = new EngineService(
        () => configured,
        async (exe, args) => (args[0] === '--version' ? { code: 0, output: versionText(exe.includes(`${root}\\b`) ? 2 : 1) } : { code: 0, output: '' })
      )
      expect((await engine.getInfo()).exePath).toBe(join(a, 'llama-server.exe'))
      configured = b
      expect((await engine.getInfo()).exePath).toBe(join(b, 'llama-server.exe'))
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })
})

// ---------- second review ----------

describe('second review: engine-setting writes vs clean up', () => {
  it('refuses an engine-folder write while clean up runs, and shows cleaning in the status', async () => {
    const w = switchWorld({ enginePath: '' })
    w.unloadAll()
    const dir = join(CO, 'build-cuda-b10000')
    await w.settings.update({ engineBuilds: [...w.settings.get().engineBuilds, { ...readyRecord(dir, join(dir, 'bin', 'Release')), build: 10000 }] })
    w.disk.add(dir)
    const trashing = deferred<void>()
    ;(w.updater as unknown as { deps: UpdaterDeps }).deps.trash = () => trashing.promise
    const cleaning = w.updater.cleanup([dir])
    await vi.waitFor(() => expect(w.updater.status().cleaning).toBe(true))
    await expect(w.updater.guardEnginePathWrite(() => w.settings.update({ enginePath: join(dir, 'bin', 'Release') }))).rejects.toThrow(/Clean up is removing/)
    trashing.resolve()
    expect((await cleaning).removed).toEqual([dir])
    expect(w.updater.status().cleaning).toBe(false)
  })

  it('a write already in flight lands before clean up decides, so its folder is protected', async () => {
    const w = switchWorld({ enginePath: '' })
    w.unloadAll()
    const dir = join(CO, 'build-cuda-b10000')
    await w.settings.update({ engineBuilds: [...w.settings.get().engineBuilds, { ...readyRecord(dir, join(dir, 'bin', 'Release')), build: 10000 }] })
    w.disk.add(dir)
    const trash = vi.fn(async (_p: string) => undefined)
    ;(w.updater as unknown as { deps: UpdaterDeps }).deps.trash = trash
    const slow = deferred<void>()
    const writing = w.updater.guardEnginePathWrite(async () => {
      await slow.promise
      return w.settings.update({ enginePath: join(dir, 'bin', 'Release') })
    })
    const cleaning = w.updater.cleanup([dir])
    await new Promise((r) => setTimeout(r, 10))
    expect(trash).not.toHaveBeenCalled()
    slow.resolve()
    await writing
    const r = await cleaning
    expect(trash).not.toHaveBeenCalled()
    expect(r.removed).toEqual([])
    expect(r.failed.map((f) => f.dir)).toEqual([dir])
  })
})

describe('second review: spawnProc kill and fallback', () => {
  it('answers only after the kill has finished, even when the process closed first', async () => {
    let killFinished = 0
    const spawn = makeSpawnProc(async (pid) => {
      process.kill(pid!)
      await new Promise((r) => setTimeout(r, 400))
      killFinished = Date.now()
    }, 10_000)
    const h = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { cwd: tmpdir(), timeoutMs: 100 })
    const r = await h.done
    expect(Date.now()).toBeGreaterThanOrEqual(killFinished)
    expect(killFinished).toBeGreaterThan(0)
    expect(r.orphaned).toBeUndefined()
    expect(r.code).toBeNull()
  }, 20_000)

  it('answers orphaned when the kill never finishes, with the fallback started at kill time', async () => {
    const spawn = makeSpawnProc(() => new Promise<void>(() => undefined), 300)
    const h = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { cwd: tmpdir(), timeoutMs: 100 })
    const r = await h.done
    expect(r.orphaned).toBe(true)
    process.kill(h.pid!)
  }, 20_000)

  it('keeps the checkout locked when a killed git may still run, and refuses the next update', async () => {
    const w = world()
    const base = w.deps.spawn!
    w.deps.spawn = (cmd, args, o) => (cmd === 'git' && args[0] === 'fetch' ? { pid: 1, done: Promise.resolve({ code: null, output: '[timed out]', stdout: '', orphaned: true }) } : base(cmd, args, o))
    const u = new EngineUpdater(w.deps)
    await u.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(u.status().running).toBe(false))
    expect(u.status().outcome?.message).toMatch(/may still be running.*Restart the app/)
    expect(w.lock.heldBy()).toBe('git')
    await expect(u.start({ build: 13171, addUpstream: false })).rejects.toThrow(/Restart the app/)
  })
})

describe('second review: stale checks, log, previous, records', () => {
  it('a check that began before the engine changed is run again', async () => {
    const w = world()
    const gate = deferred<void>()
    const base = w.deps.fetch!
    let calls = 0
    w.deps.fetch = (async (...a: Parameters<typeof fetch>) => {
      if (calls++ === 0) await gate.promise
      return base(...a)
    }) as typeof fetch
    const u = new EngineUpdater(w.deps)
    const checking = u.checkNow()
    await vi.waitFor(() => expect(calls).toBe(1))
    w.engine.getInfo.mockResolvedValue({ ok: true, exePath: OLD_EXE, version: '1.0.0-dev (build 13171, commit abc)', devices: [], searched: [] })
    await u.engineChanged()
    gate.resolve()
    const s = await checking
    expect(calls).toBe(2)
    expect(s.check?.installed.build).toBe(13171)
    expect(s.check?.updateAvailable).toBe(false)
  })

  it('returns the log with its run', async () => {
    const w = world()
    expect(w.updater.logLines()).toEqual({ runId: 0, lines: [], lastIndex: 0 })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const log = w.updater.logLines()
    expect(log.runId).toBe(1)
    expect(log.lines.length).toBeGreaterThan(0)
  })

  it('keeps the configured folder as previous when the probe of the engine in use failed', async () => {
    const w = switchWorld({ enginePath: OLD_EXE_DIR })
    w.unloadAll()
    await w.settings.update({ previousEngineDir: 'C:\\older' })
    const real = w.engine.getInfo.getMockImplementation()!
    w.engine.getInfo.mockImplementationOnce(async () => ({ ok: false, exePath: null, devices: [], searched: [], error: 'broken' }))
    w.engine.getInfo.mockImplementation(real)
    const r = await w.updater.switchTo({ kind: 'build', dir: w.NEW_DIR }, false)
    expect(r.ok).toBe(true)
    expect(w.settings.get().previousEngineDir).toBe(OLD_EXE_DIR)
  })

  it('serialises record writes, so overlapping ones keep each other', async () => {
    const w = world()
    const real = w.settings.update.getMockImplementation()!
    w.settings.update.mockImplementation(async (p) => {
      await new Promise((r) => setTimeout(r, 5))
      return real(p)
    })
    const u = w.updater as unknown as { saveRecord: (r: EngineBuildRecord) => Promise<void>; removeRecord: (d: string) => Promise<void> }
    const a = readyRecord(join(CO, 'build-cuda-b1'), join(CO, 'build-cuda-b1', 'bin', 'Release'))
    const b = readyRecord(join(CO, 'build-cuda-b2'), join(CO, 'build-cuda-b2', 'bin', 'Release'))
    await Promise.all([u.saveRecord(a), u.saveRecord(b)])
    expect(w.settings.get().engineBuilds.map((x) => x.dir)).toEqual([a.dir, b.dir])
    await Promise.all([u.removeRecord(a.dir), u.saveRecord({ ...b, state: 'failed' })])
    expect(w.settings.get().engineBuilds).toMatchObject([{ dir: b.dir, state: 'failed' }])
  })
})

describe('third review', () => {
  const orphanOn = (w: ReturnType<typeof world>, match: string): void => {
    const base = w.deps.spawn!
    w.deps.spawn = (cmd, args, o) =>
      cmd === 'git' && args.join(' ') === match ? { pid: 1, done: Promise.resolve({ code: null, output: '[timed out]', stdout: '', orphaned: true }) } : base(cmd, args, o)
  }
  const converterOf = (lock: CheckoutLock) =>
    new AdapterConverter({
      checkoutLock: lock,
      resolveExe: async () => OLD_EXE,
      getModelsDir: () => 'C:\\LLM',
      findPython: async () => null,
      onLog: () => undefined,
      onConverted: () => undefined
    })

  it('a git killed during the check keeps the checkout locked, so a conversion is refused until restart', async () => {
    const w = world()
    orphanOn(w, 'rev-parse --is-shallow-repository')
    const u = new EngineUpdater(w.deps)
    await u.checkNow().catch(() => undefined)
    expect(w.lock.heldBy()).toBe('git')
    const r = await converterOf(w.lock).convert({ sourceDir: 'C:\\peft', outName: 'x.gguf' } as never)
    expect(r).toMatchObject({ ok: false })
    expect((r as { error: string }).error).toMatch(/Restart the app/)
    await expect(u.start({ build: 13171, addUpstream: false })).rejects.toThrow(/Restart the app/)
  })

  it('a git killed while a conversion holds the lock still refuses every later take after it is released', async () => {
    const w = world()
    orphanOn(w, 'rev-parse --is-shallow-repository')
    const release = w.lock.take('convert') as () => void
    const u = new EngineUpdater(w.deps)
    await u.checkNow().catch(() => undefined)
    release()
    expect(w.lock.heldBy()).toBe('git')
    expect(typeof w.lock.take('convert')).toBe('string')
  })

  it('bumps the engine generation before an engine-folder write runs', async () => {
    const w = world()
    const u = w.updater as unknown as { engineGen: number }
    const before = u.engineGen
    let seen = -1
    await w.updater.guardEnginePathWrite(async () => {
      seen = u.engineGen
    })
    expect(seen).toBe(before + 1)
  })

  it('refuses the update when the engine folder changes after the check inside start', async () => {
    const w = world()
    const gate = deferred<void>()
    let reached = false
    const base = w.deps.spawn!
    w.deps.spawn = (cmd, args, o) => {
      if (cmd === 'git' && args[0] === 'status') {
        reached = true
        return { pid: 1, done: gate.promise.then(() => base(cmd, args, o).done) }
      }
      return base(cmd, args, o)
    }
    const u = new EngineUpdater(w.deps)
    const starting = u.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(reached).toBe(true))
    const writing = u.guardEnginePathWrite(async () => undefined)
    gate.resolve()
    await writing
    await expect(starting).rejects.toThrow(/engine in use changed/)
    expect(w.gitCalls().some((c) => c.startsWith('fetch'))).toBe(false)
  })

  it('publishes no stale inspection when the engine changed during every try', async () => {
    const w = world()
    const base = w.deps.fetch!
    let u: EngineUpdater | null = null
    let calls = 0
    w.deps.fetch = (async (...a: Parameters<typeof fetch>) => {
      calls++
      void u!.engineChanged()
      return base(...a)
    }) as typeof fetch
    u = new EngineUpdater(w.deps)
    const s = await u.checkNow()
    expect(calls).toBe(3)
    expect(s.check?.problem).toMatch(/engine in use changed during the check\. Press Check again/)
    expect(s.check?.checkout).toBeNull()
    expect(s.check?.upstreamRemote).toBeNull()
    expect(s.check?.cmakeArgs).toBeNull()
    expect(s.check?.updateAvailable).toBe(false)
    expect(s.check?.installed.build).toBe(12681)
  })

  it('numbers the log lines of each run, and the snapshot carries the index of its last line', async () => {
    const w = world()
    const lines: EngineLogLine[] = []
    w.deps.onLog = (e) => lines.push(e)
    const u = new EngineUpdater(w.deps)
    await u.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(u.status().running).toBe(false))
    expect(lines.length).toBeGreaterThan(2)
    expect(lines.map((l) => l.index)).toEqual(lines.map((_, i) => i + 1))
    expect(lines.every((l) => l.runId === 1)).toBe(true)
    const snap = u.logLines()
    expect(snap.lastIndex).toBe(lines.length)
    expect(snap.lines).toEqual(lines.map((l) => l.line))

    // A new run starts again at 1.
    lines.length = 0
    await u.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(u.status().running).toBe(false))
    expect(lines[0]).toMatchObject({ runId: 2, index: 1 })
    expect(u.logLines().lastIndex).toBe(lines.length)
  })

  it('keeps event lines newer than the snapshot when the snapshot is applied', () => {
    let view = { lines: [] as string[], runId: 0, lastIndex: 0 }
    // Events 1-3 arrive, then the snapshot taken after line 2 (answer sent before line 3 was logged is impossible, but
    // a snapshot taken at line 2 that is applied after event 3 is the race).
    for (const [i, line] of ['a', 'b', 'c'].entries()) view = applyLogLine(view, { runId: 4, index: i + 1, line })
    view = applyLogSnapshot(view, { runId: 4, lines: ['a', 'b'], lastIndex: 2 }, 4)
    expect(view).toEqual({ lines: ['a', 'b', 'c'], runId: 4, lastIndex: 3 })
    // Window opened mid-run: only event 7 seen, the snapshot holds 1-6.
    let late = applyLogLine({ lines: [], runId: 0, lastIndex: 0 }, { runId: 4, index: 7, line: 'g' })
    late = applyLogSnapshot(late, { runId: 4, lines: ['a', 'b', 'c', 'd', 'e', 'f'], lastIndex: 6 }, 4)
    expect(late.lines).toEqual(['a', 'b', 'c', 'd', 'e', 'f', 'g'])
    // A duplicate event after the snapshot is dropped; a snapshot of another run is ignored.
    expect(applyLogLine(late, { runId: 4, index: 7, line: 'g' })).toBe(late)
    expect(applyLogSnapshot(late, { runId: 3, lines: ['old'], lastIndex: 1 }, 4)).toBe(late)
  })
})

describe('builds outside the checkout (Ninja + MSVC)', () => {
  const LLAMA = [join(CO, '.git'), join(CO, 'CMakeLists.txt'), join(CO, 'include', 'llama.h'), join(CO, 'ggml', 'CMakeLists.txt')]
  const VCVER = '14.44.35207'
  const ok = (r: { checkout: string; buildDir: string } | { error: string }) => {
    if ('error' in r) throw new Error(r.error)
    return r
  }

  it('reads the build number from a 1.1.1-dev version line', () => {
    expect(parseBuild('version: 1.1.1-dev (build 12990, commit 15dd330d5)')).toEqual({ build: 12990, commit: '15dd330d5' })
  })

  it('takes the checkout from CMAKE_HOME_DIRECTORY, and walks up only when the cache names none', () => {
    const disk = fakeFs([join(NINJA_BUILD, 'CMakeCache.txt'), NINJA_EXE, ...LLAMA])
    expect(ok(locateCheckout(NINJA_EXE, disk.fs.exists, NINJA_CACHE))).toEqual({ checkout: resolve(CO), buildDir: NINJA_BUILD })
    expect(locateCheckout(NINJA_EXE, disk.fs.exists, '')).toMatchObject({ error: expect.stringMatching(/not built from a llama.cpp checkout/) })
    // In-tree build whose cache names another checkout: the cache wins.
    const other = 'C:\\other-llama'
    const tree = fakeFs([join(OLD_BUILD, 'CMakeCache.txt'), OLD_EXE, ...LLAMA, join(other, '.git'), join(other, 'CMakeLists.txt'), join(other, 'include', 'llama.h'), join(other, 'ggml', 'CMakeLists.txt')])
    expect(ok(locateCheckout(OLD_EXE, tree.fs.exists, 'CMAKE_HOME_DIRECTORY:INTERNAL=C:/other-llama'))).toEqual({ checkout: other, buildDir: OLD_BUILD })
    // No CMAKE_HOME_DIRECTORY: the checkout above the build folder.
    expect(ok(locateCheckout(OLD_EXE, tree.fs.exists, CACHE))).toEqual({ checkout: CO, buildDir: OLD_BUILD })
  })

  it('refuses a source folder that is a share, has no drive, or is not llama.cpp', () => {
    const disk = fakeFs([join(NINJA_BUILD, 'CMakeCache.txt'), NINJA_EXE, ...LLAMA, 'C:\\notllama\\.git', 'C:\\notllama\\CMakeLists.txt'])
    const home = (h: string) => locateCheckout(NINJA_EXE, disk.fs.exists, `CMAKE_HOME_DIRECTORY:INTERNAL=${h}`)
    expect(home('//host/share/llama.cpp')).toMatchObject({ error: expect.stringMatching(/not a folder on a local drive/) })
    expect(home('\\\\host\\share\\llama.cpp')).toMatchObject({ error: expect.stringMatching(/not a folder on a local drive/) })
    expect(home('\\ll')).toMatchObject({ error: expect.stringMatching(/not a folder on a local drive/) })
    expect(home('C:/notllama')).toMatchObject({ error: expect.stringMatching(/not a llama.cpp git checkout/) })
    expect(home('C:/missing')).toMatchObject({ error: expect.stringMatching(/not a llama.cpp git checkout/) })
    expect(isLlamaCheckout(CO, disk.fs.exists)).toBe(true)
    expect(isLlamaCheckout('C:\\notllama', disk.fs.exists)).toBe(false)
  })

  it('names the new folder beside the build folder in use, and reserves it with a non-recursive mkdir', async () => {
    expect(nextBuildFolder(dirname(NINJA_BUILD), 13171, () => false)).toBe(join(WORK, 'build-cuda-b13171'))
    const disk = fakeFs([join(WORK, 'build-cuda-b13171')])
    expect(await reserveBuildFolder(WORK, 13171, disk.fs.mkdir)).toBe(join(WORK, 'build-cuda-b13171-2'))
    expect(await reserveBuildFolder(WORK, 13171, disk.fs.mkdir)).toBe(join(WORK, 'build-cuda-b13171-3'))
    expect(disk.made).toEqual([join(WORK, 'build-cuda-b13171-2'), join(WORK, 'build-cuda-b13171-3')])
    const denied = async () => {
      throw Object.assign(new Error('EACCES: denied'), { code: 'EACCES' })
    }
    await expect(reserveBuildFolder(WORK, 1, denied)).rejects.toThrow(/could not be created: EACCES/)
  })

  it('keeps bin for single-config generators and builds CMAKE_BUILD_TYPE', () => {
    expect(buildConfigOf('bin', false, 'Release')).toEqual({ config: 'Release', exeRel: 'bin' })
    expect(buildConfigOf('bin', false, 'RelWithDebInfo')).toEqual({ config: 'RelWithDebInfo', exeRel: 'bin' })
    expect(buildConfigOf('bin', false, '')).toEqual({ config: 'Release', exeRel: 'bin' })
    expect(buildConfigOf(join('bin', 'Release'))).toEqual({ config: 'Release', exeRel: join('bin', 'Release') })
  })

  it('copies a Ninja build: no -A/-T, build type, make program and compilers, never *_FOUND', () => {
    const r = cmakeArgsFromCache(NINJA_CACHE, CO, join(WORK, 'build-cuda-b13171'))
    if ('error' in r) throw new Error(r.error)
    expect(r.args.slice(0, 6)).toEqual(['-S', CO, '-B', join(WORK, 'build-cuda-b13171'), '-G', 'Ninja'])
    expect(r.args).not.toContain('-A')
    expect(r.args).not.toContain('-T')
    for (const a of [
      '-DCMAKE_BUILD_TYPE:STRING=Release',
      `-DCMAKE_MAKE_PROGRAM:FILEPATH=${NINJA_PROGRAM}`,
      `-DCMAKE_C_COMPILER:FILEPATH=${CL.split('\\').join('/')}`,
      `-DCMAKE_CXX_COMPILER:FILEPATH=${CL.split('\\').join('/')}`,
      `-DCMAKE_LINKER:FILEPATH=${LINK}`,
      `-DCMAKE_CUDA_COMPILER:FILEPATH=${NVCC}`,
      '-DCMAKE_CUDA_ARCHITECTURES=89;120',
      '-DGGML_CCACHE:BOOL=ON',
      '-DBUILD_SHARED_LIBS:BOOL=ON',
      '-DLLAMA_OPENSSL:BOOL=ON',
      '-DLLAMA_CURL=OFF'
    ]) {
      expect(r.args).toContain(a)
    }
    expect(r.args.join(' ')).not.toContain('_FOUND')
    expect(r.args.join(' ')).not.toContain('CMAKE_HOME_DIRECTORY')
    expect(r).toMatchObject({ generator: { name: 'Ninja', visualStudio: false, multiConfig: false }, buildType: 'Release', needsMsvcEnv: true })
    expect(r.toolPaths.map((t) => t.name)).toEqual(['CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER', 'CMAKE_LINKER', 'CMAKE_MAKE_PROGRAM'])
  })

  it('a Visual Studio build copies no tool paths or build type, but still the CUDA compiler', () => {
    const vsTools = [
      'CMAKE_C_COMPILER:FILEPATH=C:/VS/cl.exe',
      'CMAKE_CXX_COMPILER:FILEPATH=C:/VS/cl.exe',
      'CMAKE_LINKER:FILEPATH=C:/VS/link.exe',
      'CMAKE_MAKE_PROGRAM:FILEPATH=C:/VS/MSBuild.exe',
      'CMAKE_CUDA_COMPILER:FILEPATH=C:/CUDA/nvcc.exe'
    ].join('\r\n')
    const r = cmakeArgsFromCache(`${CACHE}${vsTools}\r\n`, CO, 'x')
    if ('error' in r) throw new Error(r.error)
    const joined = r.args.join(' ')
    for (const n of ['CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_LINKER', 'CMAKE_MAKE_PROGRAM', 'CMAKE_BUILD_TYPE']) expect(joined).not.toContain(`-D${n}`)
    expect(r.args).toContain('-DCMAKE_CUDA_COMPILER:FILEPATH=C:/CUDA/nvcc.exe')
    expect(r.needsMsvcEnv).toBe(false)
    expect(r.toolPaths).toEqual([])
  })

  it('refuses in the check when a tool the Ninja build used is gone, and never runs vcvars or git for it', async () => {
    for (const gone of [CL, LINK, NINJA_PROGRAM, NVCC]) {
      const w = world({ ninja: true })
      w.disk.set.delete(key(gone))
      const s = await w.updater.checkNow()
      expect(s.check?.problem).toMatch(/is no longer installed .*Reconfigure the build once by hand/)
      expect(s.check?.problem).toContain(gone.split('\\').join('/'))
      await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/no longer installed/)
      expect(w.cmdLines).toEqual([])
      expect(w.gitCalls().some((c) => c.startsWith('fetch') || c.startsWith('merge'))).toBe(false)
    }
  })

  it('finds vcvars64.bat from the long form of the cached compiler, with the full toolset version', () => {
    const short = 'C:\\PROGRA~1\\MICROS~1\\2022\\COMMUN~1\\VC\\Tools\\MSVC\\1444~1.352\\bin\\Hostx64\\x64\\cl.exe'
    const disk = fakeFs([CL, VCVARS])
    disk.alias(short, CL)
    expect(findVcvars(short, disk.fs.exists, disk.fs.realpath)).toEqual({ bat: VCVARS, version: VCVER })
    expect(findVcvars(CL, disk.fs.exists, disk.fs.realpath)).toEqual({ bat: VCVARS, version: VCVER })
    // Gone, no version folder, no vcvars: refused, never run without a version.
    expect(findVcvars('C:\\gone\\cl.exe', disk.fs.exists, disk.fs.realpath)).toMatchObject({ error: expect.stringMatching(/no longer installed/) })
    const odd = 'C:\\tools\\cl.exe'
    disk.add(odd)
    expect(findVcvars(odd, disk.fs.exists, disk.fs.realpath)).toMatchObject({ error: expect.stringMatching(/MSVC version .* could not be read/) })
    const noBat = fakeFs([CL])
    expect(findVcvars(CL, noBat.fs.exists, noBat.fs.realpath)).toMatchObject({ error: expect.stringMatching(/No vcvars64.bat/) })
  })

  it('passes the bat and version through the environment and reads UTF-16 set output', async () => {
    const calls: { line: string; env: Record<string, string> }[] = []
    const out = ['=C:=C:\\work', 'Path=C:\\msvc\\bin', 'TEMP=C:\\Users\\M\u00fcller\\Temp', 'VCToolsInstallDir=C:\\msvc\\', '__RZ_VCVARS=x', ''].join('\r\n')
    const r = await captureMsvcEnv(VCVARS, VCVER, async (line, env) => {
      calls.push({ line, env })
      return { code: 0, stdout: Buffer.from(out, 'utf16le') }
    })
    expect(calls).toEqual([{ line: '/d /u /s /c ""%__RZ_VCVARS%" -vcvars_ver=%__RZ_VCVER% >nul && set"', env: { __RZ_VCVARS: VCVARS, __RZ_VCVER: VCVER } }])
    expect(calls[0].line).toBe(VCVARS_COMMAND_LINE)
    expect(calls[0].line).not.toContain(VCVARS)
    expect(r).toEqual({ env: { Path: 'C:\\msvc\\bin', TEMP: 'C:\\Users\\M\u00fcller\\Temp', VCToolsInstallDir: 'C:\\msvc\\' } })
    expect(parseSetOutput('=C:=C:\\x\r\nA=b=c\r\n')).toEqual({ A: 'b=c' })
    expect(mergeEnv({ PATH: 'old', Foo: '1' }, { Path: 'new' })).toEqual({ Foo: '1', Path: 'new' })
  })

  it('refuses a bat or version with a quote, and says why when vcvars fails or sets up nothing', async () => {
    const run = vi.fn(async () => ({ code: 0, stdout: Buffer.from('', 'utf16le') }))
    expect(await captureMsvcEnv('C:\\x"y\\vcvars64.bat', VCVER, run)).toMatchObject({ error: expect.any(String) })
    expect(await captureMsvcEnv(VCVARS, '14.44"&calc', run)).toMatchObject({ error: expect.any(String) })
    expect(run).not.toHaveBeenCalled()
    const failed = await captureMsvcEnv(VCVARS, VCVER, async () => ({ code: 1, stdout: Buffer.alloc(0) }))
    expect('error' in failed && failed.error).toMatch(/Visual Studio build tools failed .*-vcvars_ver=14\.44\.35207.*exit code 1/)
    const noPath = await captureMsvcEnv(VCVARS, VCVER, async () => ({ code: 0, stdout: Buffer.from('VCToolsInstallDir=C:\\m\\\r\n', 'utf16le') }))
    expect('error' in noPath && noPath.error).toMatch(/gave no MSVC environment/)
    // Keys are matched without case.
    const lower = await captureMsvcEnv(VCVARS, VCVER, async () => ({ code: 0, stdout: Buffer.from('PATH=C:\\x\r\nvctoolsinstalldir=C:\\m\\\r\n', 'utf16le') }))
    expect('env' in lower).toBe(true)
  })

  it('shows the generator and the new folder in the check', async () => {
    const w = world({ ninja: true })
    const s = await w.updater.checkNow()
    expect(s.check?.problem).toBeNull()
    expect(s.check?.installed.build).toBe(12990)
    expect(s.check?.checkout?.dir).toBe(resolve(CO))
    expect(s.check?.generator).toBe('Ninja')
    expect(s.check?.newFolder).toBe(join(WORK, 'build-cuda-b13171'))
  })

  it('updates a Ninja build in a folder it created beside the one in use, inside the MSVC environment', async () => {
    const w = world({ ninja: true })
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    const st = w.updater.status()
    expect(st.outcome?.ok).toBe(true)
    const dir = join(WORK, 'build-cuda-b13171')
    expect(w.disk.made).toEqual([dir])
    expect(st.outcome?.build).toMatchObject({ dir, exeDir: join(dir, 'bin'), state: 'ready' })
    expect(w.cmdLines).toEqual([{ line: VCVARS_COMMAND_LINE, env: { __RZ_VCVARS: VCVARS, __RZ_VCVER: VCVER } }])
    const [configure, build] = w.cmakeCalls()
    expect(configure.args.slice(0, 6)).toEqual(['-S', resolve(CO), '-B', dir, '-G', 'Ninja'])
    expect(build.args).toEqual(['--build', dir, '--config', 'Release', '--target', 'llama-server', '-j'])
    for (const c of [configure, build]) {
      expect(c.env).toMatchObject({ Path: 'C:\\msvc\\bin;C:\\ninja', VCToolsInstallDir: 'C:\\msvc\\', Foo: '1', MSBUILDDISABLENODEREUSE: '1' })
      expect(c.env?.PATH).toBeUndefined()
    }
  })

  it('never builds into a folder that appeared after the check: it takes the next free name', async () => {
    const w = world({ ninja: true })
    await w.updater.checkNow()
    w.disk.add(join(WORK, 'build-cuda-b13171'))
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome?.build?.dir).toBe(join(WORK, 'build-cuda-b13171-2'))
    expect(w.disk.made).toEqual([join(WORK, 'build-cuda-b13171-2')])
  })

  it('records nothing and builds nothing when the folder cannot be created', async () => {
    const w = world({ ninja: true })
    w.disk.fs.mkdir = async () => {
      throw Object.assign(new Error('EACCES: denied'), { code: 'EACCES' })
    }
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome).toMatchObject({ ok: false, build: null })
    expect(w.updater.status().outcome?.message).toMatch(/could not be created/)
    expect(w.settings.get().engineBuilds).toEqual([])
    expect(w.cmakeCalls()).toEqual([])
  })

  it('refuses before changing anything when vcvars fails', async () => {
    const w = world({ ninja: true, runCmd: async () => ({ code: 1, stdout: Buffer.alloc(0) }) })
    await expect(w.updater.start({ build: 13171, addUpstream: false })).rejects.toThrow(/Visual Studio build tools failed.*Nothing was changed/)
    expect(w.gitCalls().some((c) => c.startsWith('fetch') || c.startsWith('merge'))).toBe(false)
    expect(w.cmakeCalls()).toEqual([])
  })

  it('a Visual Studio build never runs vcvars', async () => {
    const w = world()
    await w.updater.start({ build: 13171, addUpstream: false })
    await w.finished()
    expect(w.updater.status().outcome?.ok).toBe(true)
    expect(w.cmdLines).toEqual([])
  })

  it('Clean up offers build-cuda-b<N> records beside the build folder in use, and nothing else there', async () => {
    const w = world({ ninja: true })
    const rec = (dir: string): EngineBuildRecord => ({ ...readyRecord(dir, join(dir, 'bin')), build: 13171 })
    const sibling = join(WORK, 'build-cuda-b13171')
    const sibling2 = join(WORK, 'build-cuda-b13171-2')
    const elsewhere = join('C:\\other', 'build-cuda-b13171')
    const oddName = join(WORK, 'build-release-copy')
    w.disk.add(sibling)
    await w.settings.update({ engineBuilds: [rec(sibling), rec(sibling2), rec(elsewhere), rec(oddName), rec(NINJA_BUILD)] })
    const list = await w.updater.cleanupList()
    expect(list.map((i) => i.dir)).toEqual([sibling, sibling2])
  })

  it('Clean up compares canonical paths, so an 8.3 alias or a junction cannot reach a protected folder', async () => {
    const w = world({ ninja: true })
    const rec = (dir: string): EngineBuildRecord => ({ ...readyRecord(dir, join(dir, 'bin')), build: 13171 })
    const prevBuild = join(WORK, 'build-cuda-b13000')
    const junction = join(WORK, 'build-cuda-b13001')
    const shortAlias = join(WORK, 'BUILD-~1')
    const fine = join(WORK, 'build-cuda-b13002')
    for (const d of [prevBuild, join(prevBuild, 'bin'), junction, fine]) w.disk.add(d)
    // The previous build is set through an 8.3 name; a record is a junction to the build folder in use.
    w.disk.alias(shortAlias, prevBuild)
    w.disk.alias(join(shortAlias, 'bin'), join(prevBuild, 'bin'))
    w.disk.alias(junction, NINJA_BUILD)
    await w.settings.update({ previousEngineDir: join(shortAlias, 'bin'), engineBuilds: [rec(prevBuild), rec(junction), rec(fine)] })
    const list = await w.updater.cleanupList()
    expect(list.map((i) => i.dir)).toEqual([fine])
    const r = await w.updater.cleanup([prevBuild, junction])
    expect(r.removed).toEqual([])
    expect(w.trash).not.toHaveBeenCalled()
  })
})
