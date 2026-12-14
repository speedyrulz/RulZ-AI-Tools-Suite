// The llama.cpp updater (src/main/engine/updater.ts). git, cmake, the exe, GitHub and the disk are all faked: no test
// runs a real program or touches a real llama.cpp checkout.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { EngineBuildRecord } from '@shared/engineUpdate'
import type { AppSettings, EngineInfo } from '@shared/types'
import { CheckoutLock } from '../src/main/engine/checkoutLock'
import { EngineService } from '../src/main/engine/engine'
import {
  cmakeArgsFromCache,
  EngineUpdater,
  isUpstreamUrl,
  nextBuildFolder,
  parseBuild,
  pickNewestBuildRelease,
  type ProcResult,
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

/** A fake disk: paths that exist, and the files that can be read. */
function fakeFs(paths: string[], files: Record<string, string> = {}) {
  const set = new Set(paths.map(key))
  return {
    set,
    add: (p: string) => set.add(key(p)),
    fs: {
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
}

const ORIGIN = 'origin\thttps://github.com/speedyrulz/llama.cpp (fetch)\norigin\thttps://github.com/speedyrulz/llama.cpp (push)\n'
const WITH_UPSTREAM = ORIGIN + 'upstream\tgit@github.com:ggml-org/llama.cpp.git (fetch)\nupstream\tgit@github.com:ggml-org/llama.cpp.git (push)\n'

/** The whole fake world of one update: the checkout, git, cmake, the new exe and GitHub. */
function world(opts: Partial<GitWorld> & { smokeBuild?: number; devices?: string; cmakeGate?: Promise<ProcResult>; settings?: Partial<AppSettings> } = {}) {
  const git: GitWorld = { head: 12990, remotes: WITH_UPSTREAM, dirty: '', shallow: 'false', branch: 'master', headInTag: 0, tagInHead: 1, ...opts }
  const disk = fakeFs([join(CO, '.git'), join(CO, 'CMakeLists.txt'), join(OLD_BUILD, 'CMakeCache.txt'), OLD_EXE, 'C:/Program Files/CMake/bin/cmake.exe'], {
    [join(OLD_BUILD, 'CMakeCache.txt')]: CACHE
  })
  const calls: { cmd: string; args: string[]; env?: NodeJS.ProcessEnv }[] = []
  const settings = fakeSettings(opts.settings)
  /** Settings as they were when cmake configure started. */
  let atConfigure: AppSettings | null = null
  let pid = 1000
  const ok = (output = ''): ProcResult => ({ code: 0, output, stdout: output })
  const spawn: SpawnProc = (cmd, args, o) => {
    calls.push({ cmd, args, env: o.env })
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
        if (a.startsWith('merge-base --is-ancestor b')) return { code: git.tagInHead, output: '', stdout: '' }
        if (args[0] === 'merge') {
          git.head = Number(args[2].slice(1))
          return ok('Fast-forward')
        }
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
        if (r.code === 0) disk.add(join(args[1], 'bin', 'Release', 'llama-server.exe'))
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
  const info: EngineInfo = { ok: true, exePath: OLD_EXE, version: '1.0.0-dev (build 12681, commit d141011c2)', devices: [{ id: 'CUDA0', name: 'a' }, { id: 'CUDA1', name: 'b' }] as EngineInfo['devices'], searched: [] }
  const engine = { getInfo: vi.fn(async () => info), setSwitching: vi.fn() }
  const killTree = vi.fn()
  const trash = vi.fn(async (_p: string) => undefined)
  const lock = new CheckoutLock()
  const releases = [{ tag_name: 'v1.1.1' }, { tag_name: 'b13171' }, { tag_name: 'b13999', draft: true }, { tag_name: 'b13170' }, { tag_name: 'nightly' }]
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
    runExe: async (_exe, args) => (args[0] === '--version' ? { code: 0, output: versionText(opts.smokeBuild ?? git.head) } : { code: 0, output: opts.devices ?? DEVICES }),
    killTree,
    fetch: (async () => ({ ok: true, status: 200, json: async () => releases })) as unknown as typeof fetch,
    fs: disk.fs,
    env: () => ({ PATH: 'x' })
  }
  const updater = new EngineUpdater(deps)
  const gitCalls = (): string[] => calls.filter((c) => c.cmd === 'git').map((c) => c.args.join(' '))
  const cmakeCalls = () => calls.filter((c) => c.cmd !== 'git')
  const finished = () => vi.waitFor(() => expect(updater.status().running).toBe(false))
  return { git, disk, calls, gitCalls, cmakeCalls, settings, engine, killTree, trash, lock, updater, deps, finished, atConfigure: () => atConfigure }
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

  it('refuses a build made with a generator other than Visual Studio', () => {
    const r = cmakeArgsFromCache(CACHE.replace('Visual Studio 17 2022', 'Ninja'), CO, 'x')
    expect('error' in r && r.error).toMatch(/Ninja/)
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
    expect(w.gitCalls()).toContain('fetch --no-tags upstream refs/tags/b13171:refs/tags/b13171')
    expect(w.gitCalls()).toContain('merge --ff-only b13171')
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
    expect(w.gitCalls()).toContain('fetch --no-tags upstream refs/tags/b13171:refs/tags/b13171')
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
    expect(s.builds).toEqual([])
  })

  it('a failed trash after cancel is not fatal and leaves a cancelled record for Clean up', async () => {
    const gate = deferred<ProcResult>()
    const w = world({ cmakeGate: gate.promise })
    w.trash.mockRejectedValueOnce(new Error('in use'))
    await w.updater.start({ build: 13171, addUpstream: false })
    await vi.waitFor(() => expect(w.updater.status().step).toMatch(/Building/))
    w.disk.add(join(CO, 'build-cuda-b13171'))
    w.updater.cancel()
    gate.resolve({ code: 1, output: '', stdout: '' })
    await w.finished()
    const s = w.updater.status()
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
function switchWorld(opts: { fallbackOnly?: boolean; newBroken?: boolean; enginePath?: string } = {}) {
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
  const updater = new EngineUpdater({
    engine,
    settings,
    gate,
    instances,
    checkoutLock: new CheckoutLock(),
    trash: async () => undefined,
    onStatus: () => undefined,
    onLog: () => undefined,
    fs: disk.fs
  })
  return { NEW_DIR, NEW_EXE_DIR, disk, settings, engine, instances, gate, updater, unloadAll: () => (loaded = []) }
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
      fs: { exists: (p) => existsSync(p), readText: async () => '', dirSize: async () => 0 }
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
