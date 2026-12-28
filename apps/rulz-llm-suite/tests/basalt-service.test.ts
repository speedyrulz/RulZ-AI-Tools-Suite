// Installing, updating and checking Basalt (src/main/basalt/service.ts). GitHub, the downloads, tar, uv and basalt.exe are
// faked; the folders are real ones in the temp folder.
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, delimiter, dirname, join } from 'node:path'
import { PassThrough } from 'node:stream'
import type { ChildProcess } from 'node:child_process'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BasaltStatus } from '@shared/basalt'
import type { BasaltSettings } from '@shared/types'
import { noReport, parseDoctor, parseVersion, problemOf } from '../src/main/basalt/doctor'
import { CUBLAS, tarUnzip, UV, uvProblem } from '../src/main/basalt/install'
import { Runner, type RunResult } from '../src/main/basalt/run'
import { BasaltService, type BasaltServiceDeps } from '../src/main/basalt/service'
import type { DownloadOptions } from '../src/main/voice/download'
import { RELEASE_JSON, RELEASE_MINISIG } from './helpers/basaltRelease'

const net = vi.hoisted(() => ({ download: null as unknown as (o: DownloadOptions) => Promise<void> }))
vi.mock('../src/main/voice/download', () => ({ downloadFile: (o: DownloadOptions) => net.download(o) }))

const DRIVER_URL = 'https://www.nvidia.com/drivers'
const TI5060 = { index: 1, name: 'NVIDIA GeForce RTX 5060 Ti', arch: '12.0', vram_mib: 16311 }
const TI4060 = { index: 0, name: 'NVIDIA GeForce RTX 4060 Ti', arch: '8.9', vram_mib: 8188 }

/** A release.json of a repository without a known key. */
const release = (version: string, sha = version.replace(/\D/g, '').padEnd(64, 'a')): string =>
  JSON.stringify({ schema: 1, version, tag: `v${version}`, min_driver: 580, assets: [{ name: `basalt-v${version}-windows-x64.zip`, platform: 'windows-x64', size: 1000, sha256: sha, cuda_version: '13.0.2' }] })

interface Spawned {
  exe: string
  args: string[]
  cwd: string
  env: NodeJS.ProcessEnv
  child: ChildProcess
}

let dir: string
let dataDir: string
let settings: BasaltSettings
let inUse: boolean
let clock: number
let env: NodeJS.ProcessEnv
let envReads: number
let served: Record<string, string>
let asked: string[]
let downloads: DownloadOptions[]
let spawned: Spawned[]
let killed: [number | undefined, boolean | undefined][]
let statuses: BasaltStatus[]
let logged: string[]
/** What this PC has. */
let pc: { cards: object[]; driver: boolean; cublasOnPath: boolean; pythonWorks: boolean; uv: 'works' | 'offline' | 'hangs'; zipWithoutServe: boolean }

const venvPython = (root: string): string => join(root, '.venv', 'Scripts', 'python.exe')
const touch = (path: string, text = ''): void => {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, text)
}
const unpackBasalt = (root: string): void => {
  touch(join(root, 'bin', 'basalt.exe'), root)
  touch(join(root, 'data', 'flags.toml'), '[engine]\nkv.flag = {value = "FORMAT"}\n[server]\nport.flag = {type = "int"}\n')
  if (!pc.zipWithoutServe) touch(join(root, 'serve', 'server.py'))
}

/** `basalt doctor --json` as v0.11.0 answers: without a working Python the keys python and disk are missing. */
function doctorAnswer(cwd: string, args: string[], childEnv: NodeJS.ProcessEnv): string {
  const python = existsSync(venvPython(cwd)) && pc.pythonWorks
  const path = Object.entries(childEnv).find(([k]) => k.toLowerCase() === 'path')?.[1] ?? ''
  const cublas = pc.cublasOnPath || path.split(delimiter).some((d) => existsSync(join(d, 'cublas64_13.dll')) && existsSync(join(d, 'cublasLt64_13.dll')))
  const main = pc.cards.some((c) => (c as { arch: string }).arch === '12.0')
  const checks = [
    pc.driver
      ? { id: 'driver', status: 'ok', message: 'the NVIDIA driver 610.57 (CUDA 13.3)' }
      : { id: 'driver', status: 'fail', message: `the NVIDIA driver 566.36 (CUDA 12.7) is older than Basalt needs (CUDA 13): install release 580 or newer from ${DRIVER_URL}` },
    { id: 'gpu', status: main ? 'ok' : 'fail', message: main ? 'GPU 1 (12.0)' : 'no Blackwell GPU of compute capability 12.0 is visible' },
    { id: 'cublas', status: cublas ? 'ok' : 'fail', message: cublas ? 'cuBLAS 13.1.0' : 'cuBLAS 13 did not load' },
    { id: 'video', status: 'warn', message: 'video input is off' },
    python ? { id: 'python', status: 'ok', message: 'Python 3.14.7' } : { id: 'python', status: 'fail', message: 'Python was not found: run `uv sync`' },
    ...(python ? [{ id: 'port', status: 'fail', message: `port ${args[args.indexOf('--port') + 1]} is not free` }] : [])
  ]
  return JSON.stringify({ schema: 1, ok: false, ...(python ? { python: { version: '3.14.7', executable: 'x' }, disk: null } : {}), gpus: pc.cards, cuda: { cublas: { found: cublas } }, checks }, null, 2)
}

let nextPid: number
function spawnFake(exe: string, args: string[], o: { cwd: string; env: NodeJS.ProcessEnv }): ChildProcess {
  const child = Object.assign(new EventEmitter(), { pid: nextPid++, stdout: new PassThrough(), stderr: new PassThrough() }) as unknown as ChildProcess
  spawned.push({ exe, args, cwd: o.cwd, env: o.env, child })
  const end = (code: number, out = '', err = ''): void => {
    ;(child.stdout as PassThrough).write(out)
    ;(child.stderr as PassThrough).write(err)
    setTimeout(() => child.emit('close', code), 1)
  }
  if (basename(exe) === 'uv.exe') {
    if (pc.uv === 'hangs') return child
    if (pc.uv === 'offline') end(2, '', 'error: Request failed after 3 retries in 4.7s\n  cause: Failed to download https://github.com/x\n  cause: Connection refused (os error 111)\n')
    else {
      touch(venvPython(o.cwd))
      end(0, '', 'Using CPython 3.14.7\nInstalled 9 packages in 10ms\n')
    }
  } else if (args[0] === 'doctor') end(1, doctorAnswer(o.cwd, args, o.env))
  else if (args[0] === '--version') end(0, 'v0.10.2 (2b6848c5cb)\r\n')
  else end(3)
  return child
}

const service = (over: Partial<BasaltServiceDeps> = {}): BasaltService =>
  new BasaltService({
    dataDir,
    settings: () => settings,
    env: async () => (envReads++, { ...env }),
    inUse: () => inUse,
    onChange: (s) => statuses.push(s),
    onLog: (l) => logged.push(l),
    fetch: (async (url: string) => {
      asked.push(url)
      const body = served[url]
      return body === undefined ? new Response('Not Found', { status: 404 }) : new Response(body)
    }) as unknown as typeof fetch,
    spawn: spawnFake,
    kill: (pid, sync) => {
      killed.push([pid, sync])
      const p = spawned.find((s) => s.child.pid === pid)
      setTimeout(() => p?.child.emit('close', null), 1)
    },
    unzip: async (_zip, into) => {
      const url = downloads.at(-1)!.url
      if (url === UV.url) touch(join(into, 'uv.exe'))
      else if (url === CUBLAS.url) for (const f of ['LICENSE', join('bin', 'x64', 'cublas64_13.dll'), join('bin', 'x64', 'cublasLt64_13.dll'), join('include', 'cublas.h')]) touch(join(into, 'libcublas-windows-x86_64-13.1.0.3-archive', f))
      else unpackBasalt(join(into, basename(url, '.zip')))
    },
    now: () => clock,
    platform: 'win32',
    ...over
  })

const done = async (s: BasaltService): Promise<BasaltStatus> => {
  await vi.waitFor(async () => expect((await s.status()).busy).toBeNull(), { timeout: 10_000, interval: 5 })
  return s.status()
}
const programs = (): string[] => spawned.map((p) => `${basename(p.exe)} ${p.args[0]}`)
const versions = (): string[] => readdirSync(dataDir).filter((n) => /^\d/.test(n)).sort()
const serve = (repo: string, json: string, minisig?: string): void => {
  served[`https://github.com/${repo}/releases/latest/download/release.json`] = json
  if (minisig) served[`https://github.com/${repo}/releases/latest/download/release.json.minisig`] = minisig
}
/** A Basalt of someone/basalt that is installed and works. */
const installed = async (version = '0.11.0'): Promise<BasaltService> => {
  settings.repo = 'someone/basalt'
  serve('someone/basalt', release(version))
  const s = service()
  await s.install()
  expect(await done(s)).toMatchObject({ ready: true, version, outcome: { ok: true } })
  spawned = []
  downloads = []
  statuses = []
  asked = []
  clock += 3_600_000
  return s
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz basalt '))
  dataDir = join(dir, 'RulZ LLM Suite', 'basalt')
  settings = { folder: '', repo: 'jesdga95/basalt' }
  inUse = false
  clock = 1_000_000
  env = { Path: 'C:\\Windows', CUDA_VISIBLE_DEVICES: 'GPU-b,GPU-a', PYTHONHOME: 'C:\\Python39', PythonPath: 'C:\\x', VIRTUAL_ENV: 'C:\\v', CONDA_PREFIX: 'C:\\conda', UV_INDEX_URL: 'https://other', HTTPS_PROXY: 'http://proxy:1' }
  envReads = 0
  served = {}
  asked = []
  downloads = []
  spawned = []
  killed = []
  statuses = []
  logged = []
  nextPid = 100
  pc = { cards: [TI5060, TI4060], driver: true, cublasOnPath: false, pythonWorks: true, uv: 'works', zipWithoutServe: false }
  net.download = async (o) => {
    downloads.push(o)
    o.onProgress?.(o.size! / 2, o.size!)
    writeFileSync(o.dest, 'zip')
  }
})
afterEach(() => rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

describe('a PC without Basalt', () => {
  it('starts no program, asks nobody and writes nothing', async () => {
    const s = service()
    const st = await s.status()
    expect(st).toMatchObject({ source: null, folder: null, version: null, ready: false, checks: [], gpus: [], busy: null, latest: null, updateAvailable: false, adapters: undefined, leftovers: false, problem: 'Basalt is not installed. Install it in Settings, under Basalt.' })
    await expect(s.launch()).rejects.toThrow('Basalt is not installed. Install it in Settings, under Basalt.')
    await s.refresh()
    const seen = statuses.length
    s.settingsChanged()
    await vi.waitFor(() => expect(statuses.length).toBeGreaterThan(seen))
    expect([spawned, asked, envReads, existsSync(dataDir)]).toEqual([[], [], 0, false])
  })
})

describe('installing', () => {
  it('fetches the signed release, uv and cuBLAS, sets up Python and is ready', async () => {
    serve('jesdga95/basalt', RELEASE_JSON, RELEASE_MINISIG)
    const s = service()
    const first = await s.install()
    expect(first.busy).not.toBeNull()
    await expect(s.install()).rejects.toThrow('already being installed')
    await expect(s.remove()).rejects.toThrow('already being installed')
    const st = await done(s)
    const root = join(dataDir, '0.11.0-9858b530')
    expect(st).toMatchObject({ source: 'app', folder: root, version: '0.11.0', ready: true, problem: null, python: true, cublas: true, updateAvailable: false, outcome: { ok: true, message: 'Basalt 0.11.0 is installed.' } })
    expect(st.latest).toEqual({ version: '0.11.0', sizeBytes: 106434979, minDriver: '580' })

    expect(downloads.map((d) => [d.url, d.size, d.sha256])).toEqual([
      ['https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-windows-x64.zip', 106434979, '9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65'],
      [UV.url, UV.size, UV.sha256],
      [CUBLAS.url, CUBLAS.size, CUBLAS.sha256]
    ])
    // One bar over all three downloads, which never goes back.
    const total = 106434979 + UV.size + CUBLAS.size
    const bar = statuses.flatMap((x) => (x.busy?.total ? [x.busy] : []))
    expect(bar.every((b) => b.total === total)).toBe(true)
    expect(bar.map((b) => b.done)).toEqual(bar.map((b) => b.done).sort((a, b) => a - b))
    expect(bar.at(-1)!.done).toBe(total)
    expect(statuses.map((x) => x.seq)).toEqual([...new Set(statuses.map((x) => x.seq))].sort((a, b) => a - b))

    expect(readdirSync(dataDir).sort()).toEqual(['0.11.0-9858b530', 'cublas', 'state.json', 'uv'])
    expect(readdirSync(join(dataDir, 'cublas', CUBLAS.version)).sort()).toEqual(['LICENSE', 'cublas64_13.dll', 'cublasLt64_13.dll'])
    expect(s.log()).toEqual(logged)
    expect(logged).toContain('Installed 9 packages in 10ms')
  })

  it("keeps uv, its cache and its Python in the app's folder and away from the person's own Python", async () => {
    await installed('0.11.0')
    // Installed again from the start, to see the calls.
    const s = service()
    await s.remove()
    await s.install()
    await done(s)
    const uv = spawned.find((p) => basename(p.exe) === 'uv.exe')!
    expect(uv.args).toEqual(['sync', '--locked', '--no-default-groups'])
    expect(uv.cwd).toBe(join(dataDir, versions()[0]))
    expect(uv.env).toMatchObject({
      UV_CACHE_DIR: join(dataDir, 'cache'),
      UV_PYTHON_INSTALL_DIR: join(dataDir, 'python'),
      UV_PYTHON_BIN_DIR: join(dataDir, 'python', 'bin'),
      UV_MANAGED_PYTHON: '1',
      UV_PYTHON_INSTALL_REGISTRY: '0',
      UV_PYTHON_INSTALL_BIN: '0',
      UV_NO_CONFIG: '1',
      HTTPS_PROXY: 'http://proxy:1'
    })
    for (const p of spawned) for (const k of ['PYTHONHOME', 'PythonPath', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'UV_INDEX_URL']) expect(p.env, basename(p.exe)).not.toHaveProperty(k)
  })

  it('does not fetch cuBLAS when the PC has it', async () => {
    pc.cublasOnPath = true
    settings.repo = 'someone/basalt'
    serve('someone/basalt', release('0.11.0'))
    const s = service()
    await s.install()
    expect(await done(s)).toMatchObject({ ready: true, cublas: true })
    expect(downloads.map((d) => d.url)).not.toContain(CUBLAS.url)
    // It was part of the total until the new Basalt could be asked; then the bar is full.
    expect(statuses.at(-2)!.busy).toMatchObject({ done: 1000 + UV.size, total: 1000 + UV.size })
  })

  it('refuses a release that is not signed with the known key', async () => {
    serve('jesdga95/basalt', RELEASE_JSON.replace('9858b530', '00000000'), RELEASE_MINISIG)
    const s = service()
    await s.install()
    const st = await done(s)
    expect(st.outcome).toMatchObject({ ok: false, message: expect.stringContaining('not signed with the key') })
    expect([st.source, downloads, spawned]).toEqual([null, [], []])
  })

  it('is kept although a card or a driver is missing, and says so', async () => {
    pc.cards = [TI4060]
    settings.repo = 'someone/basalt'
    serve('someone/basalt', release('0.11.0'))
    const s = service()
    await s.install()
    const st = await done(s)
    expect(st).toMatchObject({ source: 'app', ready: false, outcome: { ok: true }, python: true, cublas: true })
    expect(st.problem).toBe('Basalt cannot use the graphics cards of this PC (NVIDIA GeForce RTX 4060 Ti). It needs an RTX 50-series or RTX PRO Blackwell card.')
    await expect(s.launch()).rejects.toThrow('RTX 50-series')
  })

  it.each([
    ['a zip without the server', () => (pc.zipWithoutServe = true), 'not complete'],
    ['no way to PyPI', () => (pc.uv = 'offline'), 'uv could not download Python or its packages (Connection refused (os error 111)). Check the internet connection'],
    ['an environment that does not work', () => (pc.pythonWorks = false), 'It says: Python was not found'],
    ['a download that breaks off', () => (net.download = async () => Promise.reject(Object.assign(new TypeError('terminated'), { cause: { code: 'UND_ERR_SOCKET' } }))), 'Basalt 0.12.0 could not be downloaded: no connection to github.com (UND_ERR_SOCKET)']
  ])('leaves the old version in use after %s', async (_what, breakIt, message) => {
    const s = await installed('0.11.0')
    serve('someone/basalt', release('0.12.0'))
    expect(await s.check()).toMatchObject({ updateAvailable: true, latest: { version: '0.12.0' }, version: '0.11.0' })
    const before = versions()
    // The look at the old version is over and remembered; what breaks is the new one's.
    breakIt()
    await s.install()
    const st = await done(s)
    expect(st.outcome).toMatchObject({ ok: false, message: expect.stringContaining(message) })
    expect(st).toMatchObject({ version: '0.11.0', ready: true, updateAvailable: true })
    expect(versions()).toEqual(before)
    expect(readdirSync(dataDir).some((n) => /^(tmp|old)-/.test(n))).toBe(false)
  })

  it('can be stopped: the running program is ended and nothing of it stays', async () => {
    const s = await installed('0.11.0')
    serve('someone/basalt', release('0.12.0'))
    pc.uv = 'hangs'
    await s.install()
    await vi.waitFor(() => expect(programs()).toContain('uv.exe sync'))
    const pid = spawned.at(-1)!.child.pid
    // The version in use can still be started meanwhile.
    expect((await s.launch()).version).toBe('0.11.0')
    s.cancel()
    const st = await done(s)
    expect(killed).toEqual([[pid, undefined]])
    expect(st).toMatchObject({ version: '0.11.0', ready: true, outcome: { ok: false, message: 'Stopped. Basalt 0.11.0 stays as it was.' } })
    expect(versions()).toHaveLength(1)
  })

  it('stops a download through its signal', async () => {
    settings.repo = 'someone/basalt'
    serve('someone/basalt', release('0.11.0'))
    net.download = (o) => new Promise((_res, rej) => o.signal!.addEventListener('abort', () => rej(new Error('This operation was aborted'))))
    const s = service()
    await s.install()
    await vi.waitFor(() => expect(statuses.at(-1)!.busy?.step).toBe('Downloading Basalt 0.11.0'))
    await expect(s.launch()).rejects.toThrow('Basalt is being installed. Try again when that is done.')
    s.cancel()
    expect(await done(s)).toMatchObject({ source: null, outcome: { ok: false, message: 'Stopped. Basalt was not installed.' } })
  })

  it('keeps what a first install downloaded before it failed, says so by itself and can remove it', async () => {
    settings.repo = 'someone/basalt'
    serve('someone/basalt', release('0.11.0'))
    pc.pythonWorks = false
    const s = service()
    expect((await s.status()).leftovers).toBe(false)
    await s.install()
    await vi.waitFor(() => expect(statuses.at(-1)).toMatchObject({ source: null, busy: null, outcome: { ok: false }, leftovers: true }), { timeout: 10_000 })
    expect(readdirSync(dataDir).sort()).toEqual(['cublas', 'uv'])
    expect(await s.remove()).toMatchObject({ source: null, leftovers: false, outcome: null })
    expect(existsSync(dataDir)).toBe(false)
  })

  it('ends everything at once when the app quits, and starts nothing after that', async () => {
    settings.repo = 'someone/basalt'
    serve('someone/basalt', release('0.11.0'))
    pc.uv = 'hangs'
    const s = service()
    await s.install()
    await vi.waitFor(() => expect(programs()).toContain('uv.exe sync'))
    const count = spawned.length
    s.disposeSync()
    expect(killed).toContainEqual([spawned.at(-1)!.child.pid, true])
    await new Promise((r) => setTimeout(r, 50))
    expect(spawned).toHaveLength(count)
  })
})

describe('updating', () => {
  it('deletes the old version afterwards, but not while a model runs from it', async () => {
    const s = await installed('0.11.0')
    const old = versions()[0]
    serve('someone/basalt', release('0.12.0'))
    inUse = true
    await s.install()
    expect(await done(s)).toMatchObject({ version: '0.12.0', ready: true, updateAvailable: false })
    expect(versions()).toHaveLength(2)
    expect(existsSync(join(dataDir, old, 'bin', 'basalt.exe'))).toBe(true)
    // uv and cuBLAS are there already.
    expect(downloads).toHaveLength(1)
    // The next start of the app, with nothing loaded.
    inUse = false
    const next = service()
    expect(await next.status()).toMatchObject({ version: '0.12.0', ready: true })
    await vi.waitFor(() => expect(versions()).toHaveLength(1))

    serve('someone/basalt', release('0.13.0'))
    await next.install()
    expect((await done(next)).version).toBe('0.13.0')
    expect(versions()).toHaveLength(1)
  })

  it('waits with that for a load that has just been given the old folder', async () => {
    const s = await installed('0.11.0')
    serve('someone/basalt', release('0.12.0'))
    await s.launch()
    await s.install()
    await done(s)
    expect(versions()).toHaveLength(2)
  })

  it('offers the release of another repository whatever its number, and no older one of the same', async () => {
    const s = await installed('0.11.0')
    serve('someone/basalt', release('0.10.0'))
    expect(await s.check()).toMatchObject({ latest: { version: '0.10.0' }, updateAvailable: false })
    settings.repo = 'other/basalt'
    s.settingsChanged()
    await vi.waitFor(() => expect(statuses.at(-1)!.latest).toBeNull())
    serve('other/basalt', release('0.10.0', 'c'.repeat(64)))
    expect((await s.check()).updateAvailable).toBe(true)
    // Neither question started a program.
    expect(programs()).toEqual([])
  })

  it('offers a release that was built anew under the same number', async () => {
    const s = await installed('0.11.0')
    expect((await s.check()).updateAvailable).toBe(false)
    serve('someone/basalt', release('0.11.0', 'b'.repeat(64)))
    expect(await s.check()).toMatchObject({ version: '0.11.0', latest: { version: '0.11.0' }, updateAvailable: true })
    await s.install()
    expect(await done(s)).toMatchObject({ ready: true, updateAvailable: false, outcome: { ok: true, message: 'Basalt 0.11.0 is installed.' } })
    expect(versions()).toEqual(['0.11.0-bbbbbbbb'])
    // Only the program is another one.
    expect(downloads).toHaveLength(1)
  })

  it('checks and completes the newest version when it is installed already', async () => {
    const s = await installed('0.11.0')
    rmSync(join(dataDir, versions()[0], '.venv'), { recursive: true })
    await s.install()
    expect(await done(s)).toMatchObject({ ready: true, outcome: { ok: true, message: 'Basalt 0.11.0 is the newest release and is set up.' } })
    expect([downloads, programs()]).toEqual([[], ['basalt.exe doctor', 'uv.exe sync', 'basalt.exe doctor']])
  })

  it('installs again when files are missing', async () => {
    const s = await installed('0.11.0')
    rmSync(join(dataDir, versions()[0], 'bin', 'basalt.exe'))
    const st = await s.status()
    expect(st).toMatchObject({ source: null, ready: false, problem: expect.stringContaining('Install it again') })
    expect(st.checks).toEqual([{ id: 'install', status: 'fail', message: st.problem }])
    await s.install()
    expect(await done(s)).toMatchObject({ ready: true, version: '0.11.0' })
    expect(downloads).toHaveLength(1)
  })
})

describe('looking at it', () => {
  it('asks the doctor once, with a free port, and again when the order of the GPUs or the program changed', async () => {
    await installed('0.11.0')
    const s = service()
    const st = await s.status()
    await s.status()
    await s.launch()
    expect(programs()).toEqual(['basalt.exe doctor'])
    expect(spawned[0].args.slice(0, 3)).toEqual(['doctor', '--json', '--port'])
    expect(Number(spawned[0].args[3])).toBeGreaterThan(1023)
    // The card's number is its place in the list, not nvidia-smi's.
    expect(st.gpus).toEqual([
      { index: 0, smi: 1, name: 'NVIDIA GeForce RTX 5060 Ti', arch: '12.0', vramMiB: 16311, main: true },
      { index: 1, smi: 0, name: 'NVIDIA GeForce RTX 4060 Ti', arch: '8.9', vramMiB: 8188, main: false }
    ])
    env.CUDA_VISIBLE_DEVICES = 'GPU-a,GPU-b'
    pc.cards = [TI4060, TI5060]
    expect((await s.launch()).gpus.map((g) => g.main)).toEqual([false, true])
    expect(spawned).toHaveLength(2)
    writeFileSync(join(dataDir, versions()[0], 'bin', 'basalt.exe'), 'another build')
    await s.status()
    expect(spawned).toHaveLength(3)
    await s.refresh()
    expect(spawned).toHaveLength(4)
  })

  it('looks again for a load after a check that failed, once for all loads that wait, and not for an estimate', async () => {
    await installed('0.11.0')
    let blocked = true
    const s = service({
      spawn: (exe, args, o) => {
        if (!blocked) return spawnFake(exe, args, o)
        spawned.push({ exe, args, cwd: o.cwd, env: o.env, child: null as unknown as ChildProcess })
        throw new Error('spawn EPERM')
      }
    })
    // Nothing is remembered yet, so the answer is a new one and is not asked for twice.
    await expect(s.launch(true)).rejects.toThrow('Basalt could not be started (spawn EPERM). A virus scanner may have blocked it. Allow it, then try again.')
    expect(spawned).toHaveLength(1)
    await expect(s.launch(true)).rejects.toThrow('spawn EPERM')
    expect(spawned).toHaveLength(2)

    blocked = false
    // The load form asks for an estimate at every change, and the check can take two minutes.
    await expect(s.launch()).rejects.toThrow('spawn EPERM')
    expect((await s.status()).ready).toBe(false)
    expect(spawned).toHaveLength(2)
    expect((await Promise.all([s.launch(true), s.launch(true)])).map((l) => l.version)).toEqual(['0.11.0', '0.11.0'])
    expect(spawned).toHaveLength(3)
    expect(statuses.at(-1)).toMatchObject({ ready: true, problem: null })
    // One that works is remembered for loads too.
    await s.launch(true)
    expect(spawned).toHaveLength(3)
  })

  it('does not look again for a load while it is being set up', async () => {
    const s = await installed('0.11.0')
    rmSync(join(dataDir, versions()[0], '.venv'), { recursive: true })
    expect((await s.refresh()).ready).toBe(false)
    pc.uv = 'hangs'
    await s.prepare()
    await vi.waitFor(() => expect(programs()).toContain('uv.exe sync'), { timeout: 10_000 })
    const count = spawned.length
    await expect(s.launch(true)).rejects.toThrow('Basalt is being set up. Try again when that is done.')
    expect(spawned).toHaveLength(count)
    s.cancel()
    await done(s)
  })

  it('says whether this Basalt takes adapters, as far as its table of options can be read', async () => {
    const s = await installed('0.11.0')
    expect((await s.status()).adapters).toBe(false)
    const table = join(dataDir, versions()[0], 'data', 'flags.toml')
    writeFileSync(table, '[engine]\nadapter.flag = {value = "FILE[,...]", type = "string"}\n')
    expect((await s.refresh()).adapters).toBe(true)
    rmSync(table)
    expect(await s.refresh()).toMatchObject({ ready: true, adapters: undefined })
  })

  it('gives loads the program, its options and an environment with cuBLAS first on the PATH', async () => {
    const s = await installed('0.11.0')
    const launch = await s.launch()
    const root = join(dataDir, versions()[0])
    expect(launch).toMatchObject({ exe: join(root, 'bin', 'basalt.exe'), dir: root, version: '0.11.0' })
    expect([...launch.flags!]).toEqual(['kv', 'port'])
    expect(launch.env).toEqual({ Path: `${join(dataDir, 'cublas', CUBLAS.version)}${delimiter}C:\\Windows`, CUDA_VISIBLE_DEVICES: 'GPU-b,GPU-a', HTTPS_PROXY: 'http://proxy:1' })
  })

  it('sets up again what went missing', async () => {
    const s = await installed('0.11.0')
    rmSync(join(dataDir, versions()[0], '.venv'), { recursive: true })
    rmSync(join(dataDir, 'cublas'), { recursive: true })
    const st = await s.refresh()
    expect(st).toMatchObject({ ready: false, python: false, cublas: false, problem: "Basalt's Python environment and the cuBLAS library are missing. Press Set up in Settings, under Basalt." })
    await s.prepare()
    expect(await done(s)).toMatchObject({ ready: true, outcome: { ok: true, message: 'Basalt is set up.' } })
    expect(downloads.map((d) => d.url)).toEqual([CUBLAS.url])
  })

  it('survives a doctor that dies, says nothing or cannot be started', () => {
    const r = (over: Partial<RunResult>): RunResult => ({ code: 1, stdout: '', lines: [], error: null, timedOut: false, ...over })
    expect(noReport(r({ code: 3221225781 }))).toContain('Visual C++ Redistributable')
    expect(noReport(r({ code: -1073741515 }))).toContain('Visual C++ Redistributable')
    expect(noReport(r({ code: null, timedOut: true }))).toContain('did not answer in time')
    expect(noReport(r({ code: null, error: new Error('spawn UNKNOWN') }))).toContain('could not be started (spawn UNKNOWN)')
    expect(noReport(r({ code: 2, lines: ['basalt: error: no such command'] }))).toBe("Basalt's own check (basalt doctor) gave no result (exit code 2): basalt: error: no such command")
    for (const out of ['', 'usage: basalt', '{', '{}', '[]', '{"checks":5}']) expect(parseDoctor(out)).toBeNull()
    expect(parseDoctor('warning: something\n{"checks":[{"id":"ram","status":"warn"},{"id":1},null,{"id":"x","status":"odd"}],"gpus":[null]}\n')).toEqual({
      checks: [{ id: 'ram', status: 'warn', message: '' }],
      gpus: [{ index: 0, name: 'Unknown GPU', arch: null, vramMiB: null, main: false }],
      python: null,
      cublas: false
    })
  })

  it('knows which checks stop the engine and says what to do', () => {
    const report = (...failed: [string, string][]) => ({ checks: failed.map(([id, message]) => ({ id, status: 'fail' as const, message })), gpus: [], python: null, cublas: false })
    expect(problemOf(report(['model', 'x'], ['port', 'x'], ['disk', 'x'], ['web_port', 'x'], ['arguments', 'x']))).toBeNull()
    expect(problemOf({ ...report(), checks: [{ id: 'commit', status: 'warn', message: 'x' }] })).toBeNull()
    expect(problemOf(report(['cublas', 'x'], ['driver', `the driver is old: install one from ${DRIVER_URL}`]))).toBe(`The driver is old: install one from ${DRIVER_URL}.`)
    expect(problemOf(report(['cublas', 'x']))).toBe('The cuBLAS library that Basalt needs is missing. Press Set up in Settings, under Basalt.')
    expect(problemOf(report(['cublas', 'cublasLt64_13.dll has no x']), true)).toBe('CublasLt64_13.dll has no x.')
    expect(problemOf(report(['something-new', 'no room']))).toBe('No room.')
    expect(parseVersion('v0.11.0 (14a54d7236)\r\n')).toBe('0.11.0')
    expect(parseVersion('usage')).toBeNull()
  })

  it("passes on uv's own words when the network is not the reason", () => {
    const r = { code: 1, stdout: '', lines: ['Resolved 20 packages', 'error: The lockfile at `uv.lock` needs to be updated, but `--locked` was provided.', 'hint: run `uv lock`.'], error: null, timedOut: false }
    expect(uvProblem(r)).toBe("Basalt's Python environment could not be set up. uv says: The lockfile at `uv.lock` needs to be updated, but `--locked` was provided.")
    expect(uvProblem({ ...r, lines: ['error: Failed to download `numpy==2.5.3`', '  cause: There is not enough space on the disk. (os error 112)'] })).toContain('is full')
  })
})

describe('the programs it runs', () => {
  type Fake = ChildProcess & { stdout: PassThrough; stderr: PassThrough }
  const start = (): { runner: Runner; children: Fake[]; calls: unknown[][]; ended: (number | undefined)[] } => {
    const children: Fake[] = []
    const calls: unknown[][] = []
    const ended: (number | undefined)[] = []
    const runner = new Runner(
      (exe, args, o) => {
        calls.push([exe, args, o.cwd])
        const c = Object.assign(new EventEmitter(), { pid: 7, stdout: new PassThrough(), stderr: new PassThrough() }) as unknown as Fake
        children.push(c)
        return c
      },
      (pid) => ended.push(pid)
    )
    return { runner, children, calls, ended }
  }

  it('gives their output line by line, however it arrives, and the last line without an end', async () => {
    const { runner, children } = start()
    const lines: string[] = []
    const run = runner.run('x', [], { cwd: dir, env: {}, timeoutMs: 5000, onLine: (l) => lines.push(l) })
    const [c] = children
    c.stdout.write('on')
    c.stderr.write('warning\r\n')
    c.stdout.write('e\ntwo\n\nthr')
    c.stdout.write('ee')
    await vi.waitFor(() => expect(lines).toHaveLength(3))
    c.emit('close', 0)
    expect(await run).toMatchObject({ code: 0, stdout: 'one\ntwo\n\nthree', timedOut: false })
    expect([...lines].sort()).toEqual(['one', 'three', 'two', 'warning'])
  })

  it('ends one that takes too long', async () => {
    const { runner, children, ended } = start()
    const run = runner.run('x', [], { cwd: dir, env: {}, timeoutMs: 5 })
    await vi.waitFor(() => expect(ended).toEqual([7]))
    children[0].emit('close', 1)
    expect(await run).toMatchObject({ code: null, timedOut: true, error: null })
  })

  it("unpacks with Windows' tar from inside the target folder, so that no path has to be converted", async () => {
    const { runner, children, calls } = start()
    const into = join(dir, 'tmp', 'a')
    const ok = tarUnzip(runner, join(dir, 'tmp', 'a.zip'), into, new AbortController().signal)
    children[0].emit('close', 0)
    await ok
    expect(basename(calls[0][0] as string)).toBe('tar.exe')
    expect(calls[0].slice(1)).toEqual([['-xf', join('..', 'a.zip')], into])
    const bad = tarUnzip(runner, join(dir, 'tmp', 'a.zip'), into, new AbortController().signal)
    children[1].stderr.write('tar.exe: Error opening archive\n')
    setTimeout(() => children[1].emit('close', 1), 5)
    await expect(bad).rejects.toThrow('could not be unpacked: tar.exe: Error opening archive')
  })
})

describe('a folder of your own', () => {
  let own: string
  beforeEach(() => {
    own = join(dir, 'my basalt')
    unpackBasalt(own)
    settings.repo = 'someone/basalt'
  })

  it.each([
    ['the folder', () => own],
    ['its bin folder', () => join(own, 'bin')],
    ['the program', () => join(own, 'bin', 'basalt.exe')],
    ['a path in quotes', () => `"${own}"`],
    ['the folder it was unpacked into', () => dir]
  ])('is found by %s', async (_what, given) => {
    settings.folder = given()
    expect(await service().status()).toMatchObject({ source: 'own', folder: own, version: '0.10.2', ready: false, updateAvailable: false })
  })

  it('says what is wrong with a folder that has none', async () => {
    settings.folder = join(dir, 'nothing')
    const s = service()
    expect(await s.status()).toMatchObject({ source: 'own', folder: settings.folder, ready: false, problem: expect.stringContaining('There is no Basalt in') })
    await expect(s.prepare()).rejects.toThrow('There is no Basalt in')
    expect([spawned, envReads]).toEqual([[], 0])
  })

  it('gets only its Python environment; uv and cuBLAS stay with the app, and it is never updated or deleted', async () => {
    settings.folder = own
    serve('someone/basalt', release('9.0.0'))
    const s = service()
    expect((await s.check()).updateAvailable).toBe(false)
    await expect(s.install()).rejects.toThrow('A Basalt folder of your own is set')
    await s.prepare()
    expect(await done(s)).toMatchObject({ source: 'own', ready: true, outcome: { ok: true } })
    const uv = spawned.find((p) => basename(p.exe) === 'uv.exe')!
    expect([uv.cwd, uv.args.includes('--inexact'), uv.env.UV_MANAGED_PYTHON]).toEqual([own, true, '1'])
    expect(readdirSync(own).sort()).toEqual(['.venv', 'bin', 'data', 'serve'])
    expect(readdirSync(dataDir).sort()).toEqual(['cublas', 'uv'])
    await expect(s.remove()).rejects.toThrow('nothing to remove')
    expect(existsSync(join(own, 'bin', 'basalt.exe'))).toBe(true)
  })

  it('leaves files that can be removed once the field is emptied', async () => {
    settings.folder = own
    const s = service()
    await s.prepare()
    expect((await done(s)).leftovers).toBe(false)
    settings.folder = ''
    expect(await s.status()).toMatchObject({ source: null, leftovers: true })
    expect((await s.remove()).leftovers).toBe(false)
    expect([existsSync(dataDir), existsSync(join(own, 'bin', 'basalt.exe'))]).toEqual([false, true])
  })

  it('keeps an environment that runs with another Python: uv would otherwise delete it', async () => {
    settings.folder = own
    touch(venvPython(own))
    // It runs, but a package has the wrong version.
    const answer = JSON.stringify({ python: { version: '3.13.2' }, gpus: [], checks: [{ id: 'python', status: 'fail', message: 'has numpy 1.0 (uv.lock: 2.5.3)' }] })
    const s = service({
      spawn: (exe, args, o) => {
        if (args[0] !== 'doctor') return spawnFake(exe, args, o)
        const child = spawnFake(exe, ['none'], o)
        ;(child.stdout as PassThrough).write(answer)
        return child
      }
    })
    await s.prepare()
    await done(s)
    expect(spawned.find((p) => basename(p.exe) === 'uv.exe')!.env).not.toHaveProperty('UV_MANAGED_PYTHON')
  })

  it('leaves the installed Basalt alone, which comes back when the field is emptied', async () => {
    const s = await installed('0.11.0')
    settings.folder = own
    s.settingsChanged()
    await vi.waitFor(() => expect(statuses.at(-1)).toMatchObject({ source: 'own' }))
    settings.folder = ''
    expect(await s.status()).toMatchObject({ source: 'app', version: '0.11.0', ready: true })
  })
})

describe('removing', () => {
  it('deletes everything the app installed, but not while a model is loaded', async () => {
    const s = await installed('0.11.0')
    inUse = true
    await expect(s.remove()).rejects.toThrow('Unload it first')
    expect(versions()).toHaveLength(1)
    inUse = false
    expect(await s.remove()).toMatchObject({ source: null, ready: false, version: null })
    expect(existsSync(dataDir)).toBe(false)
    await expect(s.remove()).rejects.toThrow('nothing to remove')
  })

  it('gives no Basalt to a load that was waiting for one when Remove was pressed', async () => {
    const s = await installed('0.11.0')
    const load = s.launch(true)
    const removed = s.remove()
    await expect(load).rejects.toThrow('Basalt is being removed.')
    expect((await removed).source).toBeNull()
  })

  it('leaves the Python and the cuBLAS that a folder of your own uses', async () => {
    const s = await installed('0.11.0')
    const own = join(dir, 'own')
    unpackBasalt(own)
    settings.folder = own
    await s.remove()
    expect(readdirSync(dataDir).sort()).toEqual(['cublas', 'uv'])
  })
})

describe('a start after a crash', () => {
  it('clears up what was left and does not trust a changed state file', async () => {
    const s = await installed('0.11.0')
    touch(join(dataDir, 'tmp-01234567', 'x.zip'))
    touch(join(dataDir, 'old-89abcdef', 'x'))
    unpackBasalt(join(dataDir, '0.12.0-01234567'))
    touch(join(dataDir, 'notes.txt'))
    expect(await service().status()).toMatchObject({ version: '0.11.0', ready: true })
    await vi.waitFor(() => expect(readdirSync(dataDir).sort()).toEqual([versions()[0], 'cublas', 'notes.txt', 'state.json', 'uv']))
    expect((await s.status()).version).toBe('0.11.0')

    const state = JSON.parse(readFileSync(join(dataDir, 'state.json'), 'utf8')) as object
    writeFileSync(join(dataDir, 'state.json'), JSON.stringify({ ...state, dir: join('..', '..', 'elsewhere') }))
    expect((await service().status()).source).toBeNull()
  })

  it.each([
    ['cut off', '{"dir": "0.11'],
    ['empty', ''],
    ['full of zeros', '\0'.repeat(90)]
  ])('goes on with the installed build when the state file is %s', async (_what, text) => {
    await installed('0.11.0')
    const [build] = versions()
    writeFileSync(join(dataDir, 'state.json'), text)
    const s = service()
    expect(await s.status()).toMatchObject({ source: 'app', version: '0.11.0', ready: true, updateAvailable: false })
    expect(JSON.parse(readFileSync(join(dataDir, 'state.json'), 'utf8'))).toEqual({ dir: build, version: '0.11.0', repo: 'someone/basalt' })
    // Work waits for the clearing up, so this is what it left.
    await s.prepare()
    await done(s)
    expect(readdirSync(dataDir).sort()).toEqual([build, 'cublas', 'state.json', 'uv'])
    expect(downloads).toEqual([])
  })

  it('deletes no build while it is not known which one is in use', async () => {
    await installed('0.11.0')
    const build = versions()[0]
    unpackBasalt(join(dataDir, '0.12.0-01234567'))
    writeFileSync(join(dataDir, 'state.json'), '{')
    const s = service()
    expect(await s.status()).toMatchObject({ source: null, version: null, leftovers: true })
    // Work waits for the clearing up, so this is what it left.
    served = {}
    await s.install()
    expect((await done(s)).outcome?.ok).toBe(false)
    expect(versions()).toEqual([build, '0.12.0-01234567'])

    serve('someone/basalt', release('0.13.0'))
    await s.install()
    expect(await done(s)).toMatchObject({ version: '0.13.0', ready: true })
    // Known again: the others go, and the damaged file with them.
    expect(readdirSync(dataDir).sort()).toEqual([versions()[0], 'cublas', 'state.json', 'uv'])
    expect(versions()).toHaveLength(1)
  })

  it('removes builds too when it is not known which one is in use', async () => {
    await installed('0.11.0')
    unpackBasalt(join(dataDir, '0.12.0-01234567'))
    writeFileSync(join(dataDir, 'state.json'), '{')
    expect(await service().remove()).toMatchObject({ source: null, leftovers: false })
    expect(existsSync(dataDir)).toBe(false)
  })

  it('does not take a build for the installed one that is only being installed', async () => {
    const before = await installed('0.11.0')
    rmSync(join(dataDir, versions()[0], 'bin', 'basalt.exe'))
    writeFileSync(join(dataDir, 'state.json'), '{')
    pc.uv = 'hangs'
    expect((await before.status()).source).toBeNull()
    await before.install()
    await vi.waitFor(() => expect(programs()).toContain('uv.exe sync'), { timeout: 10_000 })
    expect(existsSync(join(dataDir, versions()[0], 'bin', 'basalt.exe'))).toBe(true)
    expect((await before.status()).source).toBeNull()
    expect(existsSync(join(dataDir, 'state.json'))).toBe(false)
    before.cancel()
    expect(await done(before)).toMatchObject({ source: null, outcome: { message: 'Stopped. Basalt was not installed.' }, problem: 'Basalt is not installed. Install it in Settings, under Basalt.' })
  })
})
