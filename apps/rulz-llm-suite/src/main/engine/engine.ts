import { existsSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { EngineDevice, EngineInfo } from '@shared/types'
import { describeExitCode, runCapture } from './process'

const EXE_NAME = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
const DEFAULT_LLAMA_CPP_DIR = 'C:\\coding\\llama.cpp'

export function candidateDirs(configured: string): string[] {
  const dirs: string[] = []
  const c = configured.trim()
  if (c) dirs.push(/\.exe$/i.test(c) || (existsSync(c) && statSync(c).isFile()) ? dirname(c) : c)
  for (const build of ['build-cuda', 'build']) {
    dirs.push(join(DEFAULT_LLAMA_CPP_DIR, build, 'bin', 'Release'), join(DEFAULT_LLAMA_CPP_DIR, build, 'bin'))
  }
  return [...new Set(dirs)]
}

export function parseVersion(output: string): string | undefined {
  // Anchored to a line start, so a backend line that mentions "version:" cannot stand in for llama-server's own.
  return output.match(/^[ \t]*version:\s*([^\r\n]+)/im)?.[1]?.trim()
}

export function parseDevices(output: string): EngineDevice[] {
  const devices: EngineDevice[] = []
  for (const line of output.split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Za-z][\w-]*\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)/)
    if (m) devices.push({ id: m[1], name: m[2], totalMiB: Number(m[3]), freeMiB: Number(m[4]) })
  }
  return devices
}

/** Finds and validates the user's llama-server build. */
export class EngineService {
  /** The last working probe and the configured path it was for. */
  private cached: { path: string; info: EngineInfo } | null = null
  /** The probe running now and the configured path it is for. */
  private pending: { path: string; info: Promise<EngineInfo> } | null = null

  constructor(
    private readonly getConfiguredPath: () => string,
    /** Runs llama-server with arguments and captures its output; injectable for tests. */
    private readonly run: typeof runCapture = runCapture
  ) {}

  /**
   * The engine's status. Each probe starts CUDA on every GPU, so calls made while one is running
   * share it; only a working engine is cached, so a fixed build is picked up on the next call.
   */
  getInfo(refresh = false): Promise<EngineInfo> {
    const path = this.getConfiguredPath()
    // Only for the folder configured now: a changed setting must never get the old folder's answer.
    if (this.cached && !refresh && this.cached.path === path) return Promise.resolve(this.cached.info)
    if (this.pending?.path === path) return this.pending.info
    const info = this.probe(path).then((result) => {
      // A probe for a folder that has since been changed must not replace the newer result.
      if (this.pending?.info === info) this.pending = null
      if (path === this.getConfiguredPath()) this.cached = result.ok ? { path, info: result } : null
      return result
    })
    this.pending = { path, info }
    // Clear a failed probe too, so the next call tries again.
    info.catch(() => {
      if (this.pending?.info === info) this.pending = null
    })
    return info
  }

  /** Probes of builds a model is pinned to (0.73.0), by folder; only working ones are kept. */
  private pinned = new Map<string, Promise<EngineInfo>>()

  /**
   * The status of the build in `dir` alone (no fallback to the default places), for a model pinned to it. A working answer
   * is kept; a failed one is asked again next time, so a build that was fixed is picked up.
   */
  getInfoAt(dir: string, refresh = false): Promise<EngineInfo> {
    const key = dir.trim()
    const hit = this.pinned.get(key)
    if (hit && !refresh) return hit
    const info = this.probe(key, true)
    this.pinned.set(key, info)
    info.then(
      (r) => {
        if (!r.ok && this.pinned.get(key) === info) this.pinned.delete(key)
      },
      () => {
        if (this.pinned.get(key) === info) this.pinned.delete(key)
      }
    )
    if (this.pinned.size > 32) this.pinned.delete(this.pinned.keys().next().value as string)
    return info
  }

  private async probe(configured: string, only = false): Promise<EngineInfo> {
    const searched = only ? [/\.exe$/i.test(configured) || (existsSync(configured) && statSync(configured).isFile()) ? dirname(configured) : configured] : candidateDirs(configured)
    const dir = searched.find((d) => existsSync(join(d, EXE_NAME)))
    if (!dir) {
      return {
        ok: false,
        exePath: null,
        devices: [],
        searched,
        error: `${EXE_NAME} was not found. Build llama.cpp with LLAMA_BUILD_SERVER=ON, then set the engine folder in Settings.`
      }
    }
    const exePath = join(dir, EXE_NAME)
    const [ver, dev] = await Promise.all([this.run(exePath, ['--version'], dir), this.run(exePath, ['--list-devices'], dir)])
    const version = parseVersion(ver.output)
    const ok = ver.code === 0 || !!version
    const detail = ver.output.trim().slice(-2000) || describeExitCode(ver.code) || `exit code ${ver.code}`
    return {
      ok,
      exePath,
      version,
      devices: parseDevices(dev.output),
      searched,
      error: ok ? undefined : `llama-server failed to start:\n${detail}`
    }
  }

  /** Set while the llama.cpp updater switches builds (src/main/engine/updater.ts): no load may start on either one. */
  private switching = false

  setSwitching(on: boolean): void {
    this.switching = on
  }

  async resolveExe(): Promise<string> {
    // Not every load path takes the model gate, so this is the backstop.
    if (this.switching) throw new Error('The llama.cpp engine is being switched. Try again in a moment.')
    const info = await this.getInfo()
    if (this.switching) throw new Error('The llama.cpp engine is being switched. Try again in a moment.')
    if (!info.ok || !info.exePath) throw new Error(info.error ?? 'llama-server is not available')
    return info.exePath
  }

  /** The llama-server of a load: the build the model is pinned to, or the app's engine when `dir` is empty. */
  async resolveExeFor(dir: string | undefined): Promise<string> {
    if (!dir?.trim()) return this.resolveExe()
    if (this.switching) throw new Error('The llama.cpp engine is being switched. Try again in a moment.')
    const info = await this.getInfoAt(dir)
    if (!info.ok || !info.exePath) {
      throw new Error(`This model is set to load with the llama.cpp build in ${dir.trim()}, which does not work: ${info.error ?? 'llama-server is not available'} Pick another build in the model's load settings.`)
    }
    return info.exePath
  }
}
