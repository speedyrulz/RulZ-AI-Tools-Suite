// The programs an install runs, as plain data: the same steps as WanGP's own installer (setup.py install --env uv), with
// every package fixed to one version and its checksum.
import { basename, dirname, join } from 'node:path'
import { pythonEnv } from '../engine/env'
import type { Generation } from './gpus'
import { kernelsFor, type Setup } from './pins'

export interface Places {
  /** The person's engine folder. */
  engineDir: string
  /** WanGP's folder inside it. */
  root: string
  uv: string
  python: string
  /** The folder of WanGP's Python environment. */
  environment: string
}

export interface Command {
  id: 'python' | 'torch' | 'packages' | 'kernels'
  /** What the window shows while it runs. */
  text: string
  command: string
  args: string[]
  cwd: string
  env: Record<string, string>
  timeoutMs: number
  /** Size of the downloads, null when only uv will tell. */
  bytes: number | null
}

export function placesFor(engineDir: string, folder: string, uvVersion: string, platform: string = process.platform): Places {
  const root = join(engineDir, folder)
  const environment = join(root, 'env_uv')
  return {
    engineDir,
    root,
    uv: join(engineDir, 'uv', uvVersion, platform === 'win32' ? 'uv.exe' : 'uv'),
    python: platform === 'win32' ? join(environment, 'Scripts', 'python.exe') : join(environment, 'bin', 'python'),
    environment
  }
}

/** uv keeps its cache and its Python in the engine folder, reads no settings of the person's own uv and tells Windows nothing. */
export const uvEnv = (engineDir: string, base?: Record<string, string | undefined>): Record<string, string> =>
  pythonEnv(
    {
      UV_CACHE_DIR: join(engineDir, 'cache'),
      UV_PYTHON_INSTALL_DIR: join(engineDir, 'python'),
      UV_PYTHON_BIN_DIR: join(engineDir, 'python', 'bin'),
      UV_PYTHON_INSTALL_REGISTRY: '0',
      UV_PYTHON_NO_REGISTRY: '1',
      UV_PYTHON_INSTALL_BIN: '0',
      UV_NO_CONFIG: '1',
      UV_NO_PROGRESS: '1',
      UV_HTTP_TIMEOUT: '120',
      GIT_TERMINAL_PROMPT: '0',
      NO_COLOR: '1'
    },
    base
  )

const MINUTE = 60_000

/** The commands in their order. PyTorch comes from its own server, which publishes no list this app could fix by checksum. */
export function commands(setup: Setup, places: Places, generation: Generation, base?: Record<string, string | undefined>): Command[] {
  const { pins } = setup
  const { uv, root, python, environment, engineDir } = places
  const shared = { command: uv, cwd: root, env: uvEnv(engineDir, base) }
  const install = (...args: string[]): string[] => ['pip', 'install', '--python', python, '--no-deps', ...args]
  const packages = setup.list('requirements-win')
  const kernels = setup.list(kernelsFor(generation))
  const build = setup.list('build-win')
  return [
    {
      ...shared,
      id: 'python',
      text: `Setting up Python ${pins.python}`,
      args: ['venv', '--managed-python', '--python', pins.python, '--prompt', 'WanGP', environment],
      timeoutMs: 30 * MINUTE,
      bytes: null
    },
    { ...shared, id: 'torch', text: 'Installing PyTorch, about 2 GB', args: install('--index-url', pins.torch.index, ...pins.torch.packages), timeoutMs: 180 * MINUTE, bytes: null },
    {
      ...shared,
      id: 'packages',
      text: "Installing WanGP's packages",
      // uv takes a space in this one option for the end of a file name, so it gets the name alone and starts beside the file.
      args: install('--require-hashes', '--build-constraints', basename(build.path), '-r', packages.path),
      cwd: dirname(build.path),
      timeoutMs: 120 * MINUTE,
      bytes: packages.bytes
    },
    { ...shared, id: 'kernels', text: 'Installing the parts for your card', args: install('--require-hashes', '-r', kernels.path), timeoutMs: 120 * MINUTE, bytes: kernels.bytes }
  ]
}

const UNITS: Record<string, number> = { B: 1, KiB: 1024, MiB: 1024 ** 2, GiB: 1024 ** 3 }

/** Adds up what uv says about its downloads: "Downloading torch (1.8GiB)", then " Downloaded torch". */
export class UvDownloads {
  private readonly sizes = new Map<string, number>()
  private done = 0
  private announced = 0

  /** `total`: known before, null: the sum of what uv announces. */
  constructor(private readonly total: number | null) {}

  /** True when the line changed the numbers. */
  read(line: string): boolean {
    const [, name, amount, unit] = /^\s*Downloading (\S+).*\(([\d.]+)(B|KiB|MiB|GiB)\)$/.exec(line) ?? []
    if (name) {
      const bytes = Number(amount) * UNITS[unit]
      this.sizes.set(name, bytes)
      this.announced += bytes
      return true
    }
    const finished = /^\s*Downloaded (\S+)/.exec(line)?.[1]
    const bytes = finished && this.sizes.get(finished)
    if (!finished || !bytes) return false
    this.sizes.delete(finished)
    this.done += bytes
    return true
  }

  get progress(): { done: number; total: number } | null {
    const total = this.total ?? this.announced
    return total > 0 && this.announced > 0 ? { done: Math.min(Math.round(this.done), total), total: Math.round(total) } : null
  }
}
