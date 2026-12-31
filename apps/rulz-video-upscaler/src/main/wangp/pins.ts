// What the app installs: engine/setup/wangp.json and the package lists beside it (made by engine/setup/make_lock.py).
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Generation } from './gpus'

interface PinnedFile {
  version: string
  url: string
  bytes: number
  sha256: string
}

export interface Pins {
  wangp: {
    version: string
    commit: string
    url: string
    bytes: number
    /** The oldest version of a WanGP the person has that the engine can work with. */
    minimum: string
    tested: string[]
    /** Files the engine needs; a source without one of them is not complete. */
    files: string[]
  }
  uv: PinnedFile
  ffmpeg: PinnedFile
  python: string
  torch: { index: string; packages: string[]; cuda: string }
  /** The oldest NVIDIA driver, as its major number. */
  driver: number
}

export interface PackageList {
  path: string
  /** Size of everything in it to download. */
  bytes: number
}

export type ListName = 'requirements-win' | 'build-win' | 'kernels-20' | 'kernels-30' | 'kernels-50'

/** Cards of the 40 generation use the same compiled parts as those of the 30 generation. */
export const kernelsFor = (generation: Generation): ListName => `kernels-${generation === '40' ? '30' : generation}`

export class Setup {
  readonly pins: Pins

  /** `folder`: engine/setup. */
  constructor(private readonly folder: string) {
    this.pins = JSON.parse(readFileSync(join(folder, 'wangp.json'), 'utf8')) as Pins
  }

  list(name: ListName): PackageList {
    const path = join(this.folder, `${name}.txt`)
    return { path, bytes: Number(/^# bytes: (\d+)$/m.exec(this.text(path))?.[1] ?? 0) }
  }

  /**
   * The name of the folder an install goes to. Anything that changes what is installed gives another name, so an update
   * is built beside the version in use. It is short, because Windows limits the length of paths.
   */
  folderFor(generation: Generation): string {
    const { wangp, ffmpeg, python, torch } = this.pins
    const lists = [this.text(join(this.folder, 'requirements-win.txt')), this.text(join(this.folder, `${kernelsFor(generation)}.txt`))]
    const all = JSON.stringify([wangp.commit, ffmpeg.sha256, python, torch.index, torch.packages, lists])
    return `wangp-${createHash('sha256').update(all).digest('hex').slice(0, 7)}`
  }

  /** Git may have given the files other line endings. */
  private text(path: string): string {
    return readFileSync(path, 'utf8').replace(/\r\n/g, '\n')
  }
}

export const isInstallFolder = (name: string): boolean => /^wangp-[0-9a-f]{7}$/.test(name)

/** Whether version `a` is older than `b`: "24.9" comes before "24.10". */
export function isOlder(a: string, b: string): boolean {
  const parts = (v: string): number[] => v.split('.').map((n) => Number.parseInt(n, 10) || 0)
  const [x, y] = [parts(a), parts(b)]
  const at = Array.from({ length: Math.max(x.length, y.length) }, (_, i) => i).find((i) => (x[i] ?? 0) !== (y[i] ?? 0))
  return at !== undefined && (x[at] ?? 0) < (y[at] ?? 0)
}
