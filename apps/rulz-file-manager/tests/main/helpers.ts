// A temporary folder with two "drives" (C and D) and a fake Recycle Bin. Nothing here touches the real Recycle Bin, the real
// clipboard or anything outside os.tmpdir().
import * as fs from 'node:fs'
import { tmpdir } from 'node:os'
import { join, dirname, basename } from 'node:path'
import { afterEach } from 'vitest'
import type { ConflictChoice, OperationResult } from '../../src/shared/types'
import { nodeFileSystem, type FileSystem } from '../../src/main/fileSystem'
import { Engine, type EngineDeps, type Reporter, type TransferPlan } from '../../src/main/operations'
import { isAtOrInside } from '../../src/main/paths'

export function failure(code: string): NodeJS.ErrnoException {
  return Object.assign(new Error(code), { code })
}

const made: string[] = []
afterEach(() => {
  for (const dir of made.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

export class World {
  readonly root = fs.realpathSync.native(fs.mkdtempSync(join(tmpdir(), 'rulz-fm-')))
  readonly c = join(this.root, 'C')
  readonly d = join(this.root, 'D')
  readonly bin = join(this.root, 'bin')
  readonly real = nodeFileSystem()
  /** Paths given to the fake Recycle Bin, in order. */
  readonly trashed: string[] = []
  readonly released: string[] = []
  readonly stop = new AbortController()
  readonly progress: Record<string, unknown>[] = []
  deps: EngineDeps

  constructor() {
    made.push(this.root)
    for (const dir of [this.c, this.d, this.bin]) fs.mkdirSync(dir)
    this.deps = {
      fs: { ...this.real },
      trashItem: (path) => this.trash(path),
      recycleLimit: async () => ({ ok: true, bytes: 1e12 }),
      releaseFolder: (path) => {
        this.released.push(path)
        return () => this.released.push(`back ${path}`)
      },
      wait: async () => undefined
    }
  }

  /** What Windows does: the thing is moved away, whole. */
  async trash(path: string): Promise<void> {
    this.trashed.push(path)
    fs.renameSync(path, join(this.bin, `${this.trashed.length}-${basename(path)}`))
  }

  /** Makes D another drive: a rename between the two fails with EXDEV, as Windows does it. */
  twoDrives(): this {
    this.patch({
      rename: async (from, to) => {
        if (isAtOrInside(from, this.d) !== isAtOrInside(to, this.d)) throw failure('EXDEV')
        return this.real.rename(from, to)
      }
    })
    return this
  }

  patch(change: Partial<FileSystem>): this {
    Object.assign(this.deps.fs, change)
    return this
  }

  write(path: string, content: string | Buffer = basename(path)): string {
    fs.mkdirSync(dirname(path), { recursive: true })
    fs.writeFileSync(path, content)
    return path
  }

  read(path: string): string {
    return fs.readFileSync(path, 'utf8')
  }

  /** Everything below a folder, with the content of files. */
  tree(dir: string): Record<string, string> {
    const out: Record<string, string> = {}
    const walk = (at: string, name: string): void => {
      for (const d of fs.readdirSync(at, { withFileTypes: true })) {
        const n = name ? `${name}/${d.name}` : d.name
        if (d.isSymbolicLink()) out[n] = '<link>'
        else if (d.isDirectory()) {
          out[`${n}/`] = ''
          walk(join(at, d.name), n)
        } else out[n] = fs.readFileSync(join(at, d.name), 'utf8')
      }
    }
    walk(dir, '')
    return out
  }

  names(dir: string): string[] {
    return fs.readdirSync(dir).sort()
  }

  report(): Reporter {
    return { signal: this.stop.signal, progress: (change) => void this.progress.push({ ...change }) }
  }

  engine(): Engine {
    return new Engine(this.deps)
  }

  async paste(mode: 'copy' | 'move', sources: string[], target: string, choice: ConflictChoice = 'skip', asked?: string[]): Promise<OperationResult> {
    const engine = this.engine()
    const conflicts = asked ?? (await engine.conflicts(sources, target)).map((c) => c.name)
    const plan: TransferPlan = { mode, sources, target, choice, conflicts }
    return engine.transfer(plan, this.report())
  }

  recycle(paths: string[]): Promise<OperationResult> {
    return this.engine().recycle(paths, this.report())
  }
}

/** No unfinished copy is left anywhere. */
export function leftovers(world: World): string[] {
  return [...Object.keys(world.tree(world.c)), ...Object.keys(world.tree(world.d))].filter((n) => n.includes('~rulz-'))
}
