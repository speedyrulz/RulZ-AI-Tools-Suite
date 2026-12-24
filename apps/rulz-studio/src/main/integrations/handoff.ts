// Hand-off to other apps of the suite: RulZ Image Tournament, RulZ Image Grid, RulZ ComfyUI Launcher.
// The suite launcher records every install in %APPDATA%\RulZ AI Tools Suite\installed.json (app id -> launchPath,
// launchArgs); a program the launcher only "found" is recorded there too. When that file has no entry, the catalog's
// own `detect` path (%LOCALAPPDATA%\Programs\<name>\<name>.exe) is tried. Both take picture paths as arguments.
// Image Grid gets the library's own files. Image Tournament moves the losing pictures to a Losers folder by default, so
// it only ever gets copies, kept in <libraryDir>\Tournament\<item id>\. The library index reads <libraryDir>\Library only.
import { existsSync, readFileSync } from 'node:fs'
import { copyFile, mkdir, readdir, rename, rm, stat, utimes } from 'node:fs/promises'
import { basename, join } from 'node:path'
import type { TournamentFolder } from '@shared/gallery'
import type { HandoffTargets, LibraryItem } from '@shared/types'
import { isVideoFile } from '@shared/video'
import type { Handoff, Library } from '../contracts'

export interface SpawnedChild {
  unref(): void
  once?(event: 'spawn' | 'error', cb: (err?: Error) => void): unknown
}

export interface HandoffDeps {
  library: Pick<Library, 'filePath'>
  /** Read at call time: the user can move the library while the app runs. */
  libraryDir: () => string
  /** shell.openPath: resolves to an empty string, or to why the folder did not open. */
  openPath: (path: string) => Promise<string>
  openExternal: (url: string) => Promise<void>
  showItemInFolder: (path: string) => void
  spawn: (command: string, args: string[], options: { detached: true; stdio: 'ignore'; windowsHide?: boolean }) => SpawnedChild
  /** %APPDATA% */
  appData: string
  /** %LOCALAPPDATA% (for the catalog's detect paths); omit to skip them. */
  localAppData?: string
  exists?: (path: string) => boolean
  readText?: (path: string) => string
}

/** Windows takes about 32,000 characters of command line. */
const MAX_COMMAND_CHARS = 30_000

/** The library's own id form. An id names a folder under Tournament, so nothing else may be one. */
const ITEM_ID = /^\d{8}-\d{6}-[0-9a-z]{4}-[1-9]\d{0,5}$/

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

let tmpCounter = 0

/** Copies `source` to `dir`/`name`, unless a copy with the same size and modified time is already there. The copy is
 *  made under a temporary name first, so a half-written picture is never handed over. */
async function ensureCopy(source: string, dir: string, name: string): Promise<void> {
  const dest = join(dir, name)
  const from = await stat(source)
  const there = await stat(dest).catch(() => undefined)
  // 2 ms: utimes does not keep the last digits of a file time
  if (there?.isFile() && there.size === from.size && Math.abs(there.mtimeMs - from.mtimeMs) < 2) return
  await mkdir(dir, { recursive: true })
  const tmp = `${dest}.${process.pid}.${++tmpCounter}.tmp`
  try {
    await copyFile(source, tmp)
    // the time is what says "already copied" the next time, and not every system keeps it when copying
    await utimes(tmp, from.atimeMs / 1000, from.mtimeMs / 1000)
    await rename(tmp, dest)
  } catch (e) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}

/** Files and bytes below `dir`. What is missing or cannot be read counts as nothing. */
async function measure(dir: string): Promise<{ files: number; bytes: number }> {
  const total = { files: 0, bytes: 0 }
  const entries = await readdir(dir, { withFileTypes: true }).catch(() => [])
  for (const e of entries) {
    const p = join(dir, e.name)
    if (e.isDirectory()) {
      const sub = await measure(p)
      total.files += sub.files
      total.bytes += sub.bytes
    } else if (e.isFile()) {
      const s = await stat(p).catch(() => undefined)
      if (!s) continue
      total.files += 1
      total.bytes += s.size
    }
  }
  return total
}

interface Target {
  key: keyof HandoffTargets
  appId: string
  name: string
  exeName: string
}

const IMAGE_TOURNAMENT: Target = { key: 'imageTournament', appId: 'image-tournament', name: 'RulZ Image Tournament', exeName: 'RulZ Image Tournament' }
const IMAGE_GRID: Target = { key: 'imageGrid', appId: 'image-grid', name: 'RulZ Image Grid', exeName: 'RulZ Image Grid' }
const COMFY_LAUNCHER: Target = { key: 'comfyLauncher', appId: 'comfyui-launcher', name: 'RulZ ComfyUI Launcher', exeName: 'RulZ ComfyUI Launcher' }

export function createHandoff(deps: HandoffDeps): Handoff {
  const exists = deps.exists ?? existsSync
  const readText = deps.readText ?? ((p: string) => readFileSync(p, 'utf8'))

  function installed(): Record<string, { launchPath?: unknown; launchArgs?: unknown }> {
    try {
      const data: unknown = JSON.parse(readText(join(deps.appData, 'RulZ AI Tools Suite', 'installed.json')))
      return data && typeof data === 'object' && !Array.isArray(data) ? (data as Record<string, { launchPath?: unknown }>) : {}
    } catch {
      return {}
    }
  }

  function find(t: Target, list = installed()): { exe: string; args: string[] } | undefined {
    const entry = list[t.appId]
    if (entry && typeof entry.launchPath === 'string' && exists(entry.launchPath)) {
      const args = Array.isArray(entry.launchArgs) ? entry.launchArgs.filter((a): a is string => typeof a === 'string') : []
      return { exe: entry.launchPath, args }
    }
    if (deps.localAppData) {
      const exe = join(deps.localAppData, 'Programs', t.exeName, `${t.exeName}.exe`)
      if (exists(exe)) return { exe, args: [] }
    }
    return undefined
  }

  function launch(exe: string, args: string[]): Promise<void> {
    return new Promise((resolve, reject) => {
      const child = deps.spawn(exe, args, { detached: true, stdio: 'ignore', windowsHide: false })
      if (!child.once) {
        child.unref()
        resolve()
        return
      }
      child.once('error', (e) => reject(new Error(`Could not start the program: ${e?.message ?? 'unknown error'}`)))
      child.once('spawn', () => {
        child.unref()
        resolve()
      })
    })
  }

  function installedOrThrow(t: Target): { exe: string; args: string[] } {
    const found = find(t)
    if (!found) throw new Error(`${t.name} is not installed. Install it from the RulZ AI Tools launcher.`)
    return found
  }

  /** The ids whose picture is on disk, with its path. */
  function pictures(t: Target, ids: string[]): { id: string; path: string }[] {
    const all = ids.flatMap((id) => {
      const path = deps.library.filePath(id)
      return path ? [{ id, path }] : []
    })
    // M4: both programs open pictures only
    if (all.some((p) => isVideoFile(p.path))) throw new Error(`Videos cannot be sent to ${t.name}. Pick pictures only.`)
    const there = all.filter((p) => exists(p.path))
    if (there.length === 0) throw new Error('None of the pictures could be found on disk.')
    return there
  }

  function checkLength(paths: string[]): void {
    if (paths.reduce((n, p) => n + p.length + 3, 0) > MAX_COMMAND_CHARS) {
      throw new Error('Too many pictures to hand over at once. Pick fewer.')
    }
  }

  const tournamentDir = (): string => join(deps.libraryDir(), 'Tournament')

  async function sendToTournament(ids: string[]): Promise<void> {
    const found = installedOrThrow(IMAGE_TOURNAMENT)
    const root = tournamentDir()
    const copies = pictures(IMAGE_TOURNAMENT, ids).map(({ id, path }) => {
      if (!ITEM_ID.test(id)) throw new Error('A picture has an unexpected id, so it was not copied. Nothing was sent.')
      const dir = join(root, id)
      const name = basename(path)
      return { source: path, dir, name, dest: join(dir, name) }
    })
    // checked on the copies' paths, and before anything is copied
    checkLength(copies.map((c) => c.dest))
    for (const c of copies) {
      try {
        await ensureCopy(c.source, c.dir, c.name)
      } catch (e) {
        throw new Error(`Could not copy ${c.name} to the Tournament folder, so nothing was sent to ${IMAGE_TOURNAMENT.name}: ${errText(e)}`)
      }
    }
    await launch(found.exe, [...found.args, ...copies.map((c) => c.dest)])
  }

  async function sendToGrid(ids: string[]): Promise<void> {
    const found = installedOrThrow(IMAGE_GRID)
    const paths = pictures(IMAGE_GRID, ids).map((p) => p.path)
    checkLength(paths)
    await launch(found.exe, [...found.args, ...paths])
  }

  return {
    targets(): HandoffTargets {
      const list = installed()
      const out: HandoffTargets = {}
      for (const t of [IMAGE_TOURNAMENT, IMAGE_GRID, COMFY_LAUNCHER]) {
        const f = find(t, list)
        if (f) out[t.key] = f.exe
      }
      return out
    },
    imageTournament: sendToTournament,
    async tournamentFolder(): Promise<TournamentFolder> {
      const path = tournamentDir()
      return { path, ...(await measure(path)) }
    },
    async openTournamentFolder(): Promise<void> {
      const path = tournamentDir()
      let problem: string
      try {
        await mkdir(path, { recursive: true })
        problem = await deps.openPath(path)
      } catch (e) {
        problem = errText(e)
      }
      if (problem) throw new Error(`Could not open the Tournament folder: ${problem}`)
    },
    imageGrid: sendToGrid,
    async openInComfy(item: LibraryItem, serverUrl: string): Promise<void> {
      await deps.openExternal(serverUrl)
      deps.showItemInFolder(item.file)
    }
  }
}
