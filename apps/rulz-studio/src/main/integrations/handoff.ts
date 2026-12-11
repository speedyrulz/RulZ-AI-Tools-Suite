// Hand-off to other apps of the suite: RulZ Image Tournament, RulZ Image Grid, RulZ ComfyUI Launcher.
// The suite launcher records every install in %APPDATA%\RulZ AI Tools Suite\installed.json (app id -> launchPath,
// launchArgs); a program the launcher only "found" is recorded there too. When that file has no entry, the catalog's
// own `detect` path (%LOCALAPPDATA%\Programs\<name>\<name>.exe) is tried. Both take picture paths as arguments.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { HandoffTargets, LibraryItem } from '@shared/types'
import { isVideoFile } from '@shared/video'
import type { Handoff, Library } from '../contracts'

export interface SpawnedChild {
  unref(): void
  once?(event: 'spawn' | 'error', cb: (err?: Error) => void): unknown
}

export interface HandoffDeps {
  library: Pick<Library, 'filePath'>
  /** Not used by Studio's own hand-offs; kept for the contract. */
  openPath?: (path: string) => Promise<string> | string | void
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

  async function open(t: Target, ids: string[]): Promise<void> {
    const found = find(t)
    if (!found) throw new Error(`${t.name} is not installed. Install it from the RulZ AI Tools launcher.`)
    const all = ids.map((id) => deps.library.filePath(id)).filter((p): p is string => !!p)
    // M4: both programs open pictures only
    if (all.some((p) => isVideoFile(p))) throw new Error(`Videos cannot be sent to ${t.name}. Pick pictures only.`)
    const paths = all.filter((p) => exists(p))
    if (paths.length === 0) throw new Error('None of the pictures could be found on disk.')
    if (paths.reduce((n, p) => n + p.length + 3, 0) > MAX_COMMAND_CHARS) {
      throw new Error('Too many pictures to hand over at once. Pick fewer.')
    }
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
    imageTournament: (ids) => open(IMAGE_TOURNAMENT, ids),
    imageGrid: (ids) => open(IMAGE_GRID, ids),
    async openInComfy(item: LibraryItem, serverUrl: string): Promise<void> {
      await deps.openExternal(serverUrl)
      deps.showItemInFolder(item.file)
    }
  }
}
