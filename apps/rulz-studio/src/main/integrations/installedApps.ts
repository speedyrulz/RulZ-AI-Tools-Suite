// Finds another app of the suite. The suite launcher records every install in %APPDATA%\RulZ AI Tools Suite\installed.json
// (app id -> launchPath, launchArgs); a program the launcher only "found" is recorded there too. When that file has no
// entry, the catalog's own `detect` path (%LOCALAPPDATA%\Programs\<name>\<name>.exe) is tried.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

export interface SuiteApp {
  appId: string
  exeName: string
}

export interface InstalledProgram {
  exe: string
  args: string[]
}

export interface InstalledAppsDeps {
  /** %APPDATA% */
  appData: string
  /** %LOCALAPPDATA% (for the catalog's detect paths); omit to skip them. */
  localAppData?: string
  exists?: (path: string) => boolean
  readText?: (path: string) => string
}

type InstalledList = Record<string, { launchPath?: unknown; launchArgs?: unknown }>

/** The launcher's list; empty when it is missing or cannot be read. */
export function readInstalled(d: InstalledAppsDeps): InstalledList {
  const readText = d.readText ?? ((p: string) => readFileSync(p, 'utf8'))
  try {
    const data: unknown = JSON.parse(readText(join(d.appData, 'RulZ AI Tools Suite', 'installed.json')))
    return data && typeof data === 'object' && !Array.isArray(data) ? (data as InstalledList) : {}
  } catch {
    return {}
  }
}

export function findInstalled(d: InstalledAppsDeps, app: SuiteApp, list = readInstalled(d)): InstalledProgram | undefined {
  const exists = d.exists ?? existsSync
  const entry = list[app.appId]
  if (entry && typeof entry.launchPath === 'string' && exists(entry.launchPath)) {
    const args = Array.isArray(entry.launchArgs) ? entry.launchArgs.filter((a): a is string => typeof a === 'string') : []
    return { exe: entry.launchPath, args }
  }
  if (d.localAppData) {
    const exe = join(d.localAppData, 'Programs', app.exeName, `${app.exeName}.exe`)
    if (exists(exe)) return { exe, args: [] }
  }
  return undefined
}
