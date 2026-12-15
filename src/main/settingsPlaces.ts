import { execFile } from 'node:child_process'
import { join } from 'node:path'
import type { AppView } from '@shared/types'
import { realRegistry, type RegistryPort } from './settingsStores'

/** Where Back up and restore settings looks, for this run of the launcher. */
export interface SettingsPlaces {
  env: Readonly<Record<string, string | undefined>>
  home: string
  appData: string
  localAppData: string
  /** Where the undo record is kept. */
  userData: string
  registry: RegistryPort | null
  views: (views: AppView[]) => AppView[]
}

/**
 * The apps' real settings belong to the installed launcher on its own profile. Any other run (dev, a test's --user-data-dir)
 * gets a folder of its own for every place, the app folders included, and no registry.
 */
export function settingsPlaces(o: {
  real: boolean
  env: Readonly<Record<string, string | undefined>>
  home: string
  appData: string
  userData: string
  temp: string
}): SettingsPlaces {
  if (o.real) {
    const reg = join(o.env.SystemRoot || 'C:\\Windows', 'System32', 'reg.exe')
    const run = (args: string[]): Promise<{ code: number | null }> =>
      new Promise((done) => {
        execFile(reg, args, { windowsHide: true, timeout: 10_000 }, (e) => done({ code: e ? (typeof e.code === 'number' ? e.code : null) : 0 }))
      })
    return {
      env: o.env,
      home: o.home,
      appData: o.appData,
      localAppData: o.env.LOCALAPPDATA || join(o.home, 'AppData', 'Local'),
      userData: o.userData,
      registry: realRegistry(run, o.temp),
      views: (views) => views
    }
  }
  const demo = join(o.userData, 'demo-settings')
  return {
    env: {},
    home: join(demo, 'home'),
    appData: join(demo, 'roaming'),
    localAppData: join(demo, 'local'),
    userData: demo,
    registry: null,
    views: (views) => views.map((v) => (v.installed ? { ...v, installed: { ...v.installed, dir: join(demo, 'apps', v.app.id) } } : v))
  }
}
