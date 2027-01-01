// Finds the installed RulZ Video Upscaler, as the hand-off finds the other apps. Only an app that is not packaged may be
// pointed elsewhere, for development: STUDIO_UPSCALER_APP is a program or the source folder of the upscaler, and
// STUDIO_UPSCALER_DATA its data folder.
import { existsSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { findInstalled } from '../integrations/installedApps'

const NAME = 'RulZ Video Upscaler'

export const NOT_INSTALLED = 'RulZ Video Upscaler is not installed. Install it from the RulZ AI Tools Suite launcher to upscale clips.'
export const TOO_OLD = 'The installed RulZ Video Upscaler is too old for this. Update it to version 0.5.0 or newer from the RulZ AI Tools Suite launcher.'

export interface Upscaler {
  file: string
  args: string[]
  /** Where it keeps command-line.json. */
  dataDir: string
}

export type UpscalerLookup = { ok: true; upscaler: Upscaler } | { ok: false; reason: string }

export interface FindUpscalerDeps {
  /** %APPDATA% */
  appData: string
  /** %LOCALAPPDATA% */
  localAppData?: string
  env: NodeJS.ProcessEnv
  packaged: boolean
}

/** In development Electron gets the folder of the source. */
function fromSource(folder: string): { file: string; args: string[] } {
  const electron = join(folder, 'node_modules', 'electron')
  let name = 'electron.exe'
  try {
    name = readFileSync(join(electron, 'path.txt'), 'utf8').trim()
  } catch {
    // not installed there: the program is then missing
  }
  return { file: join(electron, 'dist', name), args: [folder] }
}

export function findUpscaler(d: FindUpscalerDeps): UpscalerLookup {
  const given = d.packaged ? undefined : d.env.STUDIO_UPSCALER_APP
  const otherData = d.packaged ? undefined : d.env.STUDIO_UPSCALER_DATA
  const dataDir = otherData ? resolve(otherData) : join(d.appData, NAME)
  const more = otherData ? [`--user-data-dir=${dataDir}`] : []
  if (given) {
    const path = resolve(given)
    const program = statSync(path, { throwIfNoEntry: false })?.isDirectory() ? fromSource(path) : { file: path, args: [] }
    if (!existsSync(program.file)) return { ok: false, reason: NOT_INSTALLED }
    return { ok: true, upscaler: { file: program.file, args: [...program.args, ...more], dataDir } }
  }
  const found = findInstalled(d, { appId: 'rulz-video-upscaler', exeName: NAME })
  if (!found) return { ok: false, reason: NOT_INSTALLED }
  // the command line came together with the pipe this app talks to
  if (!existsSync(join(dirname(found.exe), 'rulz-upscale.cmd'))) return { ok: false, reason: TOO_OLD }
  return { ok: true, upscaler: { file: found.exe, args: [...found.args, ...more], dataDir } }
}
