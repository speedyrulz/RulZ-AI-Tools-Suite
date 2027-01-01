// Where the app and its data folder are, and how it is started from here.
import { spawn } from 'node:child_process'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { Unreachable } from './errors'

type Env = Record<string, string | undefined>

/** Electron names the data folder after productName in package.json, installed or not. */
const NAME = 'RulZ Video Upscaler'

/** What Electron answers for userData. RULZ_UPSCALER_DATA names another one, for development. */
export function dataFolder(env: Env, platform: string = process.platform, home = homedir()): string {
  if (env.RULZ_UPSCALER_DATA) return resolve(env.RULZ_UPSCALER_DATA)
  if (platform === 'win32') return join(env.APPDATA || join(home, 'AppData', 'Roaming'), NAME)
  if (platform === 'darwin') return join(home, 'Library', 'Application Support', NAME)
  return join(env.XDG_CONFIG_HOME || join(home, '.config'), NAME)
}

export interface Program {
  file: string
  args: string[]
}

/** In development Electron gets the folder of the source. */
function fromSource(folder: string): Program {
  const electron = join(folder, 'node_modules', 'electron')
  let name = 'electron.exe'
  try {
    name = readFileSync(join(electron, 'path.txt'), 'utf8').trim()
  } catch {
    // not installed: the start says so
  }
  return { file: join(electron, 'dist', name), args: [folder] }
}

/** `here`: the folder of cli.js. `self`: the program that runs it, which is the app itself when it is installed. */
export function appProgram(env: Env, here: string, self: string): Program {
  if (env.RULZ_UPSCALER_APP) {
    const given = resolve(env.RULZ_UPSCALER_APP)
    return statSync(given, { throwIfNoEntry: false })?.isDirectory() ? fromSource(given) : { file: given, args: [] }
  }
  return /[\\/]app\.asar[\\/]/.test(here) ? { file: self, args: [] } : fromSource(resolve(here, '..', '..'))
}

/** The environment for the app. With ELECTRON_RUN_AS_NODE it would be a Node without a window, and without
 * ELECTRON_NO_ATTACH_CONSOLE it would write into this console. */
export function appEnvironment(env: Env): Env {
  // Windows does not care about the case of these names, a copied environment does.
  const kept = Object.entries(env).filter(([name]) => !/^ELECTRON_(RUN_AS_NODE|NO_ATTACH_CONSOLE)$/i.test(name))
  return { ...Object.fromEntries(kept), ELECTRON_NO_ATTACH_CONSOLE: '1' }
}

/** Starts the app on its own: it stays when this program and its console are gone. */
export async function startApp(program: Program, env: Env): Promise<void> {
  if (!existsSync(program.file)) throw new Unreachable(`The app was not found at ${program.file}. Install it again, or start it yourself first.`)
  const args = [...program.args, ...(env.RULZ_UPSCALER_DATA ? [`--user-data-dir=${dataFolder(env)}`] : []), '--minimized']
  await new Promise<void>((done, fail) => {
    // Its own folder as the current one, so that it does not hold the one the person works in.
    const child = spawn(program.file, args, { cwd: dirname(program.file), env: appEnvironment(env) as NodeJS.ProcessEnv, detached: true, stdio: 'ignore' })
    child.once('error', (e) => fail(new Unreachable(`The app could not be started: ${e.message}`)))
    child.once('spawn', () => {
      child.unref()
      done()
    })
  })
}
