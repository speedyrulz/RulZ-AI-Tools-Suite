// Which folders the person may pick, and what is wrong with the others.
import { randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { basename, join } from 'node:path'
import { UserError } from './errors'
import { isAtOrInside } from './files'
import { isInstallFolder } from './wangp/pins'

/** Not the name of the app: its setup would install into a folder of that name, and an update empties the app's folder. */
export const FOLDER_NAME = 'RulZ Video Upscaler Engine'
/** Longer paths would push files of PyTorch over the 260 characters Windows allows by default. */
export const MAX_ENGINE_PATH = 99

/** Makes the folder when it is missing and proves that files can be written there. Throws a sentence. */
export async function mustBeWritable(folder: string, what: string): Promise<void> {
  const probe = join(folder, `.rulz-${randomBytes(4).toString('hex')}.tmp`)
  try {
    await fs.mkdir(folder, { recursive: true })
    await fs.writeFile(probe, '')
  } catch {
    throw new UserError(`The app cannot write to ${folder}. Choose another folder for ${what}.`, 'app')
  }
  await fs.rm(probe, { force: true }).catch(() => undefined)
}

/** The folder a drive or a filled folder leads to: the engine never mixes its files with others. A finished engine comes first, in
 * the folder or one step inside it. A folder that an install was begun in is the engine's own, so the next try finds what was
 * downloaded. */
export async function engineFolderIn(picked: string): Promise<string> {
  if (basename(picked).toLowerCase() === FOLDER_NAME.toLowerCase()) return picked
  const names: string[] = await fs.readdir(picked).catch(() => [])
  if (names.length === 0 || names.includes('state.json')) return picked
  const inside = join(picked, FOLDER_NAME)
  const finished = (await fs.readdir(inside).catch(() => [] as string[])).includes('state.json')
  return !finished && names.some(isInstallFolder) ? picked : inside
}

export interface EngineFolderRules {
  /** The folder the app itself is installed in; an update empties it. null in development. */
  installDir: string | null
  platform?: string
  /** The real place of a path: a mapped network drive answers with its server. */
  realPath?: (path: string) => Promise<string>
}

/** Throws a sentence when the engine cannot live there. */
export async function checkEngineFolder(folder: string, rules: EngineFolderRules): Promise<void> {
  const real = rules.realPath ?? ((p: string) => fs.realpath(p))
  if (folder.length > MAX_ENGINE_PATH)
    throw new UserError(`The path ${folder} is ${folder.length} characters long. Windows limits long paths, so choose a folder with fewer than ${MAX_ENGINE_PATH + 1}, such as D:\\${FOLDER_NAME}.`)
  if (rules.installDir && isAtOrInside(folder, rules.installDir)) throw new UserError("This folder belongs to the app's own program files, and an update empties it. Choose a folder outside it.")
  if (folder.startsWith('\\\\')) throw new UserError('This folder is on a network drive, which is too slow for the engine. Choose a folder on a drive of this PC.')
  await mustBeWritable(folder, 'the engine')
  if ((rules.platform ?? process.platform) === 'win32' && (await real(folder).catch(() => folder)).startsWith('\\\\'))
    throw new UserError('This folder is on a network drive, which is too slow for the engine. Choose a folder on a drive of this PC.')
}
