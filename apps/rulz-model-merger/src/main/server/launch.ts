// How the app's own ComfyUI is started on Windows (pure: no files are touched here). Flags checked against ComfyUI
// 0.49.0 (comfy/cli_args.py, folder_paths.py, utils/extra_config.py, main.py).
import { win32 } from 'node:path'
import type { OwnServerSettings } from '@shared/types'
import { modelsPath } from '../merge/modelFiles'
import { pythonEnv } from '../win/env'
import { expandHome } from '../win/paths'

/** The port of the user's own ComfyUI. The app never starts a server on it, never stops one there. */
export const USER_COMFY_PORT = 8188

/** The yaml file the app writes into its base folder (never ComfyUI's own extra_model_paths.yaml). */
export const EXTRA_PATHS_FILE = 'rulz_extra_model_paths.yaml'

export interface ServerLaunch {
  /** The interpreter (absolute). */
  python: string
  /** Arguments after the interpreter, main.py first. */
  args: string[]
  env: NodeJS.ProcessEnv
  /** The ComfyUI folder (absolute). */
  cwd: string
  /** The absolute base folder (passed as --base-directory). */
  baseDir: string
  /** Content of <base>\rulz_extra_model_paths.yaml, or null when custom nodes are not loaded. */
  extraPathsYaml: string | null
}

/** The ComfyUI folder, resolved (`~` is the home folder). */
export function comfyDirOf(s: Pick<OwnServerSettings, 'comfyDir'>): string {
  return win32.resolve(expandHome(s.comfyDir.trim()))
}

/** The Python: an absolute path as it is, otherwise relative to the ComfyUI folder. */
export function pythonOf(s: Pick<OwnServerSettings, 'comfyDir' | 'python'>): string {
  const p = expandHome(s.python.trim())
  return win32.isAbsolute(p) ? win32.resolve(p) : win32.resolve(comfyDirOf(s), p)
}

/** The base folder, resolved. */
export function baseDirOf(s: Pick<OwnServerSettings, 'baseDir'>): string {
  return win32.resolve(expandHome(s.baseDir.trim()))
}

/** A yaml single-quoted scalar: backslashes stay as they are, a ' is doubled. */
export function yamlQuote(s: string): string {
  return `'${s.replace(/'/g, "''")}'`
}

/** The extra model paths file that adds the ComfyUI folder's own custom_nodes (--base-directory moves that folder too). */
export function extraPathsYaml(comfyDir: string): string {
  return ['rulz_custom_nodes:', `  base_path: ${yamlQuote(comfyDir)}`, '  custom_nodes: custom_nodes', ''].join('\n')
}

/**
 * Everything needed to start the own server on `port`. `inputDirectory` (absolute) is set by the app for the second server
 * only: it reads the input images of the first one.
 */
export function buildServerArgs(s: OwnServerSettings, port: number, inputDirectory: string | null = null): ServerLaunch {
  const cwd = comfyDirOf(s)
  const baseDir = baseDirOf(s)
  const args = [
    win32.join(cwd, 'main.py'),
    '--base-directory',
    baseDir,
    '--port',
    String(Math.trunc(port)),
    '--listen',
    '127.0.0.1',
    '--disable-auto-launch'
  ]
  if (s.device.kind === 'gpu') args.push('--cuda-device', String(Math.trunc(s.device.index)))
  else args.push('--cpu')
  args.push('--models-directory', modelsPath(s))
  if (inputDirectory) args.push('--input-directory', inputDirectory)
  const yaml = s.loadCustomNodes ? extraPathsYaml(cwd) : null
  if (yaml) args.push('--extra-model-paths-config', win32.join(baseDir, EXTRA_PATHS_FILE))
  for (const a of s.extraArgs.split(/\s+/).filter(Boolean)) args.push(a)
  // CPU: no card is visible at all, so nothing can load onto a GPU. GPU: ComfyUI sets CUDA_VISIBLE_DEVICES itself from
  // --cuda-device; an inherited value is removed so it cannot hide the chosen card.
  const env = pythonEnv({ CUDA_VISIBLE_DEVICES: s.device.kind === 'gpu' ? undefined : '-1' })
  return { python: pythonOf(s), args, env, cwd, baseDir, extraPathsYaml: yaml }
}
