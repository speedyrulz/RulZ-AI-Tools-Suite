// The environment of the engine's processes: nothing of another Python on the PC may lead them astray.

import { join } from 'node:path'

const FOREIGN = /^(PYTHON|PIP_|UV_|CONDA|_CE_|VIRTUAL_ENV|__PYVENV)/i

export type Env = Record<string, string | undefined>

/** `base` without the settings of other Pythons and with `vars`. Names are matched as Windows does, without regard to case. */
export function pythonEnv(vars: Record<string, string>, base: Env = process.env): Record<string, string> {
  const out: Record<string, string> = {}
  const ours = new Set(Object.keys(vars).map((k) => k.toLowerCase()))
  for (const [key, value] of Object.entries(base)) {
    if (value !== undefined && !FOREIGN.test(key) && !ours.has(key.toLowerCase())) out[key] = value
  }
  return { ...out, PYTHONNOUSERSITE: '1', ...vars }
}

/** Where WanGP's download program keeps its own files and sign-in: in `folder`, not in the Hugging Face folder of the person. */
export const hubEnv = (folder: string): Record<string, string> => ({ HF_HOME: folder, HF_HUB_CACHE: join(folder, 'hub'), HF_XET_CACHE: join(folder, 'xet') })

/** Puts folders first on the PATH, whatever Windows calls it. */
export function withPath(env: Record<string, string>, folders: readonly string[], separator = process.platform === 'win32' ? ';' : ':'): Record<string, string> {
  if (folders.length === 0) return env
  const key = Object.keys(env).find((k) => k.toLowerCase() === 'path') ?? 'PATH'
  return { ...env, [key]: [...folders, ...(env[key] ? [env[key]] : [])].join(separator) }
}
