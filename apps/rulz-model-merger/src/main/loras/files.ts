// Windows helpers for LoRA merges: list the LoRA files of the models folder and make a staging folder.
import { promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import { expandHome } from '../win/paths'
import { walkFiles } from '../win/walk'

// eslint-disable-next-line no-control-regex
const CONTROL = /[\u0000-\u001f\u007f]/

/** The ending ComfyUI lists a LoRA by (it compares in lower case, and Windows names do not care about case). */
const LORA_EXT = '.safetensors'

/**
 * Lists `<models>\loras\**.safetensors` (junctions and links followed, a link back up skipped); names are relative to
 * the loras folder with "/" separators, sorted. Names with a control character, or an empty or "." / ".." part, are
 * skipped. A missing loras folder gives [].
 */
export async function listLoras(modelsAbs: string): Promise<string[]> {
  const dir = win32.join(modelsAbs, 'loras')
  const files = await walkFiles(dir, { include: (_rel, name) => name.toLowerCase().endsWith(LORA_EXT) && name.length > LORA_EXT.length })
  const out = new Set<string>()
  for (const f of files) {
    const name = f.rel.split('\\').join('/')
    if (CONTROL.test(name)) continue
    if (name.split('/').some((p) => p === '' || p === '.' || p === '..')) continue
    out.add(name)
  }
  return [...out].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0))
}

/** Makes `<baseDir>\lora-merge` (a leading `~` is the home folder) and returns its real path. */
export async function resolveStagingDir(baseDir: string): Promise<string> {
  const dir = win32.join(expandHome(baseDir.trim()), 'lora-merge')
  try {
    await fs.mkdir(dir, { recursive: true })
    return await fs.realpath(dir)
  } catch (e) {
    throw new Error(`Could not create the staging folder ${dir}: ${(e as Error).message}`)
  }
}
