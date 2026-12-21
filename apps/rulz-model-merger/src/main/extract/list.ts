// The model files of a kind that Extract a LoRA and Compare models can choose from.
import type { MergeSourceKind } from '@shared/merge'
import { subfolderOf } from '../merge/modelFiles'
import { win32 } from 'node:path'
import { walkFiles } from '../win/walk'

const EXT = '.safetensors'
// eslint-disable-next-line no-control-regex
const CONTROL = /[\u0000-\u001f\u007f]/

/**
 * `<models>\<checkpoints|diffusion_models>\**.safetensors` (junctions and links followed, a link back up skipped), as
 * names relative to that folder with "/" separators, sorted. Names with a control character, or an empty or "." / ".."
 * part, are skipped. A missing folder gives [].
 */
export async function listModelNames(modelsAbs: string, kind: MergeSourceKind): Promise<string[]> {
  const dir = win32.join(modelsAbs, subfolderOf(kind))
  const files = await walkFiles(dir, { include: (_rel, name) => name.toLowerCase().endsWith(EXT) && name.length > EXT.length })
  const out = new Set<string>()
  for (const f of files) {
    const name = f.rel.split('\\').join('/')
    if (CONTROL.test(name)) continue
    if (name.split('/').some((p) => p === '' || p === '.' || p === '..')) continue
    out.add(name)
  }
  return [...out].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0))
}
