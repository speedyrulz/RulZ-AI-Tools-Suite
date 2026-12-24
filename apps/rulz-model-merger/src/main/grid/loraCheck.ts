// Before a sweep on the app's own server: do its LoRAs fit model A, by the Merge page's rules? Only the file headers are
// read, from the folders of the server that runs.
import { stat } from 'node:fs/promises'
import { win32 } from 'node:path'
import { loraRules, type MergeRecipe } from '@shared/merge'
import { describeLoraFile } from '../merge/inspect'
import { subfolderOf, type ModelKind } from '../merge/modelFiles'
import { readSafetensorsHeader, type SafetensorsHeader } from '../models/safetensors'
import { relativeNameParts } from '../win/paths'
import type { OwnFolders } from './inputs'

/** How a note starts that says the check was not possible. */
export const LORAS_UNCHECKED = 'The app could not check whether the LoRAs fit'

/** How a note of this check reads. It is known by its words only: a saved sweep keeps its notes as plain sentences. */
const CHECK_NOTE =
  /^The app could not check whether the LoRAs fit|, so it was not checked\.$| only changes the text encoder \(\d+ layers\)\.$| layer names, so the app cannot check it before the sweep\.| fits only \d+% of model A's layers; the rest is skipped\.$| also changes the text encoder \(\d+ layers\); a diffusion-model file has none/
export const isLoraCheckNote = (note: string): boolean => CHECK_NOTE.test(note)

/** `problems` refuse the sweep. `notes` are kept on it: also everything that could not be checked, which never refuses it. */
export async function checkSweepLoras(recipe: MergeRecipe, folders: OwnFolders): Promise<{ problems: string[]; notes: string[] }> {
  const path = folders.path ?? win32
  const found = await stat(folders.models).then(
    (st) => st.isDirectory(),
    () => false
  )
  if (!found) return { problems: [], notes: [`The app could not check whether the LoRAs fit: the models folder "${folders.models}" was not found.`] }
  const header = async (kind: ModelKind, name: string): Promise<SafetensorsHeader> =>
    readSafetensorsHeader(path.join(folders.models, subfolderOf(kind), ...relativeNameParts(name)))

  const notes: string[] = []
  let aHeader: SafetensorsHeader | null = null
  try {
    aHeader = await header(recipe.kind, recipe.a)
  } catch (e) {
    notes.push(`The app could not check whether the LoRAs fit model A, because model A could not be read (${(e as Error).message}).`)
  }
  const infos = await Promise.all(
    recipe.loras.map(async (l) => {
      try {
        return describeLoraFile(l.name, await header('lora', l.name), aHeader, null)
      } catch (e) {
        return describeLoraFile(l.name, null, null, (e as Error).message)
      }
    })
  )
  const { problems, warnings } = loraRules(infos, recipe.kind, 'sweep')
  // The same LoRA twice says the same twice.
  return { problems: [...new Set(problems)], notes: [...new Set([...notes, ...warnings])] }
}
