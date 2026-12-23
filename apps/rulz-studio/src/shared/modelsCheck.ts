// The Models check and the ComfyUI folder setting: what the window and the main process say to each other about them.
// Window only: nothing here goes to the phone.
import type { ServerConfig } from './types'

/** Answer of `servers.setComfyFolder`: the folder was saved, or it was not and `problem` says why in plain words. */
export interface ComfyFolderResult {
  saved: boolean
  problem?: string
  /** The server list as it is now. */
  servers: ServerConfig[]
}

/** A model file a recipe needs that a server does not have. */
export interface MissingModelFile {
  /** The ComfyUI models folder: 'diffusion_models', 'vae', ... */
  folder: string
  /** The file name as the recipe gives it, with a subfolder when it has one. */
  file: string
  /** Where to get it, when RulZ Render's file list knows the file; absent for a file it does not know. */
  download?: {
    repo: string
    /** The file's path inside the repo. */
    path: string
    revision: string
    /** The file's page on Hugging Face (a link the window may open). */
    url: string
    sizeBytes: number
    /** Hugging Face asks for a licence click before the download. */
    gated: boolean
  }
  /** Names of the recipes that need it, for the list. */
  recipes: string[]
}

/** One recipe (one variant of it) on one server. */
export interface RecipeReadiness {
  recipeId: string
  variantId: string
  /** The recipe's name, with the variant's when the recipe has more than one. */
  label: string
  ok: boolean
  missingNodes: string[]
  missingFiles: { folder: string; file: string }[]
  /** Settings the server does not accept, other than a missing file or node. */
  otherProblems: number
  /** Why it could not be checked at all. */
  problem?: string
}

export interface ServerModelsReport {
  serverId: string
  name: string
  online: boolean
  /** Why the server was not checked or the check stopped. */
  error?: string
  recipes: RecipeReadiness[]
  /** Every missing file once, whatever number of recipes need it. */
  missingFiles: MissingModelFile[]
  /** Size of the missing files RulZ Render knows a size for. */
  missingBytes: number
  /** How many missing files RulZ Render has no download for. */
  unknownFiles: number
  /** The models folder of a server with a Windows folder. */
  modelsFolder?: string
  /** That folder exists, so it can be opened. */
  canOpenFolder: boolean
}

export interface ModelsReport {
  checkedAt: number
  servers: ServerModelsReport[]
}

export interface ModelsCheckApi {
  /** Checks every recipe on every enabled server of the user's own (read-only requests to ComfyUI). */
  run(): Promise<ModelsReport>
  /** Opens the `models` folder of a server with a Windows folder in Explorer. */
  openFolder(serverId: string): Promise<void>
}

/** Whether an address leads to this PC (127.x, localhost or ::1): only a server there can have a ComfyUI folder here. */
export function isThisPcUrl(url: string): boolean {
  try {
    return /^(localhost|127(\.\d{1,3}){3}|\[::1\])$/i.test(new URL(url).hostname)
  } catch {
    return false
  }
}
