// The Models check: for each of the user's own servers that answers, which recipes are ready and which model files are
// missing, with where to get them when RulZ Render's file list (rentals/manifest.json) knows the file. Read-only: it asks
// each ComfyUI for its node list and model lists and changes nothing, on the server or on disk.
import { join } from 'node:path'
import type { MissingModelFile, ModelsCheckApi, ModelsReport, RecipeReadiness, ServerModelsReport } from '@shared/modelsCheck'
import type { Recipe, RecipeCheck } from '@shared/types'
import { isDirectory } from './comfyFolder'
import type { RecipeService, ServerHandle } from './contracts'
import type { Manifest, ManifestFile } from './rental/manifest'

export interface ModelsCheckDeps {
  /** The enabled servers. */
  handles: () => ServerHandle[]
  recipes: RecipeService
  /** Ids of the servers that answered the last poll. */
  isOnline: (serverId: string) => boolean
  /** RulZ Render's list of downloadable files; undefined when it cannot be read (every missing file is then "not known"). */
  manifest?: () => Manifest | undefined
  /** Replaceable for tests: whether a path is a folder. */
  isDirectory?: (path: string) => Promise<boolean>
  /** Opens a folder in Explorer (Electron's shell.openPath): '' when it worked, else the reason. */
  openPath?: (path: string) => Promise<string>
  now?: () => number
}

/** The page of a file on Hugging Face at its pinned revision. */
export function filePageUrl(f: Pick<ManifestFile, 'repo' | 'revision' | 'path'>): string {
  return `https://huggingface.co/${f.repo}/blob/${f.revision}/${f.path.split('/').map(encodeURIComponent).join('/')}`
}

const keyOf = (folder: string, file: string): string => `${folder}/${file}`

/**
 * One server's report from the checks of its recipes: the recipe rows, every missing file once (with its download when
 * the manifest has it), and the size of those that have one. Pure: no requests, no disk.
 */
export function reportFor(
  rows: { recipe: Pick<Recipe, 'id' | 'label'>; variantId: string; variantLabel: string; variants: number; check?: RecipeCheck; problem?: string }[],
  manifest: Manifest | undefined
): Pick<ServerModelsReport, 'recipes' | 'missingFiles' | 'missingBytes' | 'unknownFiles'> {
  const known = new Map((manifest?.files ?? []).map((f) => [keyOf(f.folder, f.name), f]))
  const missing = new Map<string, MissingModelFile>()
  const recipes: RecipeReadiness[] = []
  for (const row of rows) {
    const label = row.variants > 1 ? `${row.recipe.label} (${row.variantLabel})` : row.recipe.label
    const c = row.check
    if (!c) {
      recipes.push({ recipeId: row.recipe.id, variantId: row.variantId, label, ok: false, missingNodes: [], missingFiles: [], otherProblems: 0, problem: row.problem })
      continue
    }
    recipes.push({
      recipeId: row.recipe.id,
      variantId: row.variantId,
      label,
      ok: c.ok,
      missingNodes: [...c.missingNodes],
      missingFiles: c.missingModels.map((m) => ({ folder: m.folder, file: m.file })),
      otherProblems: c.badValues.length
    })
    for (const m of c.missingModels) {
      const k = keyOf(m.folder, m.file)
      let entry = missing.get(k)
      if (!entry) {
        const f = known.get(k)
        entry = { folder: m.folder, file: m.file, recipes: [] }
        if (f) entry.download = { repo: f.repo, path: f.path, revision: f.revision, url: filePageUrl(f), sizeBytes: f.size, gated: f.gated }
        missing.set(k, entry)
      }
      if (!entry.recipes.includes(label)) entry.recipes.push(label)
    }
  }
  const missingFiles = [...missing.values()].sort((a, b) => keyOf(a.folder, a.file).localeCompare(keyOf(b.folder, b.file)))
  return {
    recipes,
    missingFiles,
    missingBytes: missingFiles.reduce((n, f) => n + (f.download?.sizeBytes ?? 0), 0),
    unknownFiles: missingFiles.filter((f) => !f.download).length
  }
}

export function createModelsCheck(deps: ModelsCheckDeps): ModelsCheckApi {
  const now = deps.now ?? Date.now
  const isDir = deps.isDirectory ?? isDirectory

  /** The `models` folder of a server with a Windows folder, and whether it can be opened. */
  async function folderOf(h: ServerHandle): Promise<{ modelsFolder?: string; canOpenFolder: boolean }> {
    const root = h.config.comfyRoot
    if (!root) return { canOpenFolder: false }
    const modelsFolder = join(root, 'models')
    return { modelsFolder, canOpenFolder: await isDir(modelsFolder) }
  }

  async function checkServer(h: ServerHandle, manifest: Manifest | undefined): Promise<ServerModelsReport> {
    const base = { serverId: h.config.id, name: h.config.name, ...(await folderOf(h)) }
    if (!deps.isOnline(h.config.id)) {
      return { ...base, online: false, error: 'This server is not answering, so it was not checked.', recipes: [], missingFiles: [], missingBytes: 0, unknownFiles: 0 }
    }
    try {
      h.client.refresh()
      const objectInfo = await h.client.objectInfo()
      const lists = new Map<string, Promise<string[]>>()
      const listOf = (folder: string): Promise<string[]> => {
        let p = lists.get(folder)
        if (!p) {
          p = h.client.listModels(folder)
          lists.set(folder, p)
        }
        return p
      }
      const rows: Parameters<typeof reportFor>[0] = []
      for (const recipe of deps.recipes.list()) {
        const modelLists: Record<string, string[]> = {}
        for (const folder of new Set(recipe.modelSlots.map((s) => s.folder))) modelLists[folder] = await listOf(folder)
        for (const v of recipe.variants) {
          const row = { recipe, variantId: v.id, variantLabel: v.label, variants: recipe.variants.length }
          try {
            const graph = deps.recipes.build(
              { recipeId: recipe.id, recipeVersion: recipe.version, variantId: v.id, values: {}, models: v.models, loras: [] },
              'probe',
              () => undefined
            ).graph
            rows.push({ ...row, check: deps.recipes.check(graph, objectInfo, modelLists, h.config.id) })
          } catch (e) {
            rows.push({ ...row, problem: e instanceof Error ? e.message : String(e) })
          }
        }
      }
      return { ...base, online: true, ...reportFor(rows, manifest) }
    } catch {
      // the server went away while it was asked
      return { ...base, online: false, error: 'This server stopped answering, so it was not checked.', recipes: [], missingFiles: [], missingBytes: 0, unknownFiles: 0 }
    }
  }

  return {
    async run(): Promise<ModelsReport> {
      let manifest: Manifest | undefined
      try {
        manifest = deps.manifest?.()
      } catch {
        manifest = undefined
      }
      // a rented card has its own handling (the Rental page): only the user's own servers are listed here
      const own = deps.handles().filter((h) => h.config.source !== 'rental')
      const servers = await Promise.all(own.map((h) => checkServer(h, manifest)))
      return { checkedAt: now(), servers }
    },
    async openFolder(serverId: string): Promise<void> {
      const h = deps.handles().find((x) => x.config.id === serverId)
      if (!h || h.config.source === 'rental') throw new Error('That server is not in the list.')
      const { modelsFolder, canOpenFolder } = await folderOf(h)
      if (!modelsFolder) throw new Error('RulZ Render does not know the ComfyUI folder of this server. Set it in Settings, under Servers.')
      if (!canOpenFolder) throw new Error('The models folder is not there (the drive may be missing).')
      const open = deps.openPath
      if (!open) throw new Error('Opening folders is not available.')
      const problem = await open(modelsFolder)
      if (problem) throw new Error(`The folder could not be opened: ${problem}`)
    }
  }
}
