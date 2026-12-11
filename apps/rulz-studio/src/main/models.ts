// Model lists and recipe checks across the servers: what the Create page offers and checks.
import type { LoraInfo, RecipeCheck } from '@shared/types'
import type { ComfyClient, LoraCatalog, RecipeService, ServerHandle } from './contracts'

export interface ModelService {
  list(folder: string, serverId?: string): Promise<string[]>
  loras(serverId?: string): Promise<LoraInfo[]>
  check(recipeId: string, variantId: string, models: Record<string, string>): Promise<RecipeCheck[]>
  /** Forgets cached LoRA lists (after trigger words changed). */
  forgetLoras(): void
}

export interface ModelServiceDeps {
  handles: () => ServerHandle[]
  recipes: RecipeService
  loras: LoraCatalog
  /** Ids of the servers that answered the last poll. */
  isOnline: (serverId: string) => boolean
  now?: () => number
  ttlMs?: number
}

export function createModelService(deps: ModelServiceDeps): ModelService {
  const now = deps.now ?? Date.now
  const ttl = deps.ttlMs ?? 30_000
  const cache = new Map<string, { at: number; value: Promise<unknown> }>()

  /** One cached call per key for `ttl` ms; a failure is not kept. */
  function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
    const hit = cache.get(key)
    if (hit && now() - hit.at < ttl) return hit.value as Promise<T>
    const value = load()
    cache.set(key, { at: now(), value })
    value.catch(() => {
      if (cache.get(key)?.value === value) cache.delete(key)
    })
    return value
  }

  function online(): ServerHandle[] {
    return deps.handles().filter((h) => deps.isOnline(h.config.id))
  }

  function pick(serverId?: string): ServerHandle {
    const hs = online()
    const h = serverId ? hs.find((x) => x.config.id === serverId) : hs[0]
    if (!h) throw new Error(serverId ? 'That server is not online.' : 'No ComfyUI server is online.')
    return h
  }

  // The key holds the address too: a profile whose port changed must not serve the old server's lists.
  const keyOf = (h: ServerHandle): string => `${h.config.id}@${h.config.url}`
  const listModels = (c: ComfyClient, key: string, folder: string): Promise<string[]> =>
    cached(`models|${key}|${folder}`, () => c.listModels(folder))

  async function checkOne(h: ServerHandle, recipeId: string, variantId: string, models: Record<string, string>): Promise<RecipeCheck | null> {
    const recipe = deps.recipes.get(recipeId)
    if (!recipe) throw new Error(`Unknown recipe "${recipeId}".`)
    const serverId = h.config.id
    try {
      const objectInfo = await h.client.objectInfo()
      const folders = [...new Set(recipe.modelSlots.map((s) => s.folder))]
      const modelLists: Record<string, string[]> = {}
      for (const f of folders) modelLists[f] = await listModels(h.client, keyOf(h), f)
      let graph
      try {
        graph = deps.recipes.build(
          { recipeId, recipeVersion: recipe.version, variantId, values: {}, models, loras: [] },
          'probe',
          () => undefined
        ).graph
      } catch (e) {
        const reason = e instanceof Error ? e.message : String(e)
        return { serverId, ok: false, missingNodes: [], missingModels: [], badValues: [{ node: '', input: '', value: null, reason }] }
      }
      return deps.recipes.check(graph, objectInfo, modelLists, serverId)
    } catch {
      return null // the server went away while asking: left out like an offline one
    }
  }

  return {
    forgetLoras() {
      for (const k of [...cache.keys()]) if (k.startsWith('loras|')) cache.delete(k)
    },
    list: async (folder, serverId) => {
      if (!serverId && online().length === 0) return [] // nothing to list yet; not an error
      const h = pick(serverId)
      return listModels(h.client, keyOf(h), folder)
    },
    loras: async (serverId) => {
      if (!serverId && online().length === 0) return []
      const h = pick(serverId)
      return cached(`loras|${keyOf(h)}`, () => deps.loras.list(h))
    },
    async check(recipeId, variantId, models) {
      const results = await Promise.all(online().map((h) => checkOne(h, recipeId, variantId, models)))
      return results.filter((r): r is RecipeCheck => r !== null)
    }
  }
}
