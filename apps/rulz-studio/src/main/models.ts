// Model lists and recipe checks across the servers: what the Create page offers and checks.
import type { LoraEntry } from '@shared/loraFiles'
import type { RecipeCheck } from '@shared/types'
import type { ComfyClient, LoraCatalog, RecipeService, ServerHandle } from './contracts'
import { rootKeyOf } from './integrations/wslFiles'
import type { LocalLoras } from './localLoras'
import { isRentalServerId, type RentalService } from './rental/contract'

export interface ModelService {
  list(folder: string, serverId?: string): Promise<string[]>
  loras(serverId?: string): Promise<LoraEntry[]>
  check(recipeId: string, variantId: string, models: Record<string, string>): Promise<RecipeCheck[]>
  /** Forgets cached LoRA lists (after trigger words changed). */
  forgetLoras(): void
  /** Forgets every list and what the servers said about their nodes, so a file added just now is seen. */
  rescan(): void
}

export interface ModelServiceDeps {
  handles: () => ServerHandle[]
  recipes: RecipeService
  loras: LoraCatalog
  /** Ids of the servers that answered the last poll. */
  isOnline: (serverId: string) => boolean
  /** The rented card: which model files it can still get. */
  rental?: Pick<RentalService, 'canHave'>
  /** The LoRA files of this PC, which a rented card is sent when a job needs them. */
  localLoras?: LocalLoras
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

  /** Without a server named, one of the user's own: a rented card is only used when it is asked for. */
  const own = (): ServerHandle[] => online().filter((h) => h.config.source !== 'rental')

  function pick(serverId?: string): ServerHandle {
    const h = serverId ? online().find((x) => x.config.id === serverId) : own()[0]
    if (!h) throw new Error(serverId ? 'That server is not online.' : 'No ComfyUI server is online.')
    return h
  }

  // The key holds the address too: a profile whose port changed must not serve the old server's lists.
  const keyOf = (h: ServerHandle): string => `${h.config.id}@${h.config.url}`
  const listModels = (c: ComfyClient, key: string, folder: string): Promise<string[]> =>
    cached(`models|${key}|${folder}`, () => c.listModels(folder))

  const lorasOf = (h: ServerHandle): Promise<LoraEntry[]> => cached(`loras|${keyOf(h)}`, () => deps.loras.list(h))

  /** The LoRAs a rented card can be given: those of the servers here that run, then those of their folders that can be
   *  read while the server is off. Only files this PC really has (a server added by hand may be another computer). */
  async function lorasForRental(): Promise<LoraEntry[]> {
    const { localLoras } = deps
    const out = new Map<string, LoraEntry>()
    const seen = new Set<string>()
    const take = async (h: ServerHandle, list: () => Promise<LoraEntry[]>): Promise<void> => {
      const root = rootKeyOf(h.config)
      if (root && seen.has(root)) return // two servers of one ComfyUI list the same files
      let infos: LoraEntry[]
      try {
        infos = await list()
      } catch {
        return // it went away meanwhile: its folder is read below
      }
      if (root) seen.add(root)
      for (const l of infos) {
        if (out.has(l.file)) continue
        // a size is only known when the file was found here
        if (l.sizeBytes !== undefined || !localLoras || (await localLoras.path(l.file).catch(() => '')) !== null) out.set(l.file, l)
      }
    }
    for (const h of own()) await take(h, () => lorasOf(h))
    for (const h of (await localLoras?.folders()) ?? []) await take(h, () => deps.loras.list(h))
    return [...out.values()]
  }
  const rentalLoras = (): Promise<LoraEntry[]> => cached('loras|rental', lorasForRental)

  /** A check on the rented card: a model file it can still get is not missing. */
  function withManifest(c: RecipeCheck): RecipeCheck {
    const missingModels = c.missingModels.filter((m) => !deps.rental?.canHave(m))
    return { ...c, missingModels, ok: c.missingNodes.length === 0 && missingModels.length === 0 && c.badValues.length === 0 }
  }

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
      const result = deps.recipes.check(graph, objectInfo, modelLists, serverId)
      return h.config.source === 'rental' ? withManifest(result) : result
    } catch {
      return null // the server went away while asking: left out like an offline one
    }
  }

  return {
    forgetLoras() {
      for (const k of [...cache.keys()]) if (k.startsWith('loras|')) cache.delete(k)
    },
    rescan() {
      // A read that is still running keeps its own promise and is never written back, so it cannot pass as fresh.
      cache.clear()
      for (const h of deps.handles()) h.client.refresh()
    },
    list: async (folder, serverId) => {
      if (folder === 'loras' && isRentalServerId(serverId)) return (await rentalLoras()).map((l) => l.file)
      if (!serverId && own().length === 0) return [] // nothing to list yet; not an error
      const h = pick(serverId)
      return listModels(h.client, keyOf(h), folder)
    },
    loras: async (serverId) => {
      if (isRentalServerId(serverId)) return rentalLoras()
      if (!serverId && own().length === 0) return []
      return lorasOf(pick(serverId))
    },
    async check(recipeId, variantId, models) {
      const results = await Promise.all(online().map((h) => checkOne(h, recipeId, variantId, models)))
      return results.filter((r): r is RecipeCheck => r !== null)
    }
  }
}
