// The app's own GPU numbering. nvidia-smi can list the same cards in another order after a reboot, while load settings,
// benchmarks and the API name a GPU by its index. The cards are remembered by uuid, so GPU0 stays the same physical card,
// and llama.cpp gets them in that order through CUDA_VISIBLE_DEVICES. Pure functions; gpuOrderStore.ts keeps the list.
import type { BenchmarkRun } from '@shared/benchmark'
import type { GpuStat } from '@shared/types'

/** A row of nvidia-smi. The uuid stays inside the engine code: it is not part of what the window and the API get. */
export interface GpuRow extends GpuStat {
  uuid?: string
}

/** A card the app has numbered; its place in the list decides its number. The name is only there for a person reading the file. */
export interface RememberedGpu {
  uuid: string
  name: string
}

export interface OrderedGpus {
  gpus: GpuStat[]
  /** The list to remember from now on: the very same array when nothing changed. */
  remembered: RememberedGpu[] | null
  /** CUDA_VISIBLE_DEVICES for llama.cpp, or null when nvidia-smi's order is the app's order. Goes with `gpus`: use both or neither. */
  visibleDevices: string | null
}

const GPU_UUID = /^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i

const toStat = ({ uuid: _uuid, ...stat }: GpuRow): GpuStat => stat

/** The rows numbered as nvidia-smi numbers them. */
export const asListed = (rows: readonly GpuRow[]): GpuStat[] => rows.map(toStat)

/** Whether the app may number the cards itself: two or more, each with its own uuid, and no CUDA_VISIBLE_DEVICES set by the user. */
export function canOrder(rows: readonly GpuRow[], env: NodeJS.ProcessEnv): boolean {
  if (rows.length < 2 || Object.keys(env).some((k) => k.toUpperCase() === 'CUDA_VISIBLE_DEVICES')) return false
  return rows.every((r) => GPU_UUID.test(r.uuid ?? '')) && new Set(rows.map((r) => r.uuid)).size === rows.length
}

/**
 * Numbers the rows: remembered cards first, in their remembered order, then new ones as nvidia-smi lists them. A remembered
 * card that is not there keeps its place in the list, so it gets its number back when it returns.
 */
export function orderGpus(rows: readonly GpuRow[], remembered: RememberedGpu[] | null, env: NodeJS.ProcessEnv): OrderedGpus {
  if (!canOrder(rows, env)) return { gpus: asListed(rows), remembered, visibleDevices: null }
  const known = remembered ?? []
  const added = rows.filter((r) => !known.some((k) => k.uuid === r.uuid))
  const list = added.length ? [...known, ...added.map((r) => ({ uuid: r.uuid!, name: r.name }))] : known
  const ordered = list.flatMap((k) => rows.filter((r) => r.uuid === k.uuid))
  if (ordered.every((r, i) => r === rows[i])) return { gpus: asListed(rows), remembered: list, visibleDevices: null }
  return { gpus: ordered.map((r, index) => ({ ...toStat(r), index })), remembered: list, visibleDevices: ordered.map((r) => r.uuid).join(',') }
}

/**
 * The order to start from when none is remembered: the numbering the newest fitting benchmark run was recorded with (`runs`
 * newest first). A run fits when it names exactly the cards there are now, one per index from 0. Null when no run fits, or
 * when two cards have the same name and so cannot be told apart.
 */
export function seedFromRuns(rows: readonly GpuRow[], runs: readonly Pick<BenchmarkRun, 'results'>[]): RememberedGpu[] | null {
  const byName = new Map(rows.map((r) => [r.name, r]))
  if (byName.size !== rows.length) return null
  for (const run of runs) {
    const seen = run.results.flatMap((r) => r.perGpu ?? [])
    const names = new Map(seen.map((g) => [g.index, g.name]))
    // One index with two names: the cards changed places during the run.
    if (names.size !== rows.length || seen.some((g) => names.get(g.index) !== g.name)) continue
    const cards = rows.map((_, i) => byName.get(names.get(i) ?? ''))
    if (cards.some((c) => !c) || new Set(cards).size !== rows.length) continue
    return cards.map((c) => ({ uuid: c!.uuid!, name: c!.name }))
  }
  return null
}

/** The list read from disk: entries that are not a card, or a card named twice, are dropped. Null when none is left. */
export function cleanRemembered(raw: unknown): RememberedGpu[] | null {
  if (!Array.isArray(raw)) return null
  const out: RememberedGpu[] = []
  for (const r of raw as ({ uuid?: unknown; name?: unknown } | null)[]) {
    if (typeof r?.uuid !== 'string' || !GPU_UUID.test(r.uuid) || out.some((o) => o.uuid === r.uuid)) continue
    out.push({ uuid: r.uuid, name: typeof r.name === 'string' ? r.name : '' })
  }
  return out.length ? out : null
}
