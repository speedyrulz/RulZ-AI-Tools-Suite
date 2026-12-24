// Which finished pictures of an old test a new one can take over. Pure (no I/O). A picture is taken only when the job
// that would be sent now is the one that made it; when in doubt it is rendered again.
import { MAX_SEED, type JobSettings, type LibraryItem, type LoraInfo, type Recipe, type TestStatus } from '@shared/types'
import type { RenderReason } from '@shared/testExtend'
import type { BuiltJob } from '../contracts'

export interface OldCell {
  jobId: string
  state: TestStatus['cells'][number]['state']
  /** The finished picture, when the library still has it. */
  item?: LibraryItem
  /** What the cell was to render, when that is known. */
  settings?: JobSettings
}

export interface ReuseInput {
  recipe: Recipe
  /** The settings of each cell of the new test. */
  wanted: JobSettings[]
  old: OldCell[]
  /** The job the scheduler would send for these settings under this job id. Throws when it cannot be built. */
  build: (settings: JobSettings, jobId: string) => BuiltJob
  lora: (file: string) => (LoraInfo & { addedAt?: number }) | undefined
  /** False when the LoRA list could not be read just now: a date in the older list may be out of date. */
  datesCurrent: boolean
}

export interface ReusePlan {
  /** Per wanted cell: the job whose picture is taken over; undefined = render it. */
  jobIds: (string | undefined)[]
  /** One per cell to render. */
  reasons: RenderReason[]
  unknownDates: number
}

/** The old pictures of one graph (its LoRA files are part of it). */
interface Match {
  /** How many were made by this very job. */
  same: number
  /** Those of them that no LoRA file is newer than. */
  usable: { jobId: string; dates: 'ok' | 'unknown' }[]
  /** How many cells took one. */
  taken: number
}

/** The value as text with sorted keys, as it is after being written to a settings file. */
function canonical(value: unknown, swap?: { from: string; to: string }): string {
  return JSON.stringify(value, (_k, v: unknown) => {
    if (swap && v === swap.from) return swap.to
    if (!v || typeof v !== 'object' || Array.isArray(v)) return v
    return Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
  })
}

const PROBE_ID = 'probe-id'
/** build.ts names the output after the job: the one place where the same picture's jobs differ. */
const prefixOf = (jobId: string): string => `RulZ Studio/${jobId}`
const anyJob = (graph: unknown, jobId: string): string => canonical(graph, { from: prefixOf(jobId), to: prefixOf(PROBE_ID) })

/** What tells two cells apart for the user, without what is looked up anew each time (trigger words, recipe version). */
const choiceKey = (s: JobSettings): string =>
  canonical([s.recipeId, s.variantId, s.values, s.models, s.loras.map((l) => [l.file, l.strength])])

/** Without a seed of its own a cell would match a picture by the seed that is filled in for it: it matches nothing instead. */
function seedFixed(recipe: Recipe, s: JobSettings): boolean {
  if (!recipe.params.some((p) => p.key === 'seed')) return true
  const { seed } = s.values
  return typeof seed === 'number' && Number.isInteger(seed) && seed >= 0 && seed <= MAX_SEED
}

/**
 * The filed apiPrompt is build()'s own graph: the scheduler changes nothing in it. The server's spelling of model names
 * is put into a copy on the way out (comfy/client.ts), and uploads keep the name build() gave them. So the two are
 * compared whole, with no exceptions.
 */
export function planReuse(o: ReuseInput): ReusePlan {
  // Building every cell for every picture would be 400 x 400 builds: pictures are looked up by their graph without the
  // job's own name, and only the one found is built and compared as it is.
  const pictures = new Map<string, (OldCell & { item: LibraryItem })[]>()
  const before = new Map<string, OldCell>()
  const listed = new Set<string>()
  for (const cell of o.old) {
    const { item, settings } = cell
    if (settings) {
      const key = choiceKey(settings)
      // of two equal cells the one with a picture explains more
      if (!before.has(key) || cell.state === 'done') before.set(key, cell)
    }
    if (cell.state !== 'done' || !item || item.kind !== 'image' || item.jobId !== cell.jobId || listed.has(cell.jobId)) continue
    listed.add(cell.jobId)
    const key = anyJob(item.apiPrompt, cell.jobId)
    pictures.set(key, [...(pictures.get(key) ?? []), { ...cell, item }])
  }

  /** 'newer': a LoRA file changed after the job was sent. 'unknown': a date is missing. */
  const dates = (settings: JobSettings, item: LibraryItem): 'ok' | 'unknown' | 'newer' => {
    const sent = item.timings?.queuedAt
    let out: 'ok' | 'unknown' = 'ok'
    for (const { file } of settings.loras) {
      const at = o.lora(file)?.addedAt
      // a picture that does not say when it was sent cannot be shown to be newer than its file
      if (at !== undefined && (sent === undefined || at > sent)) return 'newer'
      if (at === undefined || !o.datesCurrent) out = 'unknown'
    }
    return out
  }

  const plan: ReusePlan = { jobIds: [], reasons: [], unknownDates: 0 }
  const found = new Map<string, Match>()
  const find = (settings: JobSettings, key: string): Match => {
    const same = (pictures.get(key) ?? []).filter((p) => canonical(o.build(settings, p.jobId).graph) === canonical(p.item.apiPrompt))
    const usable = same.flatMap((p) => {
      const d = dates(settings, p.item)
      return d === 'newer' ? [] : [{ jobId: p.jobId, dates: d }]
    })
    return { same: same.length, usable, taken: 0 }
  }
  for (const settings of o.wanted) {
    const key = canonical(o.build(settings, PROBE_ID).graph)
    let hit: Match | undefined
    if (seedFixed(o.recipe, settings)) {
      hit = found.get(key) ?? find(settings, key)
      found.set(key, hit)
    }
    if (hit && hit.usable.length > 0) {
      // cells with the very same job each take a picture of their own while there are enough
      const pick = hit.usable[hit.taken++ % hit.usable.length]
      plan.jobIds.push(pick.jobId)
      if (pick.dates === 'unknown') plan.unknownDates++
      continue
    }
    plan.jobIds.push(undefined)
    const was = before.get(choiceKey(settings))
    plan.reasons.push(
      hit && hit.same > 0 ? 'newerLora' : !was ? 'added' : was.state === 'failed' || was.state === 'cancelled' ? 'lost' : was.state === 'done' && was.item ? 'changed' : 'gone'
    )
  }
  return plan
}
