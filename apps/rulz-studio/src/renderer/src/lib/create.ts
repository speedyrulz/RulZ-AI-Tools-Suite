import type { RentalView } from '@shared/rental'
import type { WindowItem } from '@shared/ipc'
import {
  MAX_SEED,
  type BatchRequest,
  type Family,
  type GpuChoice,
  type JobSettings,
  type LoraInfo,
  type LoraPick,
  type ParamKey,
  type RecipeCheck,
  type RecipeParam,
  type RecipeSummary,
  type RecipeVariant,
  type SeedMode,
  type ServerConfig,
  type ServerStatus
} from '@shared/types'
import { isRentalId, rentalAlive, rentalName } from './rental'

// Pure logic of the Create page: kept out of the components so it can be tested without a DOM.

// ---------------------------------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------------------------------
export const SEED_MODE_LABELS: Record<SeedMode, string> = { random: 'Random', fixed: 'Fixed', increment: 'Increment' }
export const MAX_BATCH = 64

/** A whole number 0..MAX_SEED. rng() < 1, so the result never passes MAX_SEED. */
export function randomSeed(rng: () => number = Math.random): number {
  return Math.min(MAX_SEED, Math.floor(rng() * (MAX_SEED + 1)))
}

/** Text -> seed, or null when it is not a whole number in range. */
export function parseSeed(text: string): number | null {
  const t = text.trim()
  if (!/^\d+$/.test(t)) return null
  const n = Number(t)
  return Number.isSafeInteger(n) && n <= MAX_SEED ? n : null
}

/** The first seed of the next batch: random mode rolls a new one, the others keep the field. */
export function seedForBatch(mode: SeedMode, current: number, rng: () => number = Math.random): number {
  return mode === 'random' ? randomSeed(rng) : current
}

/** What the seed field shows after a batch: increment moves past the seeds just used. */
export function seedAfterBatch(mode: SeedMode, used: number, count: number): number {
  if (mode !== 'increment') return used
  // BigInt: used + count can pass Number.MAX_SAFE_INTEGER (MAX_SEED), where a double rounds
  return Number((BigInt(used) + BigInt(count)) % (BigInt(MAX_SEED) + 1n))
}

export function clampCount(n: number): number {
  if (!Number.isFinite(n)) return 1
  return Math.min(MAX_BATCH, Math.max(1, Math.round(n)))
}

// ---------------------------------------------------------------------------------------------
// Recipes, variants, parameters
// ---------------------------------------------------------------------------------------------
const FAMILY_NAMES: Record<string, string> = {
  krea2: 'Krea 2',
  'qwen-image-2.1': 'Qwen-Image 2.1',
  'minimax-h3-image': 'MiniMax H3 Image',
  'minimax-h3-video': 'MiniMax H3 Video',
  'ideogram-4.6': 'Ideogram 4.6',
  'moss-image': 'MOSS Image'
}

/** The name of a recipe's model slot as the pages say it ('Text encoder'); the id when the recipe is not installed. */
export function slotLabel(recipe: { modelSlots: { slot: string; label: string }[] } | undefined, slot: string): string {
  return recipe?.modelSlots.find((s) => s.slot === slot)?.label ?? slot
}

export function familyLabel(family: Family | undefined): string {
  if (!family) return 'unknown family'
  return FAMILY_NAMES[family] ?? family
}

export interface FamilyGroup {
  family: Family
  label: string
  recipes: RecipeSummary[]
}

/** Recipes grouped by family, families and recipes in the order they first appear. Only text-to-image recipes: the
 *  edit recipes (M3) belong to the Edit page. */
export function groupRecipes(recipes: RecipeSummary[]): FamilyGroup[] {
  return groupAnyRecipes(recipes.filter((r) => r.task === 'text-to-image'))
}

/** Same grouping without the task filter (the Edit page filters by tab first). */
export function groupAnyRecipes(recipes: RecipeSummary[]): FamilyGroup[] {
  const groups = new Map<Family, FamilyGroup>()
  for (const r of recipes) {
    let g = groups.get(r.family)
    if (!g) {
      g = { family: r.family, label: familyLabel(r.family), recipes: [] }
      groups.set(r.family, g)
    }
    g.recipes.push(r)
  }
  return [...groups.values()]
}

export function findVariant(recipe: RecipeSummary, variantId: string): RecipeVariant {
  return recipe.variants.find((v) => v.id === variantId) ?? recipe.variants[0]
}

/** Parameters the variant does not hide. */
export function visibleParams(recipe: RecipeSummary, variant: RecipeVariant): RecipeParam[] {
  const hidden = new Set<ParamKey>(variant.hide ?? [])
  return recipe.params.filter((p) => !hidden.has(p.key))
}

export function hasParam(params: RecipeParam[], key: ParamKey): RecipeParam | undefined {
  return params.find((p) => p.key === key)
}

/** Default values by key (seed excluded: the store owns it). Size comes from the first preset. */
export function defaultValues(recipe: RecipeSummary, variant: RecipeVariant): Partial<Record<ParamKey, string | number>> {
  const out: Partial<Record<ParamKey, string | number>> = {}
  for (const p of visibleParams(recipe, variant)) {
    if (p.key === 'seed') continue
    out[p.key] = variant.defaults[p.key] ?? p.default
  }
  const first = recipe.sizes[0]
  if (first) {
    if (out.width !== undefined && variant.defaults.width === undefined) out.width = first[0]
    if (out.height !== undefined && variant.defaults.height === undefined) out.height = first[1]
  }
  return out
}

/** A recipe, one of its variants and values in place: the variant's models under the given ones, defaults under the given
 *  values, and only the parameters this variant shows. */
export function placeSetup(
  recipe: RecipeSummary,
  variantId: string,
  keep?: { models?: Record<string, string>; values?: Partial<Record<ParamKey, string | number>> }
): { recipeId: string; variantId: string; models: Record<string, string>; values: Partial<Record<ParamKey, string | number>> } {
  const variant = findVariant(recipe, variantId)
  const values = { ...defaultValues(recipe, variant), ...keep?.values }
  const shown = new Set(visibleParams(recipe, variant).map((p) => p.key))
  for (const k of Object.keys(values) as ParamKey[]) if (!shown.has(k)) delete values[k]
  return { recipeId: recipe.id, variantId: variant.id, models: { ...variant.models, ...keep?.models }, values }
}

// ComfyUI's own names: only a fallback for recipes whose params list no choices.
export const FALLBACK_CHOICES: Partial<Record<ParamKey, string[]>> = {
  sampler: ['euler', 'euler_ancestral', 'heun', 'dpmpp_2m', 'dpmpp_2m_sde', 'dpmpp_sde', 'er_sde', 'uni_pc', 'lcm', 'ddim'],
  scheduler: ['simple', 'normal', 'karras', 'exponential', 'sgm_uniform', 'beta', 'ddim_uniform']
}

export function choicesFor(p: RecipeParam): string[] {
  return p.choices ?? FALLBACK_CHOICES[p.key] ?? []
}

/** Snaps to the parameter's step (counted from min) and range. */
export function snapToStep(value: number, p: RecipeParam): number {
  const min = p.min ?? 0
  let v = value
  if (p.step && p.step > 0) v = min + Math.round((v - min) / p.step) * p.step
  if (p.min !== undefined) v = Math.max(p.min, v)
  if (p.max !== undefined) v = Math.min(p.max, v)
  const decimals = p.kind === 'int' ? 0 : 4
  return Number(v.toFixed(decimals))
}

/** A message for a value the parameter does not allow, or null. */
export function validateParam(value: number, p: RecipeParam): string | null {
  if (!Number.isFinite(value)) return 'Enter a number'
  if (p.kind === 'int' && !Number.isInteger(value)) return 'Use a whole number'
  if (p.min !== undefined && value < p.min) return `At least ${p.min}`
  if (p.max !== undefined && value > p.max) return `At most ${p.max}`
  if (p.step && p.step > 0) {
    const steps = (value - (p.min ?? 0)) / p.step
    if (Math.abs(steps - Math.round(steps)) > 1e-6) return `Use steps of ${p.step}`
  }
  return null
}

/** The first problem with the width and height, or null. */
export function validateSize(
  width: number,
  height: number,
  params: RecipeParam[]
): { field: 'width' | 'height'; message: string } | null {
  const w = hasParam(params, 'width')
  const h = hasParam(params, 'height')
  const wm = w ? validateParam(width, w) : null
  if (w && wm) return { field: 'width', message: wm }
  const hm = h ? validateParam(height, h) : null
  if (h && hm) return { field: 'height', message: hm }
  return null
}

// ---------------------------------------------------------------------------------------------
// LoRA stack
// ---------------------------------------------------------------------------------------------
export interface LoraEntry {
  file: string
  strength: number
  /** Every trigger word offered (from the LoRA's info and the saved pick). */
  candidates: string[]
  /** Candidates switched off. */
  off: string[]
}

export const STRENGTH_MIN = -2
export const STRENGTH_MAX = 2
export const STRENGTH_STEP = 0.05

export function clampStrength(n: number): number {
  if (!Number.isFinite(n)) return 1
  return Math.round(Math.min(STRENGTH_MAX, Math.max(STRENGTH_MIN, n)) * 100) / 100
}

export function newLoraEntry(info: LoraInfo): LoraEntry {
  return { file: info.file, strength: 1, candidates: [...info.triggers], off: [] }
}

/** Entry for a saved pick. The info (when the file is still on a server) adds candidates the pick had switched off. */
export function entryFromPick(pick: LoraPick, info: LoraInfo | undefined): LoraEntry {
  const candidates = dedupeWords([...pick.triggers, ...(info?.triggers ?? [])])
  const on = new Set(pick.triggers.map((w) => w.toLowerCase()))
  return {
    file: pick.file,
    strength: clampStrength(pick.strength),
    candidates,
    off: candidates.filter((w) => !on.has(w.toLowerCase()))
  }
}

export function enabledTriggers(entry: LoraEntry): string[] {
  const off = new Set(entry.off.map((w) => w.toLowerCase()))
  return entry.candidates.filter((w) => !off.has(w.toLowerCase()))
}

export function toggleTrigger(entry: LoraEntry, word: string): LoraEntry {
  const key = word.toLowerCase()
  const isOff = entry.off.some((w) => w.toLowerCase() === key)
  return { ...entry, off: isOff ? entry.off.filter((w) => w.toLowerCase() !== key) : [...entry.off, word] }
}

/** After the user edits the word list: new words start on, kept words keep their on/off state. */
export function replaceTriggers(entry: LoraEntry, words: string[]): LoraEntry {
  const candidates = dedupeWords(words)
  const keep = new Set(candidates.map((w) => w.toLowerCase()))
  return { ...entry, candidates, off: entry.off.filter((w) => keep.has(w.toLowerCase())) }
}

export function dedupeWords(words: string[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const raw of words) {
    const w = raw.trim()
    if (!w || seen.has(w.toLowerCase())) continue
    seen.add(w.toLowerCase())
    out.push(w)
  }
  return out
}

/** Words typed in the trigger editor: comma or newline separated. */
export function parseWords(text: string): string[] {
  return dedupeWords(text.split(/[,\n]/))
}

export function toLoraPicks(entries: LoraEntry[]): LoraPick[] {
  return entries.map((e) => ({ file: e.file, strength: e.strength, triggers: enabledTriggers(e) }))
}

/**
 * All words that go in front of the prompt: stack order, each word once, none the prompt already contains as a whole
 * word (case-insensitive). Same rule as the job builder's sentPromptFor (src/main/recipes/build.ts), so the preview
 * shows exactly what is sent.
 */
export function promptTriggers(entries: LoraEntry[], prompt: string): string[] {
  return dedupeWords(entries.flatMap(enabledTriggers)).filter((w) => !containsWord(prompt, w))
}

function containsWord(text: string, word: string): boolean {
  const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`(^|[^\\p{L}\\p{N}])${escaped}($|[^\\p{L}\\p{N}])`, 'iu').test(text)
}

/** What will be sent as the prompt: trigger words, then the prompt. */
export function sentPromptPreview(entries: LoraEntry[], prompt: string): string {
  const words = promptTriggers(entries, prompt)
  const body = prompt.trim()
  if (words.length === 0) return body
  return body ? `${words.join(', ')}, ${body}` : words.join(', ')
}

export type LoraNote = { kind: 'mismatch'; family: Family } | { kind: 'unknown' } | null

/** Never blocks: only a note. */
export function loraNote(info: LoraInfo | undefined, recipeFamily: Family): LoraNote {
  if (!info) return null
  if (!info.family) return { kind: 'unknown' }
  return info.family !== recipeFamily ? { kind: 'mismatch', family: info.family } : null
}

export function filterLoras<T extends LoraInfo>(loras: T[], search: string, taken: string[]): T[] {
  const q = search.trim().toLowerCase()
  const used = new Set(taken)
  return loras.filter((l) => !used.has(l.file) && (!q || l.file.toLowerCase().includes(q)))
}

// ---------------------------------------------------------------------------------------------
// Model files per slot
// ---------------------------------------------------------------------------------------------
/** Files for a slot: the folder's files that match the slot's filter; the current choice is always kept. */
export function slotFiles(files: string[], filter: string | undefined, current: string | undefined): string[] {
  let re: RegExp | null = null
  if (filter) {
    try {
      re = new RegExp(filter, 'i')
    } catch {
      re = null
    }
  }
  const out = re ? files.filter((f) => re.test(f)) : [...files]
  if (current && !out.includes(current)) out.unshift(current)
  return out
}

// ---------------------------------------------------------------------------------------------
// Servers, GPU choice
// ---------------------------------------------------------------------------------------------
/** The rented card is a server in the list, but "Both" and every count of cards mean the user's own cards only. */
export const isRentalServer = (s: Pick<ServerConfig, 'id' | 'source'>): boolean => s.source === 'rental' || isRentalId(s.id)

/** The online cards of this PC and its network: a rental is never in this list. */
export function onlineServerIds(servers: ServerConfig[], statuses: ServerStatus[]): string[] {
  const online = new Set(statuses.filter((s) => s.online).map((s) => s.id))
  return servers.filter((s) => s.enabled && online.has(s.id) && !isRentalServer(s)).map((s) => s.id)
}

/** The rentals in the server list, online or not (while its connection is made again, the rental stays chosen). */
export function rentalServerIds(servers: ServerConfig[]): string[] {
  return servers.filter((s) => s.enabled && isRentalServer(s)).map((s) => s.id)
}

/** The rentals that answer now. */
export function onlineRentalIds(servers: ServerConfig[], statuses: ServerStatus[]): string[] {
  const online = new Set(statuses.filter((s) => s.online).map((s) => s.id))
  return rentalServerIds(servers).filter((id) => online.has(id))
}

export function serverLabel(server: ServerConfig, status: ServerStatus | undefined): string {
  const gpu = status?.gpuName
  return gpu && !server.name.includes(gpu) ? `${server.name} (${gpu})` : server.name
}

/**
 * Both, the online cards of the user, then the rentals as their own entries (a rental is also offered while it is
 * connecting again, and when no own card is online). `withRentals: false` for places that only know own cards (the
 * default card in Settings).
 */
export function gpuOptions(servers: ServerConfig[], statuses: ServerStatus[], withRentals = true): { value: GpuChoice; label: string }[] {
  const online = new Set(onlineServerIds(servers, statuses))
  const byId = new Map(statuses.map((s) => [s.id, s]))
  const rentals = withRentals ? servers.filter((s) => s.enabled && isRentalServer(s)) : []
  return [
    { value: 'both', label: 'Both' },
    ...servers.filter((s) => online.has(s.id)).map((s) => ({ value: s.id, label: serverLabel(s, byId.get(s.id)) })),
    ...rentals.map((s) => ({ value: s.id, label: rentalOptionLabel(s, byId.get(s.id)) }))
  ]
}

function rentalOptionLabel(server: ServerConfig, status: ServerStatus | undefined): string {
  const name = serverLabel(server, status)
  return status?.online ? name : `${name} (connecting)`
}

/**
 * A pinned own card that is not online counts as Both. A rental that is chosen never does: it stays chosen while it
 * is only away (`rentalIds`: the rentals in the list, and the one that is still coming up), and the page that goes back
 * to the default card, with a message, is the rental choice's own check (stores/rentalChoice.ts). Without `rentalIds` a
 * rental id is read as one that is gone.
 */
export function effectiveGpu(choice: GpuChoice, onlineIds: string[], rentalIds: string[] = []): GpuChoice {
  if (choice === 'both') return choice
  if (isRentalId(choice)) return rentalIds.includes(choice) ? choice : 'both'
  return onlineIds.includes(choice) ? choice : 'both'
}

/** What the card control of a page shows and what Generate may do, from the one choice. */
export interface CardView {
  /** The own cards that answer. */
  online: string[]
  /** The rentals that can be chosen: those in the list, and the one still coming up that is chosen. */
  rentals: string[]
  effective: GpuChoice
  options: { value: GpuChoice; label: string }[]
  sum: ReturnType<typeof serverSummary>
  /** The rental is the card in effect. */
  onRental: boolean
  /** A server exists that could take a job now, or the chosen rental will once it is up. */
  hasTarget: boolean
}

export function cardView(servers: ServerConfig[], statuses: ServerStatus[], choice: GpuChoice, rental: RentalView | null): CardView {
  const online = onlineServerIds(servers, statuses)
  // The rental's own state decides whether a rental card is still one: the server list is only read again after a
  // change, so a stopped rental can still be in it for a moment.
  const rentals = rentalServerIds(servers).filter((id) => rentalAlive(rental, id))
  const byId = new Map(statuses.map((s) => [s.id, s]))
  const options = [
    ...gpuOptions(servers, statuses, false),
    ...servers.filter((s) => rentals.includes(s.id)).map((s) => ({ value: s.id, label: rentalOptionLabel(s, byId.get(s.id)) }))
  ]
  // A rental that is chosen and on its way up (a restart of Studio, the connection made again) has no server yet.
  if (isRentalId(choice) && !rentals.includes(choice) && rentalAlive(rental, choice)) {
    rentals.push(choice)
    options.push({ value: choice, label: `${rentalName(rental, choice)} (setting up)` })
  }
  const effective = effectiveGpu(choice, online, rentals)
  const onRental = isRentalId(effective)
  return { online, rentals, effective, options, sum: serverSummary(servers, statuses), onRental, hasTarget: online.length > 0 || onRental }
}

export function serverSummary(servers: ServerConfig[], statuses: ServerStatus[]): {
  online: number
  total: number
  text: string
  tone: 'ok' | 'warn' | 'danger'
} {
  const total = servers.filter((s) => s.enabled && !isRentalServer(s)).length
  const online = onlineServerIds(servers, statuses).length
  if (total === 0) return { online, total, text: 'No servers set up', tone: 'danger' }
  if (online === 0) return { online, total, text: `0 of ${total} servers running`, tone: 'danger' }
  const text = `${online} of ${total} server${total === 1 ? '' : 's'} running`
  return { online, total, text, tone: online === total ? 'ok' : 'warn' }
}

/** Checks of the servers a job could go to. "Both" is the own cards: a rental's check is left out. */
export function relevantChecks(checks: RecipeCheck[], gpu: GpuChoice): RecipeCheck[] {
  return gpu === 'both' ? checks.filter((c) => !isRentalId(c.serverId)) : checks.filter((c) => c.serverId === gpu)
}

/**
 * Generate stays on until the check says no server can run the recipe. No result yet counts as yes. A chosen rental that
 * has no check (it is not connected for a moment) counts as yes too: its jobs wait in the queue.
 */
export function canGenerate(checks: RecipeCheck[] | null, gpu: GpuChoice): boolean {
  if (checks === null) return true
  const relevant = relevantChecks(checks, gpu)
  if (isRentalId(gpu) && relevant.length === 0) return true
  return relevant.some((c) => c.ok)
}

/** The checks a page lists lines for: a rental's only when it is the card in effect. */
export function visibleChecks(checks: RecipeCheck[], effective: GpuChoice): RecipeCheck[] {
  return checks.filter((c) => !isRentalId(c.serverId) || c.serverId === effective)
}

/** One line per online server that cannot run the recipe. */
export function missingLines(checks: RecipeCheck[], serverNames: Record<string, string>): string[] {
  const lines: string[] = []
  for (const c of checks) {
    if (c.ok) continue
    const name = serverNames[c.serverId] ?? c.serverId
    for (const m of c.missingModels) lines.push(`${name}: missing model ${m.file}`)
    for (const n of c.missingNodes) lines.push(`${name}: missing node ${n}`)
    for (const b of c.badValues) lines.push(`${name}: ${b.reason} (${b.node}.${b.input})`)
    if (!c.missingModels.length && !c.missingNodes.length && !c.badValues.length) lines.push(`${name}: cannot run this`)
  }
  return lines
}

// ---------------------------------------------------------------------------------------------
// Batches from a library item (Use these settings, Same with a new seed, Variations)
// ---------------------------------------------------------------------------------------------
export interface ItemPlan {
  settings: JobSettings
  gpu: GpuChoice
  /** true when the server that made the picture is not online. */
  serverOffline: boolean
}

export const OFFLINE_NOTE =
  'The card that made it is offline; another card may give a slightly different picture.'

export function planFromItem(item: WindowItem, onlineIds: string[]): ItemPlan {
  const online = onlineIds.includes(item.server.id)
  return {
    settings: structuredClone(item.settings),
    gpu: online ? item.server.id : 'both',
    serverOffline: !online
  }
}

function withSeed(settings: JobSettings, seed: number): JobSettings {
  return { ...structuredClone(settings), values: { ...settings.values, seed } }
}

/** Same settings, one picture, a fresh random seed, on the card that made it when that is online. */
export function newSeedRequest(item: WindowItem, onlineIds: string[], rng?: () => number): BatchRequest {
  const plan = planFromItem(item, onlineIds)
  return {
    settings: withSeed(plan.settings, randomSeed(rng)),
    count: 1,
    seedMode: 'random',
    gpu: plan.gpu,
    // An edit keeps its stored input refs (they are in the cloned settings) and the picture it started from.
    ...(item.sourceItemId ? { sourceItemId: item.sourceItemId } : {})
  }
}

/** Four pictures with random seeds. */
export function variationsRequest(item: WindowItem, onlineIds: string[], rng?: () => number): BatchRequest {
  return { ...newSeedRequest(item, onlineIds, rng), count: 4 }
}
