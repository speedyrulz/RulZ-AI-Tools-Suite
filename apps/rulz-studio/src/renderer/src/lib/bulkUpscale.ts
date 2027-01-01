import type { WindowItem } from '@shared/ipc'
import { UPSCALE_MAX_OUTPUT_MP, type BatchRequest, type GpuChoice, type InputInfo, type RecipeSummary } from '@shared/types'
import { MAX_BATCH, entryFromPick, randomSeed, toLoraPicks } from './create'
import {
  buildEditRequest,
  itemSetup,
  pickRecipe,
  recipesForTab,
  renderSize,
  type EditBuild,
  type EditPlacement,
  type EditSource
} from './edit'
import { errorMessage } from './notify'

// Upscaling many gallery pictures at once: what each one gets, and the sending. No DOM, no store.

export const BULK_UPSCALE_MAX = MAX_BATCH

export const TOO_MANY_MESSAGE = (n: number): string => `At most ${BULK_UPSCALE_MAX} pictures can be upscaled at a time. ${n} are selected, so select fewer.`

export interface BulkPicture {
  id: string
  /** null: the picture is not in the library any more. */
  item: WindowItem | null
  /** Its prompt is an edit instruction that an upscale carried along (see carriesInstruction). */
  instruction?: boolean
}

/** True when a picture further back has the same prompt and is an Edit with a prompt: an upscale keeps that text. */
export async function carriesInstruction(item: WindowItem, recipes: RecipeSummary[], get: (id: string) => Promise<WindowItem | null>): Promise<boolean> {
  const prompt = String(item.settings.values.prompt ?? '').trim()
  let from = prompt ? item.sourceItemId : undefined
  for (let hop = 0; from && hop < 20; hop++) {
    const source = await get(from)
    if (!source) return false
    const same = String(source.settings.values.prompt ?? '').trim() === prompt
    if (same && recipes.find((r) => r.id === source.settings.recipeId)?.task === 'edit') return true
    from = source.sourceItemId
  }
  return false
}

export interface BulkOptions {
  recipes: RecipeSummary[]
  /** Model folder -> its files. A folder that is missing or empty is not known, so nothing is skipped for it. */
  files: Record<string, string[]>
  /** The LoRA files; empty means not known. */
  loras: string[]
  factor: number
  secondPass: boolean
  denoise: number
}

export type BulkPlan =
  | { id: string; ok: true; item: WindowItem; recipe: RecipeSummary; plain: boolean; setup: EditPlacement & { loras: BatchRequest['settings']['loras'] }; width: number; height: number; label: string }
  | { id: string; ok: false; item: WindowItem | null; reason: string }

export type ReadyPlan = Extract<BulkPlan, { ok: true }>

/**
 * The picture's own model for the detail pass, else the plain upscale-model recipe. Never another family's recipe:
 * pickRecipe falls back to any candidate, so only the picture's family is offered to it. An instruction ("make the shirt
 * blue") would be applied a second time, and a workflow's picture has no recipe of its own: both are only scaled.
 */
function chooseRecipe(item: WindowItem, instruction: boolean, opts: BulkOptions): { recipe?: RecipeSummary; itemRecipe?: RecipeSummary; plain: boolean } {
  const itemRecipe = opts.recipes.find((r) => r.id === item.settings.recipeId)
  if (opts.secondPass && itemRecipe && itemRecipe.task !== 'edit' && !instruction && !item.settings.workflow) {
    const own = recipesForTab(opts.recipes, 'upscale', true).filter((r) => r.family === itemRecipe.family)
    const recipe = pickRecipe(own, { recipeId: itemRecipe.id, family: itemRecipe.family })
    if (recipe) return { recipe, itemRecipe, plain: false }
  }
  return { recipe: pickRecipe(recipesForTab(opts.recipes, 'upscale', false)), itemRecipe, plain: true }
}

/** Output size from a source size, or why there is none. */
function outputSize(source: { width: number; height: number }, recipe: RecipeSummary, plain: boolean, factor: number): { width: number; height: number } | { reason: string } {
  const size = renderSize('upscale', { ref: '', ...source }, factor, !plain, recipe)
  if (!size) return { reason: 'Its size is not known' }
  if (size.error) return { reason: size.error }
  if (size.width * size.height <= source.width * source.height) {
    return { reason: plain ? 'It would not get larger: it is already as large as it can be made' : `It would not get larger: the detail pass stops at ${UPSCALE_MAX_OUTPUT_MP} megapixels` }
  }
  return { width: size.width, height: size.height }
}

function planOne({ id, item, instruction }: BulkPicture, opts: BulkOptions): BulkPlan {
  const skip = (reason: string): BulkPlan => ({ id, ok: false, item, reason })
  if (!item) return skip('The picture is no longer there')
  if (item.kind === 'video') return skip('It is a clip. To upscale clips, select only clips')
  if (item.kind === 'grid') return skip('It is a test grid, and only pictures can be upscaled')
  if (/\.webp$/i.test(item.file)) return skip('It is a WebP file, and only PNG and JPEG can be upscaled')
  if (!(item.width > 0 && item.height > 0)) return skip('Its size is not known')
  const { recipe, itemRecipe, plain } = chooseRecipe(item, instruction === true, opts)
  if (!recipe) return skip('The plain upscale recipe is not installed')
  const placed = itemSetup(recipe, item, itemRecipe, 'upscale')
  if (recipe.params.some((p) => p.key === 'denoise')) placed.values.denoise = opts.denoise
  // The plain recipe redraws nothing: it takes no prompt and no LoRA.
  const loras = plain ? [] : toLoraPicks(placed.loras.map((l) => entryFromPick(l, undefined)))
  const setup = { ...placed, loras }
  for (const slot of recipe.modelSlots) {
    const file = setup.models[slot.slot]
    const list = opts.files[slot.folder]
    if (file && list?.length && !list.includes(file)) return skip(`Model file missing: ${file}`)
  }
  const gone = opts.loras.length ? loras.filter((l) => !opts.loras.includes(l.file)).map((l) => l.file) : []
  if (gone.length) return skip(`LoRA file missing: ${gone.join(', ')}`)
  const size = outputSize(item, recipe, plain, opts.factor)
  if ('reason' in size) return skip(size.reason)
  return { id, ok: true, item, recipe, plain, setup, ...size, label: recipe.label }
}

/** What happens to each picture. The sizes shown are the gallery's; sending works them out again from the stored copy. */
export function planBulkUpscale(pictures: BulkPicture[], opts: BulkOptions): BulkPlan[] {
  return pictures.map((p) => planOne(p, opts))
}

/** The request of one picture, from the stored copy of it (inputs.fromItem): its ref and its size. */
export function bulkRequest(plan: ReadyPlan, source: EditSource, opts: { factor: number; gpu: GpuChoice; seed: number }): EditBuild {
  const size = outputSize(source, plan.recipe, plan.plain, opts.factor)
  if ('reason' in size) return { ok: false, message: size.reason }
  return buildEditRequest({
    tab: 'upscale',
    recipe: plan.recipe,
    variantId: plan.setup.variantId,
    values: plan.setup.values,
    models: plan.setup.models,
    loras: plan.setup.loras,
    source,
    maskRef: null,
    seed: opts.seed,
    seedMode: 'random',
    count: 1,
    gpu: opts.gpu,
    sourceItemId: plan.id,
    upscaleFactor: opts.factor,
    secondPass: !plan.plain
  })
}

export interface BulkResult {
  sent: number
  failed: { id: string; reason: string }[]
}

export interface BulkDeps {
  fromItem: (itemId: string) => Promise<InputInfo>
  submit: (req: BatchRequest) => Promise<unknown>
  /** Asked before each picture: a reason not to send any more (the rental is gone), else null. */
  stop?: () => string | null
  progress?: (done: number) => void
}

/** One job per picture, in order. A failure is listed and the others go on. */
export async function sendBulkUpscale(plans: ReadyPlan[], opts: { factor: number; gpu: GpuChoice }, deps: BulkDeps): Promise<BulkResult> {
  if (plans.length > BULK_UPSCALE_MAX) throw new Error(TOO_MANY_MESSAGE(plans.length))
  const result: BulkResult = { sent: 0, failed: [] }
  for (const [i, plan] of plans.entries()) {
    try {
      const stopped = deps.stop?.()
      if (stopped) throw new Error(stopped)
      const info = await deps.fromItem(plan.id)
      const built = bulkRequest(plan, { ref: info.ref, width: info.width, height: info.height }, { ...opts, seed: randomSeed() })
      if (!built.ok) throw new Error(built.message)
      await deps.submit(built.request)
      result.sent++
    } catch (e) {
      result.failed.push({ id: plan.id, reason: errorMessage(e) })
    }
    deps.progress?.(i + 1)
  }
  return result
}

/** Lets one run at a time through: a second click while sending gets null and does nothing. */
export function oneAtATime(): <T>(run: () => Promise<T>) => Promise<T> | null {
  let busy = false
  return (run) => {
    if (busy) return null
    busy = true
    return run().finally(() => {
      busy = false
    })
  }
}
