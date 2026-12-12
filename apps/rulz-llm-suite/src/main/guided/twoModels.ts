// Guided writing with two models (0.61.0; guided-writing-design.md 11.4 "Models").
//
// A story has a Planning model (setup.planModelId) and a Writing model (the project's modelId). Scene prose (drafting,
// writing again, the tracked-change jobs that rewrite scene text) runs on the Writing model; everything else (bible
// wizards, act, chapter and scene planning, scene questions and plans, Story check, continuity) runs on the Planning
// model. planModelId null = one model for everything, exactly as before 0.61.0.
//
// ONE helper decides the slot and the keep-or-unload question for all three load sites (runs.ts assist jobs, planRuns
// through runs.ts, and sceneRuns.ts).
import type { GuidedSetup } from '@shared/guided'
import { GUIDED_WRITING_MODEL_MISSING_MESSAGE } from '@shared/guidedScene'
import type { NovelProject } from '@shared/novel'
import type { WritingModel, WritingModels } from '../writing/runs'

export type GuidedModelSlot = 'planning' | 'writing' | 'continuity'

export interface SlotPick {
  slot: GuidedModelSlot
  /** The model to use; null = the project has none (only when the story has one model: the newest loaded one is then used). */
  modelId: string | null
  /** The model of the other slot while this story has two different models, else null (nothing to keep or unload). */
  partnerId: string | null
  /** True while the story has a Planning model that differs from the Writing model. */
  two: boolean
  /** A sentence when this slot cannot run (the Writing model is not chosen), else null. */
  refusal: string | null
  /** True when the model is a separate one (two models, and not the project's own): the project's adapters are not sent to it. */
  ownAdapters: boolean
  /** The pair this job runs with (the story's Planning model, the project's Writing model): what is remembered as the last pair used. */
  pair: { planModelId: string | null; writingModelId: string | null }
}

/** The Planning model differs from the Writing model. A Planning model with no Writing model chosen counts as two. */
export const hasTwoModels = (setup: Pick<GuidedSetup, 'planModelId'> | null | undefined, project: Pick<NovelProject, 'modelId'>): boolean =>
  typeof setup?.planModelId === 'string' && setup.planModelId !== '' && setup.planModelId !== project.modelId

/** Which model a job of `slot` runs on, and which model is its partner. */
export function pickSlot(
  slot: GuidedModelSlot,
  setup: Pick<GuidedSetup, 'planModelId' | 'continuityModelId'> | null | undefined,
  project: Pick<NovelProject, 'modelId'>
): SlotPick {
  const planId = setup?.planModelId ?? null
  const writeId = project.modelId
  const two = hasTwoModels(setup, project)
  const pair = { planModelId: planId, writingModelId: writeId }
  if (slot === 'writing') {
    // Hole 1: with two models, "newest loaded" could be the Planning model, so an empty Writing model is refused.
    return { slot, modelId: writeId, partnerId: two ? planId : null, two, refusal: two && writeId === null ? GUIDED_WRITING_MODEL_MISSING_MESSAGE : null, ownAdapters: false, pair }
  }
  if (slot === 'planning') return { slot, modelId: planId ?? writeId, partnerId: two ? writeId : null, two, refusal: null, ownAdapters: two, pair }
  // Continuity: its own model, else the Planning model, else the project's. A third model (neither slot's) is treated as before.
  const modelId = setup?.continuityModelId ?? planId ?? writeId
  const partnerId = two && modelId === planId ? writeId : two && modelId === writeId ? planId : null
  return { slot, modelId, partnerId, two, refusal: null, ownAdapters: two && modelId !== writeId, pair }
}

export interface SlotLoadHooks {
  /** Called right before a model is loaded (the job's status turns to "waiting"). */
  waiting?: () => void
  warn: (text: string) => void
  /** Throws when the job was stopped. */
  checkStop: () => void
  /** The sentence for a story with no model at all (only when the story has one model and the project has none). */
  none: () => Error
  /** The sentence for a model that could not be loaded. */
  loadFailed: (reason: string, pick: SlotPick) => Error
}

const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/**
 * What to do with the partner model before `pick.modelId` loads, when the partner is ready on this PC:
 * 'keep' = it stays loaded (both fit, or it is in use), 'unloaded' = it was unloaded to make room, null = nothing special.
 * A cloud or rental model (as the partner or as the one being loaded) is never unloaded and never counted.
 */
async function partnerOptions(models: WritingModels, pick: SlotPick, hooks: SlotLoadHooks): Promise<{ keep: string[] } | undefined> {
  const { partnerId, modelId } = pick
  if (!partnerId || !modelId) return undefined
  const library = models.list()
  const wanted = library.find((m) => m.id === modelId)
  if (wanted?.remote || wanted?.cloud) return undefined
  const partner = models.ready(partnerId)
  if (!partner || partner.rental || partner.cloud) return undefined
  const name = library.find((m) => m.id === partnerId)?.name ?? partnerId
  // The estimate counts the partner as staying loaded. Only a clear "fits" keeps it.
  const verdict = models.fit?.(modelId, 'writing', [partnerId]) ?? 'unknown'
  if (verdict === 'fits') return { keep: [partnerId] }
  // Not enough room, but the partner is in use right now: it is not unloaded, and the job says so.
  if ((models.usersOf?.(partner.instanceId) ?? 0) > 0) {
    hooks.warn(`${name} is busy, so it was not unloaded. Memory may be short for the next model.`)
    return { keep: [partnerId] }
  }
  if (!models.unload) return undefined
  try {
    await models.unload(partner.instanceId)
  } catch (e) {
    hooks.warn(`${name} could not be unloaded to make room: ${errText(e)}`)
  }
  hooks.checkStop()
  return undefined
}

/**
 * The slot's model, ready: the loaded instance, or loaded now with its saved Writing load settings. With two models,
 * the other one is kept when both fit in memory together and unloaded first when they do not.
 */
export async function loadSlotModel(models: WritingModels, pick: SlotPick, hooks: SlotLoadHooks): Promise<WritingModel> {
  if (pick.refusal) throw new Error(pick.refusal)
  let inst = models.ready(pick.modelId)
  if (inst) return inst
  if (pick.modelId === null) throw hooks.none()
  hooks.waiting?.()
  try {
    const opts = await partnerOptions(models, pick, hooks)
    // Called exactly as before 0.61.0 (two arguments) unless there is something to keep.
    inst = opts ? await models.ensure(pick.modelId, 'writing', opts) : await models.ensure(pick.modelId, 'writing')
  } catch (e) {
    hooks.checkStop()
    throw hooks.loadFailed(errText(e), pick)
  }
  return inst
}
