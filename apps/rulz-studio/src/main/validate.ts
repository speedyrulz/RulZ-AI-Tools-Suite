// Checks for values that come from the renderer (or from files the user can edit). Each function returns a clean copy
// or throws an Error with a plain message; nothing here trusts a type, a range or a path.
import {
  CLIP_REF_RE,
  INPUT_REF_RE,
  MAX_SEED,
  PROMPT_STYLE_MAX,
  PROMPT_VARIATIONS_MAX,
  PROMPT_VARIATIONS_MIN,
  TEST_MAX_CELLS,
  type BatchRequest,
  type GpuChoice,
  type JobSettings,
  type ParamKey,
  type PromptHelperAction,
  type PromptHelperRequest,
  type PromptHelperSettings,
  type PromptPattern,
  type PromptSet,
  type SeedMode,
  type TestAxis,
  type TestSpec
} from '@shared/types'
import { DATASET_MAX, type DatasetOptions, type DatasetRequest } from '@shared/datasetExport'
import type { GalleryQuery } from '@shared/gallery'
import type { RetryRequest } from '@shared/ipc'
import type { Person } from '@shared/likeness'
import { LOOK_NAME_MAX, LOOK_TEXT_MAX, type LookInput } from '@shared/looks'
import { PROMPT_BATCH_MAX, WILDCARD_NAME_MAX, cleanLines, wildcardLinesProblem, wildcardNameProblem } from '@shared/wildcards'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'

export const PARAM_KEYS: ParamKey[] = [
  'prompt', 'negative', 'seed', 'steps', 'guidance', 'sampler', 'scheduler', 'width', 'height', 'shift',
  // M3 edits
  'image', 'mask', 'denoise', 'maskGrow', 'maskBlend',
  // M4 video
  'length', 'knots',
  // extending a clip
  'clip'
]
export const MODEL_FOLDERS = ['diffusion_models', 'text_encoders', 'vae', 'checkpoints', 'loras', 'upscale_models']
const SEED_MODES: SeedMode[] = ['random', 'fixed', 'increment']
const MAX_TEXT = 20_000

export function isRecord(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v)
}

export function text(v: unknown, what: string, max = 500, allowEmpty = false): string {
  if (typeof v !== 'string') throw new Error(`${what} must be text.`)
  if (v.length > max) throw new Error(`${what} is too long.`)
  if (!allowEmpty && v.trim() === '') throw new Error(`${what} must not be empty.`)
  return v
}

export function int(v: unknown, what: string, min: number, max: number): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) {
    throw new Error(`${what} must be a whole number from ${min} to ${max}.`)
  }
  return v
}

export function num(v: unknown, what: string, min: number, max: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) {
    throw new Error(`${what} must be a number from ${min} to ${max}.`)
  }
  return v
}

/** An id of a job, picture, batch: letters, digits and . _ - only. */
export function id(v: unknown, what = 'id'): string {
  const s = text(v, what, 120)
  if (!/^[A-Za-z0-9._-]+$/.test(s)) throw new Error(`${what} is not valid.`)
  return s
}

/** A server id: 'launcher:<profile name>', 'manual:<url>' or 'rental:<label>'. */
export function serverId(v: unknown): string {
  const s = text(v, 'The server id', 400)
  if (!/^(?:(?:launcher|manual):|rental:[A-Za-z0-9._-]+$)/.test(s)) throw new Error('The server id is not valid.')
  return s
}

export function stringList(v: unknown, what: string, maxItems: number, maxLen: number): string[] {
  if (!Array.isArray(v) || v.length > maxItems) throw new Error(`${what} must be a list of at most ${maxItems} items.`)
  return v.map((x) => text(x, `Each item of ${what}`, maxLen, true))
}

/** A file name relative to a ComfyUI model folder: no absolute path, no `..`, no drive letters. */
export function modelFile(v: unknown, what = 'The model file'): string {
  const s = text(v, what, 500)
  if (/^[\\/]/.test(s) || /^[A-Za-z]:/.test(s) || s.split(/[\\/]/).includes('..') || s.includes('\0')) {
    throw new Error(`${what} is not a valid file name.`)
  }
  return s
}

export function modelFolder(v: unknown): string {
  const s = text(v, 'The model folder', 40)
  if (!MODEL_FOLDERS.includes(s)) throw new Error(`Unknown model folder "${s}".`)
  return s
}

export function parseJobSettings(v: unknown): JobSettings {
  if (!isRecord(v)) throw new Error('The settings are missing.')
  // also what the phone gets for "use these settings" on such a picture: its values never left this computer
  if (v.recipeId === WORKFLOW_RECIPE_ID || v.workflow !== undefined) {
    throw new Error('This picture was made with a workflow. Run it again from the Workflows page on the computer.')
  }
  const values: JobSettings['values'] = {}
  if (!isRecord(v.values)) throw new Error('The settings have no values.')
  for (const [k, val] of Object.entries(v.values)) {
    if (!PARAM_KEYS.includes(k as ParamKey)) throw new Error(`Unknown setting "${k}".`)
    if ((k === 'image' || k === 'mask') && !(val === '' || (typeof val === 'string' && INPUT_REF_RE.test(val)))) {
      throw new Error(`The ${k} must be a picture stored by RulZ Render.`)
    }
    if (k === 'clip' && !(val === '' || (typeof val === 'string' && CLIP_REF_RE.test(val)))) {
      throw new Error('The clip must be a clip stored by RulZ Render.')
    }
    if (typeof val === 'string') values[k as ParamKey] = text(val, k, MAX_TEXT, true)
    else if (typeof val === 'number' && Number.isFinite(val)) values[k as ParamKey] = val
    else throw new Error(`The value of ${k} must be text or a number.`)
  }
  const models: Record<string, string> = {}
  if (v.models !== undefined) {
    if (!isRecord(v.models)) throw new Error('The model choices are not valid.')
    for (const [slot, file] of Object.entries(v.models)) {
      models[text(slot, 'A model slot', 60)] = modelFile(file)
    }
  }
  const loras: JobSettings['loras'] = []
  if (v.loras !== undefined) {
    if (!Array.isArray(v.loras) || v.loras.length > 32) throw new Error('At most 32 LoRAs can be used.')
    for (const l of v.loras) {
      if (!isRecord(l)) throw new Error('A LoRA entry is not valid.')
      loras.push({
        file: modelFile(l.file, 'The LoRA file'),
        strength: num(l.strength, 'The LoRA strength', -20, 20),
        triggers: stringList(l.triggers ?? [], 'The trigger words', 50, 200)
      })
    }
  }
  return {
    recipeId: text(v.recipeId, 'The recipe id', 100),
    recipeVersion: int(v.recipeVersion, 'The recipe version', 0, 1_000_000),
    variantId: text(v.variantId, 'The variant id', 100),
    values,
    models,
    loras
  }
}

export function parseGpu(v: unknown): string {
  const s = text(v, 'The GPU choice', 400)
  if (s !== 'both') serverId(s)
  return s
}

export function parseBatchRequest(v: unknown): BatchRequest {
  if (!isRecord(v)) throw new Error('The batch request is missing.')
  const seedMode = v.seedMode
  if (typeof seedMode !== 'string' || !SEED_MODES.includes(seedMode as SeedMode)) throw new Error('Unknown seed mode.')
  return {
    settings: parseJobSettings(v.settings),
    count: int(v.count, 'The picture count', 1, 64),
    seedMode: seedMode as SeedMode,
    gpu: parseGpu(v.gpu),
    ...(v.sourceItemId !== undefined && v.sourceItemId !== '' ? { sourceItemId: id(v.sourceItemId, 'The source picture id') } : {})
  }
}

export function parseRetryRequest(v: unknown): RetryRequest {
  if (!isRecord(v)) throw new Error('The retry request is missing.')
  const { jobIds } = v
  if (!Array.isArray(jobIds) || jobIds.length < 1 || jobIds.length > TEST_MAX_CELLS) throw new Error(`The jobs must be a list of 1 to ${TEST_MAX_CELLS} items.`)
  const ids = jobIds.map((x) => id(x, 'The job id'))
  if (new Set(ids).size !== ids.length) throw new Error('A job can be retried only once.')
  return { jobIds: ids, gpu: parseGpu(v.gpu) }
}

export function parseLibraryQuery(v: unknown): GalleryQuery {
  if (!isRecord(v)) throw new Error('The query is missing.')
  const q: GalleryQuery = {}
  for (const k of ['text', 'family', 'recipeId', 'lora', 'model', 'tag'] as const) {
    if (v[k] !== undefined && v[k] !== '') q[k] = text(v[k], k, 300, true)
  }
  if (v.kind !== undefined) {
    if (v.kind !== 'image' && v.kind !== 'grid' && v.kind !== 'video') throw new Error('Unknown picture kind.')
    q.kind = v.kind
  }
  if (v.testId !== undefined && v.testId !== '') q.testId = id(v.testId, 'The test id')
  if (v.batchId !== undefined && v.batchId !== '') q.batchId = id(v.batchId, 'The batch id')
  if (v.minRating !== undefined) q.minRating = int(v.minRating, 'minRating', 0, 5)
  if (v.from !== undefined) q.from = num(v.from, 'from', 0, 1e15)
  if (v.to !== undefined) q.to = num(v.to, 'to', 0, 1e15)
  if (v.sort !== undefined) {
    if (v.sort !== 'newest' && v.sort !== 'oldest' && v.sort !== 'rating') throw new Error('Unknown sort order.')
    q.sort = v.sort
  }
  if (v.offset !== undefined) q.offset = int(v.offset, 'offset', 0, 10_000_000)
  if (v.limit !== undefined) q.limit = int(v.limit, 'limit', 1, 2000)
  return q
}

// ---- LoRA tests (M2) -----------------------------------------------------------------------------------------------------
function numberList(v: unknown, what: string, min: number, max: number, integer = false): number[] {
  if (!Array.isArray(v) || v.length < 1 || v.length > 50) throw new Error(`${what} needs 1 to 50 values.`)
  return v.map((x) => (integer ? int(x, what, min, max) : num(x, what, min, max)))
}

/** One axis of a test, unknown fields dropped. Deeper rules (LoRA index exists, text present...) are validateSpec's. */
export function parseTestAxis(v: unknown): TestAxis {
  if (!isRecord(v)) throw new Error('A test axis is missing.')
  switch (v.kind) {
    case 'loraStrength':
      return { kind: 'loraStrength', loraIndex: int(v.loraIndex, 'The LoRA number', 0, 31), values: numberList(v.values, 'The LoRA strengths', -4, 4) }
    case 'loraFile': {
      const files = stringList(v.files, 'The LoRA files', 50, 500)
      for (const f of files) if (f !== '') modelFile(f, 'A LoRA file')
      if (files.length < 1) throw new Error('The LoRA files need 1 to 50 values.')
      return { kind: 'loraFile', loraIndex: int(v.loraIndex, 'The LoRA number', 0, 31), files }
    }
    case 'variant': {
      const ids = stringList(v.variantIds, 'The model variants', 50, 100)
      if (ids.length < 1) throw new Error('The model variants need 1 to 50 values.')
      return { kind: 'variant', variantIds: ids }
    }
    case 'steps':
      return { kind: 'steps', values: numberList(v.values, 'The steps', 1, 200, true) }
    case 'guidance':
      return { kind: 'guidance', values: numberList(v.values, 'The guidance values', 0, 30) }
    case 'seed':
      return { kind: 'seed', values: numberList(v.values, 'The seeds', 0, MAX_SEED, true) }
    case 'sampler': {
      const values = stringList(v.values, 'The samplers', 50, 100)
      if (values.length < 1) throw new Error('The samplers need 1 to 50 values.')
      return { kind: 'sampler', values }
    }
    case 'promptReplace': {
      const replacements = stringList(v.replacements, 'The replacements', 50, 4000)
      if (replacements.length < 1) throw new Error('The replacements need 1 to 50 values.')
      return { kind: 'promptReplace', find: text(v.find, 'The text to replace', 4000), replacements }
    }
    default:
      throw new Error('Unknown test axis.')
  }
}

export function parseTestSpec(v: unknown): TestSpec {
  if (!isRecord(v)) throw new Error('The test is missing.')
  const spec: TestSpec = {
    name: text(v.name, 'The test name', 80),
    base: parseJobSettings(v.base),
    x: parseTestAxis(v.x),
    seeds: numberList(v.seeds, 'The seeds', 0, MAX_SEED, true).slice(0, 16),
    gpu: parseGpu(v.gpu)
  }
  if (Array.isArray(v.seeds) && v.seeds.length > 16) throw new Error('A test takes at most 16 seeds.')
  if (v.y !== undefined && v.y !== null) spec.y = parseTestAxis(v.y)
  if (v.prompts !== undefined && v.prompts !== null) {
    const prompts = stringList(v.prompts, 'The prompts', 50, 4000)
    if (prompts.length < 1 || prompts.some((p) => p.trim() === '')) throw new Error('A prompt set needs 1 to 50 prompts, none empty.')
    spec.prompts = prompts
  }
  return spec
}

/** How many pictures the page said an extended test renders. */
export function expectedRender(v: unknown): number {
  return int(v, 'The number of pictures to render', 0, TEST_MAX_CELLS)
}

export function parsePromptSet(v: unknown): Omit<PromptSet, 'id'> & { id?: string } {
  if (!isRecord(v)) throw new Error('The prompt set is missing.')
  const prompts = stringList(v.prompts, 'The prompts', 50, 4000)
  if (prompts.length < 1 || prompts.some((p) => p.trim() === '')) throw new Error('A prompt set needs 1 to 50 prompts, none empty.')
  const out: Omit<PromptSet, 'id'> & { id?: string } = { name: text(v.name, 'The prompt set name', 80), prompts }
  if (v.id !== undefined && v.id !== null) out.id = id(v.id, 'The prompt set id')
  return out
}

// ---- prompt helper (M5) ----------------------------------------------------------------------------------------------
/** An http(s) address with no login, query or fragment, as 'scheme://host[:port][/path]' without a trailing slash;
 *  null when it is not one. */
export function normalizeHelperUrl(v: unknown): string | null {
  if (typeof v !== 'string' || v.length > 300) return null
  let u: URL
  try {
    u = new URL(v.trim())
  } catch {
    return null
  }
  if ((u.protocol !== 'http:' && u.protocol !== 'https:') || u.username || u.password || u.search || u.hash || !u.hostname) return null
  return `${u.protocol}//${u.host}${u.pathname.replace(/\/+$/, '')}`
}

export function parsePromptHelperSettings(v: unknown): PromptHelperSettings {
  if (!isRecord(v)) throw new Error('The prompt helper settings are missing.')
  const url = normalizeHelperUrl(v.url)
  if (!url) throw new Error('The LLM Suite address must look like http://127.0.0.1:1234.')
  const model = v.model === undefined || v.model === null ? '' : text(v.model, 'The model', 300, true).trim()
  return { url, model }
}

const HELPER_ACTIONS: PromptHelperAction[] = ['expand', 'rewrite', 'variations']

export function parsePromptHelperRequest(v: unknown): PromptHelperRequest {
  if (!isRecord(v)) throw new Error('The prompt helper request is missing.')
  const action = v.action
  if (typeof action !== 'string' || !HELPER_ACTIONS.includes(action as PromptHelperAction)) throw new Error('Unknown prompt helper action.')
  const rid = text(v.id, 'The request id', 60)
  if (!/^[A-Za-z0-9._-]+$/.test(rid)) throw new Error('The request id is not valid.')
  const prompt = text(v.prompt, 'The prompt', MAX_TEXT)
  if (v.kind !== 'image' && v.kind !== 'video') throw new Error('The prompt kind must be image or video.')
  const out: PromptHelperRequest = { id: rid, action: action as PromptHelperAction, prompt, kind: v.kind }
  if (v.style !== undefined && v.style !== null && v.style !== '') out.style = text(v.style, 'The style note', PROMPT_STYLE_MAX)
  if (action === 'variations') {
    out.count = int(v.count, 'The number of prompts', PROMPT_VARIATIONS_MIN, PROMPT_VARIATIONS_MAX)
  }
  return out
}

/** The prompt text of a wildcard batch and what is needed to make the same picks again (Job.promptPattern). */
export function parsePromptPattern(v: unknown): PromptPattern {
  if (!isRecord(v)) throw new Error('The prompt pattern is not valid.')
  if (v.mode !== 'random' && v.mode !== 'every') throw new Error('The pick mode must be random or every.')
  const seedMode = v.seedMode
  if (typeof seedMode !== 'string' || !SEED_MODES.includes(seedMode as SeedMode)) throw new Error('Unknown seed mode.')
  return {
    text: text(v.text, 'The prompt pattern', MAX_TEXT),
    mode: v.mode,
    seed: int(v.seed, 'The pattern seed', 0, MAX_SEED),
    seedMode: seedMode as SeedMode,
    count: int(v.count, 'The pattern picture count', 1, PROMPT_BATCH_MAX)
  }
}

/** A batch of jobs with their own settings: the prompts of "generate variations" and the pictures of a wildcard batch
 *  (1 to PROMPT_BATCH_MAX). A job may carry the prompt pattern its prompt was picked from. */
export function parsePromptBatch(v: unknown): {
  jobs: { settings: JobSettings; promptPattern?: PromptPattern }[]
  gpu: GpuChoice
  sourceItemId?: string
} {
  if (!isRecord(v)) throw new Error('The batch request is missing.')
  if (!Array.isArray(v.jobs) || v.jobs.length < 1 || v.jobs.length > PROMPT_BATCH_MAX) {
    throw new Error(`A batch of prompts holds 1 to ${PROMPT_BATCH_MAX} jobs.`)
  }
  return {
    jobs: v.jobs.map((j) => ({
      settings: parseJobSettings(isRecord(j) ? j.settings : undefined),
      ...(isRecord(j) && j.promptPattern !== undefined && j.promptPattern !== null ? { promptPattern: parsePromptPattern(j.promptPattern) } : {})
    })),
    gpu: parseGpu(v.gpu),
    // validated like the normal submit path (parseBatchRequest)
    ...(v.sourceItemId !== undefined && v.sourceItemId !== '' ? { sourceItemId: id(v.sourceItemId, 'The source picture id') } : {})
  }
}

/** A look from the window: the settings without seed, prompt, image, mask and clip (those belong to the page, not to a look). */
export function parseLook(v: unknown): LookInput {
  if (!isRecord(v)) throw new Error('The look is missing.')
  const name = text(v.name, 'The look name', 400).trim()
  if (name === '') throw new Error('Give the look a name.')
  if (Array.from(name).length > LOOK_NAME_MAX) throw new Error(`A look name is at most ${LOOK_NAME_MAX} characters.`)
  const settings = parseJobSettings(v.settings)
  for (const k of ['seed', 'prompt', 'image', 'mask', 'clip'] as const) delete settings.values[k]
  return {
    ...(v.id !== undefined && v.id !== null ? { id: id(v.id, 'The look id') } : {}),
    name,
    settings,
    before: v.before === undefined || v.before === null ? '' : text(v.before, 'The text before the prompt', LOOK_TEXT_MAX, true),
    after: v.after === undefined || v.after === null ? '' : text(v.after, 'The text after the prompt', LOOK_TEXT_MAX, true)
  }
}

/** A wildcard list from the window: the name and the lines, checked by the shared rules (lines trimmed, empty ones dropped). */
export function parseWildcardList(v: unknown): { id?: string; name: string; lines: string[] } {
  if (!isRecord(v)) throw new Error('The wildcard list is missing.')
  const name = text(v.name, 'The list name', WILDCARD_NAME_MAX * 4 + 40, true).trim()
  const nameProblem = wildcardNameProblem(name)
  if (nameProblem) throw new Error(nameProblem)
  if (!Array.isArray(v.lines) || v.lines.length > 20_000) throw new Error('The lines must be a list of text.')
  const lines = cleanLines(v.lines.map((l) => text(l, 'Each line', 20_000, true)))
  const linesProblem = wildcardLinesProblem(lines)
  if (linesProblem) throw new Error(linesProblem)
  return { ...(v.id !== undefined && v.id !== null ? { id: id(v.id, 'The list id') } : {}), name, lines }
}

/** PNG bytes from the renderer (structured clone gives a Uint8Array; a Node Buffer is one too). */
export function pngBytes(v: unknown): Uint8Array {
  if (!(v instanceof Uint8Array)) throw new Error('The picture must be PNG bytes.')
  return v
}

/** The kind of a stored input: a picture or a mask. */
export function inputKind(v: unknown): 'image' | 'mask' {
  if (v !== 'image' && v !== 'mask') throw new Error('The input kind must be image or mask.')
  return v
}

/** A person from the window: the shape is checked here, the photo paths (they must come from the dialog) by the service. */
export function parsePersonInput(v: unknown): Omit<Person, 'id'> & { id?: string } {
  if (!isRecord(v)) throw new Error('The person is missing.')
  const paths = (list: unknown, what: string, min: number): string[] => {
    const out = stringList(list, what, 100, 1000)
    if (out.length < min) throw new Error(`${what} must have at least ${min}.`)
    return out
  }
  return {
    ...(v.id !== undefined ? { id: id(v.id, 'The person id') } : {}),
    name: text(v.name, 'The name', 60),
    photos: paths(v.photos, 'The photos', 1),
    bodyPhotos: v.bodyPhotos === undefined ? [] : paths(v.bodyPhotos, 'The body photos', 0)
  }
}

/** The time of the scores drawn on a grid (LikenessResult.at); undefined when not given. */
export function scoresAt(v: unknown): number | undefined {
  if (v === undefined || v === null) return undefined
  return num(v, 'The scores time', 0, Number.MAX_SAFE_INTEGER)
}

export function parseDatasetOptions(v: unknown): DatasetOptions {
  if (!isRecord(v)) throw new Error('The export settings are missing.')
  return { removeWord: text(v.removeWord, 'The word to remove', 200, true) }
}

export function parseDatasetRequest(v: unknown): DatasetRequest {
  if (!isRecord(v)) throw new Error('The export settings are missing.')
  const { ids } = v
  if (!Array.isArray(ids) || ids.length === 0 || ids.length > DATASET_MAX) throw new Error(`The pictures must be a list of 1 to ${DATASET_MAX} items.`)
  if (typeof v.keepText !== 'boolean') throw new Error('Keeping the settings must be true or false.')
  return { ...parseDatasetOptions(v), ids: ids.map((x) => id(x, 'A picture id')), keepText: v.keepText }
}
