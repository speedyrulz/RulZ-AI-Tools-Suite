// Pure checks for "Combine fine-tunes": do the files fit together, are the numbers in range, and is there enough disk and
// memory.
import {
  COMBINE_DROP_MAX,
  COMBINE_DROP_MIN,
  COMBINE_KEEP_MAX,
  COMBINE_KEEP_MIN,
  COMBINE_MAX_TUNES,
  COMBINE_MIN_TUNES,
  COMBINE_SEED_MAX,
  COMBINE_WEIGHT_MAX,
  combineMemoryProblem,
  type CombineCheck,
  type CombineInspectRequest
} from '@shared/combine'
import type { ModelFileInfo } from '@shared/merge'
import { comparePair, formatName } from '../merge/inspect'
import type { SafetensorsHeader } from '../models/safetensors'
import { planCombine, type CombinePlan } from './plan'

const GIB = 1024 ** 3
const MIB = 1024 ** 2
const gib = (n: number): string => (n / GIB).toFixed(1)
const ORIGINAL = 'Only bf16, fp16 and fp32 models can be combined. Use the bf16 or fp16 original.'

export interface CombineSource {
  info: ModelFileInfo
  header: SafetensorsHeader | null
}

const inRange = (v: unknown, min: number, max: number): v is number => typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max
export const isKeep = (v: unknown): v is number => inRange(v, COMBINE_KEEP_MIN, COMBINE_KEEP_MAX)
export const isDrop = (v: unknown): v is number => inRange(v, COMBINE_DROP_MIN, COMBINE_DROP_MAX)
export const isSeed = (v: unknown): v is number => inRange(v, 0, COMBINE_SEED_MAX) && Number.isInteger(v)
/** Above 0 also as a float32, which is what the maths uses. */
export const isWeight = (v: unknown): v is number => inRange(v, 0, COMBINE_WEIGHT_MAX) && Math.fround(v) > 0

const RAM_BASE_MIB = 1536
const RAM_PER_TUNE_MIB = 64
/** Private memory of combine_models.py: it works in slices, so the size of the model does not matter. Measured 2026-12-16 in
 *  WSL with its 8 threads (TIES, FLUX.2 Klein 9B): 0.66 GiB with two fine-tunes, 0.77 GiB with five. On Windows, starting
 *  ComfyUI's Python with numpy and torch inside the job's memory limit needs more (2026-12-21, 12 cores, 8 threads,
 *  tests/combine-real.test.ts): two fine-tunes failed in a limit of 1152 MiB and ran in 1280 MiB, five ran in 1344 MiB. The
 *  base leaves about 400 MiB over that. */
export function ramNeeded(tunes: number): number {
  return (RAM_BASE_MIB + RAM_PER_TUNE_MIB * tunes) * MIB
}

/** What is wrong with the numbers of the recipe. Only those the chosen method uses: the page does not show the others. */
export function numberProblems(r: CombineInspectRequest): string[] {
  const problems: string[] = []
  const pct = (v: number): string => `${Math.round(v * 100)}%`
  r.tunes.forEach((t, i) => {
    if (!isWeight(t.weight)) problems.push(`The weight of fine-tune ${i + 1} must be above 0 and at most ${COMBINE_WEIGHT_MAX}.`)
  })
  if (r.method !== 'ties' && r.method !== 'dare') problems.push('Choose TIES or DARE.')
  if (r.method === 'ties' && !isKeep(r.keep)) problems.push(`The share TIES keeps must be from ${pct(COMBINE_KEEP_MIN)} to ${pct(COMBINE_KEEP_MAX)}.`)
  if (r.method === 'dare') {
    if (!isDrop(r.drop)) problems.push(`The share DARE drops must be from ${pct(COMBINE_DROP_MIN)} to ${pct(COMBINE_DROP_MAX)}.`)
    if (!isSeed(r.seed)) problems.push(`The seed must be a whole number from 0 to ${COMBINE_SEED_MAX}.`)
  }
  return problems
}

const upper = (s: string): string => s[0].toUpperCase() + s.slice(1)
const fileName = (i: number): string => (i === 0 ? 'the base model' : `fine-tune ${i}`)
const some = (names: string[]): string => `${names.slice(0, 3).join(', ')}${names.length > 3 ? ', ...' : ''}`
const layersText = (n: number): string => `${n} layer${n === 1 ? '' : 's'}`

function packedName(s: CombineSource, packed: { dtype: string } | null): string | null {
  if (s.info.quantized) return s.info.quantLabel === 'mixed' ? 'quantized (mixed)' : formatName(s.info)
  if (Object.keys(s.info.dtypes).some((d) => d.startsWith('F8'))) return packed ? 'fp8' : null
  return packed ? packed.dtype.toLowerCase() : null
}

export function checkCombine(input: {
  req: CombineInspectRequest
  a: CombineSource | null
  tunes: Array<CombineSource | null>
  diskFreeBytes: number | null
  ramFreeBytes: number | null
}): { check: CombineCheck; plan: CombinePlan | null } {
  const { req, a, tunes } = input
  const problems: string[] = []
  const warnings: string[] = []
  const files = [a, ...tunes]
  if (!a) problems.push('Choose the base model.')
  if (tunes.length < COMBINE_MIN_TUNES) problems.push(`Choose at least ${COMBINE_MIN_TUNES} fine-tunes.`)
  if (tunes.length > COMBINE_MAX_TUNES) problems.push(`At most ${COMBINE_MAX_TUNES} fine-tunes can be combined.`)
  tunes.forEach((t, i) => {
    if (!t) problems.push(`Choose fine-tune ${i + 1}.`)
  })
  const pathOf = (s: CombineSource): string => s.info.name.split(/[\\/]+/).join('/')
  files.forEach((s, i) => {
    const first = s ? files.findIndex((o) => o && pathOf(o) === pathOf(s)) : i
    if (first !== i) problems.push(`${upper(fileName(i))} is the same file as ${fileName(first)}. Choose another model.`)
  })
  problems.push(...numberProblems(req))
  files.forEach((s, i) => {
    if (s && !s.header) problems.push(`${upper(fileName(i))} could not be read${s.info.error ? ` (${s.info.error})` : ''}.`)
  })

  let plan: CombinePlan | null = null
  const read = files.filter((s): s is CombineSource & { header: SafetensorsHeader } => !!s?.header)
  if (a?.header && read.length === files.length && tunes.length > 0) {
    plan = planCombine(req.kind, req.textEncoder, a.header, read.slice(1).map((s) => s.header))
    const packed = read.map((s, i) => packedName(s, i === 0 ? plan!.a.packed : plan!.tunes[i - 1].packed))
    packed.forEach((p, i) => {
      if (p) problems.push(`${upper(fileName(i))} is ${p}. ${ORIGINAL}`)
    })
    const doubles = [plan.a.double, ...plan.tunes.map((t) => t.double)]
    doubles.forEach((d, i) => {
      if (d) problems.push(`${upper(fileName(i))} has two layers that ComfyUI loads under one name (${d}), so it cannot be combined.`)
    })
    if (plan.a.tooLarge) problems.push(`The layer ${plan.a.tooLarge} has too many values to be combined.`)
    plan.tunes.forEach((fit, i) => {
      const name = fileName(i + 1)
      const pair: string[] = []
      comparePair('The base model', a.header!, name, read[i + 1].header, pair, !!(packed[0] || packed[i + 1]))
      problems.push(...pair)
      if (!packed[0] && !packed[i + 1] && pair.length === 0) {
        if (fit.missing.length) problems.push(`${upper(name)} lacks ${layersText(fit.missing.length)} of the base model (${some(fit.missing)}).`)
        if (fit.otherShape.length) problems.push(`${upper(name)} has ${layersText(fit.otherShape.length)} in another shape than the base model (${some(fit.otherShape)}).`)
      }
      // The extra layers of a quantized file are its scales: the sentence above says enough.
      if (fit.extra && pair.length === 0 && !packed[i + 1]) {
        warnings.push(`${upper(name)} has ${layersText(fit.extra)} the base model does not have. ${fit.extra === 1 ? 'It is' : 'They are'} left out.`)
      }
    })
    if (plan.layers === 0 && problems.length === 0) problems.push('The base model has no layers that can be combined.')
    if (plan.textEncoder.use === 'kept') {
      const why = { missing: 'does not have the same text encoder', otherShape: 'has a text encoder of another size', packed: 'has a text encoder that is not bf16, fp16 or fp32' }
      const parts = plan.textEncoder.because.map((b) => `${fileName(b.file)} ${why[b.why]}`)
      warnings.push(`${upper(parts.join(', and '))}. The text encoder is not combined; the base model's is kept.`)
    }
  }
  if (req.kind === 'checkpoint') warnings.push("The VAE is not combined; the base model's is kept.")

  if (req.method === 'ties' && req.keep === 1) {
    warnings.push('TIES keeps 100%: no change is trimmed. Where the fine-tunes pull in different directions, the stronger direction still wins.')
  }
  if (req.method === 'dare') {
    if (req.drop === 0) warnings.push('DARE drops 0%: nothing is dropped, so the changes of all fine-tunes are simply added and the seed has no effect.')
    const sum = req.tunes.reduce((n, t) => n + (isWeight(t.weight) ? t.weight : 0), 0)
    // Weights such as 0.7 + 0.2 + 0.1 add up to a little more than 1 in floating point.
    if (sum > 1 + 1e-9) {
      warnings.push(`DARE adds the changes of the fine-tunes, and your weights add up to ${Number(sum.toFixed(2))}. More than 1 can be too strong; lower the weights if the images look overdone.`)
    }
  }

  const bytes = a?.header?.fileBytes ?? null
  const disk = input.diskFreeBytes
  if (bytes !== null && disk !== null && bytes > disk) {
    problems.push(`The combined model needs ${gib(bytes)} GiB and only ${gib(disk)} GiB is free. Free some space.`)
  }
  const ram = plan ? ramNeeded(tunes.length) : null
  const mem = input.ramFreeBytes
  if (ram !== null && mem !== null) {
    if (ram > mem) problems.push(combineMemoryProblem(ram, mem))
    else if (ram > mem * 0.8) warnings.push(`This needs about ${gib(ram)} GiB of memory and only ${gib(mem)} GiB is free. It may fail if other programs take more.`)
  }
  return {
    check: {
      a: a?.info ?? null,
      tunes: tunes.map((t) => t?.info ?? null),
      problems,
      warnings,
      layers: plan?.layers ?? null,
      estimatedBytes: bytes,
      diskFreeBytes: disk,
      ramNeededBytes: ram,
      ramFreeBytes: mem
    },
    plan
  }
}
