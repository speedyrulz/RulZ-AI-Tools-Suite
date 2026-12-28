// The mix optimizer: a TypeScript port of the mqo dashboard's (dashboard/index.html, about lines 2000-2340 and 2440-2480:
// normalizeReport, scoreCandidates, getInitialUnpinnedFormat, computeAssignments, computeEstimates and the recipe
// writer, plus layerTargets to nvfp4Only: the three-format search of 0.6.0), with the same results, checked against the dashboard's own script (golden files made by running it) and
// mqo's optimize.py (vram_target), including its two rules about scores (see nvfp4HeldBack). JS number semantics are kept on purpose (toFixed, sort comparators, `|| 0`).
// Pure: no Node, no DOM. Used by the renderer (live sliders) and the main process (building a mix).
import type { QuantFormat, QuantOptimizerSettings, QuantReport, QuantReportLayer } from './quant'

/**
 * The dashboard's starting values for a new mix: budget 0.45, int8 protection threshold 0.0018, speed weight 0.25
 * (its initial `state`). targetGb is 0 here: the dashboard starts at 6.5 GB for its example model, which means nothing
 * for another model, so the UI fills in a size from the report when the user picks vram_target.
 */
export const DEFAULT_OPTIMIZER_SETTINGS: QuantOptimizerSettings = {
  mode: 'error_budget',
  budget: 0.45,
  targetGb: 0,
  speedWeight: 0.25,
  int8Threshold: 0.0018,
  pins: {}
}

export interface MixAssignment {
  /** Format per layer name, for every layer of the report. */
  assignments: Record<string, QuantFormat>
  /** Plain sentences as the dashboard shows them: budget below the minimum (error_budget) or target not reached
   *  (vram_target), then "speed ignored" when timing is missing, then the layers kept out of nvfp4 (and w6a8). Empty when there is nothing to say. */
  notes: string[]
  /** The speed weight that was really used (0 when timing is missing). */
  effectiveSpeedWeight: number
}

export interface MixEstimate {
  /** Estimated file size: non_quantizable_bytes + each layer in its format. */
  bytes: number
  /** The same model left as stored. */
  bf16Bytes: number
  /** baseline_step_ms minus the layer time saved; null without timing. */
  stepMs: number | null
  baselineStepMs: number | null
  /** Sum of rel_mse of the assigned formats (bf16 = 0): a ranking aid, not a promise. */
  sumRelMse: number
  /** The w6a8 key is there only when a layer got w6a8. */
  counts: Record<Exclude<QuantFormat, 'w6a8'>, number> & { w6a8?: number }
  /** Layers assigned nvfp4 whose own timing is slower in nvfp4 than in int8 (the dashboard's count). */
  slowerLayers: number
  /** The same count for w6a8; only there when it is not 0. */
  slowerW6a8Layers?: number
}

const KNOWN_FORMATS: QuantFormat[] = ['bf16', 'int8_convrot', 'w6a8', 'nvfp4']

/** The formats the optimizer moves layers to, the larger first (the order of a layer's two steps). */
type Target = 'w6a8' | 'nvfp4'
const TARGETS: Target[] = ['w6a8', 'nvfp4']

function isNum(x: unknown): x is number {
  return typeof x === 'number' && isFinite(x)
}

function fmtGB(bytes: unknown): string {
  if (!isNum(bytes)) return '-'
  return (bytes / 1e9).toFixed(2) + ' GB'
}

function getLayerError(layer: QuantReportLayer, fmt: QuantFormat): number {
  if (fmt === 'bf16') return 0
  const e = layer.error && layer.error[fmt]
  return e && isNum(e.rel_mse) ? e.rel_mse : 0
}

type Metric = 'rel_mse' | 'model_mse'

function hasScore(layer: QuantReportLayer, fmt: QuantFormat, metric: Metric): boolean {
  return fmt === 'bf16' || isNum(layer.error?.[fmt]?.[metric])
}

function getLayerScore(layer: QuantReportLayer, fmt: QuantFormat, metric: Metric): number {
  return fmt === 'bf16' ? 0 : hasScore(layer, fmt, metric) ? (layer.error[fmt]![metric] as number) : 0
}

/** The score a vram_target mix ranks by, as optimize.py's metric "auto": model_mse when any layer has one, else rel_mse. */
function rankingMetric(layers: QuantReportLayer[]): Metric {
  const found = layers.some((l) => Object.values(l.error ?? {}).some((e) => isNum((e as { model_mse?: unknown } | null)?.model_mse)))
  return found ? 'model_mse' : 'rel_mse'
}

/**
 * Why the optimizer itself never moves this layer to `fmt` (w6a8 or nvfp4; a pin still can), as optimize.py: its error
 * was measured on made-up inputs, or the mix ranks by model_mse and the layer has none. null = it may move.
 */
function heldBack(layer: QuantReportLayer, startFmt: QuantFormat, fmt: Target, metric: Metric): 'synthetic' | 'no-score' | null {
  if (layer.error_source === 'synthetic') return 'synthetic'
  if (metric === 'model_mse' && !(hasScore(layer, fmt, metric) && hasScore(layer, startFmt, metric))) return 'no-score'
  return null
}

/** `formats` names what was held: "nvfp4", or "w6a8 or nvfp4" for a report with w6a8. */
function heldBackNote(held: Record<'synthetic' | 'no-score', number>, formats: string): string {
  const n = (count: number): string => count + (count === 1 ? ' layer was' : ' layers were')
  return [
    held.synthetic ? n(held.synthetic) + ' not considered for ' + formats + ': the workflow never ran them, so their error was measured on made-up inputs. Pin a layer to ' + formats + ' to use it anyway.' : '',
    held['no-score'] ? n(held['no-score']) + ' not considered for ' + formats + ': the report has no model_mse for them.' : ''
  ]
    .filter(Boolean)
    .join(' ')
}

function getLayerBytes(layer: QuantReportLayer, fmt: QuantFormat): number {
  const b = layer.bytes && layer.bytes[fmt]
  return isNum(b) ? b : 0
}

/** JS `x || 0` for the report's byte total. */
function nonQuantBytes(report: QuantReport): number {
  return (report.non_quantizable_bytes as number) || 0
}

/**
 * Layers whose width ComfyUI reads to recognise the model (comfy/model_detection.py). nvfp4 stores two numbers in a byte,
 * so the stored width is half (w6a8: three quarters), and ComfyUI then answers "Could not detect model type" for the whole file:
 * - label_emb.0.0 and the first block's attn2.to_k of SD / SDXL models (tried with every 2D layer of an SDXL model against
 *   ComfyUI's own code: these two, alone, break it; the same layer of the later input blocks is left out with them, and
 *   so is its name in a diffusers-format UNet, down_blocks.N.attentions.N...),
 * - blocks.0.norm1.linear of CogVideoX.
 * int8 keeps the width. The same test found no such layer in MOSS-Image, Krea2 and Kandinsky ImageSR models; the other
 * model types are recognised by layers the engine never quantizes (embedders, in and out layers), as far as read.
 */
const WIDTH_LAYERS = /(?:^|\.)(?:label_emb\.0\.0|input_blocks\.\d+\.1\.transformer_blocks\.0\.attn2\.to_k|down_blocks\.\d+\.attentions\.\d+\.transformer_blocks\.0\.attn2\.to_k|blocks\.0\.norm1\.linear)$/

/** The formats a layer may really get: `allowed` without w6a8 and nvfp4 where those would stop ComfyUI from loading the
 *  file (unchanged when nothing else is allowed). */
export function loadableFormats(name: string, allowed: QuantFormat[]): QuantFormat[] {
  if (!WIDTH_LAYERS.test(name)) return allowed
  const kept = allowed.filter((f) => !(TARGETS as QuantFormat[]).includes(f))
  return kept.length ? kept : allowed
}

/**
 * Checks and normalises a parsed report.json (throws an Error with a plain message when it is not usable). Returns a
 * normalised copy (the input is not changed); unknown fields are kept. Use reportWarnings for the soft problems.
 */
export function normalizeReport(raw: unknown): QuantReport {
  const obj = raw as Record<string, unknown> | null
  if (!obj || typeof obj !== 'object' || obj.schema !== 'mqo/1' || obj.kind !== 'report' || !Array.isArray(obj.layers)) {
    throw new Error('Invalid report.json: expected "schema": "mqo/1", "kind": "report", and a "layers" array.')
  }
  if (obj.layers.length === 0) throw new Error('Invalid report.json: "layers" is empty.')
  const seen = new Set<string>()
  const layers: QuantReportLayer[] = []
  for (let i = 0; i < obj.layers.length; i++) {
    const src = obj.layers[i] as Record<string, unknown> | null
    if (!src || typeof src !== 'object' || typeof src.name !== 'string' || !src.name) {
      throw new Error('Invalid report.json: layer #' + (i + 1) + ' has no "name".')
    }
    if (seen.has(src.name)) throw new Error('Invalid report.json: duplicate layer name "' + src.name + '".')
    seen.add(src.name)
    if (!Array.isArray(src.allowed)) throw new Error('Invalid report.json: layer "' + src.name + '" has no "allowed" array.')
    const allowed: QuantFormat[] = []
    for (const a of src.allowed) {
      if (KNOWN_FORMATS.includes(a as QuantFormat) && !allowed.includes(a as QuantFormat)) allowed.push(a as QuantFormat)
    }
    if (!allowed.length) throw new Error('Invalid report.json: layer "' + src.name + '" allows no known format.')
    const l = { ...src } as Record<string, unknown>
    l.allowed = loadableFormats(src.name, allowed)
    l.block = typeof l.block === 'string' && l.block ? l.block : 'other'
    l.kind = typeof l.kind === 'string' && l.kind ? l.kind : 'other'
    if (!isNum(l.params)) l.params = 0
    if (!isNum(l.calls_per_step)) l.calls_per_step = 1
    if (!Array.isArray(l.shape)) l.shape = null
    if (!l.bytes || typeof l.bytes !== 'object') l.bytes = {}
    if (!l.error || typeof l.error !== 'object') l.error = {}
    layers.push(l as unknown as QuantReportLayer)
  }
  return { ...obj, layers } as unknown as QuantReport
}

/** The dashboard's soft warnings for a normalised report (missing numbers, no baseline, offloaded baseline). */
export function reportWarnings(report: QuantReport): string[] {
  let missingData = 0
  let noTime = 0
  for (const l of report.layers) {
    let layerMissing = false
    for (const f of l.allowed) {
      if (!isNum(l.bytes[f])) layerMissing = true
      if (f !== 'bf16' && !(l.error[f] && isNum(l.error[f]!.rel_mse))) layerMissing = true
    }
    if (layerMissing) missingData++
    const t = l.time_ms
    if (!t || typeof t !== 'object' || !isNum(t.bf16)) {
      noTime++
    } else {
      for (const f of l.allowed) {
        if (!isNum(t[f])) {
          noTime++
          break
        }
      }
    }
  }
  const warnings: string[] = []
  if (missingData) {
    warnings.push(
      missingData +
        ' layer(s) lack bytes or rel_mse for an allowed format; missing values count as 0, so size and error estimates are unreliable.'
    )
  }
  if (!isNum(report.baseline_step_ms) || report.baseline_step_ms <= 0) {
    warnings.push(
      'No usable baseline_step_ms: step-time estimate is off; layer time is shown instead when timing is available for the current mix.'
    )
  } else if (noTime) {
    warnings.push(noTime + ' layer(s) have no complete time_ms: step-time estimate is off.')
  }
  if (baselineHasOffload(report)) {
    warnings.push(
      'About ' +
        fmtGB(report.baseline_offloaded_bytes) +
        ' of the model was not on the GPU when the baseline step was timed. That time probably includes moving weights between RAM and VRAM, so the step estimate for a mix that fits in VRAM is probably pessimistic.'
    )
  }
  return warnings
}

/** True when the baseline step was timed with weights offloaded (the dashboard's "pessimistic step" case). */
export function baselineHasOffload(report: QuantReport): boolean {
  const bf16Bytes = nonQuantBytes(report) + report.layers.reduce((sum, l) => sum + getLayerBytes(l, 'bf16'), 0)
  return (
    isNum(report.baseline_step_ms) &&
    report.baseline_step_ms > 0 &&
    isNum(report.baseline_offloaded_bytes) &&
    report.baseline_offloaded_bytes > bf16Bytes * 0.01
  )
}

interface Candidate {
  layer: QuantReportLayer
  startFmt: QuantFormat
  /** The formats the layer can move to (w6a8 before nvfp4); the records below are filled for these. */
  targets: Target[]
  saved: Record<Target, number>
  err: Record<Target, number>
  time: Record<Target, number>
  /** The cost of the move (vram_target) or its benefit (error_budget). */
  value: Record<Target, number>
}

/** One step of a layer's path: to w6a8 or nvfp4 from the start, or from w6a8 on to nvfp4. */
interface Step {
  cand: Candidate
  to: Target
  before: Step | null
  after: Step | null
  taken: boolean
  pos: number
  score: number
  saved: number
  cost: number
  err: number
}

interface SearchResult {
  moved: Map<string, Target>
  /** The summed cost (or benefit) of the chosen formats. */
  J: number
}

/** The formats this layer can move to. w6a8 needs real measurements: a missing size or score would make it look free. */
function layerTargets(layer: QuantReportLayer, startFmt: QuantFormat, startBytes: number, metric: Metric): Target[] {
  return TARGETS.filter((f) => {
    if (f === startFmt || !layer.allowed.includes(f) || !(startBytes - getLayerBytes(layer, f) > 0)) return false
    return f !== 'w6a8' || (isNum(layer.bytes && layer.bytes[f]) && hasScore(layer, f, metric))
  })
}

/** Adds the layer with its targets, less the ones it is held from. errorOf(f) = added error. */
function addCandidate(
  candidates: Candidate[],
  layer: QuantReportLayer,
  startFmt: QuantFormat,
  targets: Target[],
  metric: Metric,
  held: Record<'synthetic' | 'no-score', number>,
  errorOf: (f: Target) => number
): void {
  if (!targets.length) return
  const kept = targets.filter((f) => !heldBack(layer, startFmt, f, metric))
  if (!kept.length) {
    held[heldBack(layer, startFmt, targets[0], metric)!]++
    return
  }
  const c: Candidate = {
    layer,
    startFmt,
    targets: kept,
    saved: { w6a8: 0, nvfp4: 0 },
    err: { w6a8: 0, nvfp4: 0 },
    time: { w6a8: 0, nvfp4: 0 },
    value: { w6a8: 0, nvfp4: 0 }
  }
  for (const f of kept) {
    c.saved[f] = getLayerBytes(layer, startFmt) - getLayerBytes(layer, f)
    c.err[f] = errorOf(f)
  }
  candidates.push(c)
}

/** Dashboard scoreCandidates: fills `value` per target and returns the speed weight used plus the speed note. */
function scoreCandidates(
  candidates: Candidate[],
  mode: 'error_budget' | 'vram_target',
  speedWeightIn: number
): { weight: number; speedNote: string } {
  let bytes = 0
  let error = 0
  let time = 0
  let missing = 0
  const most = (c: Candidate, of: Record<Target, number>): number => Math.max(...c.targets.map((f) => Math.abs(of[f])))
  for (const c of candidates) {
    bytes += most(c, c.saved)
    error += most(c, c.err)
    const t = c.layer.time_ms
    if (!t || !isNum(t[c.startFmt]) || !c.targets.every((f) => isNum(t[f]))) {
      missing++
      for (const f of c.targets) c.time[f] = 0
    } else {
      const calls = isNum(c.layer.calls_per_step) ? c.layer.calls_per_step : 1
      for (const f of c.targets) c.time[f] = calls * (t[c.startFmt]! - t[f]!)
      time += most(c, c.time)
    }
  }
  const speedWeight = isNum(speedWeightIn) ? Math.max(0, Math.min(0.9, speedWeightIn)) : 0
  const weight = missing || !time ? 0 : speedWeight
  const speedNote =
    missing && speedWeight > 0 ? 'Speed was ignored: timing is missing for ' + missing + ' candidate layer(s).' : ''
  for (const c of candidates) {
    for (const f of c.targets) {
      if (mode === 'error_budget') {
        c.value[f] = weight === 0 ? c.saved[f] : (1 - weight) * (bytes ? c.saved[f] / bytes : 0) + weight * (time ? c.time[f] / time : 0)
      } else {
        c.value[f] = weight === 0 ? c.err[f] : (1 - weight) * (error ? c.err[f] / error : 0) - weight * (time ? c.time[f] / time : 0)
      }
    }
  }
  return { weight, speedNote }
}

/** vram_target: the formats one layer goes through, in order (one or two of its targets). */
function vramPath(c: Candidate): Target[] {
  if (c.targets.length === 1) return c.targets
  const [a, b] = c.targets
  const { saved, value: cost } = c
  if (saved[a] >= saved[b]) return [cost[a] < cost[b] ? a : b] // w6a8 not larger than nvfp4: the cheaper one
  const s1 = cost[a] / saved[a]
  const s2 = (cost[b] - cost[a]) / (getLayerBytes(c.layer, a) - getLayerBytes(c.layer, b))
  return s1 < s2 ? [a, b] : [b]
}

/** error_budget: the same, leaving out targets with no benefit. */
function budgetPath(c: Candidate): Target[] {
  const ben = c.value
  const err = c.err
  const options = c.targets.filter((f) => ben[f] > 0)
  if (options.length < 2) return options
  const [a, b] = options
  const scoreA = ben[a] / Math.max(err[a], 1e-12)
  const scoreB = ben[b] / Math.max(err[b], 1e-12)
  if (err[a] < err[b] && ben[a] < ben[b] && scoreA > (ben[b] - ben[a]) / Math.max(err[b] - err[a], 1e-12)) return [a, b]
  return [scoreA > scoreB ? a : b]
}

/** The paths as steps, in (layer order, step order). */
function makeSteps(candidates: Candidate[], paths: Target[][], mode: 'error_budget' | 'vram_target'): Step[] {
  const steps: Step[] = []
  candidates.forEach((c, i) => {
    let prev: Step | null = null
    for (const f of paths[i]) {
      const step: Step = { cand: c, to: f, before: prev, after: null, taken: false, pos: 0, score: 0, saved: 0, cost: 0, err: 0 }
      if (mode === 'error_budget') {
        step.err = prev ? c.err[f] - c.err[prev.to] : c.err[f]
        step.score = (prev ? c.value[f] - c.value[prev.to] : c.value[f]) / Math.max(step.err, 1e-12)
      } else {
        step.saved = prev ? getLayerBytes(c.layer, prev.to) - getLayerBytes(c.layer, f) : c.saved[f]
        step.cost = prev ? c.value[f] - c.value[prev.to] : c.value[f]
        step.score = step.cost / step.saved
      }
      if (prev) prev.after = step
      steps.push(step)
      prev = step
    }
  })
  return steps
}

/** Tries the steps in list order, each once its earlier step is taken. A second step can rank ahead of its first one;
 *  it is then tried right after it. */
function walkSteps(steps: Step[], done: () => boolean, take: (s: Step) => void): void {
  steps.forEach((s, i) => {
    s.pos = i
  })
  for (const s of steps) {
    if (done()) break
    if (s.before && !s.before.taken) continue
    take(s)
    const n = s.after
    if (s.taken && n && n.pos < s.pos && !done()) take(n)
  }
}

/** The format of every moved layer, and J = the summed cost (or benefit) of those formats. */
function searchResult(candidates: Candidate[], steps: Step[]): SearchResult {
  const moved = new Map<string, Target>()
  for (const s of steps) {
    if (s.taken && !(s.after && s.after.taken)) moved.set(s.cand.layer.name, s.to)
  }
  let J = 0
  for (const c of candidates) {
    const f = moved.get(c.layer.name)
    if (f) J += c.value[f]
  }
  return { moved, J }
}

function searchVram(candidates: Candidate[], paths: Target[][], currentBytes: number, targetBytes: number, weight: number): SearchResult & { bytes: number } {
  const steps = makeSteps(candidates, paths, 'vram_target')
  steps.sort(
    weight === 0
      ? (a, b) => a.score - b.score
      : (a, b) => {
          if (a.cost <= 0 !== b.cost <= 0) return a.cost <= 0 ? -1 : 1
          return a.cost <= 0 ? a.cost - b.cost : a.score - b.score
        }
  )
  let bytes = currentBytes
  walkSteps(
    steps,
    () => bytes <= targetBytes,
    (s) => {
      s.taken = true
      bytes -= s.saved
    }
  )
  if (weight > 0) {
    // Give back, the most costly first, each layer's last step while the size still fits. Giving back a second step
    // makes the first one the layer's last, so it joins the queue. A step that does not fit never will (the size only grows).
    const order = (a: Step, b: Step): number => b.cost - a.cost || a.pos - b.pos
    const queue = steps.filter((s) => s.taken && s.cost > 0 && !(s.after && s.after.taken)).sort(order)
    for (let i = 0; i < queue.length; i++) {
      const s = queue[i]
      if (!(bytes + s.saved <= targetBytes)) continue
      s.taken = false
      bytes += s.saved
      const p = s.before
      if (p && p.cost > 0) {
        let j = i + 1
        while (j < queue.length && order(queue[j], p) < 0) j++
        queue.splice(j, 0, p)
      }
    }
  }
  return { ...searchResult(candidates, steps), bytes }
}

function searchBudget(candidates: Candidate[], paths: Target[][], currentError: number, budget: number): SearchResult {
  const steps = makeSteps(candidates, paths, 'error_budget')
  steps.sort((a, b) => b.score - a.score)
  let error = currentError
  walkSteps(
    steps,
    () => false,
    (s) => {
      const nextErr = error + s.err
      if (nextErr <= budget + 1e-12) {
        s.taken = true
        error = nextErr
      }
    }
  )
  return searchResult(candidates, steps)
}

const usesW6a8 = (paths: Target[][]): boolean => paths.some((p) => p.includes('w6a8'))
const nvfp4Paths = (list: Candidate[]): Target[][] => list.map(() => ['nvfp4'])

function getInitialUnpinnedFormat(layer: QuantReportLayer, applyThreshold: boolean, int8Threshold: number): QuantFormat {
  const canInt8 = layer.allowed.includes('int8_convrot')
  const canBf16 = layer.allowed.includes('bf16')
  let fmt: QuantFormat = canInt8 ? 'int8_convrot' : canBf16 ? 'bf16' : layer.allowed[0]
  if (applyThreshold && fmt === 'int8_convrot' && canBf16) {
    if (getLayerError(layer, 'int8_convrot') > int8Threshold) fmt = 'bf16'
  }
  return fmt
}

export function computeAssignments(report: QuantReport, settings: QuantOptimizerSettings): MixAssignment {
  const layers = report.layers
  const pins = settings.pins || {}
  const assign: Record<string, QuantFormat> = {}
  let mainNote = ''
  let speed: { weight: number; speedNote: string }
  const held = { synthetic: 0, 'no-score': 0 }
  // Only a report that lists w6a8 has it named in the notes.
  const smaller = layers.some((l) => l.allowed.includes('w6a8')) ? 'w6a8 or nvfp4' : 'nvfp4'

  if (settings.mode === 'error_budget') {
    // The budget and the threshold are sums of rel_mse, so this mode never uses model_mse.
    const budget = settings.budget
    let currentError = 0
    const candidates: Candidate[] = []
    for (const l of layers) {
      const pinned = pins[l.name]
      if (pinned && l.allowed.includes(pinned)) {
        assign[l.name] = pinned
        currentError += getLayerError(l, pinned)
        continue
      }
      const startFmt = getInitialUnpinnedFormat(l, true, settings.int8Threshold)
      assign[l.name] = startFmt
      const startErr = getLayerError(l, startFmt)
      currentError += startErr
      // Movable: int8 layers, and layers that sit at bf16 only because int8 is not allowed.
      // Layers sent to bf16 by the int8 protection threshold stay at bf16 (intended).
      const movable = startFmt === 'int8_convrot' || (startFmt === 'bf16' && !l.allowed.includes('int8_convrot'))
      if (movable) {
        const targets = layerTargets(l, startFmt, getLayerBytes(l, startFmt), 'rel_mse')
        addCandidate(candidates, l, startFmt, targets, 'rel_mse', held, (f) => Math.max(0, getLayerError(l, f) - startErr))
      }
    }
    const startTotal = currentError
    if (startTotal > budget + 1e-12) {
      mainNote =
        'Budget ' +
        budget.toFixed(4) +
        ' is below the minimum achievable error ' +
        startTotal.toFixed(4) +
        ' (the starting assignment: int8_convrot, bf16 where int8 is not allowed or above the protection threshold, plus pinned layers). ' +
        'No layer can move to ' + smaller + '. Raise the budget to at least ' +
        startTotal.toFixed(4) +
        ', lower the int8 protection threshold, or release pins.'
    }
    speed = scoreCandidates(candidates, 'error_budget', settings.speedWeight)
    const paths = candidates.map(budgetPath)
    let result = searchBudget(candidates, paths, currentError, budget)
    if (usesW6a8(paths)) {
      // Keep w6a8 only if it beats the mix without it. Only layers whose nvfp4 has a benefit, as without w6a8.
      const list = candidates.filter((c) => c.targets.includes('nvfp4') && c.value.nvfp4 > 0)
      const plain = searchBudget(list, nvfp4Paths(list), currentError, budget)
      if (plain.J >= result.J) result = plain
    }
    result.moved.forEach((f, name) => {
      assign[name] = f
    })
  } else {
    // vram_target mode
    const metric = rankingMetric(layers)
    let currentBytes = nonQuantBytes(report)
    const candidates: Candidate[] = []
    for (const l of layers) {
      const pinned = pins[l.name]
      if (pinned && l.allowed.includes(pinned)) {
        assign[l.name] = pinned
        currentBytes += getLayerBytes(l, pinned)
        continue
      }
      const startFmt = getInitialUnpinnedFormat(l, false, settings.int8Threshold)
      assign[l.name] = startFmt
      const startBytes = getLayerBytes(l, startFmt)
      currentBytes += startBytes
      addCandidate(candidates, l, startFmt, layerTargets(l, startFmt, startBytes, metric), metric, held, (f) =>
        Math.max(0, getLayerScore(l, f, metric) - getLayerScore(l, startFmt, metric))
      )
    }
    // Move the best-scoring steps (to w6a8 or nvfp4) until size <= target
    speed = scoreCandidates(candidates, 'vram_target', settings.speedWeight)
    const targetBytes = settings.targetGb * 1e9
    const paths = candidates.map(vramPath)
    let result = searchVram(candidates, paths, currentBytes, targetBytes, speed.weight)
    if (usesW6a8(paths)) {
      // Keep w6a8 only if it beats the mix without it (nvfp4 only, same costs).
      const list = candidates.filter((c) => c.targets.includes('nvfp4'))
      const plain = searchVram(list, nvfp4Paths(list), currentBytes, targetBytes, speed.weight)
      if (plain.bytes <= targetBytes && (result.bytes > targetBytes || plain.J <= result.J)) result = plain
    }
    result.moved.forEach((f, name) => {
      assign[name] = f
    })
    currentBytes = result.bytes
    if (currentBytes > targetBytes) {
      const diffGb = ((currentBytes - targetBytes) / 1e9).toFixed(2)
      // How much do pins hold above their smallest size (nvfp4, or w6a8)?
      let pinExcess = 0
      for (const l of layers) {
        const p = pins[l.name]
        if (!p || !l.allowed.includes(p)) continue
        const start = getInitialUnpinnedFormat(l, false, 0)
        const narrow = TARGETS.filter((f) => l.allowed.includes(f) && (f === 'nvfp4' || isNum(l.bytes && l.bytes[f])) && !heldBack(l, start, f, metric))
        if (narrow.length) pinExcess += Math.max(0, getLayerBytes(l, p) - Math.min(...narrow.map((f) => getLayerBytes(l, f))))
      }
      if (pinExcess > 0 && currentBytes - pinExcess <= targetBytes) {
        mainNote =
          'Target ' +
          settings.targetGb.toFixed(2) +
          ' GB is not reached with the current pins: closest is ' +
          (currentBytes / 1e9).toFixed(2) +
          ' GB (+' +
          diffGb +
          ' GB over target). Releasing pins would free up to ' +
          (pinExcess / 1e9).toFixed(2) +
          ' GB.'
      } else {
        mainNote =
          'Target ' +
          settings.targetGb.toFixed(2) +
          ' GB is below minimum achievable size; closest possible is ' +
          (currentBytes / 1e9).toFixed(2) +
          ' GB (+' +
          diffGb +
          ' GB over target).'
      }
    }
  }
  const notes = [mainNote, speed.speedNote, heldBackNote(held, smaller)].filter(Boolean)
  return { assignments: assign, notes, effectiveSpeedWeight: speed.weight }
}

export function computeEstimates(report: QuantReport, assignments: Record<string, QuantFormat>): MixEstimate {
  const nonQuant = nonQuantBytes(report)
  let mixBytes = nonQuant
  let bf16Bytes = nonQuant
  let sumRelMse = 0
  let timeSavedMs = 0
  let hasTiming = true
  let slowerLayers = 0
  let slowerW6a8Layers = 0
  const counts: MixEstimate['counts'] = { bf16: 0, int8_convrot: 0, nvfp4: 0 }
  for (const l of report.layers) {
    const fmt = assignments[l.name] || l.allowed[0]
    counts[fmt] = (counts[fmt] || 0) + 1
    mixBytes += getLayerBytes(l, fmt)
    bf16Bytes += getLayerBytes(l, 'bf16')
    sumRelMse += getLayerError(l, fmt)
    const t = l.time_ms
    if ((fmt === 'nvfp4' || fmt === 'w6a8') && t && isNum(t.int8_convrot) && isNum(t[fmt]) && t[fmt]! > t.int8_convrot) {
      if (fmt === 'w6a8') slowerW6a8Layers++
      else slowerLayers++
    }
    if (hasTiming) {
      if (t && isNum(t.bf16) && isNum(t[fmt])) {
        const calls = isNum(l.calls_per_step) ? l.calls_per_step : 1
        timeSavedMs += calls * (t.bf16 - t[fmt]!)
      } else {
        hasTiming = false
      }
    }
  }
  const base = report.baseline_step_ms
  const hasBaseline = isNum(base) && base > 0
  const calculatedStep = hasTiming && hasBaseline ? (base as number) - timeSavedMs : null
  return {
    bytes: Math.round(mixBytes),
    bf16Bytes: Math.round(bf16Bytes),
    stepMs: calculatedStep !== null && calculatedStep > 0 ? calculatedStep : null,
    baselineStepMs: hasBaseline ? (base as number) : null,
    sumRelMse,
    counts,
    slowerLayers,
    ...(slowerW6a8Layers ? { slowerW6a8Layers } : {})
  }
}

/**
 * The mqo recipe (schema mqo/1, kind recipe) for a mix, as the dashboard writes it: default_format "bf16", every
 * layer that is not at bf16 listed, mode and params (budget or target_bytes, speed_weight = the effective one),
 * report_sha256, model {name, sha256}, output_name "<outputStem>.safetensors", estimate {bytes, step_ms, sum_rel_mse}.
 */
export function makeRecipe(
  report: QuantReport,
  reportSha256: string,
  settings: QuantOptimizerSettings,
  assignment: MixAssignment,
  outputStem: string
): Record<string, unknown> {
  const est = computeEstimates(report, assignment.assignments)
  const layers: Record<string, QuantFormat> = {}
  for (const l of report.layers) {
    const f = assignment.assignments[l.name]
    if (f && f !== 'bf16') layers[l.name] = f
  }
  const params: Record<string, number> =
    settings.mode === 'error_budget'
      ? { budget: Number(settings.budget.toFixed(4)) }
      : { target_bytes: Math.round(settings.targetGb * 1e9) }
  params.speed_weight = Number(assignment.effectiveSpeedWeight.toFixed(4))
  const model: Record<string, string> = { name: (report.model && report.model.name) || '' }
  if (report.model && typeof report.model.sha256 === 'string' && report.model.sha256) model.sha256 = report.model.sha256
  const recipe: Record<string, unknown> = { schema: 'mqo/1', kind: 'recipe' }
  if (reportSha256) recipe.report_sha256 = reportSha256
  recipe.model = model
  recipe.mode = settings.mode
  recipe.params = params
  recipe.default_format = 'bf16'
  recipe.layers = layers
  recipe.output_name = (outputStem.trim() || 'model_mqo_mix') + '.safetensors'
  recipe.estimate = {
    bytes: est.bytes,
    step_ms: est.stepMs !== null ? Number(est.stepMs.toFixed(1)) : null,
    sum_rel_mse: Number(est.sumRelMse.toFixed(5))
  }
  return recipe
}
