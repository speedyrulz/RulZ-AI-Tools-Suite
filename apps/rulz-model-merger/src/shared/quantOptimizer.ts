// The mix optimizer: a TypeScript port of the mqo dashboard's (dashboard/index.html, about lines 2000-2340 and 2440-2480:
// normalizeReport, scoreCandidates, getInitialUnpinnedFormat, computeAssignments, computeEstimates and the recipe
// writer), with the same results, checked against the dashboard's own script (golden files made by running it) and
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
   *  (vram_target), then "speed ignored" when timing is missing, then the layers kept out of nvfp4. Empty when there is nothing to say. */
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
  counts: Record<QuantFormat, number>
  /** Layers assigned nvfp4 whose own timing is slower in nvfp4 than in int8 (the dashboard's count). */
  slowerLayers: number
}

const KNOWN_FORMATS: QuantFormat[] = ['bf16', 'int8_convrot', 'nvfp4']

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
 * Why the optimizer itself never moves this layer to nvfp4 (a pin still can), as optimize.py: its error was measured on
 * made-up inputs, or the mix ranks by model_mse and the layer has none. null = it may move.
 */
function nvfp4HeldBack(layer: QuantReportLayer, startFmt: QuantFormat, metric: Metric): 'synthetic' | 'no-score' | null {
  if (layer.error_source === 'synthetic') return 'synthetic'
  if (metric === 'model_mse' && !(hasScore(layer, 'nvfp4', metric) && hasScore(layer, startFmt, metric))) return 'no-score'
  return null
}

function heldBackNote(held: Record<'synthetic' | 'no-score', number>): string {
  const n = (count: number): string => count + (count === 1 ? ' layer was' : ' layers were')
  return [
    held.synthetic ? n(held.synthetic) + ' not considered for nvfp4: the workflow never ran them, so their error was measured on made-up inputs. Pin a layer to nvfp4 to use it anyway.' : '',
    held['no-score'] ? n(held['no-score']) + ' not considered for nvfp4: the report has no model_mse for them.' : ''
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
 * so the stored width is half, and ComfyUI then answers "Could not detect model type" for the whole file:
 * - label_emb.0.0 and the first block's attn2.to_k of SD / SDXL models (tried with every 2D layer of an SDXL model against
 *   ComfyUI's own code: these two, alone, break it; the same layer of the later input blocks is left out with them, and
 *   so is its name in a diffusers-format UNet, down_blocks.N.attentions.N...),
 * - blocks.0.norm1.linear of CogVideoX.
 * int8 keeps the width. The same test found no such layer in MOSS-Image, Krea2 and Kandinsky ImageSR models; the other
 * model types are recognised by layers the engine never quantizes (embedders, in and out layers), as far as read.
 */
const WIDTH_LAYERS = /(?:^|\.)(?:label_emb\.0\.0|input_blocks\.\d+\.1\.transformer_blocks\.0\.attn2\.to_k|down_blocks\.\d+\.attentions\.\d+\.transformer_blocks\.0\.attn2\.to_k|blocks\.0\.norm1\.linear)$/

/** The formats a layer may really get: `allowed` without nvfp4 where that would stop ComfyUI from loading the file. */
export function loadableFormats(name: string, allowed: QuantFormat[]): QuantFormat[] {
  return allowed.length > 1 && WIDTH_LAYERS.test(name) ? allowed.filter((f) => f !== 'nvfp4') : allowed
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
  bytesSaved: number
  errAdded: number
  startFmt: QuantFormat
  timeSaved: number
  score: number
  cost: number
  skip: boolean
}

/** Dashboard scoreCandidates: sorts `candidates` in place and returns the speed weight used plus the speed note. */
function scoreCandidates(
  candidates: Candidate[],
  mode: 'error_budget' | 'vram_target',
  speedWeightIn: number
): { weight: number; speedNote: string } {
  let bytes = 0
  let error = 0
  let time = 0
  let missing = 0
  for (const c of candidates) {
    bytes += c.bytesSaved
    error += c.errAdded
    const t = c.layer.time_ms
    if (!t || !isNum(t[c.startFmt]) || !isNum(t.nvfp4)) {
      missing++
      c.timeSaved = 0
    } else {
      const calls = isNum(c.layer.calls_per_step) ? c.layer.calls_per_step : 1
      c.timeSaved = calls * (t[c.startFmt]! - t.nvfp4)
      time += Math.abs(c.timeSaved)
    }
  }
  const speedWeight = isNum(speedWeightIn) ? Math.max(0, Math.min(0.9, speedWeightIn)) : 0
  const weight = missing || !time ? 0 : speedWeight
  const speedNote =
    missing && speedWeight > 0 ? 'Speed was ignored: timing is missing for ' + missing + ' candidate layer(s).' : ''
  for (const c of candidates) {
    if (weight === 0) {
      c.score = mode === 'error_budget' ? c.bytesSaved / Math.max(c.errAdded, 1e-12) : c.errAdded / c.bytesSaved
    } else if (mode === 'error_budget') {
      const benefit = (1 - weight) * (bytes ? c.bytesSaved / bytes : 0) + weight * (time ? c.timeSaved / time : 0)
      c.score = benefit / Math.max(c.errAdded, 1e-12)
      c.skip = benefit <= 0
    } else {
      const cost = (1 - weight) * (error ? c.errAdded / error : 0) - weight * (time ? c.timeSaved / time : 0)
      c.cost = cost
      c.score = cost / c.bytesSaved
    }
  }
  candidates.sort(
    mode === 'error_budget'
      ? (a, b) => b.score - a.score
      : weight === 0
        ? (a, b) => a.score - b.score
        : (a, b) => {
            if (a.cost <= 0 !== b.cost <= 0) return a.cost <= 0 ? -1 : 1
            return a.cost <= 0 ? a.cost - b.cost : a.score - b.score
          }
  )
  return { weight, speedNote }
}

function getInitialUnpinnedFormat(layer: QuantReportLayer, applyThreshold: boolean, int8Threshold: number): QuantFormat {
  const canInt8 = layer.allowed.includes('int8_convrot')
  const canBf16 = layer.allowed.includes('bf16')
  let fmt: QuantFormat = canInt8 ? 'int8_convrot' : canBf16 ? 'bf16' : layer.allowed[0]
  if (applyThreshold && fmt === 'int8_convrot' && canBf16) {
    if (getLayerError(layer, 'int8_convrot') > int8Threshold) fmt = 'bf16'
  }
  return fmt
}

function newCandidate(layer: QuantReportLayer, bytesSaved: number, errAdded: number, startFmt: QuantFormat): Candidate {
  return { layer, bytesSaved, errAdded, startFmt, timeSaved: 0, score: 0, cost: 0, skip: false }
}

export function computeAssignments(report: QuantReport, settings: QuantOptimizerSettings): MixAssignment {
  const layers = report.layers
  const pins = settings.pins || {}
  const assign: Record<string, QuantFormat> = {}
  let mainNote = ''
  let speed: { weight: number; speedNote: string }
  const held = { synthetic: 0, 'no-score': 0 }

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
      if (movable && l.allowed.includes('nvfp4')) {
        const bytesSaved = getLayerBytes(l, startFmt) - getLayerBytes(l, 'nvfp4')
        const errAdded = Math.max(0, getLayerError(l, 'nvfp4') - startErr)
        const why = nvfp4HeldBack(l, startFmt, 'rel_mse')
        if (bytesSaved > 0 && why) held[why]++
        else if (bytesSaved > 0) candidates.push(newCandidate(l, bytesSaved, errAdded, startFmt))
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
        'No layer can move to nvfp4. Raise the budget to at least ' +
        startTotal.toFixed(4) +
        ', lower the int8 protection threshold, or release pins.'
    }
    speed = scoreCandidates(candidates, 'error_budget', settings.speedWeight)
    for (const c of candidates) {
      if (c.skip) continue
      const nextErr = currentError + c.errAdded
      if (nextErr <= budget + 1e-12) {
        assign[c.layer.name] = 'nvfp4'
        currentError = nextErr
      }
    }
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
      if (startFmt !== 'nvfp4' && l.allowed.includes('nvfp4')) {
        const bytesSaved = startBytes - getLayerBytes(l, 'nvfp4')
        const errAdded = getLayerScore(l, 'nvfp4', metric) - getLayerScore(l, startFmt, metric)
        const why = nvfp4HeldBack(l, startFmt, metric)
        if (bytesSaved > 0 && why) held[why]++
        else if (bytesSaved > 0) candidates.push(newCandidate(l, bytesSaved, Math.max(0, errAdded), startFmt))
      }
    }
    // Move the best-scoring layers to nvfp4 until size <= target
    speed = scoreCandidates(candidates, 'vram_target', settings.speedWeight)
    const targetBytes = settings.targetGb * 1e9
    for (const c of candidates) {
      if (currentBytes <= targetBytes) break
      assign[c.layer.name] = 'nvfp4'
      currentBytes -= c.bytesSaved
    }
    // Undo moves that cost more than they gain when the target still holds without them.
    if (speed.weight > 0) {
      const moved = candidates.filter((c) => assign[c.layer.name] === 'nvfp4')
      moved.sort((a, b) => b.cost - a.cost)
      for (const c of moved) {
        if (c.cost > 0 && currentBytes + c.bytesSaved <= targetBytes) {
          assign[c.layer.name] = c.startFmt
          currentBytes += c.bytesSaved
        }
      }
    }
    if (currentBytes > targetBytes) {
      const diffGb = ((currentBytes - targetBytes) / 1e9).toFixed(2)
      // How much do pins that are not nvfp4 hold above their nvfp4 size?
      let pinExcess = 0
      for (const l of layers) {
        const p = pins[l.name]
        if (p && l.allowed.includes(p) && p !== 'nvfp4' && l.allowed.includes('nvfp4') && !nvfp4HeldBack(l, getInitialUnpinnedFormat(l, false, 0), metric)) {
          pinExcess += Math.max(0, getLayerBytes(l, p) - getLayerBytes(l, 'nvfp4'))
        }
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
  const notes = [mainNote, speed.speedNote, heldBackNote(held)].filter(Boolean)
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
  const counts: Record<QuantFormat, number> = { bf16: 0, int8_convrot: 0, nvfp4: 0 }
  for (const l of report.layers) {
    const fmt = assignments[l.name] || l.allowed[0]
    counts[fmt] = (counts[fmt] || 0) + 1
    mixBytes += getLayerBytes(l, fmt)
    bf16Bytes += getLayerBytes(l, 'bf16')
    sumRelMse += getLayerError(l, fmt)
    const t = l.time_ms
    if (fmt === 'nvfp4' && t && isNum(t.int8_convrot) && isNum(t.nvfp4) && t.nvfp4 > t.int8_convrot) slowerLayers++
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
    slowerLayers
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
