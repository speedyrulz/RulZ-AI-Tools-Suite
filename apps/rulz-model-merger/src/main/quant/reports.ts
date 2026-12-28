// File store for measurement reports (mqo report.json) and the mixes saved for each one. One folder per report:
// <userData>/quant/reports/<id>/ holds report.json (the exact text it was added with), mixes.json and meta.json.
// meta.json is written last, so a folder without it is an unfinished add and is skipped by list().
import { createHash, randomBytes, randomInt } from 'node:crypto'
import { mkdir, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises'
import path from 'node:path'
import type { QuantFormat, QuantMix, QuantMixMode, QuantReport, QuantReportLayer, QuantReportMeta } from '@shared/quant'

export interface QuantReportStoreDeps {
  /** <userData>/quant/reports */
  dir: string
  now?: () => number
  newId?: () => string
}

export const MAX_MIXES = 50

const FORMATS: QuantFormat[] = ['bf16', 'int8_convrot', 'w6a8', 'nvfp4']
const MODES: QuantMixMode[] = ['error_budget', 'vram_target']
const ORIGINS = ['measured', 'imported'] as const
const ID_RULE = /^[A-Za-z0-9-]{1,64}$/
const ID_ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789'
const NOT_KNOWN = 'That report is not known.'
const NOT_MQO = 'This file is not an mqo report.'

export class QuantReportStore {
  private readonly dir: string
  private readonly now: () => number
  private readonly newId: () => string
  /** Every write goes through this chain, so two calls never interleave. */
  private queue: Promise<unknown> = Promise.resolve()

  constructor(deps: QuantReportStoreDeps) {
    this.dir = path.resolve(deps.dir)
    this.now = deps.now ?? (() => Date.now())
    this.newId = deps.newId ?? defaultId
  }

  /** Every readable report, newest first by createdAt. A folder whose meta.json or report.json is missing or broken is skipped (never deleted). */
  async list(): Promise<QuantReportMeta[]> {
    let names: string[]
    try {
      names = await readdir(this.dir)
    } catch {
      return []
    }
    const out: QuantReportMeta[] = []
    for (const name of names) {
      if (!isValidId(name)) continue
      const entry = await this.readEntry(name)
      if (entry) out.push(entry.meta)
    }
    return out.sort((a, b) => b.createdAt - a.createdAt)
  }

  /** Throws Error('That report is not known.') for an unknown or invalid id. */
  async get(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> {
    // Queued writes land first, so a reload never reads mixes older than a save that was handed over.
    await this.queue.catch(() => undefined)
    const entry = await this.requireEntry(id)
    const mixes = await this.readMixes(id)
    return { meta: entry.meta, report: entry.report, mixes }
  }

  /** Stores a report from its raw JSON text. Checks it is an mqo report, computes reportSha256 (sha256 hex of the exact text bytes, utf8) and the meta fields, writes report.json (the text exactly as given), mixes.json (empty) and meta.json. Returns the meta. */
  add(text: string, opts: { origin: 'measured' | 'imported'; source: string | null; measureJobId: string | null }): Promise<QuantReportMeta> {
    return this.serial(async () => {
      if (typeof text !== 'string') throw new Error(NOT_MQO)
      const report = parseReport(text)
      if (!(ORIGINS as readonly string[]).includes(opts.origin)) throw new Error('That report origin is not valid.')
      const source = normalizeSource(opts.source)
      const id = this.newId()
      if (!isValidId(id)) throw new Error('The new report id is not valid.')
      const folder = path.join(this.dir, id)
      if (await exists(folder)) throw new Error('That report already exists.')

      const createdAt = this.now()
      const meta: QuantReportMeta = {
        id,
        name: `${modelStem(report.model.name)} · ${dayOf(report.created, createdAt)}`,
        origin: opts.origin,
        source,
        modelName: report.model.name,
        modelSha256: report.model.sha256,
        reportSha256: sha256(text),
        createdAt,
        layers: report.layers.length,
        hasTiming: computeHasTiming(report),
        measureJobId: opts.measureJobId ?? null,
      }

      await mkdir(folder, { recursive: true })
      await writeAtomic(this.file(id, 'report.json'), text)
      await writeAtomic(this.file(id, 'mixes.json'), '[]\n')
      await writeAtomic(this.file(id, 'meta.json'), JSON.stringify(meta, null, 2) + '\n')
      return meta
    })
  }

  setSource(id: string, source: string | null): Promise<QuantReportMeta> {
    return this.serial(async () => {
      if (source !== null && typeof source !== 'string') throw new Error('That source is not valid.')
      const entry = await this.requireEntry(id)
      const meta: QuantReportMeta = { ...entry.meta, source: normalizeSource(source) }
      await writeAtomic(this.file(id, 'meta.json'), JSON.stringify(meta, null, 2) + '\n')
      return meta
    })
  }

  /** Validates and replaces the mixes; returns what was saved. */
  saveMixes(id: string, mixes: QuantMix[]): Promise<QuantMix[]> {
    return this.serial(async () => {
      const entry = await this.requireEntry(id)
      const saved = checkMixes(mixes, entry.report)
      await writeAtomic(this.file(id, 'mixes.json'), JSON.stringify(saved, null, 2) + '\n')
      return saved
    })
  }

  /** Removes <dir>/<id> (only a folder whose name passes the id rule and that is directly inside dir). */
  remove(id: string): Promise<void> {
    return this.serial(async () => {
      if (!isValidId(id)) throw new Error(NOT_KNOWN)
      const target = path.join(this.dir, id)
      if (path.dirname(target) !== this.dir) throw new Error(NOT_KNOWN)
      await rm(target, { recursive: true, force: true })
    })
  }

  private file(id: string, name: string): string {
    return path.join(this.dir, id, name)
  }

  private serial<T>(task: () => Promise<T>): Promise<T> {
    const run = this.queue.then(task)
    this.queue = run.then(
      () => undefined,
      () => undefined,
    )
    return run
  }

  /** The meta and the parsed report of a readable folder, or null when either file is missing or broken. */
  private async readEntry(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport } | null> {
    try {
      const meta: unknown = JSON.parse(await readFile(this.file(id, 'meta.json'), 'utf8'))
      if (!isObject(meta) || meta.id !== id || typeof meta.name !== 'string' || !isFiniteNumber(meta.createdAt)) return null
      const report = parseReport(await readFile(this.file(id, 'report.json'), 'utf8'))
      return { meta: meta as unknown as QuantReportMeta, report }
    } catch {
      return null
    }
  }

  private async requireEntry(id: string): Promise<{ meta: QuantReportMeta; report: QuantReport }> {
    if (!isValidId(id)) throw new Error(NOT_KNOWN)
    const entry = await this.readEntry(id)
    if (!entry) throw new Error(NOT_KNOWN)
    return entry
  }

  private async readMixes(id: string): Promise<QuantMix[]> {
    let text: string
    try {
      text = await readFile(this.file(id, 'mixes.json'), 'utf8')
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return []
      throw err
    }
    let parsed: unknown
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = null
    }
    if (!Array.isArray(parsed)) throw new Error('The saved mixes for that report cannot be read.')
    return parsed as QuantMix[]
  }
}

function defaultId(): string {
  let rand = ''
  for (let i = 0; i < 6; i++) rand += ID_ALPHABET[randomInt(ID_ALPHABET.length)]
  return `r-${Date.now().toString(36)}-${rand}`
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

function isValidId(id: unknown): id is string {
  return typeof id === 'string' && ID_RULE.test(id)
}

function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

async function exists(p: string): Promise<boolean> {
  try {
    await stat(p)
    return true
  } catch {
    return false
  }
}

/** Writes to a temp file next to the target, then renames it over the target. A failed write removes its temp file. */
async function writeAtomic(file: string, text: string): Promise<void> {
  const tmp = `${file}.tmp-${randomBytes(4).toString('hex')}`
  try {
    await writeFile(tmp, text, 'utf8')
    await rename(tmp, file)
  } catch (err) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw err
  }
}

function normalizeSource(source: string | null): string | null {
  // Not trimmed: Windows allows a name that starts with a space.
  return source === null || source.trim() === '' ? null : source
}

function modelStem(name: string): string {
  const stem = name.trim().replace(/\.safetensors$/i, '').trim()
  return stem || name.trim()
}

/** The YYYY-MM-DD of the report's created text when it starts with one, else of now (UTC). */
function dayOf(created: unknown, now: number): string {
  if (typeof created === 'string' && /^\d{4}-\d{2}-\d{2}/.test(created)) return created.slice(0, 10)
  return new Date(now).toISOString().slice(0, 10)
}

/** Parses and checks an mqo report.json (schema mqo/1, kind report). Throws a plain message when it is not one. */
export function parseReport(text: string): QuantReport {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    throw new Error(NOT_MQO)
  }
  if (!isObject(raw) || raw.schema !== 'mqo/1' || raw.kind !== 'report') throw new Error(NOT_MQO)
  const model = raw.model
  if (!isObject(model) || typeof model.name !== 'string' || model.name.trim() === '') {
    throw new Error('The report has no model name.')
  }
  if (typeof model.sha256 !== 'string' || !/^[0-9a-fA-F]{64}$/.test(model.sha256)) {
    throw new Error('The report has no valid model checksum.')
  }
  if (!Array.isArray(raw.layers) || raw.layers.length === 0) throw new Error('The report has no layers.')
  raw.layers.forEach((layer: unknown, i: number) => {
    if (!isObject(layer) || typeof layer.name !== 'string' || !Array.isArray(layer.allowed) || !isObject(layer.bytes)) {
      throw new Error(`Layer ${i + 1} of the report is not valid.`)
    }
  })
  if (!isFiniteNumber(raw.non_quantizable_bytes) || raw.non_quantizable_bytes < 0) {
    throw new Error('The report has no valid non-quantizable size.')
  }
  return raw as unknown as QuantReport
}

/** True when the baseline step is timed and every allowed format of every layer is timed. */
function computeHasTiming(report: QuantReport): boolean {
  if (!isFiniteNumber(report.baseline_step_ms) || report.baseline_step_ms <= 0) return false
  return report.layers.every((layer) => {
    const times: unknown = layer.time_ms
    if (!isObject(times)) return false
    return layer.allowed.every((format) => isFiniteNumber(times[format]))
  })
}

/** Checks the mixes for one report and returns them cleaned: pins to unknown layers or formats the layer does not allow are dropped. */
function checkMixes(input: unknown, report: QuantReport): QuantMix[] {
  if (!Array.isArray(input)) throw new Error('The mixes must be a list.')
  if (input.length > MAX_MIXES) throw new Error(`At most ${MAX_MIXES} mixes can be saved.`)
  const layers = new Map<string, QuantReportLayer>()
  for (const layer of report.layers) layers.set(layer.name, layer)

  const names = new Set<string>()
  const ids = new Set<string>()
  return input.map((raw: unknown, i: number): QuantMix => {
    const label = mixLabel(raw, i)
    if (!isObject(raw)) throw new Error(`The mix ${label} is not valid.`)
    if (!isValidId(raw.id)) throw new Error(`The mix ${label} has an invalid id.`)
    if (ids.has(raw.id)) throw new Error(`The mix ${label} has an id that is already used.`)
    ids.add(raw.id)
    const name = typeof raw.name === 'string' ? raw.name.trim() : ''
    if (name.length < 1 || name.length > 80) throw new Error(`The mix ${label} needs a name of 1 to 80 characters.`)
    const key = name.toLowerCase()
    if (names.has(key)) throw new Error(`A mix named "${name}" is already saved.`)
    names.add(key)

    const settings = raw.settings
    if (!isObject(settings)) throw new Error(`The mix ${label} has no settings.`)
    if (!MODES.includes(settings.mode as QuantMixMode)) throw new Error(`The mix ${label} has an unknown mode.`)
    if (!isNonNegative(settings.budget)) throw new Error(`The mix ${label} has a budget that is not 0 or more.`)
    if (!isNonNegative(settings.targetGb)) throw new Error(`The mix ${label} has a target size that is not 0 or more.`)
    if (!isFiniteNumber(settings.speedWeight) || settings.speedWeight < 0 || settings.speedWeight > 0.9) {
      throw new Error(`The mix ${label} has a speed weight outside 0 to 0.9.`)
    }
    if (!isNonNegative(settings.int8Threshold)) throw new Error(`The mix ${label} has an int8 threshold that is not 0 or more.`)
    if (!isObject(settings.pins)) throw new Error(`The mix ${label} has no pins object.`)

    const pins: Record<string, QuantFormat> = {}
    for (const [layerName, format] of Object.entries(settings.pins)) {
      if (!FORMATS.includes(format as QuantFormat)) throw new Error(`The mix ${label} pins ${layerName} to an unknown format.`)
      const layer = layers.get(layerName)
      if (!layer) continue
      if (!Array.isArray(layer.allowed) || !layer.allowed.includes(format as QuantFormat)) continue
      pins[layerName] = format as QuantFormat
    }

    if (!isFiniteNumber(raw.createdAt) || !isFiniteNumber(raw.updatedAt)) throw new Error(`The mix ${label} has no valid dates.`)

    return {
      id: raw.id,
      name,
      settings: {
        mode: settings.mode as QuantMixMode,
        budget: settings.budget as number,
        targetGb: settings.targetGb as number,
        speedWeight: settings.speedWeight,
        int8Threshold: settings.int8Threshold as number,
        pins,
      },
      createdAt: raw.createdAt,
      updatedAt: raw.updatedAt,
    }
  })
}

function mixLabel(raw: unknown, i: number): string {
  if (isObject(raw) && typeof raw.name === 'string' && raw.name.trim() !== '') return `"${raw.name.trim()}"`
  return `number ${i + 1}`
}

function isNonNegative(v: unknown): v is number {
  return isFiniteNumber(v) && v >= 0
}
