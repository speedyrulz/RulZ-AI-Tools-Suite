// Saved quality measurements (see src/shared/quality.ts), one JSON file in the app's data folder. An entry belongs to a
// file by its path, size and modified time: when the file was replaced or changed, its numbers no longer describe it
// and are not shown.
import { promises as fs } from 'node:fs'
import { resolve } from 'node:path'
import type { QualityMeasurement, QualityNumbers } from '@shared/quality'
import { readJson, writeJsonAtomic } from '../util/jsonFile'

/** Oldest entries go first when the file grows past this. */
const MAX_ENTRIES = 2000

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

/** One key per file: Windows paths differ in case and slashes without naming another file. */
export function qualityKey(path: string): string {
  const full = resolve(path)
  return process.platform === 'win32' ? full.toLowerCase() : full
}

/** A saved entry read back from disk: null when it is not usable. */
export function cleanMeasurement(raw: unknown): QualityMeasurement | null {
  if (!isObj(raw) || typeof raw.path !== 'string' || !raw.path || !isObj(raw.numbers)) return null
  const n = raw.numbers
  const sizeBytes = num(raw.sizeBytes)
  const mtimeMs = num(raw.mtimeMs)
  const meanKld = num(n.meanKld)
  const sameTopPercent = num(n.sameTopPercent)
  const pplRatio = num(n.pplRatio)
  if (sizeBytes === undefined || mtimeMs === undefined || meanKld === undefined || sameTopPercent === undefined || pplRatio === undefined) return null
  const numbers: QualityNumbers = {
    meanKld,
    meanKldUncertainty: num(n.meanKldUncertainty) ?? null,
    sameTopPercent,
    sameTopUncertainty: num(n.sameTopUncertainty) ?? null,
    pplRatio,
    pplRatioUncertainty: num(n.pplRatioUncertainty) ?? null,
    chunks: num(n.chunks) ?? null
  }
  for (const k of ['kld999', 'maxKld', 'ppl', 'pplBase', 'meanDeltaP', 'rmsDeltaP'] as const) {
    const v = num(n[k])
    if (v !== undefined) numbers[k] = v
  }
  return {
    path: raw.path,
    sizeBytes,
    mtimeMs,
    numbers,
    referenceName: typeof raw.referenceName === 'string' ? raw.referenceName.slice(0, 300) : '',
    ...(typeof raw.referenceQuantization === 'string' ? { referenceQuantization: raw.referenceQuantization.slice(0, 40) } : {}),
    textName: typeof raw.textName === 'string' ? raw.textName.slice(0, 300) : '',
    measuredAt: num(raw.measuredAt) ?? 0
  }
}

export class QualityStore {
  private entries: Promise<Map<string, QualityMeasurement>> | null = null

  constructor(
    private readonly path: string,
    /** Size and modified time of a file; injectable for tests. */
    private readonly stat: (path: string) => Promise<{ size: number; mtimeMs: number }> = (p) => fs.stat(p)
  ) {}

  /** One read for everyone, tried again after a failure. Throws when the file exists but cannot be read: writing then would replace the saved numbers with nothing. */
  private load(): Promise<Map<string, QualityMeasurement>> {
    this.entries ??= this.read().catch((err) => {
      this.entries = null
      throw err
    })
    return this.entries
  }

  private async read(): Promise<Map<string, QualityMeasurement>> {
    const raw = await readJson<unknown>(this.path, null)
    const map = new Map<string, QualityMeasurement>()
    if (isObj(raw) && isObj(raw.files)) {
      for (const v of Object.values(raw.files)) {
        const m = cleanMeasurement(v)
        if (m) map.set(qualityKey(m.path), m)
      }
    }
    return map
  }

  /** The saved numbers of this file, or null when there are none or the file is not the one that was measured. */
  async get(path: string): Promise<QualityMeasurement | null> {
    if (typeof path !== 'string' || !path) return null
    try {
      const m = (await this.load()).get(qualityKey(path))
      if (!m) return null
      const s = await this.stat(path)
      return s.size === m.sizeBytes && Math.floor(s.mtimeMs) === Math.floor(m.mtimeMs) ? m : null
    } catch {
      return null
    }
  }

  async save(m: QualityMeasurement): Promise<void> {
    const map = await this.load()
    const key = qualityKey(m.path)
    // Re-inserted at the end, so the order stays oldest first.
    map.delete(key)
    map.set(key, m)
    while (map.size > MAX_ENTRIES) map.delete(map.keys().next().value as string)
    await writeJsonAtomic(this.path, { version: 1, files: Object.fromEntries(map) })
  }
}
