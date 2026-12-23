// scores.json in a grid's folder: read with checks, written with tmp + rename, one queue per grid. grid.json is never
// touched. A missing, damaged or newer-version file reads as "no scores"; a newer-version file is never overwritten.
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { GridCard, GridJob } from '@shared/grid'
import {
  PURE_A_NAME,
  SCORES_VERSION,
  referenceKey,
  type LpipsAbsent,
  type PureARender,
  type ScoreEntry,
  type ScoreReference,
  type ScoresFile
} from '@shared/scores'
import { renameWithRetry } from '../win/retry'

export const SCORES_FILE = 'scores.json'
export const NEWER_TEXT = 'The scores of this grid were saved by a newer version of the app, so this version does not change them. Update the app to score this grid.'

const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const numOrNull = (v: unknown): boolean => v === null || (typeof v === 'number' && Number.isFinite(v))

function readReference(v: unknown): ScoreReference | null {
  if (!isObj(v)) return null
  if (v.kind === 'pureA') return { kind: 'pureA' }
  if (v.kind === 'column' && typeof v.col === 'number' && Number.isInteger(v.col) && v.col >= 0) return { kind: 'column', col: v.col }
  return null
}

function readRender(v: unknown): PureARender | null {
  if (!isObj(v) || !Array.isArray(v.files) || v.files.length === 0) return null
  if (!v.files.every((f) => typeof f === 'string' && PURE_A_NAME.test(f))) return null
  if (typeof v.serverUrl !== 'string' || !(v.serverVersion === null || typeof v.serverVersion === 'string')) return null
  if (typeof v.renderedAt !== 'number' || !Number.isFinite(v.renderedAt)) return null
  const render: PureARender = { files: v.files as string[], serverUrl: v.serverUrl, serverVersion: v.serverVersion as string | null, renderedAt: v.renderedAt }
  if (v.cards !== undefined) {
    // One card per file. A list that does not fit says nothing sure about which card made which image: the render is not used.
    if (!Array.isArray(v.cards) || v.cards.length !== render.files.length) return null
    const cards: GridCard[] = []
    for (const c of v.cards as unknown[]) {
      if (!isObj(c) || typeof c.index !== 'number' || !Number.isInteger(c.index) || typeof c.name !== 'string') return null
      cards.push({ index: c.index, name: c.name })
    }
    render.cards = cards
  }
  return render
}

function readEntry(v: unknown, cells: number, cols: number): ScoreEntry | null {
  if (!isObj(v)) return null
  const reference = readReference(v.reference)
  if (!reference || (reference.kind === 'column' && reference.col >= cols)) return null
  const list = (x: unknown): x is Array<number | null> => Array.isArray(x) && x.length === cells && x.every(numOrNull)
  if (!list(v.ssim) || !list(v.lpips)) return null
  let lpipsAbsent: LpipsAbsent | null = null
  if (v.lpipsAbsent !== null && v.lpipsAbsent !== undefined) {
    const a = v.lpipsAbsent
    if (!isObj(a) || (a.code !== 'notInstalled' && a.code !== 'noWeights' && a.code !== 'other') || typeof a.message !== 'string') return null
    lpipsAbsent = { code: a.code, message: a.message }
  }
  if (!Array.isArray(v.notes) || !v.notes.every((n) => typeof n === 'string')) return null
  if (typeof v.createdAt !== 'number' || !Number.isFinite(v.createdAt)) return null
  const entry: ScoreEntry = { reference, ssim: v.ssim, lpips: v.lpips, lpipsAbsent, notes: v.notes as string[], createdAt: v.createdAt }
  if (reference.kind === 'pureA') {
    const render = readRender(v.pureA)
    if (!render) return null
    entry.pureA = render
  }
  return entry
}

export interface ReadScores {
  file: ScoresFile | null
  /** The file is from a newer app. */
  newer: boolean
}

/** Checks what was read: wrong lengths, non-finite numbers or unknown shapes drop the entry (or the file). */
export function parseScores(text: string, job: GridJob): ReadScores {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return { file: null, newer: false }
  }
  if (!isObj(raw) || typeof raw.version !== 'number' || !Number.isFinite(raw.version)) return { file: null, newer: false }
  if (raw.version > SCORES_VERSION) return { file: null, newer: true }
  if (raw.version !== SCORES_VERSION || !isObj(raw.entries)) return { file: null, newer: false }
  const cells = job.cells.length
  const cols = job.request.axis.values.length
  const entries: Record<string, ScoreEntry> = {}
  for (const [key, v] of Object.entries(raw.entries)) {
    const e = readEntry(v, cells, cols)
    if (e && referenceKey(e.reference) === key) entries[key] = e
  }
  const file: ScoresFile = { version: SCORES_VERSION, app: 'RulZ Model Merger', appVersion: typeof raw.appVersion === 'string' ? raw.appVersion : '', entries }
  const render = readRender(raw.pureARender)
  if (render) file.pureARender = render
  return { file, newer: false }
}

export class ScoreStore {
  private queues = new Map<string, Promise<void>>()
  private seq = 0

  constructor(
    private readonly gridsDir: string,
    private readonly appVersion: string
  ) {}

  private path(gridId: string): string {
    return join(this.gridsDir, gridId, SCORES_FILE)
  }

  async read(job: GridJob): Promise<ReadScores> {
    let text: string
    try {
      text = await readFile(this.path(job.id), 'utf8')
    } catch (e) {
      // Only a missing file means "no scores". Anything else (a locked file, no access) is not known to be empty, so nothing
      // may be written over it.
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { file: null, newer: false }
      throw new Error(`The saved scores of this grid could not be read: ${(e as Error).message}`)
    }
    return parseScores(text.replace(/^﻿/, ''), job)
  }

  /**
   * Changes the file as `fn` says, after earlier changes of the same grid. A newer-version file is refused with a plain
   * message; a missing or damaged one starts again from empty.
   */
  update(job: GridJob, fn: (file: ScoresFile) => void): Promise<void> {
    const previous = this.queues.get(job.id) ?? Promise.resolve()
    const run = previous.then(async () => {
      const read = await this.read(job)
      if (read.newer) throw new Error(NEWER_TEXT)
      const file: ScoresFile = read.file ?? { version: SCORES_VERSION, app: 'RulZ Model Merger', appVersion: this.appVersion, entries: {} }
      fn(file)
      file.appVersion = this.appVersion
      const target = this.path(job.id)
      const tmp = `${target}.${++this.seq}.tmp`
      await writeFile(tmp, `${JSON.stringify(file, null, 2)}\n`, 'utf8')
      await renameWithRetry(tmp, target)
    })
    const settled = run.then(
      () => undefined,
      () => undefined
    )
    this.queues.set(job.id, settled)
    void settled.then(() => {
      if (this.queues.get(job.id) === settled) this.queues.delete(job.id)
    })
    return run
  }
}
