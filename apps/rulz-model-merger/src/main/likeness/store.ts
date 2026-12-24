// likeness.json in a grid's folder: read with checks, written with tmp + rename. grid.json is never touched. A missing or
// damaged file reads as "not scored"; a newer-version file is never overwritten. Scores are kept by image file name with
// the file's size and modified time, so an image made again later does not get an old score. Deleting the grid moves its
// whole folder to the Recycle Bin, this file with it.
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { LikenessMeta, PictureScore } from '@shared/likeness'
import { renameWithRetry } from '../win/retry'

export const LIKENESS_FILE = 'likeness.json'
export const LIKENESS_VERSION = 1
export const NEWER_TEXT = 'The likeness scores of this grid were saved by a newer version of the app, so this version does not change them. Update the app to score this grid.'

export interface FileStamp {
  size: number
  mtimeMs: number
}

export interface StoredImage extends FileStamp, PictureScore {
  file: string
}

export interface StoredGroup extends PictureScore {
  /** The images the group's score was made from. */
  files: string[]
  pictures: number
  withFace: number
  min: number | null
  max: number | null
  /** Sent as made without any LoRA (baselineGroups). The view takes it from here, so both use the same answer. */
  baseline: boolean
}

/** A reference photo as it was when the grid was scored: the file name without its folder. */
export interface UsedPhoto extends FileStamp {
  name: string
}

export interface LikenessFile extends LikenessMeta {
  version: typeof LIKENESS_VERSION
  app: 'RulZ Model Merger'
  appVersion: string
  /** The Trainer's: changes when the photos, the models or the scale change. */
  signature: string
  /** The reference photos that were sent. Empty: not known. */
  photos: UsedPhoto[]
  images: StoredImage[]
  groups: StoredGroup[]
}

const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const isCount = (v: unknown): v is number => isNum(v) && Number.isInteger(v) && v >= 0
/** The Trainer scales every score to 0..100. */
export const isScore = (v: unknown): v is number | null => v === null || (isNum(v) && v >= 0 && v <= 100)

/** The score fields of an object, or null when one of them is not a score. */
export function readScore(o: Record<string, unknown>): PictureScore | null {
  const { face, secondFace, body, overall, overallSecond, faceNote } = o
  if (!isScore(face) || !isScore(secondFace) || !isScore(body) || !isScore(overall) || !isScore(overallSecond)) return null
  return { face, secondFace, body, overall, overallSecond, ...(typeof faceNote === 'string' && faceNote !== '' ? { faceNote: faceNote.slice(0, 300) } : {}) }
}

function readImage(v: unknown): StoredImage | null {
  if (!isObj(v) || typeof v.file !== 'string' || !isNum(v.size) || !isNum(v.mtimeMs)) return null
  const s = readScore(v)
  return s ? { file: v.file, size: v.size, mtimeMs: v.mtimeMs, ...s } : null
}

function readGroup(v: unknown): StoredGroup | null {
  if (!isObj(v) || !Array.isArray(v.files) || v.files.length === 0 || !v.files.every((f) => typeof f === 'string')) return null
  if (!isCount(v.pictures) || !isCount(v.withFace) || !isScore(v.min) || !isScore(v.max) || typeof v.baseline !== 'boolean') return null
  const s = readScore(v)
  return s ? { files: v.files as string[], pictures: v.pictures, withFace: v.withFace, min: v.min, max: v.max, baseline: v.baseline, ...s } : null
}

/** The whole list or nothing: a part of it would look like another choice of photos. */
function readPhotos(v: unknown): UsedPhoto[] {
  if (!Array.isArray(v) || !v.every((p) => isObj(p) && typeof p.name === 'string' && isNum(p.size) && isNum(p.mtimeMs))) return []
  return (v as UsedPhoto[]).map(({ name, size, mtimeMs }) => ({ name, size, mtimeMs }))
}

export interface ReadLikeness {
  file: LikenessFile | null
  /** The file is from a newer app. */
  newer: boolean
}

/** Checks what was read: an unknown shape drops the file, a wrong image or group drops that one. */
export function parseLikeness(text: string): ReadLikeness {
  const none = { file: null, newer: false }
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return none
  }
  if (!isObj(raw) || !isNum(raw.version)) return none
  if (raw.version > LIKENESS_VERSION) return { file: null, newer: true }
  if (raw.version !== LIKENESS_VERSION || !Array.isArray(raw.images) || !Array.isArray(raw.groups)) return none
  if (!isNum(raw.at) || typeof raw.trainerVersion !== 'string' || typeof raw.secondFace !== 'boolean') return none
  if (raw.zeroPoint !== 'baseline' && raw.zeroPoint !== 'default') return none
  if (!isCount(raw.faceUsed) || !isCount(raw.faceFound) || !isCount(raw.bodyUsed) || !isCount(raw.bodyFound)) return none
  return {
    newer: false,
    file: {
      version: LIKENESS_VERSION,
      app: 'RulZ Model Merger',
      appVersion: typeof raw.appVersion === 'string' ? raw.appVersion : '',
      at: raw.at,
      trainerVersion: raw.trainerVersion,
      secondFace: raw.secondFace,
      zeroPoint: raw.zeroPoint,
      faceUsed: raw.faceUsed,
      faceFound: raw.faceFound,
      bodyUsed: raw.bodyUsed,
      bodyFound: raw.bodyFound,
      signature: typeof raw.signature === 'string' ? raw.signature : '',
      notes: Array.isArray(raw.notes) ? raw.notes.filter((n): n is string => typeof n === 'string') : [],
      photos: readPhotos(raw.photos),
      images: raw.images.flatMap((v) => readImage(v) ?? []),
      groups: raw.groups.flatMap((v) => readGroup(v) ?? [])
    }
  }
}

/** One likeness run at a time, so one writer at a time. */
export class LikenessStore {
  private seq = 0

  constructor(private readonly gridsDir: string) {}

  private path(gridId: string): string {
    return join(this.gridsDir, gridId, LIKENESS_FILE)
  }

  async read(gridId: string): Promise<ReadLikeness> {
    let text: string
    try {
      text = await readFile(this.path(gridId), 'utf8')
    } catch (e) {
      // Only a missing file means "not scored". Anything else is not known to be empty, so nothing may be written over it.
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { file: null, newer: false }
      throw new Error(`The saved likeness scores of this grid could not be read: ${(e as Error).message}`)
    }
    return parseLikeness(text.replace(/^﻿/, ''))
  }

  /** Replaces the file. Refused for a newer-version one. */
  async write(gridId: string, file: LikenessFile): Promise<void> {
    if ((await this.read(gridId)).newer) throw new Error(NEWER_TEXT)
    const target = this.path(gridId)
    const tmp = `${target}.${++this.seq}.tmp`
    await writeFile(tmp, `${JSON.stringify(file, null, 2)}\n`, 'utf8')
    await renameWithRetry(tmp, target)
  }
}
