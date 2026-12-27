// What is kept on disk: <appDataDir>/likeness-people.json and <appDataDir>/likeness/<testId>.json. A record read from a
// file is checked before it is used; one that does not fit is set aside as .bad, never replaced.
import { existsSync, mkdirSync, readdirSync } from 'node:fs'
import { isAbsolute, join } from 'node:path'
import type { LikenessPhase, LikenessRecord, LikenessResult, Person, PictureScore } from '@shared/likeness'
import { copyAside, readJsonFile, removeFile, setAside, writeJsonFile } from './files'

export const PERSON_NAME_MAX = 60
export const PHOTOS_MAX = 100
export const MAX_PEOPLE = 200
const PATH_MAX = 1000

/** A record as kept: the shared one, plus what the window never sees. */
export interface StoredRecord extends LikenessRecord {
  /** Set while `result` belongs to another person than `person` (a new scoring is under way or was cancelled). */
  previousPerson?: Person
  /** When it was queued: the order of the scoring queue. */
  queuedAt?: number
}

/** The shared part only. */
export function publicRecord(r: StoredRecord): LikenessRecord {
  const { previousPerson: _p, queuedAt: _q, ...rest } = r
  void _p
  void _q
  return rest
}

const PHASES: LikenessPhase[] = ['waiting', 'queued', 'scoring', 'done', 'failed', 'cancelled']
const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isNum = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x)
const numOrNull = (x: unknown): boolean => x === null || (isNum(x) && x >= 0 && x <= 100)

export function pathOk(p: unknown): p is string {
  return typeof p === 'string' && p.length > 0 && p.length <= PATH_MAX && !p.includes('\0') && isAbsolute(p)
}

export function isPerson(x: unknown): x is Person {
  if (!isObj(x)) return false
  const { id, name, photos, bodyPhotos } = x
  return (
    typeof id === 'string' &&
    id !== '' &&
    typeof name === 'string' &&
    name.length >= 1 &&
    name.length <= PERSON_NAME_MAX &&
    Array.isArray(photos) &&
    photos.length >= 1 &&
    photos.length <= PHOTOS_MAX &&
    photos.every(pathOk) &&
    Array.isArray(bodyPhotos) &&
    bodyPhotos.length <= PHOTOS_MAX &&
    bodyPhotos.every(pathOk)
  )
}

const isPicture = (x: unknown): x is PictureScore =>
  isObj(x) && ['face', 'secondFace', 'body', 'overall', 'overallSecond'].every((k) => numOrNull(x[k])) && (x.faceNote === undefined || typeof x.faceNote === 'string')

function isResult(x: unknown): x is LikenessResult {
  if (!isObj(x)) return false
  const r = x.references
  const s = x.scale
  return (
    isNum(x.at) &&
    typeof x.trainerVersion === 'string' &&
    typeof x.secondFace === 'boolean' &&
    Array.isArray(x.cells) &&
    x.cells.every((c) => c === null || isPicture(c)) &&
    Array.isArray(x.columns) &&
    x.columns.every((c) => isPicture(c) && isNum((c as unknown as Record<string, unknown>).pictures) && typeof (c as unknown as Record<string, unknown>).baseline === 'boolean') &&
    (x.zeroPoint === 'baseline' || x.zeroPoint === 'default') &&
    isObj(r) &&
    isNum(r.faceUsed) &&
    isNum(r.faceFound) &&
    isNum(r.bodyUsed) &&
    isNum(r.bodyFound) &&
    isObj(s) &&
    typeof x.signature === 'string' &&
    Array.isArray(x.notes) &&
    x.notes.every((n) => typeof n === 'string')
  )
}

export function isStoredRecord(x: unknown): x is StoredRecord {
  if (!isObj(x)) return false
  return (
    typeof x.testId === 'string' &&
    isPerson(x.person) &&
    PHASES.includes(x.phase as LikenessPhase) &&
    (x.step === undefined || typeof x.step === 'string') &&
    (x.progress === undefined || isNum(x.progress)) &&
    (x.error === undefined || typeof x.error === 'string') &&
    (x.result === undefined || isResult(x.result)) &&
    (x.gridScoresAt === undefined || isNum(x.gridScoresAt)) &&
    (x.previousPerson === undefined || isPerson(x.previousPerson)) &&
    (x.queuedAt === undefined || isNum(x.queuedAt)) &&
    // a finished scoring has its result
    (x.phase !== 'done' || x.result !== undefined)
  )
}

/** A test id as it is used in a file name. */
export function safeTestId(testId: string): boolean {
  return /^[A-Za-z0-9._-]{1,120}$/.test(testId) && !/^\.+$/.test(testId)
}

export interface RecordStore {
  all(): StoredRecord[]
  save(r: StoredRecord): void
  remove(testId: string): void
}

export function createRecordStore(appDataDir: string): RecordStore {
  const dir = join(appDataDir, 'likeness')
  const fileOf = (testId: string): string => join(dir, `${testId}.json`)
  return {
    all() {
      if (!existsSync(dir)) return []
      const out: StoredRecord[] = []
      let names: string[] = []
      try {
        names = readdirSync(dir)
      } catch {
        return []
      }
      for (const name of names) {
        if (!name.endsWith('.json')) continue
        const file = join(dir, name)
        const raw = readJsonFile(file)
        if (raw === undefined) continue
        if (isStoredRecord(raw) && safeTestId(raw.testId) && `${raw.testId}.json` === name) out.push(raw)
        else setAside(file)
      }
      return out
    },
    save(r) {
      if (!safeTestId(r.testId)) throw new Error('The test id is not valid.')
      mkdirSync(dir, { recursive: true })
      writeJsonFile(fileOf(r.testId), r)
    },
    remove(testId) {
      if (safeTestId(testId)) removeFile(fileOf(testId))
    }
  }
}

export interface PeopleStore {
  list(): Person[]
  set(people: Person[]): void
}

export function createPeopleStore(appDataDir: string): PeopleStore {
  const file = join(appDataDir, 'likeness-people.json')
  let people: Person[] = []
  /** The damaged file could not be copied aside: nothing may be written over it until a copy works. */
  let unsafe = false
  const raw = readJsonFile(file)
  if (raw !== undefined) {
    const list = isObj(raw) ? raw.people : undefined
    if (Array.isArray(list)) {
      const kept: Person[] = []
      for (const p of list) if (isPerson(p)) kept.push(p)
      people = kept
      // A person that cannot be used is not dropped silently: the whole file is copied aside first. The others are written
      // back at once, not at the next save, so they are still there at the next start (as in presets/store.ts).
      if (kept.length !== list.length) {
        if (copyAside(file)) {
          try {
            writeJsonFile(file, { version: 1, people: kept })
          } catch (e) {
            console.warn(`RulZ Render: the good people could not be written back at once: ${e instanceof Error ? e.message : String(e)}`)
          }
        } else unsafe = true
      }
    } else setAside(file)
  }
  return {
    list: () => people,
    set(next) {
      if (unsafe) {
        if (!copyAside(file)) throw new Error('The people file has an entry that cannot be read and could not be kept safe, so nothing was saved.')
        unsafe = false
      }
      writeJsonFile(file, { version: 1, people: next })
      people = next
    }
  }
}
