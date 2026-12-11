// tests.json and prompt-sets.json in the app data folder: written atomically (temp file + rename), an unreadable
// file is moved to <name>.<time>.bad and the list starts empty; dropped entries go to <name>.bad.
import { appendFileSync, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { PromptSet, TestRun } from '@shared/types'
import { parseTestAxis } from '../validate'

export const MAX_TESTS = 200

function writeAtomicSync(file: string, data: string): void {
  mkdirSync(dirname(file), { recursive: true })
  const tmp = `${file}.tmp`
  for (let attempt = 0; ; attempt++) {
    try {
      writeFileSync(tmp, data)
      renameSync(tmp, file)
      return
    } catch (e) {
      rmSync(tmp, { force: true })
      // Windows can refuse a rename for a moment while a virus scanner holds the file
      if (attempt >= 2) throw e
    }
  }
}

/** What a read could not keep safe yet. The file itself is never replaced while something from it is unsaved: the next
 *  save first tries again (`beforeSave`), and when that still fails it copies the original to
 *  <name>.<time>.bak (a copy, so nothing is lost), and when even that fails the save throws and the file stays as it was. */
interface Keeper {
  /** Entries dropped from the file that could not be appended to <name>.bad yet. */
  entries: unknown[]
  /** The whole file was unreadable and could not be moved to <name>.<time>.bad yet. */
  whole: boolean
  beforeSave(): void
}

const stamp = (): string => new Date().toISOString().replace(/[:.]/g, '-')

function freeName(file: string, ext: string): string {
  const base = `${file}.${stamp()}`
  let name = `${base}.${ext}`
  for (let n = 2; existsSync(name); n++) name = `${base}-${n}.${ext}`
  return name
}

function makeKeeper(file: string): Keeper {
  const k: Keeper = {
    entries: [],
    whole: false,
    beforeSave() {
      if (!k.whole && k.entries.length === 0) return
      try {
        flush(k, file)
        return
      } catch {
        // fall through to the copy
      }
      if (existsSync(file)) copyFileSync(file, freeName(file, 'bak')) // throws: the save stops, the file stays
      k.whole = false
      k.entries = []
    }
  }
  return k
}

/** Writes what is pending to the .bad files. Throws when it cannot (the keeper keeps what is left). */
function flush(k: Keeper, file: string): void {
  if (k.whole) {
    // an unreadable file is moved (not copied or marked), so its bytes are kept whole
    if (existsSync(file)) renameSync(file, freeName(file, 'bad'))
    k.whole = false
  }
  if (k.entries.length > 0) {
    const at = new Date().toISOString()
    appendFileSync(`${file}.bad`, k.entries.map((entry) => `${JSON.stringify({ droppedAt: at, entry })}\n`).join(''))
    k.entries = []
  }
}

function readList<T>(file: string, key: 'tests' | 'sets', ok: (x: unknown) => x is T, keeper: Keeper): T[] {
  if (!existsSync(file)) return []
  let list: unknown[]
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown> | null
    const l = raw?.[key]
    if (!raw || !Array.isArray(l)) throw new Error('no list')
    list = l
  } catch {
    // the whole file is unreadable: moved to <name>.<time>.bad and the list starts empty
    keeper.whole = true
    try {
      flush(keeper, file)
    } catch {
      // kept pending: the file stays where it is until the next save has dealt with it
    }
    return []
  }
  const kept: T[] = []
  // an entry the app cannot use is kept in <name>.bad, so a damaged record is never silently lost
  for (const x of list) if (ok(x)) kept.push(x)
  else keeper.entries.push(x)
  try {
    flush(keeper, file)
  } catch {
    // kept pending, see Keeper
  }
  return kept
}

const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isStrings = (x: unknown): x is string[] => Array.isArray(x) && x.every((s) => typeof s === 'string')
const isAxis = (x: unknown): boolean => {
  try {
    parseTestAxis(x)
    return true
  } catch {
    return false
  }
}

const isRun = (x: unknown): x is TestRun => {
  if (!isObj(x)) return false
  const spec = x.spec
  if (!isObj(spec)) return false
  const base = spec.base
  return (
    typeof x.id === 'string' &&
    typeof x.createdAt === 'number' &&
    isObj(base) &&
    typeof base.recipeId === 'string' &&
    isObj(base.values) &&
    isObj(base.models) &&
    Array.isArray(base.loras) &&
    typeof spec.name === 'string' &&
    Array.isArray(spec.seeds) &&
    spec.seeds.every((n) => typeof n === 'number') &&
    typeof spec.gpu === 'string' &&
    isAxis(spec.x) &&
    (spec.y === undefined || spec.y === null || isAxis(spec.y)) &&
    isStrings(x.cols) &&
    isStrings(x.rows) &&
    Array.isArray(x.cells) &&
    x.cells.every((c) => isObj(c) && typeof c.col === 'number' && typeof c.row === 'number' && typeof c.jobId === 'string') &&
    (x.gridItemId === undefined || typeof x.gridItemId === 'string')
  )
}

const isSet = (x: unknown): x is PromptSet => {
  const s = x as PromptSet | null
  return !!s && typeof s.id === 'string' && typeof s.name === 'string' && isStrings(s.prompts)
}

export interface TestStore {
  tests(): TestRun[]
  /** Newest first is the caller's business: this keeps insertion order (oldest first). */
  add(run: TestRun): void
  update(run: TestRun): void
  remove(id: string): boolean
  sets(): PromptSet[]
  setSets(sets: PromptSet[]): void
}

export function createTestStore(appDataDir: string): TestStore {
  const testsFile = join(appDataDir, 'tests.json')
  const setsFile = join(appDataDir, 'prompt-sets.json')
  const testsKeeper = makeKeeper(testsFile)
  const setsKeeper = makeKeeper(setsFile)
  let tests = readList(testsFile, 'tests', isRun, testsKeeper)
  let sets = readList(setsFile, 'sets', isSet, setsKeeper)

  const saveTests = (list: TestRun[]): void => {
    testsKeeper.beforeSave()
    writeAtomicSync(testsFile, JSON.stringify({ version: 1, tests: list }))
  }

  // Every change is written first and kept in memory only when the write worked.
  return {
    tests: () => tests,
    add(run) {
      // no eviction here: the record is only a stub until its cells are written (update), and a run that fails
      // afterwards must not have cost an older test its place
      const next = [...tests, run]
      saveTests(next)
      tests = next
    },
    update(run) {
      const i = tests.findIndex((t) => t.id === run.id)
      if (i < 0) return
      const next = [...tests]
      next[i] = run
      // keep at most MAX_TESTS: the oldest ones that have a grid go first (in the same write as the cells)
      while (next.length > MAX_TESTS) {
        const j = next.findIndex((t) => t.gridItemId && t.id !== run.id)
        if (j < 0) break
        next.splice(j, 1)
      }
      saveTests(next)
      tests = next
    },
    remove(id) {
      const next = tests.filter((t) => t.id !== id)
      if (next.length === tests.length) return false
      saveTests(next)
      tests = next
      return true
    },
    sets: () => sets,
    setSets(next) {
      setsKeeper.beforeSave()
      writeAtomicSync(setsFile, JSON.stringify({ version: 1, sets: next }))
      sets = next
    }
  }
}
