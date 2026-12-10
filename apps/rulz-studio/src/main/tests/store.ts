// tests.json and prompt-sets.json in the app data folder: written atomically (temp file + rename), an unreadable
// file is kept as <name>.bad and the list starts empty.
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { PromptSet, TestRun } from '@shared/types'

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

/** Where an unreadable file or dropped entries go: <name>.bad. An unreadable file is moved there (or, when a .bad
 *  file is already there, appended to it so the earlier one is not lost); a dropped entry is appended. */
function keepBad(file: string, entry: unknown, whole?: string): void {
  try {
    const bad = `${file}.bad`
    if (whole !== undefined) {
      if (!existsSync(bad)) {
        renameSync(file, bad)
        return
      }
      let text = ''
      try {
        text = readFileSync(file, 'utf8')
      } catch {
        // an unreadable file: only a marker is kept
      }
      appendFileSync(bad, `${JSON.stringify({ droppedAt: new Date().toISOString(), entry: text })}
`)
      rmSync(file, { force: true })
      return
    }
    appendFileSync(bad, `${JSON.stringify({ droppedAt: new Date().toISOString(), entry })}
`)
  } catch {
    // ignore
  }
}

function readList<T>(file: string, key: 'tests' | 'sets', ok: (x: unknown) => x is T): T[] {
  if (!existsSync(file)) return []
  let list: unknown[]
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown> | null
    const l = raw?.[key]
    if (!raw || !Array.isArray(l)) throw new Error('no list')
    list = l
  } catch {
    // the whole file is unreadable: kept as <name>.bad (or appended to the one already there), and the list starts empty
    keepBad(file, undefined, 'whole file')
    return []
  }
  const kept: T[] = []
  for (const x of list) {
    if (ok(x)) kept.push(x)
    // an entry the app cannot use is kept in <name>.bad, so a damaged record is never silently lost
    else keepBad(file, x)
  }
  return kept
}

const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x)
const isStrings = (x: unknown): x is string[] => Array.isArray(x) && x.every((s) => typeof s === 'string')
const isAxis = (x: unknown): boolean => isObj(x) && typeof x.kind === 'string'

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
    isAxis(spec.x) &&
    (spec.y === undefined || isAxis(spec.y)) &&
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
  let tests = readList(testsFile, 'tests', isRun)
  let sets = readList(setsFile, 'sets', isSet)

  const saveTests = (list: TestRun[]): void => writeAtomicSync(testsFile, JSON.stringify({ version: 1, tests: list }))

  // Every change is written first and kept in memory only when the write worked.
  return {
    tests: () => tests,
    add(run) {
      const next = [...tests, run]
      // keep at most MAX_TESTS: the oldest ones that have a grid go first
      while (next.length > MAX_TESTS) {
        const i = next.findIndex((t) => t.gridItemId && t.id !== run.id)
        if (i < 0) break
        next.splice(i, 1)
      }
      saveTests(next)
      tests = next
    },
    update(run) {
      const i = tests.findIndex((t) => t.id === run.id)
      if (i < 0) return
      const next = [...tests]
      next[i] = run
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
      writeAtomicSync(setsFile, JSON.stringify({ version: 1, sets: next }))
      sets = next
    }
  }
}
