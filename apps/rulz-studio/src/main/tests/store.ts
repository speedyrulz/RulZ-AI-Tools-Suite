// tests.json and prompt-sets.json in the app data folder: written atomically (temp file + rename), an unreadable
// file is kept as <name>.bad and the list starts empty.
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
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

function readList<T>(file: string, key: 'tests' | 'sets', ok: (x: unknown) => x is T): T[] {
  if (!existsSync(file)) return []
  try {
    const raw = JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown> | null
    const list = raw?.[key]
    if (!raw || !Array.isArray(list)) throw new Error('no list')
    return list.filter(ok)
  } catch {
    try {
      renameSync(file, `${file}.bad`)
    } catch {
      // ignore
    }
    return []
  }
}

const isRun = (x: unknown): x is TestRun => {
  const r = x as TestRun | null
  return (
    !!r &&
    typeof r.id === 'string' &&
    typeof r.createdAt === 'number' &&
    !!r.spec &&
    typeof r.spec === 'object' &&
    Array.isArray(r.cols) &&
    Array.isArray(r.rows) &&
    Array.isArray(r.cells)
  )
}

const isSet = (x: unknown): x is PromptSet => {
  const s = x as PromptSet | null
  return !!s && typeof s.id === 'string' && typeof s.name === 'string' && Array.isArray(s.prompts)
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

  const saveTests = (): void => writeAtomicSync(testsFile, JSON.stringify({ version: 1, tests }))

  return {
    tests: () => tests,
    add(run) {
      tests.push(run)
      // keep at most MAX_TESTS: the oldest ones that have a grid go first
      while (tests.length > MAX_TESTS) {
        const i = tests.findIndex((t) => t.gridItemId && t.id !== run.id)
        if (i < 0) break
        tests.splice(i, 1)
      }
      saveTests()
    },
    update(run) {
      const i = tests.findIndex((t) => t.id === run.id)
      if (i < 0) return
      tests[i] = run
      saveTests()
    },
    remove(id) {
      const before = tests.length
      tests = tests.filter((t) => t.id !== id)
      if (tests.length === before) return false
      saveTests()
      return true
    },
    sets: () => sets,
    setSets(next) {
      sets = next
      writeAtomicSync(setsFile, JSON.stringify({ version: 1, sets }))
    }
  }
}
