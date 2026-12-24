// <userData>/test-sets.json: the Sweep page's saved test sets. Written with tmp + rename. The same rules as queue.json
// (queue/store.ts): a missing file is an empty list; a file that cannot be read as test sets is renamed to
// test-sets.damaged-<time>.json (never deleted); a file of a newer format version is not read and not overwritten.
// The file is read for every call, so nothing is ever written over a file this app did not just read.
import { copyFile, readFile } from 'node:fs/promises'
import { GRID_MAX_PROMPTS, GRID_MAX_SEEDS, GRID_PROMPT_MAX } from '@shared/grid'
import { TEST_SET_NAME_MAX, TEST_SET_PATH_MAX, TEST_SET_VERSION, testSetNameProblem, type TestSet, type TestSetContent } from '@shared/testSets'
import { isObj, withoutBom } from '../queue/validate'
import { renameWithRetry, writeFileAtomic } from '../win/retry'

export const NEWER_TEST_SETS_TEXT = 'The test sets file was saved by a newer version of the app, so it is not read or changed. Update the app to use test sets.'

export interface TestSetRead {
  sets: TestSet[]
  /** Why the file is neither used nor written over, or null. */
  locked: string | null
}

const isSeed = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0

/** The known fields of a set's content, checked (the page and the file are not trusted). Throws a plain message. */
export function parseTestSetContent(v: unknown): TestSetContent {
  if (!isObj(v)) throw new Error('The test set is not valid.')
  const { workflowPath, rowKind, prompts, seed, seeds } = v
  if (typeof workflowPath !== 'string' || !workflowPath || workflowPath.length > TEST_SET_PATH_MAX || workflowPath.includes('\0')) throw new Error('The workflow path is not valid.')
  if (rowKind !== 'prompts' && rowKind !== 'seeds') throw new Error('The kind of rows is not valid.')
  if (!Array.isArray(prompts) || prompts.length > GRID_MAX_PROMPTS || !prompts.every((p): p is string => typeof p === 'string')) throw new Error('The prompts are not valid.')
  const texts = prompts.map((p) => p.trim())
  if (texts.length === 0 || texts.some((p) => !p)) throw new Error('Write at least one prompt.')
  if (texts.some((p) => p.length > GRID_PROMPT_MAX)) throw new Error(`A prompt is longer than ${GRID_PROMPT_MAX} characters.`)
  if (rowKind === 'seeds' && texts.length !== 1) throw new Error('Seed rows use one prompt.')
  if (!isSeed(seed)) throw new Error('The seed must be a whole number from 0 up.')
  if (!Array.isArray(seeds) || seeds.length > GRID_MAX_SEEDS || !seeds.every(isSeed) || new Set(seeds).size !== seeds.length) throw new Error('The seeds are not valid.')
  if (rowKind === 'seeds' && seeds.length === 0) throw new Error('Give at least one seed.')
  return { workflowPath, rowKind, prompts: texts, seed, seeds: seeds.slice() }
}

/** The sets of a file that can be used: a broken one, or one that repeats an id or a name, is left out. */
function readSets(list: unknown[]): TestSet[] {
  const sets: TestSet[] = []
  for (const v of list) {
    if (!isObj(v)) continue
    const { id, name, workflowSha256 } = v
    if (typeof id !== 'string' || !id || sets.some((s) => s.id === id)) continue
    if (typeof name !== 'string' || name.length > TEST_SET_NAME_MAX || testSetNameProblem(name, sets)) continue
    if (typeof workflowSha256 !== 'string') continue
    try {
      sets.push({ id, name: name.trim(), ...parseTestSetContent(v), workflowSha256 })
    } catch {
      // Left out.
    }
  }
  return sets
}

export class TestSetStore {
  /** What happened to a damaged file, kept for the session so a page opened later still says it. */
  notice: string | null = null

  constructor(
    private readonly file: string,
    private readonly now: () => number = Date.now
  ) {}

  private damagedName(): string {
    return this.file.replace(/\.json$/i, '') + `.damaged-${this.now()}.json`
  }

  async read(): Promise<TestSetRead> {
    let text: string
    try {
      text = await readFile(this.file, 'utf8')
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { sets: [], locked: null }
      return { sets: [], locked: `The test sets file could not be read (${(e as Error).message}), so test sets are not used.` }
    }
    let raw: unknown
    try {
      raw = JSON.parse(withoutBom(text))
    } catch {
      return this.setAside()
    }
    // The version first: a newer version may have another shape, which is not damage.
    if (isObj(raw) && typeof raw.version === 'number' && raw.version > TEST_SET_VERSION) return { sets: [], locked: NEWER_TEST_SETS_TEXT }
    if (!isObj(raw) || typeof raw.version !== 'number' || !Number.isInteger(raw.version) || raw.version < 1 || !Array.isArray(raw.sets)) return this.setAside()
    const sets = readSets(raw.sets)
    return sets.length === raw.sets.length ? { sets, locked: null } : this.dropBroken(sets)
  }

  private async setAside(): Promise<TestSetRead> {
    const name = this.damagedName()
    try {
      await renameWithRetry(this.file, name)
    } catch (e) {
      // It could not be moved: leave it alone and do not write over it.
      return { sets: [], locked: `The test sets file was damaged, and it could not be set aside (${(e as Error).message}), so test sets are not used.` }
    }
    this.notice = `The test sets file was damaged. It was kept as ${name} and the list starts empty.`
    return { sets: [], locked: null }
  }

  /** Some sets cannot be used: the file is copied aside first, so the next save does not lose them. */
  private async dropBroken(sets: TestSet[]): Promise<TestSetRead> {
    const name = this.damagedName()
    try {
      await copyFile(this.file, name)
      await this.write(sets)
    } catch (e) {
      return { sets, locked: `Some test sets could not be read, and the file could not be copied aside (${(e as Error).message}), so it is not changed.` }
    }
    this.notice = `Some test sets could not be read. The old file was kept as ${name}.`
    return { sets, locked: null }
  }

  write(sets: TestSet[]): Promise<void> {
    return writeFileAtomic(this.file, `${JSON.stringify({ version: TEST_SET_VERSION, app: 'RulZ Model Merger', sets })}\n`)
  }
}
