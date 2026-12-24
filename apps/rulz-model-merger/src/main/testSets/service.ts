// Lists and changes the saved test sets. Every call runs after the ones before it, so two changes cannot lose one another.
// The main process hashes the workflow itself: the page only names the file.
import { createHash, randomUUID } from 'node:crypto'
import { readFile, stat } from 'node:fs/promises'
import { isAbsolute } from 'node:path'
import { TEST_SET_MAX, testSetNameProblem, type TestSet, type TestSetContent, type TestSetList, type TestSetOpened } from '@shared/testSets'
import { GRID_TEMPLATE_MAX_BYTES } from '../grid/service'
import { inspectTemplate } from '../grid/template'
import { withoutBom } from '../queue/validate'
import { parseTestSetContent, TestSetStore } from './store'

const sha256 = (data: Buffer): string => createHash('sha256').update(data).digest('hex')

/** The hash of a workflow a set may be saved with; throws when the sweep could not use the file. */
async function hashWorkflow(path: string): Promise<string> {
  if (!isAbsolute(path)) throw new Error('The workflow path is not valid.')
  let data: Buffer
  try {
    const st = await stat(path)
    if (!st.isFile()) throw new Error('That is not a file.')
    if (st.size > GRID_TEMPLATE_MAX_BYTES) throw new Error('The file is larger than 5 MB.')
    data = await readFile(path)
  } catch (e) {
    throw new Error(`The workflow could not be read: ${(e as Error).message}`)
  }
  let json: unknown
  try {
    json = JSON.parse(withoutBom(data.toString('utf8')))
  } catch {
    throw new Error('The workflow file is not valid JSON.')
  }
  const problem = inspectTemplate(json, path).error
  if (problem) throw new Error(`The workflow has a problem: ${problem}`)
  return sha256(data)
}

/** Whether the workflow is still the saved one. A file that cannot be read for another reason is left to the page, which
 *  loads it next and shows why. */
async function workflowState(set: TestSet): Promise<TestSetOpened['workflow']> {
  try {
    const st = await stat(set.workflowPath)
    if (!st.isFile()) return 'missing'
    if (st.size > GRID_TEMPLATE_MAX_BYTES) return 'changed'
    return sha256(await readFile(set.workflowPath)) === set.workflowSha256 ? 'same' : 'changed'
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code
    return code === 'ENOENT' || code === 'ENOTDIR' ? 'missing' : 'same'
  }
}

function cleanName(name: unknown, sets: TestSet[], selfId: string | null = null): string {
  if (typeof name !== 'string') throw new Error('The name must be text.')
  const problem = testSetNameProblem(name, sets, selfId)
  if (problem) throw new Error(problem)
  return name.trim()
}

function find(sets: TestSet[], id: unknown): TestSet {
  const set = sets.find((s) => s.id === id)
  if (!set) throw new Error('That test set is not known.')
  return set
}

export class TestSetService {
  private readonly store: TestSetStore
  private chain: Promise<unknown> = Promise.resolve()

  constructor(file: string, now?: () => number) {
    this.store = new TestSetStore(file, now)
  }

  private enqueue<T>(job: () => Promise<T>): Promise<T> {
    const result = this.chain.then(job)
    this.chain = result.catch(() => undefined)
    return result
  }

  /** Reads the sets, writes what `apply` makes of them and answers with the new list. A failed write changes nothing. */
  private change(apply: (sets: TestSet[]) => Promise<TestSet[]> | TestSet[]): Promise<TestSetList> {
    return this.enqueue(async () => {
      const { sets, locked } = await this.store.read()
      if (locked) throw new Error(locked)
      const next = await apply(sets)
      await this.store.write(next)
      return { sets: next, notice: this.store.notice, locked: null }
    })
  }

  list(): Promise<TestSetList> {
    return this.enqueue(async () => ({ ...(await this.store.read()), notice: this.store.notice }))
  }

  open(id: string): Promise<TestSetOpened> {
    return this.enqueue(async () => {
      const { sets, locked } = await this.store.read()
      if (locked) throw new Error(locked)
      const set = find(sets, id)
      return { set, workflow: await workflowState(set) }
    })
  }

  save(name: string, content: TestSetContent): Promise<TestSetList> {
    return this.change(async (sets) => {
      const clean = cleanName(name, sets)
      if (sets.length >= TEST_SET_MAX) throw new Error(`There are ${TEST_SET_MAX} test sets. Delete one first.`)
      const body = parseTestSetContent(content)
      return [...sets, { id: randomUUID(), name: clean, ...body, workflowSha256: await hashWorkflow(body.workflowPath) }]
    })
  }

  /** Stores the form's content, and the workflow as it is now, under the set's name. */
  update(id: string, content: TestSetContent): Promise<TestSetList> {
    return this.change(async (sets) => {
      const old = find(sets, id)
      const body = parseTestSetContent(content)
      const next: TestSet = { id: old.id, name: old.name, ...body, workflowSha256: await hashWorkflow(body.workflowPath) }
      return sets.map((s) => (s === old ? next : s))
    })
  }

  rename(id: string, name: string): Promise<TestSetList> {
    return this.change((sets) => {
      const old = find(sets, id)
      const clean = cleanName(name, sets, old.id)
      return sets.map((s) => (s === old ? { ...old, name: clean } : s))
    })
  }

  delete(id: string): Promise<TestSetList> {
    return this.change((sets) => {
      const old = find(sets, id)
      return sets.filter((s) => s !== old)
    })
  }

  /** Resolves when every call made so far has ended (the quit waits for it). */
  whenIdle(): Promise<unknown> {
    return this.chain
  }
}
