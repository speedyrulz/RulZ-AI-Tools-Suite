// The library as the window and the phone use it: it tells the test service what changed, and finds the reused pictures of
// an extended test.
import type { Library } from '../contracts'
import type { TestServiceImpl } from './index'

export function libraryForTests(lib: Library, tests: Pick<TestServiceImpl, 'libraryChanged' | 'jobIdsOf'>): Library {
  return {
    ...lib,
    query: (q, opts) => lib.query(q, q.testId ? { ...opts, jobIds: tests.jobIdsOf(q.testId) } : opts),
    // a picture trashed in the Gallery, or a rebuild, changes what the tests see in the library
    async trash(ids) {
      const items = ids.flatMap((id) => lib.get(id) ?? [])
      const r = await lib.trash(ids)
      tests.libraryChanged(
        items.map((i) => i.testId).filter((t): t is string => !!t),
        items.map((i) => i.jobId)
      )
      return r
    },
    async rebuild() {
      const r = await lib.rebuild()
      tests.libraryChanged()
      return r
    }
  }
}
