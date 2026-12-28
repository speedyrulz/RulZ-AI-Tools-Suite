// The window reads the whole list of jobs when it opens and after a retry: the notice after that names every job again.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'

it("the window's own reading of the list restarts its notices, and that of the phone does not", () => {
  // tests/renderer/jobs-feed.test.ts shows why
  const index = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
  expect(index).toMatch(/const windowQueue = \{\s*'queue\.list': \(\) => \{\s*jobsFeed\.restart\(\)\s*return handlers\['queue\.list'\]\(\)/)
  const uses = index.split(/\r?\n/).filter((l) => l.includes('windowQueue'))
  expect(uses).toHaveLength(2) // the declaration, and the spread into registerIpc
  expect(uses[1]).toMatch(/registerIpc\(ipcMain, \{ \.\.\.handlers, \.\.\.windowQueue,/)
})
