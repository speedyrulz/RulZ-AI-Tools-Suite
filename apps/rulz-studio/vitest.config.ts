import { resolve } from 'node:path'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  resolve: {
    alias: { '@shared': resolve(__dirname, 'src/shared'), '@renderer': resolve(__dirname, 'src/renderer/src') }
  },
  test: {
    include: ['tests/**/*.test.ts', 'tests/**/*.test.tsx'],
    environment: 'node',
    // job notes (docs/job-notes-contract.md) and Send to (docs/send-to-contract.md) go nowhere unless a test gives them
    // a folder: set and blank means none
    env: { RULZ_EVENTS_DIR: '', RULZ_SEND_DIR: '' },
    // Most cases take well under a second, but several write real files and databases and wait on timers; on a loaded
    // Windows runner (files run in parallel, a virus scanner on every write) 5 s was not enough for them. A stuck test
    // still fails, after 30 s.
    testTimeout: 30_000,
    hookTimeout: 30_000
  }
})
