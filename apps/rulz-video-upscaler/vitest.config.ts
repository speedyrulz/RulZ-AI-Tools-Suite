import { resolve } from 'node:path'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  resolve: {
    alias: { '@shared': resolve(__dirname, 'src/shared'), '@renderer': resolve(__dirname, 'src/renderer/src') }
  },
  test: {
    include: ['tests/**/*.test.ts', 'tests/**/*.test.tsx'],
    environment: 'node',
    // Some tests start a real Python or work in temporary folders, which is slow on a loaded Windows runner.
    testTimeout: 30_000,
    hookTimeout: 30_000,
    // Tests never write job notes into the launcher's folder on the PC they run on.
    env: { RULZ_EVENTS_DIR: '' }
  }
})
