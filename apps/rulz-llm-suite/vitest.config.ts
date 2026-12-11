import { resolve } from 'node:path'
import { defineConfig } from 'vitest/config'

// 0.56.0 (guided-writing-design.md 12.13): the S4 approval suites run once per recorder mode
// (tests/helpers/recorderModes.ts). The default project runs every test with the recorder disabled (0.55.0's path).
const RECORDER_SUITES = [
  'tests/guided-s4-crash.test.ts',
  'tests/guided-s4-reconcile.test.ts',
  'tests/guided-s4-reconcile-table.test.ts',
  'tests/guided-s4-rerun-more.test.ts',
  'tests/guided-s4-fixes.test.ts',
  'tests/guided-continuity-rerun.test.ts',
  'tests/guided-reopen.test.ts'
]
// A plain `vitest run` (npm test, CI) runs `unit` and `recorder-enabled`. The other modes are defined only when the
// command names a recorder project (`npm run test:recorders` = --project "recorder-*"), so CI does not run the S4
// suites six times.
const ALL_MODES = ['enabled', 'slow', 'retry', 'off', 'throwing']
const MODES = process.argv.some((a) => a.includes('recorder-')) ? ALL_MODES : ['enabled']

export default defineConfig({
  resolve: { alias: { '@shared': resolve(__dirname, 'src/shared') } },
  test: {
    environment: 'node',
    projects: [
      { extends: true, test: { name: 'unit', include: ['tests/**/*.test.ts'], env: { GUIDED_TEST_RECORDER: 'disabled' } } },
      ...MODES.map((mode) => ({ extends: true as const, test: { name: `recorder-${mode}`, include: RECORDER_SUITES, testTimeout: 30_000, env: { GUIDED_TEST_RECORDER: mode } } }))
    ]
  }
})
