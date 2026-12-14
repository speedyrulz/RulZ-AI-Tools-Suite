import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

// src/shared/*.ts are byte-for-byte copies of RulZ Studio's contract files (run `node scripts/sync-shared.mjs` to refresh).
const here = resolve(__dirname, '..')
const studio = resolve(here, '..', 'rulz-studio', 'src', 'shared')

describe('shared contract copies', () => {
  for (const name of ['phone.ts', 'types.ts', 'video.ts']) {
    it.skipIf(!existsSync(resolve(studio, name)))(`${name} is identical to RulZ Studio's`, () => {
      const ours = readFileSync(resolve(here, 'src', 'shared', name))
      const theirs = readFileSync(resolve(studio, name))
      expect(ours.equals(theirs)).toBe(true)
    })
  }
})
