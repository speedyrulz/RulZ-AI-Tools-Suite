import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

const yml = readFileSync(join(__dirname, '..', '.github', 'workflows', 'wiki-sync.yml'), 'utf8').replace(/\r\n/g, '\n')

describe('the Wiki sync workflow', () => {
  it('starts from the last synced commit, so a run cancelled by a close merge is caught up by the next', () => {
    expect(yml).toContain('for c in "$last" "$BEFORE"; do')
    expect(yml).toContain('git diff --name-status --no-renames "$base" "$head" -- wiki/')
    // the line the next sync reads is the one this sync writes
    expect(yml).toContain('-m "From ${GITHUB_REPOSITORY}@${head} (wiki/ folder)."')
    expect(yml).toContain('^From ${GITHUB_REPOSITORY}@([0-9a-f]{7,40}) \\(wiki/ folder\\)\\.\\$')
  })

  it('copies main as it is now, never the older commit a late run was started for', () => {
    expect(yml).toMatch(/uses: actions\/checkout@v4\n\s+with:\n\s+ref: main\b/)
    expect(yml).not.toContain('GITHUB_SHA')
  })
})
