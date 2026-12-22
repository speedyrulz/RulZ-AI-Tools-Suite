// The prompt library after a write that failed once (a locked file, a full disk), and an import with a byte order mark.
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { PromptStore } from '../src/main/prompts/store'

describe('the prompt library', () => {
  let dir: string
  beforeEach(() => (dir = mkdtempSync(join(tmpdir(), 'rulz-prompts-'))))
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  it('saves again after one write failed', async () => {
    const path = join(dir, 'prompts.json')
    const s = new PromptStore(path)
    await s.save({ id: '', title: 'A', text: 'one' })
    // A folder in the file's place makes the write fail on every system.
    rmSync(path)
    mkdirSync(join(path, 'x'), { recursive: true })
    await expect(s.save({ id: '', title: 'B', text: 'two' })).rejects.toThrow()
    rmSync(path, { recursive: true })
    const list = await s.save({ id: '', title: 'C', text: 'three' })
    expect(list.map((p) => p.title)).toContain('C')
    expect(JSON.parse(readFileSync(path, 'utf8')).prompts.map((p: { title: string }) => p.title)).toContain('C')
  }, 30_000)

  it('imports a JSON file that starts with a byte order mark', async () => {
    const file = join(dir, 'in.json')
    writeFileSync(file, '\uFEFF' + JSON.stringify({ prompts: [{ title: 'A', text: 'one' }] }))
    expect((await new PromptStore(join(dir, 'p.json')).importFile(file)).added).toBe(1)
  })
})
