import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { afterAll, describe, expect, it } from 'vitest'
import { modelLibraryIndexPath, readModelLibraryTriggers, splitTriggerWords } from '../src/main/integrations/modelLibrary'

const root = mkdtempSync(join(tmpdir(), 'studio-ml-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))

const SHA_A = 'a'.repeat(64)
const SHA_B = 'b'.repeat(64)

/** A small index with Model Library's layout (files + civitai), in WAL mode as the real one is. */
function makeIndex(name: string, opts: { files?: boolean } = {}): string {
  const path = join(root, name)
  const db = new DatabaseSync(path)
  db.exec('PRAGMA journal_mode = WAL')
  if (opts.files !== false) {
    db.exec('CREATE TABLE files (key TEXT PRIMARY KEY, side TEXT, path TEXT, sha256 TEXT, run TEXT)')
    db.exec('CREATE TABLE civitai (sha256 TEXT PRIMARY KEY, json TEXT, checked_at REAL)')
    const ins = db.prepare('INSERT INTO files (key, side, path, sha256, run) VALUES (?, ?, ?, ?, ?)')
    ins.run('wsl:/c/models/loras/run.safetensors', 'wsl', '/c/models/loras/run.safetensors', SHA_A, JSON.stringify({ trigger_word: 'ohwx person, style x' }))
    ins.run('wsl:/c/models/loras/civ.safetensors', 'wsl', '/c/models/loras/civ.safetensors', SHA_B, null)
    ins.run('wsl:/c/models/loras/none.safetensors', 'wsl', '/c/models/loras/none.safetensors', null, null)
    db.prepare('INSERT INTO civitai VALUES (?, ?, ?)').run(SHA_B, JSON.stringify({ trained_words: ['civ word', 'second'] }), 1)
  } else db.exec('CREATE TABLE other (x TEXT)')
  db.close()
  return path
}

describe('Model Library triggers', () => {
  it('finds the linked run\'s trigger word by path', () => {
    const idx = makeIndex('a.sqlite')
    expect(readModelLibraryTriggers(idx, { linuxPath: '/c/models/loras/run.safetensors' })).toEqual(['ohwx person', 'style x'])
  })
  it('falls back to Civitai trained words, and finds a row by sha256', () => {
    const idx = makeIndex('b.sqlite')
    expect(readModelLibraryTriggers(idx, { linuxPath: '/c/models/loras/civ.safetensors' })).toEqual(['civ word', 'second'])
    expect(readModelLibraryTriggers(idx, { sha256: SHA_B.toUpperCase() })).toEqual(['civ word', 'second'])
  })
  it('gives nothing for an unknown file or one without words', () => {
    const idx = makeIndex('c.sqlite')
    expect(readModelLibraryTriggers(idx, { linuxPath: '/c/models/loras/none.safetensors' })).toEqual([])
    expect(readModelLibraryTriggers(idx, { linuxPath: '/c/models/loras/other.safetensors' })).toEqual([])
    expect(readModelLibraryTriggers(idx, {})).toEqual([])
  })
  it('gives nothing, and no error, for a missing file, another layout or a broken file', () => {
    expect(readModelLibraryTriggers(join(root, 'missing.sqlite'), { linuxPath: '/x' })).toEqual([])
    expect(readModelLibraryTriggers(makeIndex('d.sqlite', { files: false }), { linuxPath: '/x' })).toEqual([])
    const broken = join(root, 'broken.sqlite')
    writeFileSync(broken, 'this is not a database at all, just text')
    expect(readModelLibraryTriggers(broken, { linuxPath: '/x' })).toEqual([])
  })
  it('does not change the index', () => {
    const idx = makeIndex('e.sqlite')
    const db = new DatabaseSync(idx)
    db.prepare('UPDATE files SET run = ? WHERE sha256 = ?').run(JSON.stringify({ trigger_word: 'before' }), SHA_A)
    db.close()
    expect(readModelLibraryTriggers(idx, { sha256: SHA_A })).toEqual(['before'])
    const check = new DatabaseSync(idx, { readOnly: true })
    expect((check.prepare('SELECT count(*) AS n FROM files').get() as { n: number }).n).toBe(3)
    check.close()
  })
  it('knows the index path and splits words', () => {
    expect(modelLibraryIndexPath('C:\\x')).toBe(join('C:\\x', 'RulZ-Model-Library', 'index.sqlite'))
    expect(splitTriggerWords(' a, b ;a,, c\nd')).toEqual(['a', 'b', 'c', 'd'])
  })
})
