// Pasting many files of one folder: whether that folder is the target is asked once, not for every file. The rules of
// docs/design.md stay as they were, also when a folder changes meanwhile.
import * as fs from 'node:fs'
import { describe, expect, it } from 'vitest'
import type { FileSystem } from '../../src/main/fileSystem'
import { Engine, type Reporter } from '../../src/main/operations'
import type { ConflictChoice, OperationResult, PasteConflict } from '../../src/shared/types'
import { drives, type Drives } from './driveFs'
import { failure } from './helpers'

interface Asked {
  drive: Drives
  /** How often each folder's real path was asked for. */
  real: Record<string, number>
  conflicts(sources: string[], target: string): Promise<PasteConflict[]>
  paste(mode: 'copy' | 'move', sources: string[], target: string, choice?: ConflictChoice, names?: string[]): Promise<OperationResult>
}

function world(change: (d: Drives) => Partial<FileSystem> = () => ({})): Asked {
  const drive = drives()
  const real: Record<string, number> = {}
  const patched: FileSystem = { ...drive.fs, ...change(drive) }
  const realpath = patched.realpath
  patched.realpath = (p) => {
    real[p] = (real[p] ?? 0) + 1
    return realpath(p)
  }
  const engine = new Engine({ fs: patched, trashItem: async () => undefined, recycleLimit: async () => ({ ok: true, bytes: 1e12 }) })
  const report: Reporter = { signal: new AbortController().signal, progress: () => undefined }
  return {
    drive,
    real,
    conflicts: (sources, target) => engine.conflicts(sources, target),
    paste: (mode, sources, target, choice = 'skip', names = []) => engine.transfer({ mode, sources, target, choice, conflicts: names }, report)
  }
}

const files = (drive: Drives, folder: string, names: string[]): string[] => names.map((n) => drive.write(`${folder}\\${n}`))
const names = (drive: Drives, folder: string): string[] => fs.readdirSync(drive.at(folder)).sort()
const many = Array.from({ length: 40 }, (_, i) => `file ${i}.txt`)

describe('many files of one folder', () => {
  it.each(['copy', 'move'] as const)('a %s asks once where the folder really is', async (mode) => {
    const w = world()
    const sources = files(w.drive, 'C:\\from', many)
    fs.mkdirSync(w.drive.at('D:\\to'))
    expect(await w.paste(mode, sources, 'D:\\to')).toMatchObject({ created: many.map((n) => `D:\\to\\${n}`), problems: [] })
    expect(w.real).toEqual({ 'C:\\from': 1, 'D:\\to': 1 })
  })

  it('so does the question before the paste, when all names are taken', async () => {
    const w = world()
    const sources = files(w.drive, 'C:\\from', many)
    files(w.drive, 'D:\\to', many)
    expect((await w.conflicts(sources, 'D:\\to')).map((c) => c.name)).toEqual(many)
    expect(w.real).toEqual({ 'C:\\from': 1, 'D:\\to': 1 })
  })

  it('files of several folders (found by a search) are looked at for each folder', async () => {
    const w = world()
    const sources = [...files(w.drive, 'C:\\été', ['1', '2']), ...files(w.drive, 'C:\\from\\deep', ['3']), ...files(w.drive, 'D:\\to', ['4']), ...files(w.drive, 'C:\\été', ['5'])]
    const r = await w.paste('copy', sources, 'D:\\to')
    expect(r.problems).toEqual([])
    // The one that was in the target already is copied beside itself.
    expect(names(w.drive, 'D:\\to')).toEqual(['1', '2', '3', '4', '4 - Copy', '5'])
    expect(w.real['C:\\été']).toBe(1)
    expect(w.real['C:\\from\\deep']).toBe(1)
  })
})

describe('the same folder under another name', () => {
  // C:\link is C:\from, as with a junction.
  const linked = (d: Drives): Partial<FileSystem> => {
    const plain = (p: string): string => p.replace(/^C:\\link/, 'C:\\from')
    return {
      lstat: (p) => d.fs.lstat(plain(p)),
      stat: (p) => d.fs.stat(plain(p)),
      realpath: (p) => d.fs.realpath(plain(p)),
      copyFile: (from, to) => d.fs.copyFile(plain(from), plain(to)),
      link: (from, to) => d.fs.link(plain(from), plain(to)),
      unlink: (p) => d.fs.unlink(plain(p))
    }
  }

  it('is still seen for every file: copies get a name of their own, and a move is refused', async () => {
    const w = world(linked)
    const sources = files(w.drive, 'C:\\from', ['a.txt', 'b.txt'])
    expect(await w.conflicts(sources, 'C:\\link')).toEqual([])
    const copied = await w.paste('copy', sources, 'C:\\link')
    expect(copied).toMatchObject({ created: ['C:\\link\\a - Copy.txt', 'C:\\link\\b - Copy.txt'], problems: [] })
    const moved = await w.paste('move', sources, 'C:\\link')
    expect(moved.problems.map((p) => p.reason)).toEqual(Array(2).fill('It is already in this folder.'))
    expect(names(w.drive, 'C:\\from')).toEqual(['a - Copy.txt', 'a.txt', 'b - Copy.txt', 'b.txt'])
  })
})

describe('a folder that changes during the paste', () => {
  it('that turns into the target: nothing is replaced, also when "Replace" was chosen', async () => {
    let swapped = false
    // After the first file, C:\from is a junction to the target.
    const w = world((d) => {
      const now = (p: string): string => (swapped ? p.replace(/^C:\\from/, 'D:\\to') : p)
      return {
        lstat: (p) => d.fs.lstat(now(p)),
        stat: (p) => d.fs.stat(now(p)),
        realpath: (p) => d.fs.realpath(now(p)),
        copyFile: async (from, to) => {
          await d.fs.copyFile(now(from), to)
          swapped = true
        }
      }
    })
    const sources = files(w.drive, 'C:\\from', ['a', 'b', 'c'])
    for (const n of ['b', 'c']) w.drive.write(`D:\\to\\${n}`, `the old ${n}`)
    const r = await w.paste('copy', sources, 'D:\\to', 'replace', ['b'])
    expect(r.created).toEqual(['D:\\to\\a'])
    expect(r.problems.map((p) => p.path)).toEqual(['C:\\from\\b', 'C:\\from\\c'])
    expect(r.problems[0].reason).toBe('Both are the same file, so this was left out.')
    for (const n of ['b', 'c']) expect(fs.readFileSync(w.drive.at(`D:\\to\\${n}`), 'utf8')).toBe(`the old ${n}`)
    expect(names(w.drive, 'D:\\to')).toEqual(['a', 'b', 'c'])
  })

  it('that could not be read is asked again for the next file', async () => {
    let fails = 1
    const w = world((d) => ({
      stat: async (p) => {
        if (p === 'C:\\from' && fails-- > 0) throw failure('EBUSY')
        return d.fs.stat(p)
      }
    }))
    const sources = files(w.drive, 'C:\\from', ['a', 'b', 'c'])
    fs.mkdirSync(w.drive.at('D:\\to'))
    const r = await w.paste('copy', sources, 'D:\\to')
    expect(r.problems).toEqual([{ path: 'C:\\from\\a', reason: 'It is in use by another program.' }])
    expect(names(w.drive, 'D:\\to')).toEqual(['b', 'c'])
  })
})
