// Image Tournament moves losing pictures away, so it must only ever get copies. Real temp folders, so this runs on
// Windows and Linux alike.
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { createHandoff, type HandoffDeps } from '../src/main/integrations/handoff'

const A = '20260101-120000-abcd-1'
const B = '20260101-120000-abcd-2'

let root: string
let libraryDir: string
let exe: string
let paths: Record<string, string>
let spawned: string[][]
let opened: string[]
let how: unknown[]

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'handoff-'))
  libraryDir = join(root, 'library')
  exe = join(root, 'tournament.exe')
  writeFileSync(exe, '')
  const day = join(libraryDir, 'Library', '2026-01-01')
  mkdirSync(day, { recursive: true })
  paths = { [A]: join(day, 'a.png'), [B]: join(day, 'b.png') }
  writeFileSync(paths[A], 'first')
  writeFileSync(paths[B], 'second picture')
  utimesSync(paths[A], 1_700_000_000.5, 1_700_000_000.5)
  spawned = []
  opened = []
  how = []
})
afterEach(() => rmSync(root, { recursive: true, force: true }))

function handoff(over: Partial<HandoffDeps> = {}) {
  return createHandoff({
    library: { filePath: (id) => paths[id] ?? null },
    libraryDir: () => libraryDir,
    openPath: async (p) => {
      opened.push(p)
      return ''
    },
    openExternal: async () => undefined,
    showItemInFolder: () => undefined,
    spawn: (command, args, options) => {
      spawned.push(args)
      how.push(command, options)
      const child = Object.assign(new EventEmitter(), { unref: () => void how.push('unref') })
      setImmediate(() => child.emit('spawn'))
      return child as never
    },
    appData: root,
    readText: () => JSON.stringify({ 'image-tournament': { launchPath: exe, launchArgs: ['--x'] }, 'image-grid': { launchPath: exe } }),
    ...over
  })
}

const copyOf = (id: string, name: string): string => join(libraryDir, 'Tournament', id, name)

describe('Image Tournament gets copies', () => {
  it('copies each picture into its own folder, keeps the time, and hands over the copies', async () => {
    await handoff().imageTournament([A, '20260101-120000-abcd-9', B])
    expect(spawned).toEqual([['--x', copyOf(A, 'a.png'), copyOf(B, 'b.png')]])
    expect(readFileSync(copyOf(A, 'a.png'), 'utf8')).toBe('first')
    expect(Math.abs(statSync(copyOf(A, 'a.png')).mtimeMs - statSync(paths[A]).mtimeMs)).toBeLessThan(2)
    expect(how).toEqual([exe, expect.objectContaining({ detached: true, stdio: 'ignore' }), 'unref'])
    // the originals stay, and no temporary file is left
    expect(readFileSync(paths[A], 'utf8')).toBe('first')
    expect(readdirSync(join(libraryDir, 'Tournament', A))).toEqual(['a.png'])
  })

  it('reuses an unchanged copy, and copies again when it was moved away or differs', async () => {
    const h = handoff()
    await h.imageTournament([A])
    const dest = copyOf(A, 'a.png')
    // same size and time: left alone, which the changed letters show
    const { atime, mtime } = statSync(dest)
    writeFileSync(dest, 'FIRST')
    utimesSync(dest, atime, mtime)
    await h.imageTournament([A])
    expect(readFileSync(dest, 'utf8')).toBe('FIRST')
    // another time: copied again
    utimesSync(dest, 1_600_000_000, 1_600_000_000)
    await h.imageTournament([A])
    expect(readFileSync(dest, 'utf8')).toBe('first')
    // a lost match: the tournament moved it to Losers
    mkdirSync(join(dirname(dest), 'Losers'))
    renameSync(dest, join(dirname(dest), 'Losers', 'a.png'))
    await h.imageTournament([A])
    expect(readFileSync(dest, 'utf8')).toBe('first')
  })

  it('launches nothing when a copy fails', async () => {
    // a file where the second picture's folder belongs
    mkdirSync(join(libraryDir, 'Tournament'))
    writeFileSync(join(libraryDir, 'Tournament', B), '')
    await expect(handoff().imageTournament([A, B])).rejects.toThrow(/Could not copy b\.png.*nothing was sent/)
    expect(spawned).toHaveLength(0)
  })

  it('checks the length of the copies\' paths before copying anything', async () => {
    // long enough that only the copies' paths are over the limit, not the originals'
    libraryDir = join(root, 'x'.repeat(100))
    const ids = Array.from({ length: 200 }, (_, i) => `20260101-120000-abcd-${i + 1}`)
    await expect(handoff({ library: { filePath: () => paths[A] } }).imageTournament(ids)).rejects.toThrow(/Too many/)
    expect(existsSync(join(libraryDir, 'Tournament'))).toBe(false)
    expect(spawned).toHaveLength(0)
  })

  it('refuses an id that is not a library id', async () => {
    const h = handoff({ library: { filePath: () => paths[A] } })
    await expect(h.imageTournament(['..'])).rejects.toThrow(/unexpected id/)
    expect(existsSync(join(libraryDir, 'Tournament'))).toBe(false)
  })

  it('leaves Image Grid on the originals', async () => {
    await handoff().imageGrid([A])
    expect(spawned).toEqual([[paths[A]]])
    expect(existsSync(join(libraryDir, 'Tournament'))).toBe(false)
  })
})

describe('the Tournament folder', () => {
  it('counts files and bytes, also in subfolders, and says zero when there is none', async () => {
    const h = handoff()
    const path = join(libraryDir, 'Tournament')
    expect(await h.tournamentFolder()).toEqual({ path, files: 0, bytes: 0 })
    await h.imageTournament([A, B])
    mkdirSync(join(path, A, 'Losers'))
    writeFileSync(join(path, A, 'Losers', 'c.png'), '123')
    expect(await h.tournamentFolder()).toEqual({ path, files: 3, bytes: 5 + 14 + 3 })
  })

  it('follows the library folder as it is at the time of the call', async () => {
    const h = handoff()
    libraryDir = join(root, 'elsewhere')
    expect((await h.tournamentFolder()).path).toBe(join(root, 'elsewhere', 'Tournament'))
  })

  it('is created and opened, and says in words when Explorer cannot open it', async () => {
    await handoff().openTournamentFolder()
    expect(opened).toEqual([join(libraryDir, 'Tournament')])
    expect(existsSync(opened[0])).toBe(true)
    await expect(handoff({ openPath: async () => 'No app for folders' }).openTournamentFolder()).rejects.toThrow(
      'Could not open the Tournament folder: No app for folders'
    )
  })
})
