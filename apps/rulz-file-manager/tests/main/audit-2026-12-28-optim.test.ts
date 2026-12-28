// Regression tests for the optimization audit of 28 December 2026: a change in the open folder reads only what changed, and coming
// back to the window reads the free space without starting PowerShell. In every doubtful case all is read, as before.
import * as fs from 'node:fs'
import { tmpdir } from 'node:os'
import { win32 } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { Drive, Listing, Result } from '../../src/shared/types'
import { createDrives } from '../../src/main/drives'
import { nodeFileSystem } from '../../src/main/fileSystem'
import { createHandlers, type IpcDeps } from '../../src/main/ipc'
import { FolderReader } from '../../src/main/listing'
import { createPowerShell } from '../../src/main/systemPrograms'
import { FolderWatchers, type WatcherLike } from '../../src/main/watch'
import { drives as twoDrives } from './driveFs'
import { failure } from './helpers'

const OUT = 'C:\\out'
const LONG_AGO = Date.now() / 1000 - 30 * 24 * 60 * 60

/** A window that has the folder open: 30 files that nobody has written to for a month. */
async function open(realWatch = false) {
  const d = twoDrives()
  const write = (name: string, content: string, settled = true): void => {
    d.write(`${OUT}\\${name}`, content)
    if (settled) fs.utimesSync(d.at(`${OUT}\\${name}`), LONG_AGO, LONG_AGO)
  }
  for (let i = 0; i < 30; i++) write(`${i}.png`, 'x')
  const hidden = new Set<string>()
  /** The files that were read. */
  const read: string[] = []
  /** Runs while the names of the folder are read. */
  const during = { now: (): void => undefined }
  let tell: (event?: string, name?: string | null) => void = () => undefined
  let fail: (e: Error) => void = () => undefined
  const told: string[] = []
  const names: (string | null | undefined)[] = []
  const watchers = new FolderWatchers({
    watch: (folder, changed): WatcherLike => {
      if (realWatch) return fs.watch(d.at(folder), { persistent: false }, (event, name) => (names.push(name), changed(event, name)))
      tell = changed
      return { close: () => undefined, on: (_e, l) => void (fail = l) }
    },
    notify: (_o, folder) => told.push(folder)
  })
  const files = {
    ...d.fs,
    lstat: (path: string) => (read.push(win32.basename(path)), d.fs.lstat(path)),
    readdir: async (path: string) => {
      const dirents = await d.fs.readdir(path)
      during.now()
      return dirents
    }
  }
  const reader = new FolderReader(files, async () => new Set(hidden), {})
  const h = createHandlers({ fs: files, reader, watchers, searches: { stop: () => undefined } } as unknown as IpcDeps)
  const ask = async (follow?: boolean): Promise<Listing> => {
    read.length = 0
    const r = (await h.calls.list(1, OUT, follow)) as Result<Listing>
    if (!r.ok) throw new Error(r.error)
    return r.value
  }
  await h.calls.watch(1, OUT)
  await ask(true) // what changed between the first listing and the watching is not known, so this one reads all
  expect(read).toHaveLength(30)
  return {
    d, write, hidden, read, during, told, names, watchers, files, reader, h, ask,
    tell: (name: string | null, event = 'change') => tell(event, name),
    fail: () => fail(failure('EPERM')),
    /** What a window that reads everything would show. */
    truth: async () => (await new FolderReader(d.fs, async () => new Set(hidden), {}).list(OUT)).entries,
    done: () => h.forget(1)
  }
}

describe('a change in the open folder', () => {
  it('reads the changed and the new files only, and answers with the whole folder', async () => {
    const f = await open()
    f.write('7.png', 'longer than before')
    f.tell('7.png')
    f.write('new.png', 'xx')
    f.tell('new.png', 'rename')
    fs.unlinkSync(f.d.at(`${OUT}\\3.png`))
    f.tell('3.png', 'rename')
    f.hidden.add('9.png')
    f.tell('9.png')
    f.hidden.add('10.png') // hidden ones are asked for each time
    const now = await f.ask(true)
    expect([...f.read].sort()).toEqual(['7.png', '9.png', 'new.png'])
    expect(now.entries).toEqual(await f.truth())
    expect(now.entries.find((e) => e.name === '7.png')).toMatchObject({ size: 18, hidden: false })
    expect(now.entries.find((e) => e.name === '10.png')).toMatchObject({ size: 1, hidden: true })
    // the next one builds on this one
    f.tell('new.png')
    expect((await f.ask(true)).entries).toEqual(await f.truth())
    expect(f.read).toEqual(['new.png'])
    f.done()
  })

  it('F5, and the listing after an operation, read everything', async () => {
    const f = await open()
    f.write('7.png', 'changed, and Windows said nothing')
    expect((await f.ask()).entries).toEqual(await f.truth())
    expect(f.read).toHaveLength(30)
    // and what they found is not forgotten at the next change
    f.tell('1.png')
    expect((await f.ask(true)).entries).toEqual(await f.truth())
    expect(f.read).toEqual(['1.png'])
    f.done()
  })

  it('another folder in the place of the open one is read whole', async () => {
    const f = await open()
    fs.renameSync(f.d.at(OUT), f.d.at('C:\\old')) // the watcher goes with it
    for (let i = 0; i < 30; i++) f.write(`${i}.png`, 'other pictures')
    f.tell('1.png')
    expect((await f.ask(true)).entries).toEqual(await f.truth())
    expect(f.read).toHaveLength(30)
    f.done()
  })

  it('a change of only the capitals in a name leaves one row', async () => {
    const f = await open()
    fs.renameSync(f.d.at(`${OUT}\\7.png`), f.d.at(`${OUT}\\7.PNG`))
    f.tell('7.png', 'rename')
    f.tell('7.PNG', 'rename')
    const names = (await f.ask(true)).entries.map((e) => e.name)
    expect(names.filter((n) => n.toLowerCase() === '7.png')).toEqual(['7.PNG'])
    expect(f.read).toEqual(['7.PNG'])
    f.done()
  })

  it.each<[string, (f: Awaited<ReturnType<typeof open>>) => unknown]>([
    ['Windows gives no name', (f) => f.tell(null)],
    ['the name is in no list, as a short one', (f) => f.tell('LONGNA~1.PNG')],
    ['very many files changed', (f) => {
      for (let i = 0; i < 201; i++) {
        f.write(`more ${i}.png`, 'x')
        f.tell(`more ${i}.png`, 'rename')
      }
    }],
    ['the watcher failed', (f) => f.fail()],
    ['an operation needed the folder', (f) => f.watchers.release(OUT)()],
    ['an operation has the folder now, so nobody watches it', (f) => f.watchers.release(OUT)],
    ['the folder changed before it was watched', (f) => f.watchers.missed(1, OUT)],
    ['the window went on and came back', async (f) => (await f.h.calls.watch(1, 'C:\\'), f.h.calls.watch(1, OUT))],
    ['the last reading failed', async (f) => {
      f.tell('1.png')
      const { stat } = f.files
      f.files.stat = async () => Promise.reject(failure('EIO'))
      await expect(f.ask(true)).rejects.toThrow()
      f.files.stat = stat
    }]
  ])('reads everything when %s', async (_why, doubt) => {
    const f = await open()
    f.tell('2.png')
    await doubt(f)
    f.write('7.png', 'changed') // nobody told
    const now = await f.ask(true)
    expect(now.entries).toEqual(await f.truth())
    expect(f.read).toHaveLength(now.entries.length)
    f.done()
  })

  it('what happens while the folder is read is for the next time, and something unknown makes that read everything', async () => {
    const f = await open()
    f.tell('1.png')
    f.during.now = () => f.tell('5.png')
    await f.ask(true)
    expect(f.read).toEqual(['1.png'])
    f.during.now = () => f.tell(null)
    await f.ask(true)
    expect(f.read).toEqual(['5.png'])
    f.during.now = () => undefined
    await f.ask(true)
    expect(f.read).toHaveLength(30)
    f.done()
  })

  it('only the last of two readings at a time counts', async () => {
    const f = await open()
    const [first, second] = [f.watchers.follow(1, OUT), f.watchers.follow(1, OUT)]
    first?.shown(await f.reader.list(OUT))
    expect(f.watchers.follow(1, OUT)?.since).toBeNull()
    second?.shown(await f.reader.list(OUT)) // overtaken as well by now
    expect(f.watchers.follow(1, OUT)?.since).toBeNull()
    f.done()
  })

  it('files written to lately, folders and links are always read: Windows does not tell everything about them', async () => {
    const f = await open()
    f.write('training.log', 'step 1', false)
    fs.mkdirSync(f.d.at(`${OUT}\\sub`))
    fs.symlinkSync(f.d.at(`${OUT}\\sub`), f.d.at(`${OUT}\\link`), 'junction')
    for (const name of ['training.log', 'sub', 'link']) f.tell(name, 'rename')
    await f.ask(true)
    fs.appendFileSync(f.d.at(`${OUT}\\training.log`), ', step 2')
    f.tell('1.png')
    const now = await f.ask(true)
    expect([...f.read].sort()).toEqual(['1.png', 'link', 'sub', 'training.log'])
    expect(now.entries.find((e) => e.name === 'training.log')?.size).toBe(14)
    f.done()
  })

  it('a network folder is always read whole, also one with a drive letter', async () => {
    const f = await open()
    for (const real of ['\\\\nas\\out', null]) {
      f.files.realpath = async () => real ?? Promise.reject(failure('EISDIR')) // null: Windows cannot tell
      await f.ask(true)
      f.tell('1.png')
      await f.ask(true)
      expect(f.read).toHaveLength(30)
    }
    f.done()
  })

  it('works with the names that the real fs.watch gives', async () => {
    const f = await open(true)
    f.write('7.png', 'longer than before')
    f.write('new.png', 'xx')
    fs.unlinkSync(f.d.at(`${OUT}\\3.png`))
    await vi.waitFor(() => expect(f.names).toEqual(expect.arrayContaining(['7.png', 'new.png', '3.png'])), 20_000)
    await vi.waitFor(async () => expect((await f.ask(true)).entries).toEqual(await f.truth()), 20_000)
    f.done()
  })
})

describe('the free space of the drives', () => {
  const GB = 1024 ** 3
  const list: Drive[] = [
    { path: 'C:\\', label: 'Fast', kind: 'fixed', total: 900 * GB, free: 40 * GB },
    { path: 'D:\\', label: 'CD drive', kind: 'cd', total: null, free: null },
    { path: 'E:\\', label: 'Stick', kind: 'removable', total: 64 * GB, free: 5 * GB },
    { path: 'F:\\', label: 'USB drive', kind: 'removable', total: null, free: null },
    { path: 'Z:\\', label: 'NAS', kind: 'network', total: 100 * GB, free: 9 * GB }
  ]
  const KIND = { fixed: 'Fixed', removable: 'Removable', network: 'Network', cd: 'CDRom', other: 'Ram' }

  function setup() {
    const s = { programs: 0, asked: [] as string[], now: 0, device: false, space: new Map([['C:\\', { total: 900 * GB, free: 40 * GB }], ['E:\\', { total: 64 * GB, free: 5 * GB }]]) }
    const drives = createDrives(
      async () => {
        s.programs++
        return { ok: true, lines: list.map(({ kind, ...d }) => ({ ...d, type: KIND[kind] })) }
      },
      {
        fs: {
          space: async (path) => {
            s.asked.push(path)
            return s.space.get(path) ?? Promise.reject(failure('ENXIO'))
          }
        },
        devicesChanged: () => [s.device, (s.device = false)][0],
        now: () => s.now
      }
    )
    return { s, drives }
  }

  it('coming back to the window 20 times starts no program, and shows what is free now', async () => {
    const { s, drives } = setup()
    expect(await drives()).toEqual(list)
    s.space.set('C:\\', { total: 900 * GB, free: 39 * GB })
    for (let i = 0; i < 20; i++) {
      s.now += 2000
      expect(await drives(true)).toEqual(list.map((d) => (d.path === 'C:\\' ? { ...d, free: 39 * GB } : d)))
    }
    expect(s.programs).toBe(1)
    expect([...new Set(s.asked)]).toEqual(['C:\\', 'E:\\', 'F:\\']) // a network drive that is off would not answer for long
  })

  it('PowerShell makes the list at the start, after an operation, after a minute, and when a drive is new, gone or another one', async () => {
    const { s, drives } = setup()
    await drives(true)
    expect(s.programs).toBe(1)
    await drives()
    expect(s.programs).toBe(2)
    s.now += 60_000
    await drives(true)
    expect(s.programs).toBe(3)
    s.device = true
    await drives(true)
    expect(s.programs).toBe(4)
    s.space.set('E:\\', { total: 32 * GB, free: 1 * GB })
    await drives(true)
    expect(s.programs).toBe(5)
    s.space.delete('E:\\')
    await drives(true)
    expect(s.programs).toBe(6)
    s.space.set('E:\\', { total: 64 * GB, free: 5 * GB })
    s.space.set('F:\\', { total: 8 * GB, free: 1 * GB })
    await drives(true)
    expect(s.programs).toBe(7)
  })

  it('is asked for once at a time, and not at all while the list is made', async () => {
    const { s, drives } = setup()
    await Promise.all([drives(), drives(true)])
    expect([s.programs, s.asked.length]).toEqual([1, 0])
    const [a, b] = await Promise.all([drives(true), drives(true)])
    expect(b).toBe(a)
    expect(s.asked).toHaveLength(3)
  })

  it('is what the system says', async () => {
    const at = win32.parse(tmpdir()).root || '/'
    const { total, free } = await nodeFileSystem().space(at)
    const s = fs.statfsSync(at)
    expect(total).toBe(s.blocks * s.bsize)
    expect(total).toBeGreaterThan(0)
    expect(free).toBeGreaterThanOrEqual(0)
    expect(free).toBeLessThanOrEqual(total)
    await expect(nodeFileSystem().space(`${at}rulz-no-such-folder/x`)).rejects.toThrow()
  })

  it.runIf(process.platform === 'win32')('has the same total as in the list of PowerShell, so the list is used again', async () => {
    let programs = 0
    const powershell = createPowerShell()
    const drives = createDrives((script, input) => (programs++, powershell(script, input, 60_000)))
    const first = await drives()
    expect(first.find((d) => d.path === win32.parse(tmpdir()).root.toUpperCase())?.total).toBeGreaterThan(0)
    const again = await drives(true)
    expect(programs).toBe(1)
    expect(again.map((d) => ({ ...d, free: null }))).toEqual(first.map((d) => ({ ...d, free: null })))
  })
})
