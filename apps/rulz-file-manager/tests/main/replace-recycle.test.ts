// Replace and the Recycle Bin (rules 1, 3 and 4 of docs/design.md), with a fake Recycle Bin inside the temporary folder.
import * as fs from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { failure, leftovers, World } from './helpers'

function clashing(twoDrives: boolean): { w: World; source: string; old: string } {
  const w = new World()
  if (twoDrives) w.twoDrives()
  return { w, source: w.write(join(w.c, 'a.txt'), 'new'), old: w.write(join(w.d, 'a.txt'), 'old') }
}

const WAYS = [
  ['copy', false],
  ['move', false],
  ['move', true]
] as const

describe('replace (rule 3)', () => {
  for (const [mode, twoDrives] of WAYS) {
    const way = `${mode}${twoDrives ? ' to another drive' : ''}`

    it(`${way}: the old file goes to the Recycle Bin, the new one takes its name`, async () => {
      const { w, source, old } = clashing(twoDrives)
      const r = await w.paste(mode, [source], w.d, 'replace')
      expect(r).toEqual({ created: [old], problems: [], cancelled: false })
      expect(w.read(old)).toBe('new')
      expect(w.trashed).toEqual([old])
      expect(w.tree(w.bin)).toEqual({ '1-a.txt': 'old' })
      expect(fs.existsSync(source)).toBe(mode === 'copy')
      expect(leftovers(w)).toEqual([])
    })

    it(`${way}: the new file is complete under another name before the old one goes`, async () => {
      const { w, source } = clashing(twoDrives)
      let there: string[] = []
      w.deps.trashItem = async (path) => {
        there = Object.values(w.tree(w.d)).sort()
        await w.trash(path)
      }
      await w.paste(mode, [source], w.d, 'replace')
      expect(there).toEqual(['new', 'old'])
    })

    const refusals: [string, (w: World) => void][] = [
      ['Windows refuses', (w) => void (w.deps.trashItem = async () => Promise.reject(new Error('no')))],
      ['Windows says yes but leaves the file', (w) => void (w.deps.trashItem = async () => undefined)],
      ['the limit cannot be read', (w) => void (w.deps.recycleLimit = async () => ({ ok: false, reason: 'unknown' }))],
      ['the old file is larger than the Recycle Bin', (w) => void (w.deps.recycleLimit = async () => ({ ok: true, bytes: 3 }))]
    ]
    for (const [why, arrange] of refusals) {
      it(`${way}: both files stay as they were when ${why}`, async () => {
        const { w, source, old } = clashing(twoDrives)
        arrange(w)
        const r = await w.paste(mode, [source], w.d, 'replace')
        expect(r.created).toEqual([])
        expect(r.problems.map((p) => p.path)).toEqual([source])
        expect([w.read(source), w.read(old)]).toEqual(['new', 'old'])
        expect(leftovers(w)).toEqual([])
      })
    }

    it(`${way}: when the last step fails, both files exist and the message says where`, async () => {
      const { w, source, old } = clashing(twoDrives)
      w.patch({ link: async () => Promise.reject(failure('EIO')) })
      const rename = w.deps.fs.rename
      w.patch({ rename: async (from, to) => (to === old ? Promise.reject(failure('EIO')) : rename(from, to)) })
      const r = await w.paste(mode, [source], w.d, 'replace')
      const [temp] = leftovers(w)
      expect(w.read(join(w.d, temp))).toBe('new')
      expect(w.tree(w.bin)).toEqual({ '1-a.txt': 'old' })
      expect(r.problems).toHaveLength(1)
      expect(r.problems[0].reason).toContain('Recycle Bin')
      expect(r.problems[0].reason).toContain(join(w.d, temp))
      if (mode === 'copy' || twoDrives) expect(w.read(source)).toBe('new')
    })

    it(`${way}: a file that takes the name in the last moment is not replaced`, async () => {
      const { w, source, old } = clashing(twoDrives)
      w.deps.trashItem = async (path) => {
        await w.trash(path)
        w.patch({
          link: async (from, to) => {
            w.write(old, 'someone else')
            return w.real.link(from, to)
          }
        })
      }
      const r = await w.paste(mode, [source], w.d, 'replace')
      expect(w.read(old)).toBe('someone else')
      expect(w.read(join(w.d, leftovers(w)[0]))).toBe('new')
      expect(r.problems).toHaveLength(1)
    })

    it(`${way}: cancel after the old file went does not stop the last step`, async () => {
      const { w, source, old } = clashing(twoDrives)
      w.deps.trashItem = async (path) => {
        await w.trash(path)
        w.stop.abort()
      }
      await w.paste(mode, [source], w.d, 'replace')
      expect(w.read(old)).toBe('new')
      expect(leftovers(w)).toEqual([])
    })

    it(`${way}: cancel before that leaves both as they were`, async () => {
      const { w, source, old } = clashing(twoDrives)
      // after the new file has its temporary name
      const lstat = w.deps.fs.lstat
      w.patch({
        lstat: (path) => {
          if (leftovers(w).length > 0) w.stop.abort()
          return lstat(path)
        }
      })
      const r = await w.paste(mode, [source], w.d, 'replace')
      expect(r.cancelled).toBe(true)
      expect([w.read(source), w.read(old)]).toEqual(['new', 'old'])
      expect(leftovers(w)).toEqual([])
    })
  }

  it('an existing file that changed since then is not replaced (rule 10)', async () => {
    const { w, source, old } = clashing(false)
    w.patch({
      copyFile: async (from, to) => {
        await w.real.copyFile(from, to)
        fs.writeFileSync(old, 'edited meanwhile')
      }
    })
    const r = await w.paste('copy', [source], w.d, 'replace')
    expect(r.problems[0].reason).toContain('changed meanwhile')
    expect(w.read(old)).toBe('edited meanwhile')
    expect(w.trashed).toEqual([])
    expect(leftovers(w)).toEqual([])
  })

  it('does not start a long copy when the old file could not be recycled anyway', async () => {
    const { w, source } = clashing(false)
    let copies = 0
    w.patch({ copyFile: async () => void copies++ })
    w.deps.recycleLimit = async () => ({ ok: false, reason: 'No Recycle Bin.' })
    expect((await w.paste('copy', [source], w.d, 'replace')).problems[0].reason).toBe('No Recycle Bin.')
    expect(copies).toBe(0)
  })

  it('a failing copy never touches the old file', async () => {
    const { w, source, old } = clashing(false)
    w.patch({ copyFile: async () => Promise.reject(failure('ENOSPC')) })
    await w.paste('copy', [source], w.d, 'replace')
    expect(w.read(old)).toBe('old')
    expect(w.trashed).toEqual([])
  })

  it('a source that cannot go back to its name is reported with its place', async () => {
    const { w, source } = clashing(false)
    w.deps.trashItem = async () => {
      w.write(source, 'someone else')
    }
    const r = await w.paste('move', [source], w.d, 'replace')
    const [temp] = leftovers(w)
    expect(w.read(join(w.d, temp))).toBe('new')
    expect(w.read(source)).toBe('someone else')
    expect(r.problems.some((p) => p.reason.includes(join(w.d, temp)))).toBe(true)
  })

  it('the same file is left out: a hard link, and the same folder through a junction', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'only one')
    fs.linkSync(a, join(w.d, 'a.txt'))
    fs.symlinkSync(w.c, join(w.d, 'same'), 'junction')
    for (const mode of ['copy', 'move'] as const) {
      const r = await w.paste(mode, [a], w.d, 'replace')
      expect(r.problems[0].reason).toContain('the same file')
    }
    const through = await w.paste('move', [a], join(w.d, 'same'), 'replace', ['a.txt'])
    expect(through.problems[0].reason).toBe('It is already in this folder.')
    expect(await w.engine().conflicts([a], join(w.d, 'same'))).toEqual([])
    expect(w.read(a)).toBe('only one')
    expect(w.trashed).toEqual([])
  })

  it('links are left out on either side', async () => {
    const w = new World()
    const dir = join(w.root, 'there')
    fs.mkdirSync(dir)
    const a = w.write(join(w.c, 'x'), 'file')
    fs.symlinkSync(dir, join(w.d, 'x'), 'junction')
    expect((await w.paste('copy', [a], w.d, 'replace')).problems[0].reason).toContain('link')
    const link = join(w.c, 'y')
    fs.symlinkSync(dir, link, 'junction')
    w.write(join(w.d, 'y'), 'file')
    expect((await w.paste('move', [link], w.d, 'replace')).problems[0].reason).toContain('link')
    expect(w.trashed).toEqual([])
  })
})

describe('folders are never merged or replaced (rule 4)', () => {
  it('"Replace" keeps both when either side is a folder', async () => {
    const w = new World()
    w.write(join(w.c, 'x', 'new'))
    w.write(join(w.d, 'x', 'old'))
    w.write(join(w.c, 'y'), 'file')
    w.write(join(w.d, 'y', 'old'))
    const sources = [join(w.c, 'x'), join(w.c, 'y')]
    expect(await w.engine().conflicts(sources, w.d)).toEqual([
      { name: 'x', isFolder: true },
      { name: 'y', isFolder: true }
    ])
    const r = await w.paste('copy', sources, w.d, 'replace')
    expect(r.created).toEqual([join(w.d, 'x (2)'), join(w.d, 'y (2)')])
    expect(w.tree(w.d)).toEqual({ 'x/': '', 'x/old': 'old', 'x (2)/': '', 'x (2)/new': 'new', 'y/': '', 'y/old': 'old', 'y (2)': 'file' })
    expect(w.trashed).toEqual([])
  })
})

describe('delete means the Recycle Bin (rule 1)', () => {
  it('recycles files and folders, and only what is gone counts', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    const dir = join(w.c, 'dir')
    const inside = w.write(join(dir, 'b.txt'))
    expect(await w.recycle([a, dir, inside])).toEqual({ created: [], problems: [], cancelled: false })
    expect(w.trashed).toEqual([a, dir])
    expect(w.names(w.c)).toEqual([])
    expect(w.released).toContain(dir)
  })

  it('reports what Windows leaves in place, also when it said yes, and goes on', async () => {
    const w = new World()
    const files = ['1', '2', '3'].map((n) => w.write(join(w.c, n)))
    w.deps.trashItem = async (path) => {
      if (path === files[0]) return
      if (path === files[1]) throw new Error('Failed to move item to trash')
      await w.trash(path)
    }
    const r = await w.recycle(files)
    expect(r.problems.map((p) => p.path)).toEqual(files.slice(0, 2))
    expect(r.problems[0].reason).toContain('still here')
    expect(w.names(w.c)).toEqual(['1', '2'])
  })

  it('asks before every item and refuses with the reason', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'))
    w.deps.recycleLimit = async () => ({ ok: false, reason: 'This drive has no Recycle Bin, so nothing was deleted.' })
    expect((await w.recycle([a])).problems).toEqual([{ path: a, reason: 'This drive has no Recycle Bin, so nothing was deleted.' }])
    expect(w.trashed).toEqual([])
  })

  it('refuses what is as large as the Recycle Bin or larger, a folder with all that is in it', async () => {
    const w = new World()
    const file = w.write(join(w.c, 'big'), Buffer.alloc(100))
    const dir = join(w.c, 'dir')
    w.write(join(dir, '1'), Buffer.alloc(50))
    w.write(join(dir, 'sub', '2'), Buffer.alloc(50))
    w.deps.recycleLimit = async () => ({ ok: true, bytes: 100 })
    const r = await w.recycle([file, dir])
    expect(r.problems).toHaveLength(2)
    expect(r.problems[1].reason).toContain('delete it for good')
    expect(w.trashed).toEqual([])
    w.deps.recycleLimit = async () => ({ ok: true, bytes: 101 })
    expect((await w.recycle([file, dir])).problems).toEqual([])
  })

  it('refuses a folder that could not be counted completely, or with another drive in it', async () => {
    const w = new World()
    const dir = join(w.c, 'dir')
    const inside = w.write(join(dir, 'sub', 'a'))
    w.patch({ readdir: async (p) => (p.endsWith('sub') ? Promise.reject(failure('EPERM')) : w.real.readdir(p)) })
    expect((await w.recycle([dir])).problems[0].reason).toContain('could not be counted')
    w.patch({ readdir: w.real.readdir, lstat: async (p) => (p === inside ? Promise.reject(failure('EPERM')) : w.real.lstat(p)) })
    expect((await w.recycle([dir])).problems[0].reason).toContain('could not be counted')
    w.patch({
      lstat: async (p) => {
        const st = await w.real.lstat(p)
        if (p.endsWith('sub')) st.dev += 1n
        return st
      }
    })
    expect((await w.recycle([dir])).problems[0].reason).toContain('could not be counted')
    expect(w.trashed).toEqual([])
  })

  it('refuses links, drive roots and names the Windows shell would take for another file', async () => {
    const w = new World()
    const link = join(w.c, 'link')
    fs.symlinkSync(w.d, link, 'junction')
    const plain = w.write(join(w.c, 'foo'), 'keep me')
    const dotted = `${plain}.`
    fs.writeFileSync(`\\\\?\\${dotted}`, 'dotted')
    const r = await w.recycle([link, 'C:\\', '\\\\server\\share\\', 'relative', '', dotted])
    expect(r.problems).toHaveLength(6)
    expect(w.trashed).toEqual([])
    fs.unlinkSync(`\\\\?\\${dotted}`)
  })

  it('counts links in a folder as nothing and does not follow them', async () => {
    const w = new World()
    const dir = join(w.c, 'dir')
    w.write(join(dir, 'a'), 'a')
    w.write(join(w.d, 'huge'), Buffer.alloc(5000))
    fs.symlinkSync(w.d, join(dir, 'link'), 'junction')
    w.deps.recycleLimit = async () => ({ ok: true, bytes: 100 })
    expect((await w.recycle([dir])).problems).toEqual([])
    expect(w.names(w.d)).toEqual(['huge'])
  })

  it('refuses a file that changed while it was being checked', async () => {
    const w = new World()
    const a = w.write(join(w.c, 'a.txt'), 'small')
    w.deps.recycleLimit = async () => ({ ok: true, bytes: 10 })
    let looks = 0
    w.patch({
      lstat: async (p) => {
        if (p === a && ++looks === 2) fs.writeFileSync(a, 'much larger than the bin')
        return w.real.lstat(p)
      }
    })
    expect((await w.recycle([a])).problems[0].reason).toContain('changed')
    expect(w.trashed).toEqual([])
  })

  it('cancel stops between items', async () => {
    const w = new World()
    const files = ['1', '2'].map((n) => w.write(join(w.c, n)))
    w.deps.trashItem = async (path) => {
      await w.trash(path)
      w.stop.abort()
    }
    expect((await w.recycle(files)).cancelled).toBe(true)
    expect(w.names(w.c)).toEqual(['2'])
  })
})
