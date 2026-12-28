// Packing the restore points (speed audit of 2026-12-28): they take far less room, and not one saved state is lost by
// it, also when it is cut off anywhere. With real git.
import { execFileSync } from 'node:child_process'
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, promises, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { GitSnapshots, gitInstalled, type Snapshot } from '../src/main/project/snapshots'

const base = mkdtempSync(join(tmpdir(), 'rulz-optim-snap-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }), 120_000)
afterEach(() => void vi.restoreAllMocks())

/** Packs from the first file on. */
const ANY = { objects: 1, kib: 1 }
let n = 0

interface Project {
  root: string
  gitDir: string
  snaps: GitSnapshots
}
function project(): Project {
  const root = join(base, `p${++n}`)
  mkdirSync(root)
  return { root, gitDir: join(base, `p${n}.git`), snaps: new GitSnapshots(join(base, `p${n}.git`), root) }
}
const put = (p: Project, rel: string, text: string): void => {
  mkdirSync(dirname(join(p.root, rel)), { recursive: true })
  writeFileSync(join(p.root, rel), text)
}
const git = (p: Project, ...args: string[]): string => execFileSync('git', ['--git-dir', p.gitDir, ...args], { cwd: p.root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim()

function tree(root: string, dir = ''): Record<string, string> {
  const out: Record<string, string> = {}
  for (const e of readdirSync(join(root, dir), { withFileTypes: true })) {
    const rel = dir ? `${dir}/${e.name}` : e.name
    if (e.isDirectory()) Object.assign(out, tree(root, rel))
    else out[rel] = readFileSync(join(root, rel), 'latin1')
  }
  return out
}
const packFolder = (p: Project): string => join(p.gitDir, 'objects', 'pack')
const packs = (p: Project): string[] => readdirSync(packFolder(p)).filter((f) => f.endsWith('.pack'))
const looseFiles = (p: Project): string[] =>
  readdirSync(join(p.gitDir, 'objects')).flatMap((d) => (/^[0-9a-f]{2}$/.test(d) ? readdirSync(join(p.gitDir, 'objects', d)).map((f) => d + f) : []))
/** Everything git holds, named by a restore point or not, with its content's check. */
const everything = (p: Project): string => git(p, 'cat-file', '--batch-all-objects', '--batch-check').split('\n').sort().join('\n')
const bytes = (dir: string): number =>
  readdirSync(dir, { recursive: true, withFileTypes: true }).reduce((sum, e) => sum + (e.isFile() ? statSync(join(e.parentPath, e.name)).size : 0), 0)

type When = 'before' | 'running' | 'after'
/** Calls `hook` with the name of every git command: before it is started, while it runs and after it has ended. */
function watchGit(snaps: GitSnapshots, hook: (command: string, when: When) => unknown): void {
  const inside = snaps as unknown as { git: (args: string[], opts?: { started?: (child: unknown) => void }) => Promise<string | Buffer> }
  const run = inside.git.bind(snaps)
  vi.spyOn(inside, 'git').mockImplementation(async (args, opts) => {
    hook(args[0], 'before')
    const started = (child: unknown): void => {
      opts?.started?.(child)
      hook(args[0], 'running')
    }
    const out = await run(args, { ...opts, started })
    hook(args[0], 'after')
    return out
  })
}

interface Saved {
  points: { snap: Snapshot; files: Record<string, string> }[]
  /** A commit and a file that nothing names any more. */
  unnamed: string[]
}
/** A project with the history of a few tasks, an undo that can be brought back, and states that nothing names. */
async function history(p: Project, tasks = 3): Promise<Saved> {
  const rows = Array.from({ length: 4000 }, (_, i) => `row ${i} ${(i * 7919) % 100003}`)
  put(p, 'src/deep/a.txt', 'a')
  const points: Saved['points'] = []
  for (let t = 0; t < tasks; t++) {
    rows[(t * 997) % rows.length] = `changed by ${t}`
    put(p, 'data.txt', rows.join('\n'))
    put(p, `src/new${t}.txt`, `new ${t}`)
    points.push({ snap: await p.snaps.begin(`t${t}`, `Task ${t}`), files: tree(p.root) })
  }
  const file = execFileSync('git', ['--git-dir', p.gitDir, 'hash-object', '-w', '--stdin'], { input: 'nobody names me', encoding: 'utf8' }).trim()
  const commit = git(p, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit-tree', '-m', 'nobody names me either', `${(points[0].snap as { commit: string }).commit}^{tree}`)
  return { points, unnamed: [file, commit] }
}
/** Every state can still be restored, and git finds nothing wrong. */
async function expectAllThere(p: Project, saved: Saved): Promise<void> {
  git(p, 'fsck', '--full')
  for (const { snap, files } of [...saved.points].reverse()) {
    await p.snaps.restore(snap, 'x')
    expect(tree(p.root)).toEqual(files)
  }
  for (const id of saved.unnamed) git(p, 'cat-file', '-e', id)
}

describe.runIf(await gitInstalled())('packing the restore points', { timeout: 120_000 }, () => {
  it('takes a fraction of the room, and every saved state is still there, named or not', async () => {
    const p = project()
    const saved = await history(p, 10)
    put(p, 'src/new0.txt', 'work of a task')
    const work = tree(p.root)
    const point = (await p.snaps.restore(saved.points.at(-1)!.snap, 'undone'))!
    const [before, size, count] = [everything(p), bytes(join(p.gitDir, 'objects')), looseFiles(p).length]
    await p.snaps.pack(ANY)
    expect(everything(p)).toBe(before)
    expect(packs(p)).toHaveLength(1)
    // Only what nothing names is a file of its own still.
    expect(looseFiles(p).sort()).toEqual([...saved.unnamed].sort())
    expect(count).toBeGreaterThan(40)
    expect(bytes(join(p.gitDir, 'objects'))).toBeLessThan(size / 3)
    expect(await p.snaps.whyNotBringBack(point)).toBeNull()
    await p.snaps.bringBack(point)
    expect(tree(p.root)).toEqual(work)
    await expectAllThere(p, saved)
    // Later points go on from there, and are packed beside the first.
    const later = await history(p, 2)
    await p.snaps.pack(ANY)
    expect(packs(p)).toHaveLength(2)
    await expectAllThere(p, { points: [...saved.points, ...later.points], unnamed: [...saved.unnamed, ...later.unnamed] })
  })

  it('waits until there is a lot to pack, and does not try over and over what stays as it is', async () => {
    const p = project()
    const did: string[] = []
    watchGit(p.snaps, (c, when) => when === 'before' && did.push(c))
    // No restore points yet: none are made for this.
    await p.snaps.pack(ANY)
    expect(did).toEqual([])
    expect(existsSync(p.gitDir)).toBe(false)
    const saved = await history(p, 2)
    did.length = 0
    await p.snaps.pack()
    expect(did).toEqual(['count-objects'])
    did.length = 0
    await p.snaps.pack({ objects: 1e9, kib: 1 })
    // Each new pack is read back before the single files go.
    expect(did).toEqual(['count-objects', 'pack-objects', 'index-pack', 'prune-packed', 'count-objects'])
    did.length = 0
    // Two files are left, which nothing names.
    await p.snaps.pack({ objects: 2, kib: 1e9 })
    expect(did).toEqual(['count-objects'])
    await expectAllThere(p, saved)
  })

  it('does not pack when the disk could get full by it: the single files go only at the end', async () => {
    const p = project()
    const saved = await history(p, 2)
    const loose = looseFiles(p).sort()
    const did: string[] = []
    watchGit(p.snaps, (c, when) => when === 'before' && did.push(c))
    const spy = vi.spyOn(promises, 'statfs').mockResolvedValue({ bavail: 1, bsize: 4096 } as never)
    await p.snaps.pack(ANY)
    expect(spy).toHaveBeenCalledWith(p.gitDir)
    expect(did).toEqual(['count-objects'])
    expect(looseFiles(p).sort()).toEqual(loose)
    // Once there is room again, the next quiet moment does it.
    spy.mockRestore()
    await p.snaps.pack(ANY)
    expect(looseFiles(p).sort()).toEqual([...saved.unnamed].sort())
    await expectAllThere(p, saved)
  })

  const moments = ['count-objects', 'pack-objects', 'index-pack', 'prune-packed'].flatMap((c) => (['before', 'running'] as const).map((when) => [when, c] as const))
  it.each(moments)('ends at once for a new restore point, wherever it is (%s %s)', async (moment, stage) => {
    const p = project()
    const saved = await history(p)
    const before = everything(p)
    const did: string[] = []
    // Every use makes an object of its own, as the app does.
    const other = new GitSnapshots(p.gitDir, p.root)
    watchGit(other, (c, when) => when === 'before' && did.push(`point: ${c}`))
    put(p, 'more.txt', 'more')
    let begun: Promise<Snapshot> | null = null
    watchGit(p.snaps, (c, when) => {
      did.push(`pack: ${c}`)
      if (c === stage && when === moment) begun ??= other.begin('new', 'New')
    })
    await p.snaps.pack(ANY)
    expect(begun).not.toBeNull()
    saved.points.push({ snap: await begun!, files: tree(p.root) })
    // Nothing of the packing runs any more once the restore point is being made.
    expect(did.slice(did.findIndex((d) => d.startsWith('point: '))).filter((d) => d.startsWith('pack: '))).toEqual([])
    expect(did.filter((d) => d.startsWith('pack: ')).at(-1)).toBe(`pack: ${stage}`)
    const now = new Set(everything(p).split('\n'))
    expect(before.split('\n').filter((line) => !now.has(line))).toEqual([])
    expect(readdirSync(packFolder(p)).filter((f) => f.startsWith('tmp_'))).toEqual([])
    await expectAllThere(p, saved)
    // The next quiet moment does the rest.
    await p.snaps.pack(ANY)
    expect(looseFiles(p).sort()).toEqual([...saved.unnamed].sort())
    await expectAllThere(p, saved)
  })

  it('goes on after the app was ended in the middle of it: what was packed is checked first, unfinished packs go', async () => {
    const p = project()
    const saved = await history(p)
    // Ended after the pack was written: it is there, and so is every single file.
    git(p, 'pack-objects', '-q', '--all', '--reflog', '--indexed-objects', '--unpacked', '--incremental', join(packFolder(p), 'pack'))
    expect(packs(p)).toHaveLength(1)
    const count = looseFiles(p).length
    // Another folder: for this one the app has just started.
    const q: Project = { root: p.root, gitDir: `${p.gitDir}-2`, snaps: new GitSnapshots(`${p.gitDir}-2`, p.root) }
    cpSync(p.gitDir, q.gitDir, { recursive: true })
    for (const name of ['tmp_pack_AbC123', 'tmp_idx_AbC123']) writeFileSync(join(packFolder(q), name), 'cut off')
    await q.snaps.changedSince(saved.points[0].snap)
    expect(readdirSync(packFolder(q)).filter((f) => f.startsWith('tmp_'))).toEqual([])
    expect(looseFiles(q)).toHaveLength(count)
    const did: string[] = []
    watchGit(q.snaps, (c, when) => when === 'before' && did.push(c))
    await q.snaps.pack(ANY)
    expect(did).toEqual(['count-objects', 'pack-objects', 'index-pack', 'prune-packed', 'count-objects'])
    expect(packs(q)).toHaveLength(1)
    expect(looseFiles(q).sort()).toEqual([...saved.unnamed].sort())
    await expectAllThere(q, saved)
  })

  it('keeps every single file when the pack turns out damaged, and does not try that again at once', async () => {
    const p = project()
    const saved = await history(p)
    const loose = looseFiles(p).sort()
    const did: string[] = []
    watchGit(p.snaps, (c, when) => {
      if (when === 'before') did.push(c)
      if (c !== 'pack-objects' || when !== 'after') return
      const pack = join(packFolder(p), packs(p)[0])
      const data = readFileSync(pack)
      const middle = Math.floor(data.length / 2)
      data.fill(0, middle, middle + 200)
      chmodSync(pack, 0o666)
      writeFileSync(pack, data)
    })
    await p.snaps.pack(ANY)
    expect(did).toEqual(['count-objects', 'pack-objects', 'index-pack', 'count-objects'])
    expect(looseFiles(p).sort()).toEqual(loose)
    did.length = 0
    await p.snaps.pack(ANY)
    expect(did).toEqual(['count-objects'])
    // Git takes the single files for what it can't read in the pack.
    for (const { snap, files } of saved.points) {
      await p.snaps.restore(snap, 'x')
      expect(tree(p.root)).toEqual(files)
    }
  })

  it('a pack that can not be read now is not called gone', async () => {
    const p = project()
    put(p, 'a.txt', 'a')
    const snap = await p.snaps.begin('t', 't')
    put(p, 'a.txt', 'A')
    const point = (await p.snaps.restore(snap, 't'))!
    await p.snaps.pack(ANY)
    expect(looseFiles(p)).toEqual([])
    const index = join(packFolder(p), packs(p)[0].replace(/pack$/, 'idx'))
    const saved = readFileSync(index)
    // Git, which no test can lock out, is shown no index at all, and the app that it is in use.
    chmodSync(index, 0o666)
    writeFileSync(index, 'junk')
    const open = promises.open.bind(promises)
    const spy = vi.spyOn(promises, 'open').mockImplementation(((path: string, ...rest: []) =>
      path === index ? Promise.reject(Object.assign(new Error('EBUSY: made up'), { code: 'EBUSY' })) : open(path, ...rest)) as never)
    await expect(p.snaps.whyNotBringBack(point)).rejects.toThrow('EBUSY')
    spy.mockRestore()
    writeFileSync(index, saved)
    expect(await p.snaps.whyNotBringBack(point)).toBeNull()
  })
})
