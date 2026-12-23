// The memory audit (0.34.5): each fix keeps the results the app gave before, with less in memory at once.
import { mkdirSync, mkdtempSync, promises as fs, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'
import { AttachmentStore } from '../src/main/agent/attachments'
import { ProjectSession } from '../src/main/agent/session'
import { GithubSaver } from '../src/main/github/save'
import type { RunOptions, RunResult } from '../src/main/github/tools'
import type { PdfReader } from '../src/main/pdf/reader'
import { CopySnapshots, GitSnapshots, gitInstalled, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'

const base = mkdtempSync(join(tmpdir(), 'rulz-memory-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }))
afterEach(() => void vi.restoreAllMocks())
let n = 0

const LIMIT = 400 * 1024
const text = (bytes: number): string => 'a line of text\n'.repeat(Math.ceil(bytes / 15)).slice(0, bytes)
/** Once either side is too large or binary, neither text is shown. */
const FILES: Record<string, { old: string | Buffer; now?: string; want: object }> = {
  'small.txt': { old: 'old é\n', now: 'new\n', want: { before: 'old é\n', after: 'new\n', binary: false, tooLarge: false } },
  'empty.txt': { old: '', now: 'new\n', want: { before: '', after: 'new\n', binary: false, tooLarge: false } },
  'exact.txt': { old: text(LIMIT), now: 'new\n', want: { before: text(LIMIT), after: 'new\n', binary: false, tooLarge: false } },
  'over.txt': { old: text(LIMIT + 1), now: 'new\n', want: { before: null, after: null, binary: false, tooLarge: true } },
  'big.txt': { old: text(9_000_000), now: 'new\n', want: { before: null, after: null, binary: false, tooLarge: true } },
  'big.bin': { old: Buffer.alloc(3_000_000), now: 'new\n', want: { before: null, after: null, binary: true, tooLarge: true } },
  'gone.txt': { old: text(LIMIT + 1), want: { before: null, after: null, binary: false, tooLarge: true } }
}

const kinds: [string, (dir: string, root: string) => Snapshotter][] = [['copy', (dir, root) => new CopySnapshots(dir, root, async (p) => rmSync(p, { recursive: true, force: true }))]]
if (await gitInstalled()) kinds.push(['git', (dir, root) => new GitSnapshots(dir, root)])

describe.each(kinds)('a changed file shown from a restore point (%s)', { timeout: 60_000 }, (kind, make) => {
  it('is the same as before, and never more than the limit plus one byte in memory', async () => {
    const root = join(base, `p${++n}`)
    mkdirSync(join(root, 'folder'), { recursive: true })
    for (const [rel, f] of Object.entries(FILES)) writeFileSync(join(root, rel), f.old)
    const snaps = make(join(base, `s${n}`), root)
    const snapshot = await snaps.begin('t1', 'One')
    for (const rel of Object.keys(FILES)) await snaps.beforeChange(snapshot, rel)
    for (const [rel, f] of Object.entries(FILES)) {
      if (f.now === undefined) rmSync(join(root, rel))
      else writeFileSync(join(root, rel), f.now)
    }
    writeFileSync(join(root, 'created.txt'), 'made\n')

    for (const [rel, f] of Object.entries(FILES)) {
      const whole = await snaps.fileBefore(snapshot, rel)
      expect(whole?.equals(Buffer.from(f.old as string))).toBe(true)
      const head = await snaps.fileBefore(snapshot, rel, LIMIT + 1)
      expect(head?.equals(whole!.subarray(0, LIMIT + 1))).toBe(true)
    }
    expect(await snaps.fileBefore(snapshot, 'created.txt', 10)).toEqual(await snaps.fileBefore(snapshot, 'created.txt'))

    const data = emptyProject(root)
    data.tasks.push({ id: 't1', title: 'One', startedAt: 1, endedAt: 2, outcome: 'done', steps: [], files: [], snapshot })
    const session = new ProjectSession(data, {
      settings: () => ({ ...DEFAULT_SETTINGS }),
      store: new ProjectStore(join(base, `d${n}`)),
      emit: () => undefined,
      snapshotter: async (k: string) => (expect(k).toBe(kind), snaps)
    } as unknown as ConstructorParameters<typeof ProjectSession>[1])
    const asked = vi.spyOn(snaps, 'fileBefore')
    for (const [rel, f] of Object.entries(FILES)) expect(await session.diff('t1', rel)).toEqual({ path: rel, ...f.want })
    expect(await session.diff('t1', 'created.txt')).toEqual({ path: 'created.txt', before: null, after: 'made\n', binary: false, tooLarge: false })
    for (const call of asked.mock.calls) expect(call[2]).toBe(LIMIT + 1)
  })
})

describe('a folder in a copied restore point', () => {
  it('has no text to show, also where a folder can be opened like an empty file (Windows)', async () => {
    const root = join(base, `p${++n}`)
    mkdirSync(join(root, 'folder'), { recursive: true })
    writeFileSync(join(root, 'folder', 'a.txt'), 'a')
    const snaps = new CopySnapshots(join(base, `s${n}`), root, async () => undefined)
    const snapshot = await snaps.begin('t1')
    await snaps.beforeChange(snapshot, 'folder')
    expect(await snaps.fileBefore(snapshot, 'folder')).toBeUndefined()
    expect(await snaps.fileBefore(snapshot, 'folder', 10)).toBeUndefined()
    let closed = 0
    vi.spyOn(fs, 'open').mockResolvedValue({ stat: async () => ({ size: 0, isFile: () => false }), close: async () => void closed++ } as never)
    expect(await snaps.fileBefore(snapshot, 'folder', 10)).toBeUndefined()
    expect(closed).toBe(1)
  })
})

describe('attaching a file by its path', () => {
  it('reads it once, and stores the same bytes', async () => {
    const file = join(base, 'doc.pdf')
    const bytes = Buffer.concat([Buffer.from('%PDF-1.4\n'), Buffer.alloc(200_000, 7)])
    writeFileSync(file, bytes)
    let given: Buffer | null = null
    // The real reader takes the bytes over: nothing may need them afterwards.
    const reader: PdfReader = {
      run: async (data) => {
        given = Buffer.from(data)
        data.fill(0)
        return { pageCount: 3, title: '', pages: [] }
      }
    }
    const store = new AttachmentStore(join(base, 'attach'), reader)
    const reads = vi.spyOn(fs, 'readFile')
    const item = await store.attachPath('proj', file)
    expect(reads.mock.calls.length).toBe(1)
    expect(item).toMatchObject({ name: 'doc.pdf', pages: 3, bytes: bytes.length })
    expect(given!.equals(bytes)).toBe(true)
    const found = await store.resolve('proj', item.id)
    expect(readFileSync(join(dirname(found!.path), 'doc.pdf')).equals(bytes)).toBe(true)
  })
})

describe('the check for secrets before Save to GitHub', () => {
  it('asks git for a few MB at a time, reads a bigger file alone, and finds the same in every file', async () => {
    const MB = 1024 * 1024
    const key = `AKIA${'QWERTYUIOPASDFGH'}`
    const sizes = [3, 3, 3, 12, 1, 7, 1]
    const blobs = sizes.map((mb, i) => {
      const line = `aws = "${key}"\n`
      const body = Buffer.concat([Buffer.from(line), Buffer.alloc(mb * MB - line.length, 'x\n'.padStart(4000, ' '))])
      return { path: `f${i}.txt`, sha: String(i).padStart(40, '0'), size: body.length, body }
    })
    const asked: number[] = []
    const run = async (_f: string, args: string[], opts: RunOptions): Promise<RunResult> => {
      expect(args.slice(-2)).toEqual(['cat-file', '--batch'])
      const group = String(opts.input).trim().split('\n').map((sha) => blobs.find((b) => b.sha === sha)!)
      const stdout = Buffer.concat(group.flatMap((b) => [Buffer.from(`${b.sha} blob ${b.size}\n`), b.body, Buffer.from('\n')]))
      expect(stdout.length).toBeLessThanOrEqual(opts.maxBuffer!)
      asked.push(group.length)
      return { code: 0, stdout, stderr: '' }
    }
    const saver = new GithubSaver({ dir: join(base, 'gh'), run, userData: base } as ConstructorParameters<typeof GithubSaver>[0])
    const scan = (saver as unknown as { scan: (p: object, root: string, b: typeof blobs) => Promise<{ hits: { file: string; line?: number }[] }> }).scan.bind(saver)
    const { hits } = await scan({ git: 'git', gh: 'gh' }, base, blobs)
    expect(asked).toEqual([2, 1, 1, 2, 1])
    expect(hits.map((h) => [h.file, h.line])).toEqual(blobs.map((b) => [b.path, 1]))
  })
})
