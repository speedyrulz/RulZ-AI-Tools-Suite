import { randomBytes } from 'node:crypto'
import { mkdir, mkdtemp, readdir, readFile, rm, stat, utimes, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DAY_MS, FRESH_MS, KEEP_MS, noticeFor, type JobNewsState, type JobNote, type JobNoticeSettings, type Notice } from '../src/shared/jobNews'
import { JobNews, jobNewsFile, jobNotesFolder } from '../src/main/jobNews'

// Every test has folders of its own under the temp folder, a clock it sets itself and timers that only record. Nothing
// here reaches the real %APPDATA% folder or waits for a real timer.

let root: string
let folder: string
let newsFile: string
let clock: number
let settings: JobNoticeSettings
let notices: Notice[]
let states: JobNewsState[]
let timers: Array<{ fn: () => void; ms: number; id: number }>
let cleared: unknown[]
const made: JobNews[] = []

const hex = (n: number): string => randomBytes(n / 2).toString('hex')

function news(over: { folder?: string | null; newsFile?: string; remove?: (path: string) => Promise<void> } = {}): JobNews {
  const n = new JobNews({
    folder: over.folder === undefined ? folder : over.folder,
    newsFile: over.newsFile ?? newsFile,
    now: () => clock,
    timers: {
      set: (fn, ms) => {
        const id = timers.length + 1
        timers.push({ fn, ms, id })
        return id
      },
      clear: (h) => void cleared.push(h)
    },
    emit: (s) => void states.push(s),
    notify: (x) => void notices.push(x),
    settings: () => settings,
    remove: over.remove
  })
  made.push(n)
  return n
}

/** Waits until `count` looks have ended: the timer for the next look is set when one ends. */
async function looksEnded(count: number): Promise<void> {
  await vi.waitFor(() => expect(timers.length).toBeGreaterThanOrEqual(count), { timeout: 4000, interval: 1 })
}

/**
 * Starts it and waits until the look that start() begins, but does not wait for, is over. While that look is under way
 * look() returns at once, so a test that writes a note and looks for it would find nothing. Needs a folder.
 */
async function started(n: JobNews): Promise<void> {
  const before = timers.length
  await n.start()
  await looksEnded(before + 1)
}

/** Writes a note the way a writer does (the final name), and returns its path. */
async function note(over: Partial<{ app: string; at: number; key: string; result: string; title: string; where: string; extra: object; name: string; body: string }> = {}): Promise<string> {
  const app = over.app ?? 'rulz-trainer'
  const at = over.at ?? clock - 1000
  const name = over.name ?? `${at}-${app}-${hex(8)}.json`
  const body = over.body ?? JSON.stringify({ version: 1, app, key: over.key ?? hex(32), result: over.result ?? 'done', title: over.title ?? 'a job', where: over.where ?? 'pc', at, ...over.extra })
  const path = join(folder, name)
  await writeFile(path, body, 'utf8')
  return path
}

async function aged(path: string, ms: number): Promise<void> {
  const t = new Date(clock - ms)
  await utimes(path, t, t)
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-jobnews-'))
  folder = join(root, 'events')
  newsFile = join(root, 'job-news.json')
  clock = Date.now()
  settings = {}
  notices = []
  states = []
  timers = []
  cleared = []
})
afterEach(async () => {
  for (const n of made.splice(0)) n.dispose()
  await rm(root, { recursive: true, force: true })
})

describe('JobNews: finding notes', () => {
  it('makes the folder, lists a note, tells the window, notifies once and deletes the file', async () => {
    const n = news()
    await started(n)
    expect(existsSync(folder)).toBe(true)
    const path = await note({ title: 'my-character-v3', key: 'a'.repeat(32), extra: { seconds: 5400, done: 12, failed: 1 } })
    await n.look()
    const s = n.state()
    expect(s.active).toBe(true)
    expect(s.unread).toBe(1)
    expect(s.items[0]).toMatchObject({ app: 'rulz-trainer', title: 'my-character-v3', read: false, seconds: 5400, done: 12, failed: 1, id: `rulz-trainer:${'a'.repeat(32)}` })
    expect(existsSync(path)).toBe(false)
    expect(notices).toHaveLength(1)
    expect(notices[0].appIds).toEqual(['rulz-trainer'])
    expect(states.at(-1)?.items).toHaveLength(1)
    expect(states.at(-1)?.seq).toBe(s.seq)
  })

  it('saves the news file before the note goes, and a new launcher reads the list again', async () => {
    const n = news()
    await started(n)
    await note({ key: 'b'.repeat(32) })
    await n.look()
    const saved = JSON.parse(await readFile(newsFile, 'utf8')) as { items: Array<{ id: string }>; seen: Array<{ id: string }> }
    expect(saved.items.map((i) => i.id)).toEqual([`rulz-trainer:${'b'.repeat(32)}`])
    expect(saved.seen.map((i) => i.id)).toContain(`rulz-trainer:${'b'.repeat(32)}`)
    const again = news()
    await started(again)
    expect(again.state().items).toHaveLength(1)
    // The same note comes again (a writer's copy): it is dropped, not listed or announced a second time.
    notices = []
    await note({ key: 'b'.repeat(32) })
    await again.look()
    expect(again.state().items).toHaveLength(1)
    expect(notices).toEqual([])
    expect((await readdir(folder)).filter((f) => f.endsWith('.json'))).toEqual([])
  })

  it('makes one notification of several fresh notes, and none for an old one', async () => {
    const n = news()
    await started(n)
    await note({ app: 'rulz-trainer', result: 'done' })
    await note({ app: 'rulz-studio', result: 'failed' })
    await note({ app: 'music-trainer', at: clock - FRESH_MS - 1000 })
    await n.look()
    expect(n.state().items).toHaveLength(3)
    expect(notices).toHaveLength(1)
    expect(notices[0].appIds.sort()).toEqual(['rulz-studio', 'rulz-trainer'])
    expect(notices[0].title).toBe('2 jobs ended')
    notices = []
    await note({ app: 'music-trainer', at: clock - FRESH_MS - 1000 })
    await n.look()
    expect(notices).toEqual([])
  })

  it('counts a time in the future as now, and drops a note older than 7 days', async () => {
    const n = news()
    await started(n)
    const future = await note({ at: clock + 3600_000 })
    const ancient = await note({ at: clock - KEEP_MS - 5000 })
    await n.look()
    expect(n.state().items).toHaveLength(1)
    expect(n.state().items[0].at).toBe(clock)
    expect(notices).toHaveLength(1)
    expect(existsSync(future)).toBe(false)
    expect(existsSync(ancient)).toBe(false)
  })

  it('compares the file name when a note has no usable key', async () => {
    const n = news()
    await started(n)
    await note({ key: 'C:\\runs\\a', name: `${clock - 1000}-rulz-trainer-0a1b2c3d.json` })
    await n.look()
    expect(n.state().items[0].id).toBe(`file:${clock - 1000}-rulz-trainer-0a1b2c3d.json`)
    await note({ key: 'C:\\runs\\a', name: `${clock - 1000}-rulz-trainer-0a1b2c3d.json` })
    await n.look()
    expect(n.state().items).toHaveLength(1)
  })

  it('looks at 200 files at most in one look', async () => {
    const n = news()
    await started(n)
    await Promise.all(Array.from({ length: 205 }, (_, i) => note({ at: clock - 1000 - i })))
    await n.look()
    expect((await readdir(folder)).length).toBe(5)
    await n.look()
    expect(await readdir(folder)).toEqual([])
    // 205 notes, a list of 50.
    expect(n.state().items).toHaveLength(50)
    expect(n.state().items[0].at).toBeGreaterThan(n.state().items[49].at)
  })
})

describe('JobNews: duplicates, Clear and muting', () => {
  it('drops a second note with the same app and key, also after Clear', async () => {
    const n = news()
    await started(n)
    const key = hex(32)
    await note({ key })
    await note({ key })
    await n.look()
    expect(n.state().items).toHaveLength(1)
    await n.clear()
    expect(n.state().items).toEqual([])
    notices = []
    await note({ key })
    await n.look()
    expect(n.state().items).toEqual([])
    expect(notices).toEqual([])
    // The same key from another app is another job.
    await note({ key, app: 'rulz-studio' })
    await n.look()
    expect(n.state().items).toHaveLength(1)
  })

  it('deletes the notes of a muted app unseen, and remembers their keys', async () => {
    settings = { jobNotificationsOff: ['rulz-studio'] }
    const n = news()
    await started(n)
    const key = hex(32)
    const path = await note({ app: 'rulz-studio', key })
    await n.look()
    expect(existsSync(path)).toBe(false)
    expect(n.state().items).toEqual([])
    expect(notices).toEqual([])
    settings = {}
    await note({ app: 'rulz-studio', key })
    await n.look()
    expect(n.state().items).toEqual([])
  })

  it('deletes everything unseen while the whole setting is off', async () => {
    settings = { jobNotifications: false }
    const n = news()
    await started(n)
    const path = await note()
    await n.look()
    expect(existsSync(path)).toBe(false)
    expect(n.state().items).toEqual([])
    expect(notices).toEqual([])
  })

  it('marks everything read and tells the window', async () => {
    const n = news()
    await started(n)
    await note()
    await note()
    await n.look()
    expect(n.state().unread).toBe(2)
    const before = n.state().seq
    const s = await n.markAllRead()
    expect(s.unread).toBe(0)
    expect(s.seq).toBeGreaterThan(before)
    expect(states.at(-1)?.unread).toBe(0)
    const seq = s.seq
    expect((await n.markAllRead()).seq).toBe(seq)
    const again = news()
    await again.start()
    expect(again.state().unread).toBe(0)
    expect(again.state().items).toHaveLength(2)
  })

  it('keeps the list to 7 days: an item that ages out goes at the next look', async () => {
    const n = news()
    await started(n)
    await note()
    await n.look()
    expect(n.state().items).toHaveLength(1)
    clock += KEEP_MS + 60_000
    await n.look()
    expect(n.state().items).toEqual([])
  })

  it('forgets a key after 7 days', async () => {
    const n = news()
    await started(n)
    const key = hex(32)
    await note({ key })
    await n.look()
    await n.clear()
    clock += KEEP_MS + 60_000
    await note({ key })
    await n.look()
    expect(n.state().items).toHaveLength(1)
  })
})

describe('JobNews: when something goes wrong', () => {
  it('leaves the note where it is when the news file cannot be saved', async () => {
    const n = news({ newsFile: join(root, 'no-such-folder', 'job-news.json') })
    await started(n)
    const path = await note()
    await n.look()
    expect(existsSync(path)).toBe(true)
    expect(n.state().items).toEqual([])
    expect(notices).toEqual([])
  })

  it('does not list or announce a note again when it could not be deleted', async () => {
    const n = news({ remove: () => Promise.reject(new Error('EPERM')) })
    await started(n)
    const path = await note()
    await n.look()
    expect(existsSync(path)).toBe(true)
    expect(n.state().items).toHaveLength(1)
    expect(notices).toHaveLength(1)
    await n.look()
    await n.look()
    expect(existsSync(path)).toBe(true)
    expect(n.state().items).toHaveLength(1)
    expect(notices).toHaveLength(1)
  })

  it('starts the list again from a damaged news file', async () => {
    await mkdir(root, { recursive: true })
    await writeFile(newsFile, '{"version":1,"items":[', 'utf8')
    const n = news()
    await started(n)
    expect(n.state().items).toEqual([])
    await note()
    await n.look()
    expect(n.state().items).toHaveLength(1)
    expect(JSON.parse(await readFile(newsFile, 'utf8')).items).toHaveLength(1)
  })

  it('reads a news file field by field: unknown apps and rubbish are left out', async () => {
    const good = { id: 'rulz-trainer:' + hex(32), app: 'rulz-trainer', key: null, result: 'weird', title: 'x\n\ty', where: 'moon', at: clock - 1000, seconds: -3, done: 'x', failed: 2, read: true }
    await writeFile(newsFile, JSON.stringify({ version: 1, items: [good, { ...good, id: 'x', app: 'evil' }, 5, null, { ...good, id: 'y', at: 'now' }], seen: [{ id: 'q', at: clock }, 7] }), 'utf8')
    const n = news()
    await n.start()
    expect(n.state().items).toHaveLength(1)
    expect(n.state().items[0]).toMatchObject({ result: 'ended', title: 'x y', where: 'pc', seconds: null, done: null, failed: 2, read: true })
  })

  it('deletes notes that cannot be read, and .tmp leftovers, only after a day', async () => {
    const n = news()
    await started(n)
    const rubbish = await note({ body: '{"version":1,' })
    const tmp = await note({ name: `${clock - 1000}-rulz-trainer-0a1b2c3d.json.tmp` })
    const big = await note({ body: JSON.stringify({ filler: 'x'.repeat(5000) }) })
    const foreign = join(folder, 'readme.txt')
    await writeFile(foreign, 'mine', 'utf8')
    const oddName = join(folder, 'note.json')
    await writeFile(oddName, '{}', 'utf8')
    await n.look()
    for (const p of [rubbish, tmp, big]) expect(existsSync(p)).toBe(true)
    for (const p of [rubbish, tmp, big]) await aged(p, DAY_MS + 60_000)
    await aged(foreign, 10 * DAY_MS)
    await aged(oddName, 10 * DAY_MS)
    await n.look()
    for (const p of [rubbish, tmp, big]) expect(existsSync(p)).toBe(false)
    // Files that are not notes by name are never touched.
    expect(existsSync(foreign)).toBe(true)
    expect(existsSync(oddName)).toBe(true)
    expect(n.state().items).toEqual([])
  })

  it('leaves a note of an unknown app or another app than its name says for a day', async () => {
    const n = news()
    await started(n)
    const evil = await note({ app: 'evil-app' })
    const other = await note({ name: `${clock - 1000}-music-trainer-0a1b2c3d.json`, body: JSON.stringify({ version: 1, app: 'rulz-trainer', key: hex(32), result: 'done', title: '', where: 'pc', at: clock - 1000 }) })
    await n.look()
    expect(existsSync(evil)).toBe(true)
    expect(existsSync(other)).toBe(true)
    expect(n.state().items).toEqual([])
    expect((await stat(evil)).isFile()).toBe(true)
  })
})

describe('JobNews: timers and a run that writes nothing', () => {
  it('looks at once and then every 5 seconds, one look after the other, and stops at dispose', async () => {
    const n = news()
    await started(n)
    await new Promise((r) => setTimeout(r, 20))
    expect(timers.map((t) => t.ms)).toEqual([5000])
    await note()
    timers[0].fn()
    await looksEnded(2)
    await new Promise((r) => setTimeout(r, 100))
    expect(n.state().items).toHaveLength(1)
    expect(timers.map((t) => t.ms)).toEqual([5000, 5000])
    n.dispose()
    expect(cleared).toEqual([2])
    await note()
    await n.look()
    expect(n.state().items).toHaveLength(1)
  })

  it('a look that is under way is not joined by another', async () => {
    const n = news()
    await started(n)
    await note()
    await Promise.all([n.look(), n.look(), n.look()])
    expect(n.state().items).toHaveLength(1)
    expect(notices).toHaveLength(1)
  })

  it('with no folder makes nothing, writes nothing and says it is not active', async () => {
    const n = news({ folder: null })
    await n.start()
    await n.look()
    expect(n.state()).toMatchObject({ active: false, items: [], unread: 0 })
    expect(timers).toEqual([])
    expect(existsSync(folder)).toBe(false)
    expect(existsSync(newsFile)).toBe(false)
    await n.clear()
    await n.markAllRead()
    expect(existsSync(newsFile)).toBe(false)
  })
})

describe('where a run looks', () => {
  const env = {}
  it('uses the contract folder in the installed launcher, with the override', () => {
    expect(jobNotesFolder({ mode: 'real', env, appData: 'C:\\A', userData: 'C:\\U' })).toBe(join('C:\\A', 'RulZ AI Tools Suite', 'events'))
    expect(jobNotesFolder({ mode: 'real', env: { RULZ_EVENTS_DIR: 'D:\\ev' }, appData: 'C:\\A', userData: 'C:\\U' })).toBe('D:\\ev')
    expect(jobNotesFolder({ mode: 'real', env: { RULZ_EVENTS_DIR: '  ' }, appData: 'C:\\A', userData: 'C:\\U' })).toBeNull()
  })
  it('uses a folder of its own in every other run, and none when it must write nothing', () => {
    expect(jobNotesFolder({ mode: 'preview', env: { RULZ_EVENTS_DIR: 'D:\\ev' }, appData: 'C:\\A', userData: 'C:\\U' })).toBe(join('C:\\U', 'job-notes-demo'))
    expect(jobNotesFolder({ mode: 'off', env, appData: 'C:\\A', userData: 'C:\\U' })).toBeNull()
  })
  it('names the news file by mode', () => {
    expect(jobNewsFile('real', 'C:\\U')).toBe(join('C:\\U', 'job-news.json'))
    expect(jobNewsFile('preview', 'C:\\U')).toBe(join('C:\\U', 'job-news-demo.json'))
  })
})

describe('noticeFor', () => {
  const base: JobNote = { app: 'rulz-trainer', key: null, result: 'done', title: 'my-character-v3', where: 'vast', at: 1, seconds: null, done: 12, failed: 1 }
  it('says one job in a few lines', () => {
    const n = noticeFor([base])
    expect(n?.title).toBe('RulZ AI Trainer: job finished')
    expect(n?.body).toBe('my-character-v3\n12 done, 1 failed, on vast.ai')
    expect(n?.appIds).toEqual(['rulz-trainer'])
  })
  it('says several jobs per app, and nothing for none', () => {
    expect(noticeFor([])).toBeNull()
    const n = noticeFor([base, { ...base, result: 'failed' }, { ...base, app: 'rulz-studio', result: 'ended' }])
    expect(n?.title).toBe('3 jobs ended')
    expect(n?.body).toContain('RulZ AI Trainer: 1 finished, 1 failed')
    expect(n?.body).toContain('1 ended')
  })
})
