import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readdir, readFile, rename, rm, symlink, unlink, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG, findApp } from '../src/shared/catalog'
import type { OpenAppRequest } from '../src/shared/launchRequest'
import {
  loraNameOk,
  parseSend,
  receivesKind,
  REQUEST_MAX_AGE_MS,
  sameSend,
  SEND_MAX_BYTES,
  SEND_NAME,
  SEND_PAIRS,
  SEND_RECEIVERS,
  SEND_STALE_MS,
  sendPathOk,
  sendQuestion,
  shownName,
  type SendQuestion,
  type SendRequest
} from '../src/shared/sendTo'
import type { SendKind } from '../src/shared/types'
import {
  COMING_UP_MS,
  DRIVE_LIMIT_MS,
  PATHS_AT_ONCE,
  RUNNING_WAIT_MS,
  sendFolder,
  SendTo,
  STEP_LIMIT_MS,
  TAKE_POLL_MS,
  TAKE_WAIT_MS,
  type PathSort,
  type SendToDeps
} from '../src/main/sendTo'

// Every test has a folder of its own under the temp folder, timers it fires itself, and fakes for the question, the apps
// and the shortcut. Nothing here reaches the real %APPDATA% folder, starts a program or waits for a real timer.
vi.stubEnv('RULZ_SEND_DIR', '')
vi.stubEnv('RULZ_EVENTS_DIR', '')

// ---------- the shared rules ----------

interface Fixture {
  paths: Array<{ kind: SendKind; path: string; ok: boolean; why: string }>
  loraNames: Array<{ name: string; ok: boolean }>
  requests: Array<{ why: string; ok: boolean; data: unknown }>
}
const fixture = JSON.parse(await readFile(join(__dirname, 'fixtures', 'send-to.json'), 'utf8')) as Fixture

describe('the rules against the shared fixture', () => {
  for (const c of fixture.paths) it(`path, ${c.kind}: ${c.why}: ${c.path.slice(0, 40)}`, () => expect(sendPathOk(c.kind, c.path)).toBe(c.ok))
  for (const c of fixture.loraNames) it(`LoRA name: ${JSON.stringify(c.name).slice(0, 60)}`, () => expect(loraNameOk(c.name)).toBe(c.ok))
  for (const c of fixture.requests) {
    it(`request: ${c.why}`, () => {
      const r = parseSend(c.data)
      expect(r !== null).toBe(c.ok)
      const d = c.data as SendRequest
      if (r) expect(r).toEqual({ from: d.from, to: d.to, kind: d.kind, paths: d.paths, at: d.at, ...(d.lora ? { lora: d.lora } : {}) })
    })
  }
})

describe("the apps' copies", () => {
  it('has the same Python module in every app that sends or receives', async () => {
    const files = [
      'apps/RulZ-Image-Preparer/rulz/rulz_sendto.py',
      'apps/rulz-image-crawler/crawler_app/rulz_sendto.py',
      'apps/RulZ-Image-Organizer/rulz/rulz_sendto.py',
      'apps/Rulz-Training-Captioner/captioner/rulz_sendto.py',
      'apps/RulzTrainer/rulztrainer/rulz_sendto.py'
    ]
    const [first, ...rest] = await Promise.all(files.map(async (f) => (await readFile(join(__dirname, '..', f), 'utf8')).replace(/\r\n/g, '\n')))
    expect(first.length).toBeGreaterThan(500)
    for (const other of rest) expect(other).toBe(first)
  })

  it('says in every receiving app what the catalog says', async () => {
    // Where the file is in the repository (RulZ Studio's is put into resources by its installer).
    const files: Record<string, string> = {
      'image-preparer': 'apps/RulZ-Image-Preparer/rulz-receive.json',
      'training-captioner': 'apps/Rulz-Training-Captioner/rulz-receive.json',
      'rulz-trainer': 'apps/RulzTrainer/rulz-receive.json',
      'rulz-studio': 'apps/rulz-studio/build/rulz-receive.json'
    }
    const receivers = CATALOG.filter((a) => a.receives)
    expect(receivers.map((a) => a.id).sort()).toEqual(Object.keys(files).sort())
    for (const a of receivers) {
      const said = JSON.parse(await readFile(join(__dirname, '..', files[a.id]), 'utf8')) as unknown
      expect(said, a.id).toEqual({ version: 1, kinds: a.receives?.kinds })
    }
  })
})

describe('the rules, more cases', () => {
  it('counts characters as the Python readers do', () => {
    const cat = String.fromCodePoint(0x1f431)
    expect(sendPathOk('folder', `F:\\${cat.repeat(1021)}`)).toBe(true)
    expect(sendPathOk('folder', `F:\\${cat.repeat(1022)}`)).toBe(false)
  })

  it('takes no text that cannot be written as UTF-8, and only a whole number as the time', () => {
    const half = String.fromCharCode(0xd83d)
    expect(sendPathOk('folder', `F:\\${half}`)).toBe(false)
    expect(loraNameOk(`${half}.safetensors`)).toBe(false)
    const data = { version: 1, from: 'rulz-image-crawler', to: 'image-preparer', kind: 'pictures', paths: ['F:\\a.jpg'] }
    expect(parseSend({ ...data, at: 5 })?.at).toBe(5)
    for (const at of [1.5, 1e300, NaN]) expect(parseSend({ ...data, at })).toBeNull()
  })

  it('keeps `background` only when it is exactly true', () => {
    const data = { version: 1, from: 'image-preparer', to: 'training-captioner', kind: 'folder', paths: ['F:\\set'], at: 1 }
    expect(parseSend({ ...data, background: true })?.background).toBe(true)
    for (const background of [undefined, false, 'true', 1, null]) {
      const r = parseSend({ ...data, background })
      expect(r).not.toBeNull()
      expect(r).not.toHaveProperty('background')
    }
  })

  it('does not count a background send and a normal one of the same thing as one', () => {
    const r = { from: 'image-preparer', to: 'training-captioner', kind: 'folder' as const, paths: ['F:\\set'], at: 1 }
    expect(sameSend(r, { ...r, at: 2 })).toBe(true)
    expect(sameSend(r, { ...r, background: true })).toBe(false)
  })

  it('takes 20000 pictures and not one more', () => {
    const paths = Array.from({ length: 20_001 }, (_, i) => `F:\\cats\\${i}.jpg`)
    const data = { version: 1, from: 'rulz-image-crawler', to: 'image-preparer', kind: 'pictures', at: 1 }
    expect(parseSend({ ...data, paths })).toBeNull()
    expect(parseSend({ ...data, paths: paths.slice(1) })?.paths).toHaveLength(20_000)
  })

  it('reads rulz-receive.json', () => {
    expect(receivesKind({ version: 1, kinds: ['folder', 'pictures'] }, 'pictures')).toBe(true)
    expect(receivesKind({ version: 1, kinds: ['folder'] }, 'pictures')).toBe(false)
    for (const bad of [null, [], 'x', {}, { version: 2, kinds: ['folder'] }, { version: 1, kinds: 'folder' }, { version: 1 }]) {
      expect(receivesKind(bad, 'folder')).toBe(false)
    }
  })

  it('agrees with the catalog: every receiver names its file and the kinds it is sent', () => {
    for (const p of SEND_PAIRS) expect(findApp(p.from), p.from).toBeTruthy()
    expect(CATALOG.filter((a) => a.receives).map((a) => a.id).sort()).toEqual([...SEND_RECEIVERS.keys()].sort())
    for (const id of SEND_RECEIVERS.keys()) {
      const sent = new Set(SEND_PAIRS.filter((p) => p.to === id).flatMap((p) => p.kinds))
      expect([...findApp(id)!.receives!.kinds].sort(), id).toEqual([...sent].sort())
    }
    expect(findApp('rulz-studio')!.receives!.file).toBe('resources\\rulz-receive.json')
  })
})

describe('the question', () => {
  const ask = (over: Partial<SendRequest>): SendQuestion =>
    sendQuestion({ from: 'rulz-image-crawler', to: 'image-preparer', kind: 'pictures', paths: ['F:\\cats\\a.jpg'], at: 1, ...over })

  it('names the sender, what is sent and the receiver', () => {
    expect(ask({ paths: ['F:\\cats\\a.jpg', 'f:\\Cats\\b.jpg'] }).message).toBe('RulZ Image Crawler wants to open 2 pictures from F:\\cats in RulZ Image Preparer.')
    expect(ask({}).message).toBe('RulZ Image Crawler wants to open the picture F:\\cats\\a.jpg in RulZ Image Preparer.')
    expect(ask({ paths: ['F:\\a.jpg', 'F:\\b.jpg'] }).message).toContain('2 pictures from F:\\ in')
    expect(ask({ from: 'image-organizer', kind: 'folder', paths: ['F:\\cats'] }).message).toBe('RulZ Image Organizer wants to open the folder F:\\cats in RulZ Image Preparer.')
    const lora = ask({ from: 'rulz-trainer', to: 'rulz-studio', kind: 'lora', paths: ['F:\\out\\x.safetensors'], lora: 'krea2/x.safetensors' })
    expect(lora.message).toBe('RulZ AI Trainer wants to open the LoRA krea2/x.safetensors in RulZ Studio.')
    expect(lora.detail).toContain('F:\\out\\x.safetensors')
    expect(lora.buttons).toEqual(['Open', 'Cancel'])
  })

  it('counts the folders of pictures from several, and lists the first ones', () => {
    const q = ask({ paths: ['F:\\a\\1.jpg', 'F:\\b\\1.jpg', 'F:\\c\\1.jpg', 'F:\\d\\1.jpg', 'F:\\e\\1.jpg', 'F:\\a\\2.jpg'] })
    expect(q.message).toContain('6 pictures from 5 folders')
    expect(q.detail.split('\n').slice(0, 4)).toEqual(['F:\\a', 'F:\\b', 'F:\\c', 'and 2 more folders'])
  })

  it('shows no character that hides or turns text, and shortens a long path in the middle', () => {
    const odd = [0x202e, 0x2066, 0x200b, 0x200f, 0x07, 0x2028, 0xfeff].map((c) => String.fromCodePoint(c)).join('')
    expect(shownName(`F:\\ca${odd}ts`)).toBe('F:\\cats')
    const long = shownName(`F:\\start${'x'.repeat(500)}end`)
    expect(long).toHaveLength(90)
    expect(long.startsWith('F:\\start')).toBe(true)
    expect(long.endsWith('end')).toBe(true)
  })
})

// ---------- the launcher's side ----------

let root: string
let folder: string
let clock: number
/** The time the fired timers have reached. */
let passed: number
let timers: Array<{ id: number; at: number; ms: number; fn: () => void }>
let timerId: number
let questions: Array<{ q: SendQuestion; signal: AbortSignal; answer: (open: boolean) => void }>
let autoAnswer: boolean | null
let problems: OpenAppRequest[]
let logs: string[]
let starts: Array<{ id: string; at: number }>
/** Per start that went through: whether it was a background one (RULZ_BACKGROUND for the app). */
let startsInBackground: boolean[]
/** What the launcher started last, per app; `alive`: it still runs. */
let own: Map<string, { at: number; alive: boolean }>
let running: boolean | null
let startError: Error | null
let receive: () => Promise<string | null>
let sorts: (path: string) => Promise<PathSort>
let shortcut: { target: string; args: string } | null
let shortcutWrites: number
const made: SendTo[] = []

/** LAUNCH_REPEAT_MS of apps.ts. */
const REPEAT = 3000

function sendTo(over: Partial<SendToDeps> = {}): SendTo {
  const s = new SendTo({
    folder,
    shortcut: {
      target: 'C:\\Apps\\Launcher.exe',
      args: '--rulz-send',
      read: () => shortcut,
      write: (path, to) => {
        expect(path).toBe(join(folder, 'launcher.lnk'))
        shortcutWrites++
        shortcut = to
      }
    },
    now: () => clock,
    timers: {
      set: (fn, ms) => {
        timers.push({ id: ++timerId, at: passed + ms, ms, fn })
        return timerId
      },
      clear: (h) => void (timers = timers.filter((t) => t.id !== h))
    },
    ask: (q, signal) =>
      new Promise((resolve) => {
        questions.push({ q, signal, answer: resolve })
        signal.addEventListener('abort', () => resolve(false))
        if (autoAnswer !== null) resolve(autoAnswer)
      }),
    receiveProblem: () => receive(),
    isRunning: async () => running,
    ownStart: (id) => {
      const o = own.get(id)
      const ago = o ? passed - o.at : null
      return { ago, alive: !!o?.alive, repeatLeft: ago === null ? 0 : Math.max(0, REPEAT - ago) }
    },
    // As AppManager.launch: a repeat does nothing and reports no error.
    start: async (id, background) => {
      if (startError) throw startError
      const o = own.get(id)
      if (o && passed - o.at < REPEAT) return
      own.set(id, { at: passed, alive: true })
      starts.push({ id, at: passed })
      startsInBackground.push(background)
    },
    log: (m) => void logs.push(m),
    sortOf: (path) => sorts(path),
    ...over
  })
  made.push(s)
  return s
}

const refuse = (p: OpenAppRequest): void => void problems.push(p)

/** Waits (really) until something is so: the file work is real. */
async function until(so: () => boolean | Promise<boolean>): Promise<void> {
  const end = Date.now() + 4000
  while (!(await so())) {
    if (Date.now() > end) throw new Error('waited too long')
    await new Promise((r) => setImmediate(r))
  }
}

/** Fires the earliest timer of this length. */
async function fire(ms: number): Promise<void> {
  await until(() => timers.some((t) => t.ms === ms))
  const t = timers.filter((x) => x.ms === ms).sort((a, b) => a.at - b.at)[0]
  timers = timers.filter((x) => x !== t)
  passed = Math.max(passed, t.at)
  t.fn()
}

/** Lets `ms` pass while `waits` hand-overs wait: each step waits until every look at a file has set its next timer. */
async function pass(s: SendTo, ms: number, waits = 1): Promise<void> {
  const target = passed + ms
  for (;;) {
    await until(() => !s.active || timers.filter((t) => t.ms === TAKE_POLL_MS).length >= waits)
    if (!s.active) return
    const next = [...timers].sort((a, b) => a.at - b.at)[0]
    if (next.at > target) break
    timers = timers.filter((t) => t !== next)
    passed = next.at
    next.fn()
  }
  passed = target
}

let seq = 0
const hex = (): string => (++seq).toString(16).padStart(8, '0')

const body = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
  version: 1,
  from: 'rulz-image-crawler',
  to: 'image-preparer',
  kind: 'pictures',
  paths: ['F:\\cats\\a.jpg', 'F:\\cats\\b.jpg'],
  at: clock - 1000,
  ...over
})
const toTrainer = { from: 'training-captioner', to: 'rulz-trainer', kind: 'folder', paths: ['F:\\set'] }

/** Leaves a request as a sender does; returns its path. */
async function request(over: Record<string, unknown> = {}, raw?: string | Uint8Array): Promise<string> {
  const b = body(over)
  const path = join(folder, 'requests', `${clock}-${String(b.from)}-${hex()}.json`)
  await writeFile(path, raw ?? JSON.stringify(b))
  return path
}

const waiting = (): Promise<string[]> => readdir(join(folder, 'requests'))
const inbox = (id = 'image-preparer'): Promise<string[]> => readdir(join(folder, 'inbox', id))

/** What a receiver does: rename (only one can), read, delete. */
async function takeOne(id = 'image-preparer'): Promise<SendRequest & { version: number }> {
  const dir = join(folder, 'inbox', id)
  const name = (await readdir(dir)).filter((n) => SEND_NAME.test(n)).sort()[0]
  await rename(join(dir, name), join(dir, `${name}.taken`))
  const data = JSON.parse(await readFile(join(dir, `${name}.taken`), 'utf8')) as SendRequest & { version: number }
  await unlink(join(dir, `${name}.taken`))
  return data
}

/** Sends one request (agreed to) and waits until its hand-over is there. */
async function sent(s: SendTo, over: Record<string, unknown> = {}): Promise<void> {
  const id = String(body(over).to)
  const before = (await inbox(id)).length
  await request(over)
  void s.run(refuse)
  await until(async () => (await inbox(id)).filter((n) => SEND_NAME.test(n)).length > before)
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-sendto-'))
  folder = join(root, 'send')
  clock = Date.now()
  passed = 0
  timers = []
  timerId = 0
  questions = []
  autoAnswer = true
  problems = []
  logs = []
  starts = []
  startsInBackground = []
  own = new Map()
  running = false
  startError = null
  receive = async () => null
  sorts = async (p) => (/\.[a-z]+$/.test(p) ? 'file' : 'folder')
  shortcut = null
  shortcutWrites = 0
  await mkdir(join(folder, 'requests'), { recursive: true })
  for (const id of SEND_RECEIVERS.keys()) await mkdir(join(folder, 'inbox', id), { recursive: true })
})
afterEach(async () => {
  for (const s of made.splice(0)) {
    s.close()
    await s.flush()
  }
  // Nothing is left waiting after a close, in any test.
  expect(timers).toEqual([])
  await rm(root, { recursive: true, force: true })
})

describe('prepare', () => {
  it('makes the folders and the shortcut, and writes the shortcut again only when it differs', async () => {
    await rm(folder, { recursive: true })
    await sendTo().prepare()
    expect((await readdir(folder)).sort()).toEqual(['inbox', 'requests'])
    expect((await readdir(join(folder, 'inbox'))).sort()).toEqual([...SEND_RECEIVERS.keys()].sort())
    expect(shortcut).toEqual({ target: 'C:\\Apps\\Launcher.exe', args: '--rulz-send' })
    await sendTo().prepare()
    expect(shortcutWrites).toBe(1)
    shortcut = { target: 'c:\\apps\\LAUNCHER.exe', args: '--rulz-send' }
    await sendTo().prepare()
    expect(shortcutWrites).toBe(1)
    shortcut = { target: 'C:\\Old\\Launcher.exe', args: '--rulz-send' }
    await sendTo().prepare()
    expect(shortcutWrites).toBe(2)
    shortcut = { target: 'C:\\Apps\\Launcher.exe', args: '. --rulz-send' }
    await sendTo().prepare()
    expect(shortcutWrites).toBe(3)
  })

  it('does nothing at all without a folder', async () => {
    const s = sendTo({ folder: null })
    await s.prepare()
    await request()
    await s.run(refuse)
    expect(shortcutWrites).toBe(0)
    expect(questions).toEqual([])
    expect(await waiting()).toHaveLength(1)
  })

  it('never rejects when the shortcut cannot be made', async () => {
    const write = (): void => {
      throw new Error('no')
    }
    const s = sendTo({ shortcut: { target: 'x', args: '', read: () => null, write } })
    await expect(s.prepare()).resolves.toBeUndefined()
    expect(logs).toHaveLength(1)
  })

  it('deletes day-old leftovers with our names and touches nothing else', async () => {
    const old = async (path: string, ms = SEND_STALE_MS + 60_000): Promise<string> => {
      await writeFile(path, 'x')
      const t = new Date(clock - ms)
      await utimes(path, t, t)
      return path
    }
    const name = (): string => `1765780000000-image-preparer-${hex()}.json`
    const box = join(folder, 'inbox', 'training-captioner')
    const gone = [
      await old(join(folder, 'requests', `${name()}.tmp`)),
      await old(join(folder, 'requests', name())),
      await old(join(box, `${name()}.taken`)),
      await old(join(box, `${name()}.tmp`)),
      await old(join(box, name()))
    ]
    const kept = [
      await old(join(box, `${name()}.taken`), 60_000),
      await old(join(folder, 'requests', 'notes.txt')),
      await old(join(folder, 'requests', 'x.json.tmp')),
      await old(join(folder, 'other.tmp'))
    ]
    await sendTo().prepare()
    for (const p of gone) expect(existsSync(p), p).toBe(false)
    for (const p of kept) expect(existsSync(p), p).toBe(true)
  })
})

describe('reading the requests', () => {
  it('deletes the request before it asks, and hands over what was agreed to', async () => {
    autoAnswer = null
    const path = await request()
    const at = clock
    const s = sendTo()
    const done = s.run(refuse)
    await until(() => questions.length === 1)
    expect(existsSync(path)).toBe(false)
    expect(questions[0].q.message).toBe('RulZ Image Crawler wants to open 2 pictures from F:\\cats in RulZ Image Preparer.')
    expect(await inbox()).toEqual([])
    // The question was open for longer than a receiver keeps a file: the hand-over has a time of its own.
    clock = at + 30 * 60_000
    questions[0].answer(true)
    await until(() => starts.length === 1)
    const names = await inbox()
    expect(names).toHaveLength(1)
    expect(names[0]).toMatch(SEND_NAME)
    expect(names[0].startsWith(`${clock}-rulz-image-crawler-`)).toBe(true)
    expect(await takeOne()).toEqual({ ...body(), at: clock })
    await pass(s, 1000)
    await done
    expect(problems).toEqual([])
    expect(s.active).toBe(false)
    expect(timers).toEqual([])
  })

  it('hands the LoRA name on', async () => {
    const s = sendTo()
    const lora = { from: 'rulz-trainer', to: 'rulz-studio', kind: 'lora', paths: ['F:\\out\\x.safetensors'], lora: 'krea2/x.safetensors' }
    await sent(s, { ...lora, note: 'dropped' })
    expect(await takeOne('rulz-studio')).toEqual({ version: 1, ...lora, at: clock })
  })

  it('does nothing after a No', async () => {
    autoAnswer = false
    await request()
    await sendTo().run(refuse)
    expect(questions).toHaveLength(1)
    expect(await inbox()).toEqual([])
    expect(starts).toEqual([])
    expect(problems).toEqual([])
  })

  it('deletes what is old, broken or not in the table, without a question', async () => {
    const json = JSON.stringify(body())
    await request({ at: clock - REQUEST_MAX_AGE_MS - 1 })
    await request({ to: 'rulz-trainer' })
    await request({ paths: ['\\\\server\\a.jpg'] })
    await request({}, '{')
    await request({}, '')
    await request({}, `${String.fromCharCode(0xfeff)}${json}`)
    // Not UTF-8.
    await request({}, Buffer.concat([Buffer.from('{"x":"'), Buffer.from([0xff]), Buffer.from(`",${json.slice(1)}`)]))
    await request({}, json + ' '.repeat(SEND_MAX_BYTES))
    expect(await waiting()).toHaveLength(8)
    await sendTo().run(refuse)
    expect(questions).toEqual([])
    expect(await waiting()).toEqual([])
    expect(problems).toEqual([])
  })

  it('leaves other files, half-written ones, folders and links alone', async () => {
    const dir = join(folder, 'requests')
    await writeFile(join(dir, `${clock}-rulz-image-crawler-${hex()}.json.tmp`), JSON.stringify(body()))
    await writeFile(join(dir, 'request.json'), JSON.stringify(body()))
    await mkdir(join(dir, `${clock}-rulz-image-crawler-${hex()}.json`))
    await symlink(root, join(dir, `${clock}-rulz-image-crawler-${hex()}.json`), 'junction')
    await sendTo().run(refuse)
    expect(questions).toEqual([])
    expect(await waiting()).toHaveLength(4)
  })

  it('asks one question at a time, equal requests once, also while the first one is asked or handed over', async () => {
    autoAnswer = null
    await request()
    await request()
    const s = sendTo()
    const first = s.run(refuse)
    await until(() => questions.length === 1)
    await request()
    await request({ paths: ['F:\\dogs\\a.jpg'] })
    const second = s.run(refuse)
    await until(async () => (await waiting()).length === 0)
    expect(questions).toHaveLength(1)
    questions[0].answer(true)
    await until(() => questions.length === 2)
    expect(questions[1].q.message).toContain('F:\\dogs\\a.jpg')
    questions[1].answer(false)
    await until(() => starts.length === 1)
    await request()
    const third = s.run(refuse)
    await until(async () => (await waiting()).length === 0)
    await takeOne()
    await pass(s, 1000)
    await Promise.all([first, second, third])
    expect(questions).toHaveLength(2)
    expect(starts).toHaveLength(1)
    // Not any more once it arrived: sending it again is a new request.
    autoAnswer = false
    await request()
    await s.run(refuse)
    expect(questions).toHaveLength(3)
  })

  it('lets ten wait behind the open question and drops the rest', async () => {
    autoAnswer = null
    for (let i = 0; i < 14; i++) await request({ paths: [`F:\\cats\\${i}.jpg`] })
    const s = sendTo()
    const done = s.run(refuse)
    await until(() => logs.length === 3)
    for (let i = 0; i < 11; i++) {
      await until(() => questions.length === i + 1)
      questions[i].answer(false)
    }
    await done
    expect(questions).toHaveLength(11)
    expect(await waiting()).toEqual([])
  })

  it('waits for a file another program holds', async () => {
    autoAnswer = false
    let held = 2
    await request()
    const done = sendTo({
      remove: async (p) => {
        if (held-- > 0) throw Object.assign(new Error('held'), { code: 'EBUSY' })
        await unlink(p)
      }
    }).run(refuse)
    await fire(50)
    await fire(100)
    await done
    expect(await waiting()).toEqual([])
    expect(questions).toHaveLength(1)
  })

  it('asks only once about a request that cannot be deleted', async () => {
    autoAnswer = false
    await request()
    const s = sendTo({ remove: () => Promise.reject(Object.assign(new Error('no'), { code: 'EROFS' })) })
    await s.run(refuse)
    await s.run(refuse)
    expect(questions).toHaveLength(1)
  })

  it('rejects when the folder cannot be read, and not when there is none', async () => {
    await rm(join(folder, 'requests'), { recursive: true })
    await sendTo().run(refuse)
    await writeFile(join(folder, 'requests'), 'a file')
    await expect(sendTo().run(refuse)).rejects.toThrow()
  })
})

describe('the checks', () => {
  it('opens the page with the reason when the receiver cannot take it, without a question', async () => {
    receive = async () => 'Update RulZ Image Preparer first, then send again.'
    await request()
    await sendTo().run(refuse)
    expect(questions).toEqual([])
    expect(problems).toEqual([{ appId: 'image-preparer', message: 'Update RulZ Image Preparer first, then send again.' }])
  })

  it('looks at the receiver again after the answer', async () => {
    autoAnswer = null
    await request()
    const done = sendTo().run(refuse)
    await until(() => questions.length === 1)
    receive = async () => 'Wait.'
    questions[0].answer(true)
    await done
    expect(problems).toEqual([{ appId: 'image-preparer', message: 'Wait.' }])
    expect(await inbox()).toEqual([])
    expect(starts).toEqual([])
  })

  it('goes on with the next request when a check hangs or fails', async () => {
    let call = 0
    autoAnswer = false
    receive = () => (++call === 1 ? new Promise(() => undefined) : call === 2 ? Promise.reject(new Error('x')) : Promise.resolve(null))
    for (const n of [1, 2, 3]) await request({ paths: [`F:\\${n}.jpg`] })
    const done = sendTo().run(refuse)
    // Only the check's own limit is left once the look is done.
    await until(async () => call === 1 && timers.length === 1 && (await waiting()).length === 0)
    await fire(STEP_LIMIT_MS)
    await done
    expect(problems).toHaveLength(2)
    expect(questions).toHaveLength(1)
  })

  it.each<[string, PathSort]>([
    ['a missing file', 'missing'],
    ['a folder among pictures', 'folder'],
    ['a link', 'other']
  ])('refuses %s', async (_why, sort) => {
    sorts = async (p) => (p.endsWith('b.jpg') ? sort : 'file')
    await request()
    await sendTo().run(refuse)
    expect(questions).toEqual([])
    expect(problems).toHaveLength(1)
    expect(problems[0].message).toContain('F:\\cats\\b.jpg')
  })

  it('refuses a file where a folder was said, and a path that cannot be looked at', async () => {
    const s = sendTo()
    sorts = async () => 'file'
    await request(toTrainer)
    await s.run(refuse)
    sorts = () => Promise.reject(Object.assign(new Error('x'), { code: 'UNKNOWN' }))
    await request(toTrainer)
    await s.run(refuse)
    expect(problems.map((p) => p.appId)).toEqual(['rulz-trainer', 'rulz-trainer'])
    expect(questions).toEqual([])
  })

  it('gives up on a drive that does not answer, and does not ask it again meanwhile', async () => {
    const answers: Array<() => void> = []
    sorts = () => new Promise((resolve) => answers.push(() => resolve('file')))
    const s = sendTo()
    await request({ paths: Array.from({ length: 500 }, (_, i) => `Z:\\cats\\${i}.jpg`) })
    const done = s.run(refuse)
    // Only the drive's own limit is left once the look is done.
    await until(async () => answers.length === 1 && timers.length === 1 && (await waiting()).length === 0)
    await fire(DRIVE_LIMIT_MS)
    await done
    expect(problems[0].message).toContain('Z:')
    await request({ paths: ['z:\\dogs\\a.jpg'] })
    await s.run(refuse)
    expect(answers).toHaveLength(1)
    expect(problems).toHaveLength(2)
    expect(questions).toEqual([])
    // Once it has answered it is asked again.
    answers[0]()
    autoAnswer = false
    sorts = async () => 'file'
    await request({ paths: ['Z:\\dogs\\a.jpg'] })
    await s.run(refuse)
    expect(questions).toHaveLength(1)
  })

  it('looks at two paths at a time', async () => {
    let open = 0
    let most = 0
    let all = 0
    autoAnswer = false
    sorts = async () => {
      most = Math.max(most, ++open)
      all++
      await new Promise((r) => setImmediate(r))
      open--
      return 'file'
    }
    await request({ paths: Array.from({ length: 100 }, (_, i) => `F:\\cats\\${i}.jpg`) })
    await sendTo().run(refuse)
    expect(most).toBe(PATHS_AT_ONCE)
    expect(all).toBeGreaterThanOrEqual(100)
    expect(questions).toHaveLength(1)
  })

  it.runIf(process.platform === 'win32')('looks at the real files, and at what a linked folder leads to', async () => {
    autoAnswer = false
    const real = join(root, 'set')
    await mkdir(real)
    await writeFile(join(real, 'a.jpg'), 'x')
    await symlink(real, join(root, 'link'), 'junction')
    const s = sendTo({ sortOf: undefined })
    await request({ paths: [join(real, 'a.jpg')] })
    await request({ ...toTrainer, paths: [real] })
    await s.run(refuse)
    expect(questions).toHaveLength(2)
    expect(problems).toEqual([])
    await request({ ...toTrainer, paths: [join(root, 'link')] })
    await request({ paths: [join(real, 'b.jpg')] })
    await s.run(refuse)
    expect(questions).toHaveLength(3)
    expect(problems).toHaveLength(1)
    // A link that leads nowhere is missing.
    await rm(real, { recursive: true })
    await request({ ...toTrainer, paths: [join(root, 'link')] })
    await s.run(refuse)
    expect(questions).toHaveLength(3)
    expect(problems).toHaveLength(2)
  })

  it('says so when the question cannot be shown', async () => {
    await request()
    await sendTo({ ask: () => Promise.reject(new Error('no dialog')) }).run(refuse)
    expect(problems).toHaveLength(1)
    expect(await inbox()).toEqual([])
  })
})

describe('handing over', () => {
  it('starts an app that does not run, at once', async () => {
    const s = sendTo()
    await sent(s)
    await pass(s, 1000)
    expect(starts).toHaveLength(1)
    expect(startsInBackground).toEqual([false])
    expect(await takeOne()).not.toHaveProperty('background')
  })

  it('passes on a send from an app an agent is testing: the hand-over says so, and the app starts in the background', async () => {
    const s = sendTo()
    await sent(s, { background: true })
    await pass(s, 1000)
    expect(startsInBackground).toEqual([true])
    expect((await takeOne()).background).toBe(true)
  })

  it('gives a running copy 8 seconds, and starts nothing when it takes the file', async () => {
    running = true
    const s = sendTo()
    await sent(s)
    await pass(s, 5000)
    expect(starts).toEqual([])
    await takeOne()
    await pass(s, 1000)
    expect(s.active).toBe(false)
    expect(starts).toEqual([])
    expect(problems).toEqual([])
  })

  it.each([
    ['closes meanwhile or does not answer', true],
    ['cannot be told', null]
  ])('starts the app after 8 seconds when the running copy %s', async (_why, is) => {
    running = is
    const s = sendTo()
    await sent(s)
    await pass(s, RUNNING_WAIT_MS - 500)
    expect(starts).toEqual([])
    await pass(s, 1500)
    expect(starts).toHaveLength(1)
    await takeOne()
    await pass(s, 1000)
    expect(problems).toEqual([])
  })

  it('does not wait longer than 8 seconds for the look at the programs', async () => {
    const s = sendTo({ isRunning: () => new Promise(() => undefined) })
    await sent(s)
    await pass(s, RUNNING_WAIT_MS + 1000)
    expect(starts).toHaveLength(1)
  })

  it('opens one window for two requests, also when the app takes long to come up', async () => {
    const s = sendTo()
    await sent(s)
    await until(() => starts.length === 1)
    running = true
    await sent(s, { paths: ['F:\\dogs\\a.jpg'] })
    await pass(s, 20_000, 2)
    expect(starts).toHaveLength(1)
    await takeOne()
    await takeOne()
    await until(() => timers.filter((t) => t.ms === TAKE_POLL_MS).length === 2)
    await fire(TAKE_POLL_MS)
    await fire(TAKE_POLL_MS)
    await until(() => !s.active)
    expect(starts).toHaveLength(1)
    expect(problems).toEqual([])
  })

  it('starts the app once when two hand-overs find it not running at the same time', async () => {
    const answers: Array<(v: boolean) => void> = []
    const s = sendTo({ isRunning: () => new Promise((resolve) => answers.push(resolve)) })
    await request()
    await request({ paths: ['F:\\dogs\\a.jpg'] })
    void s.run(refuse)
    await until(() => answers.length === 2)
    for (const a of answers) a(false)
    await pass(s, 10_000, 2)
    expect(starts).toHaveLength(1)
    expect(await inbox()).toHaveLength(2)
  })

  it('starts it again when what the launcher started is gone, after the time a repeat is dropped', async () => {
    own.set('image-preparer', { at: 0, alive: false })
    passed = 1000
    const s = sendTo()
    await sent(s)
    await pass(s, 1500)
    expect(starts).toEqual([])
    await pass(s, 1500)
    expect(starts).toHaveLength(1)
    expect(starts[0].at).toBeGreaterThanOrEqual(REPEAT)
  })

  it('starts another copy when the first one is still not there after a minute', async () => {
    own.set('image-preparer', { at: 0, alive: true })
    running = true
    const s = sendTo()
    await sent(s)
    await pass(s, COMING_UP_MS - 1000)
    expect(starts).toEqual([])
    await pass(s, 2000)
    expect(starts).toHaveLength(1)
  })

  it('starts the Trainer also when it runs: that brings it forward', async () => {
    running = true
    own.set('rulz-trainer', { at: -10_000, alive: true })
    const s = sendTo()
    await sent(s, toTrainer)
    await until(() => starts.length === 1)
    expect(passed).toBe(0)
    await takeOne('rulz-trainer')
    await pass(s, 1000)
    expect(s.active).toBe(false)
  })

  it('takes a refused start back: the file goes and the page says why', async () => {
    startError = new Error("Couldn't start RulZ AI Trainer: x")
    await request(toTrainer)
    await sendTo().run(refuse)
    expect(problems).toEqual([{ appId: 'rulz-trainer', message: "Couldn't start RulZ AI Trainer: x" }])
    expect(await inbox('rulz-trainer')).toEqual([])
  })

  it('counts it as arrived when a copy took the file although the start was refused', async () => {
    await request(toTrainer)
    const start = async (): Promise<void> => {
      await takeOne('rulz-trainer')
      throw new Error('refused')
    }
    await sendTo({ start }).run(refuse)
    expect(problems).toEqual([])
  })

  it('deletes the file and says so when nobody takes it in 3 minutes', async () => {
    const s = sendTo()
    await sent(s, toTrainer)
    await until(() => starts.length === 1)
    await pass(s, TAKE_WAIT_MS - 1000)
    expect(await inbox('rulz-trainer')).toHaveLength(1)
    expect(problems).toEqual([])
    await pass(s, 2000)
    expect(s.active).toBe(false)
    expect(await inbox('rulz-trainer')).toEqual([])
    expect(problems).toHaveLength(1)
    expect(problems[0].message).toContain('did not pick up')
  })

  it('counts it as arrived when it is taken just as the launcher gives up', async () => {
    let giveUp = false
    const s = sendTo({
      remove: async (p) => {
        if (p.includes('inbox')) {
          giveUp = true
          await takeOne('rulz-trainer')
        }
        await unlink(p)
      }
    })
    await sent(s, toTrainer)
    await pass(s, TAKE_WAIT_MS + 1000)
    expect(s.active).toBe(false)
    expect(giveUp).toBe(true)
    expect(problems).toEqual([])
  })

  it('asks the next question while the first hand-over still waits', async () => {
    const s = sendTo()
    await sent(s)
    autoAnswer = null
    await request(toTrainer)
    void s.run(refuse)
    await until(() => questions.length === 2)
    expect(await inbox()).toHaveLength(1)
  })

  it('says so when the file cannot be written, and logs no path', async () => {
    await rm(join(folder, 'inbox'), { recursive: true })
    await writeFile(join(folder, 'inbox'), 'a file')
    await request()
    await sendTo().run(refuse)
    expect(problems).toHaveLength(1)
    expect(starts).toEqual([])
    expect(logs).toHaveLength(1)
    expect(logs[0]).not.toMatch(/cats|inbox/)
  })
})

describe('a folder or an app that does not answer', () => {
  it('counts as active while the requests are still being read', async () => {
    const s = sendTo()
    await request()
    const run = s.run(refuse)
    expect(s.active).toBe(true)
    await until(() => questions.length === 1)
    s.close()
    await run
    expect(s.active).toBe(false)
  })

  it('gives up on the receiver check after its limit and says so', async () => {
    let checking = false
    receive = () => {
      checking = true
      return new Promise(() => undefined)
    }
    const s = sendTo()
    await request()
    const run = s.run(refuse)
    // Reading the folder has the same limit: only the check's own may be left.
    await until(() => checking && timers.filter((t) => t.ms === STEP_LIMIT_MS).length === 1)
    await fire(STEP_LIMIT_MS)
    await run
    expect(problems).toHaveLength(1)
    expect(await inbox()).toEqual([])
  })
})

describe('a quit', () => {
  it('closes an open question as a No, and drops what waits', async () => {
    autoAnswer = null
    await request()
    await request({ paths: ['F:\\dogs\\a.jpg'] })
    const s = sendTo()
    const done = s.run(refuse)
    await until(async () => questions.length === 1 && (await waiting()).length === 0)
    s.close()
    expect(questions[0].signal.aborted).toBe(true)
    await done
    expect(questions).toHaveLength(1)
    expect(await inbox()).toEqual([])
    expect(timers).toEqual([])
    await request()
    await s.run(refuse)
    expect(await waiting()).toHaveLength(1)
  })

  it('does not wait for a dialog that does not close', async () => {
    await request()
    let asked = false
    const ask = (): Promise<boolean> => {
      asked = true
      return new Promise(() => undefined)
    }
    const s = sendTo({ ask })
    const done = s.run(refuse)
    await until(() => asked)
    s.close()
    await done
    await s.flush()
  })

  it('deletes the file when the app was not started for it', async () => {
    running = true
    const s = sendTo()
    await sent(s)
    await pass(s, 1000)
    s.close()
    await s.flush()
    expect(await inbox()).toEqual([])
    expect(starts).toEqual([])
    expect(problems).toEqual([])
  })

  it('leaves the file for an app that was started', async () => {
    const s = sendTo()
    await sent(s)
    await pass(s, 1000)
    expect(starts).toHaveLength(1)
    s.close()
    await s.flush()
    expect(await inbox()).toHaveLength(1)
    expect(problems).toEqual([])
    expect(timers).toEqual([])
  })

  it('leaves no file and starts nothing at whatever step it comes', { timeout: 60_000 }, async () => {
    // A few more turns of the event loop each time, until a send gets through to the start.
    for (let turns = 0; turns < 5000; turns += 1 + Math.floor(turns / 8)) {
      starts = []
      own.clear()
      await request({ ...toTrainer, paths: [`F:\\${turns}`] })
      const s = sendTo()
      const done = s.run(refuse)
      for (let i = 0; i < turns && !starts.length; i++) await new Promise((r) => setImmediate(r))
      const started = starts.length
      s.close()
      await Promise.all([done, s.flush()])
      expect(starts.length).toBe(started)
      expect((await inbox('rulz-trainer')).length, `after ${turns} turns`).toBe(started)
      expect(timers).toEqual([])
      expect(problems).toEqual([])
      // (force: a quit right after a request was read does not wait for the launcher's own delete of it)
      for (const n of await waiting()) await rm(join(folder, 'requests', n), { force: true })
      if (started) return
    }
    throw new Error('no send got to the start')
  })
})

describe('sendFolder', () => {
  const o = { env: {}, appData: 'A', userData: 'U' }
  it('is the shared folder only for the installed launcher', () => {
    expect(sendFolder({ ...o, mode: 'real' })).toBe(join('A', 'RulZ AI Tools Suite', 'send'))
    expect(sendFolder({ ...o, mode: 'real', env: { RULZ_SEND_DIR: 'X' } })).toBe('X')
    expect(sendFolder({ ...o, mode: 'real', env: { RULZ_SEND_DIR: ' ' } })).toBeNull()
    expect(sendFolder({ ...o, mode: 'preview', env: { RULZ_SEND_DIR: 'X' } })).toBe(join('U', 'send-demo'))
    expect(sendFolder({ ...o, mode: 'off', env: { RULZ_SEND_DIR: 'X' } })).toBeNull()
  })
})
