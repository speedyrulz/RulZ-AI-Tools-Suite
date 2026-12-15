// Send to, the receiving half of RulZ Studio (src/main/rulzSendto.ts). The contract and the shared cases are in the suite
// repository: docs/send-to-contract.md and tests/fixtures/send-to.json (a missing fixture fails the tests, it is not skipped).
//
// Isolation: every test works in a temporary folder of its own and gives the folder, the clock and the timers to the code. The
// default of the whole suite is RULZ_SEND_DIR set and blank (vitest.config.ts), and the first test checks it.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createHandlers, type IpcDeps } from '../src/main/ipc'
import {
  FILE_CHECK_MS,
  OWN_ID,
  PENDING_MAX,
  POLL_MS,
  SendReceiver,
  STALE_MS,
  nodeFiles,
  createSendHandlers,
  loraNameOk,
  parseSend,
  sendDir,
  sendPairOk,
  sendPathOk,
  type ReceiverTimers
} from '../src/main/rulzSendto'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'

const FIXTURE = resolve(__dirname, '../../../tests/fixtures/send-to.json')
const fixture = JSON.parse(readFileSync(FIXTURE, 'utf8')) as {
  paths: { kind: 'folder' | 'pictures' | 'lora'; path: string; ok: boolean; why: string }[]
  loraNames: { name: string; ok: boolean }[]
  requests: { why: string; ok: boolean; data: unknown }[]
}

describe('isolation', () => {
  it('has no send folder by default in tests (RULZ_SEND_DIR is set and blank)', () => {
    expect(process.env.RULZ_SEND_DIR).toBe('')
    expect(sendDir({ env: process.env, platform: process.platform, packaged: true })).toBeNull()
  })
})

describe('the shared cases (tests/fixtures/send-to.json)', () => {
  it('has the cases', () => {
    expect(fixture.paths.length).toBeGreaterThan(40)
    expect(fixture.loraNames.length).toBeGreaterThan(10)
    expect(fixture.requests.length).toBeGreaterThan(30)
  })
  it.each(fixture.paths.map((c) => [`${c.kind}: ${c.why}`, c] as const))('path rule: %s', (_why, c) => {
    expect(sendPathOk(c.kind, c.path)).toBe(c.ok)
  })
  it.each(fixture.loraNames.map((c) => [c.name.slice(0, 40) || '(empty)', c] as const))('LoRA name: %s', (_n, c) => {
    expect(loraNameOk(c.name)).toBe(c.ok)
  })
  it.each(fixture.requests.map((c) => [c.why, c] as const))('request: %s', (_why, c) => {
    expect(parseSend(c.data) !== null).toBe(c.ok)
  })
  it('only the Trainer may hand a LoRA to Studio', () => {
    expect(sendPairOk('rulz-trainer', 'rulz-studio', 'lora')).toBe(true)
    expect(sendPairOk('rulz-trainer', 'rulz-studio', 'folder')).toBe(false)
    expect(sendPairOk('image-preparer', 'rulz-studio', 'lora')).toBe(false)
    expect(sendPairOk('rulz-studio', 'rulz-studio', 'lora')).toBe(false)
  })
})

describe('where the folder is', () => {
  const env = (e: Record<string, string | undefined>) => e
  it('follows RULZ_SEND_DIR; set and blank means none', () => {
    expect(sendDir({ env: env({ RULZ_SEND_DIR: 'D:\\x\\send' }), platform: 'win32', packaged: false })).toBe('D:\\x\\send')
    expect(sendDir({ env: env({ RULZ_SEND_DIR: '' }), platform: 'win32', packaged: true })).toBeNull()
    expect(sendDir({ env: env({ RULZ_SEND_DIR: '  ' }), platform: 'win32', packaged: true })).toBeNull()
  })
  it('an installed app on Windows falls back to the real folder', () => {
    expect(sendDir({ env: env({ APPDATA: 'C:\\Users\\a\\AppData\\Roaming' }), platform: 'win32', packaged: true })).toBe(
      join('C:\\Users\\a\\AppData\\Roaming', 'RulZ AI Tools Suite', 'send')
    )
  })
  it('a development run, the no-servers mode, another system or no APPDATA has none', () => {
    const appdata = env({ APPDATA: 'C:\\Users\\a\\AppData\\Roaming' })
    expect(sendDir({ env: appdata, platform: 'win32', packaged: false })).toBeNull()
    expect(sendDir({ env: appdata, platform: 'linux', packaged: true })).toBeNull()
    expect(sendDir({ env: env({}), platform: 'win32', packaged: true })).toBeNull()
  })
})

// ---------- the inbox ----------

const WIN = process.platform === 'win32'
let root: string
let inbox: string
let loraFile: string

/** A clock and timers the test moves by hand. */
function manual(start = 1_765_780_000_000) {
  let now = start
  const timers: { fn: () => void; ms: number; id: number }[] = []
  let next = 1
  const api: ReceiverTimers = {
    set: (fn, ms) => {
      const id = next++
      timers.push({ fn, ms, id })
      return id
    },
    clear: (h) => {
      const i = timers.findIndex((t) => t.id === h)
      if (i >= 0) timers.splice(i, 1)
    }
  }
  return { now: () => now, setNow: (n: number) => (now = n), timers, api }
}

let seq = 0
const hex = (): string => (0x10000000 + seq++).toString(16)

function request(over: Record<string, unknown> = {}, at = 1_765_780_000_000): Record<string, unknown> {
  return {
    version: 1,
    from: 'rulz-trainer',
    to: 'rulz-studio',
    kind: 'lora',
    paths: [loraFile],
    at,
    lora: 'krea2/x.safetensors',
    ...over
  }
}

/** Leaves a hand-over file the way the launcher does (a .tmp file, then the rename). Returns its name. */
function leave(body: unknown | Buffer, at = 1_765_780_000_000, sender = 'rulz-trainer'): string {
  const name = `${at}-${sender}-${hex()}.json`
  const data = Buffer.isBuffer(body) ? body : Buffer.from(JSON.stringify(body), 'utf8')
  writeFileSync(join(inbox, `${name}.tmp`), data)
  renameSync(join(inbox, `${name}.tmp`), join(inbox, name))
  return name
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'studio-sendto-'))
  inbox = join(root, 'inbox', OWN_ID)
  mkdirSync(inbox, { recursive: true })
  loraFile = join(root, 'x.safetensors')
  writeFileSync(loraFile, 'not a real LoRA')
})
afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

function receiver(clock = manual(), extra: { onArrived?: () => void; folder?: string | null } = {}) {
  const r = new SendReceiver({
    folder: extra.folder === undefined ? root : extra.folder,
    now: clock.now,
    timers: clock.api,
    onArrived: extra.onArrived
  })
  return { r, clock }
}

describe.runIf(WIN)('receiving', () => {
  it('takes a good hand-over at once, deletes the file and keeps what it says', async () => {
    const arrived = vi.fn()
    const { r } = receiver(manual(), { onArrived: arrived })
    const name = leave(request())
    r.start() // onArrived only tells while it runs
    expect(await r.poll()).toBe(1)
    expect(readdirSync(inbox)).toEqual([]) // no .taken left either
    expect(r.pending()).toEqual([{ id: name.slice(0, -5), from: 'RulZ AI Trainer', lora: 'krea2/x.safetensors' }])
    expect(arrived).toHaveBeenCalledTimes(1)
    r.stop()
  })

  it('the arrival carries no path', async () => {
    const { r } = receiver()
    leave(request())
    await r.poll()
    expect(JSON.stringify(r.pending())).not.toContain(JSON.stringify(root).slice(1, -1))
  })

  it('keeps it until the window says it is done, and what pending() gives cannot change it', async () => {
    const { r } = receiver()
    const name = leave(request())
    await r.poll()
    r.pending()[0].lora = 'changed'
    expect(r.pending()[0].lora).toBe('krea2/x.safetensors')
    expect(await r.poll()).toBe(0) // nothing new, still kept
    expect(r.pending()).toHaveLength(1)
    r.done(name.slice(0, -5))
    expect(r.pending()).toEqual([])
  })

  it('takes several, oldest first', async () => {
    const { r } = receiver()
    leave(request({ lora: 'b.safetensors' }), 1_765_780_000_002)
    leave(request({ lora: 'a.safetensors' }), 1_765_780_000_001)
    expect(await r.poll()).toBe(2)
    expect(r.pending().map((a) => a.lora)).toEqual(['a.safetensors', 'b.safetensors'])
  })

  it('keeps at most PENDING_MAX, dropping the oldest', async () => {
    const { r } = receiver()
    for (let i = 0; i < PENDING_MAX + 3; i++) leave(request({ lora: `l${i}.safetensors` }), 1_765_780_000_000 + i)
    await r.poll()
    const names = r.pending().map((a) => a.lora)
    expect(names).toHaveLength(PENDING_MAX)
    expect(names[names.length - 1]).toBe(`l${PENDING_MAX + 2}.safetensors`)
  })

  it('three copies of the app: exactly one takes each file (also when their renames start together)', async () => {
    const copies = [receiver().r, receiver().r, receiver().r]
    for (let i = 0; i < 30; i++) leave(request({ lora: `l${i}.safetensors` }), 1_765_780_000_000 + i)
    const added = await Promise.all(copies.map((c) => c.poll()))
    expect(added.reduce((x, y) => x + y, 0)).toBe(30)
    const names = copies.flatMap((c) => c.pending().map((a) => a.lora))
    expect(new Set(names).size).toBe(30)
    expect(names).toHaveLength(30)
    expect(readdirSync(inbox)).toEqual([])
  })

  it('two looks at once are one look', async () => {
    const list = vi.spyOn(nodeFiles, 'list')
    const { r } = receiver()
    leave(request())
    const [x, y] = await Promise.all([r.poll(), r.poll()])
    expect([x, y]).toEqual([1, 1])
    expect(list).toHaveBeenCalledTimes(1)
    list.mockRestore()
  })

  describe('a file that fails the check shows a message', () => {
    const problem = async (body: unknown | Buffer, at?: number, sender?: string): Promise<string | undefined> => {
      const { r } = receiver()
      leave(body, at, sender)
      await r.poll()
      const list = r.pending()
      expect(list).toHaveLength(1)
      expect(list[0].lora).toBeUndefined()
      return list[0].problem
    }
    it('damaged', async () => {
      expect(await problem(Buffer.from('{not json'))).toBe('RulZ AI Trainer sent something that cannot be used: it is damaged.')
    })
    it('a byte order mark (the contract says none)', async () => {
      const body = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(JSON.stringify(request()))])
      expect(await problem(body)).toContain('it is damaged')
    })
    it('not UTF-8', async () => {
      expect(await problem(Buffer.from([0x7b, 0xff, 0xfe, 0x7d]))).toContain('it is damaged')
    })
    it('too big', async () => {
      expect(await problem(Buffer.alloc(8 * 1024 * 1024 + 1, 0x20))).toContain('it is too big')
    })
    it('breaks the rules (a bad LoRA name)', async () => {
      expect(await problem(request({ lora: '../x.safetensors' }))).toContain('breaks the rules')
    })
    it('breaks the rules (a path with a slash)', async () => {
      expect(await problem(request({ paths: ['F:/x/x.safetensors'] }))).toContain('breaks the rules')
    })
    it('a pair that is not in the table', async () => {
      expect(await problem(request({ from: 'image-preparer' }), undefined, 'image-preparer')).toContain('breaks the rules')
    })
    it('meant for another app', async () => {
      const body = request({ from: 'image-organizer', to: 'image-preparer', kind: 'folder', paths: [root], lora: undefined })
      expect(await problem(body, undefined, 'image-organizer')).toBe(
        'RulZ Image Organizer sent something that cannot be used: it was meant for another app.'
      )
    })
    it('its file is gone', async () => {
      rmSync(loraFile)
      expect(await problem(request())).toBe('RulZ AI Trainer sent the LoRA krea2/x.safetensors, but its file is not there any more.')
    })
    it('its path is a folder', async () => {
      mkdirSync(join(root, 'dir.safetensors'))
      expect(await problem(request({ paths: [join(root, 'dir.safetensors')] }))).toContain('not there any more')
    })
    it('a file that is not a request at all', async () => {
      expect(await problem(Buffer.from('[]'))).toContain('breaks the rules')
    })
    it('the file is deleted after each of them', async () => {
      const { r } = receiver()
      leave(Buffer.from('{not json'))
      leave(request({ lora: '../x.safetensors' }))
      await r.poll()
      expect(readdirSync(inbox)).toEqual([])
    })
  })

  it('a message never shows a control character of the name', async () => {
    const { r } = receiver()
    rmSync(loraFile)
    leave(request({ lora: 'a\u202eb.safetensors' })) // loraNameOk allows it (Cf); the message must not turn the text around
    await r.poll()
    expect(r.pending()[0].problem).toBe('RulZ AI Trainer sent the LoRA ab.safetensors, but its file is not there any more.')
  })

  describe('what is left in the inbox', () => {
    it('deletes a file older than 10 minutes unread, and leaves younger ones to be taken', async () => {
      const at = 1_765_780_000_000
      const clock = manual(at + STALE_MS + 1)
      const { r } = receiver(clock)
      const old = leave(request(), at)
      const fresh = leave(request({ lora: 'b.safetensors' }), at + 5)
      expect(await r.poll()).toBe(1)
      expect(existsSync(join(inbox, old))).toBe(false)
      expect(existsSync(join(inbox, fresh))).toBe(false)
      expect(r.pending().map((a) => a.lora)).toEqual(['b.safetensors'])
    })
    it('exactly 10 minutes is not too old', async () => {
      const at = 1_765_780_000_000
      const { r } = receiver(manual(at + STALE_MS))
      leave(request(), at)
      expect(await r.poll()).toBe(1)
    })
    it('leaves a .tmp file, a fresh .taken file and anything with another name alone', async () => {
      const at = 1_765_780_000_000
      writeFileSync(join(inbox, `${at}-rulz-trainer-abcdef01.json.tmp`), '{}')
      writeFileSync(join(inbox, `${at}-rulz-trainer-abcdef02.json.taken`), '{}')
      writeFileSync(join(inbox, 'notes.txt'), 'x')
      mkdirSync(join(inbox, `${at}-rulz-trainer-abcdef03.json`)) // a folder with a good name: renamed, then unreadable
      const { r } = receiver()
      await r.poll()
      expect(readdirSync(inbox).sort()).toEqual([
        `${at}-rulz-trainer-abcdef01.json.tmp`,
        `${at}-rulz-trainer-abcdef02.json.taken`,
        `${at}-rulz-trainer-abcdef03.json.taken`,
        'notes.txt'
      ])
    })
    it('deletes an old .taken leftover too', async () => {
      const at = 1_765_780_000_000
      writeFileSync(join(inbox, `${at}-rulz-trainer-abcdef02.json.taken`), '{}')
      const { r } = receiver(manual(at + STALE_MS + 1))
      await r.poll()
      expect(readdirSync(inbox)).toEqual([])
    })
    it('a missing inbox is nothing (only the launcher makes it)', async () => {
      rmSync(join(root, 'inbox'), { recursive: true })
      const { r } = receiver()
      expect(await r.poll()).toBe(0)
      expect(existsSync(join(root, 'inbox'))).toBe(false)
    })
  })

  describe('the timer', () => {
    it('looks at once, then again after 2 seconds, and stops', async () => {
      const clock = manual()
      const { r } = receiver(clock)
      leave(request())
      r.start()
      await vi.waitFor(() => expect(r.pending()).toHaveLength(1))
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      expect(clock.timers[0].ms).toBe(POLL_MS)
      expect(POLL_MS).toBe(2000)
      leave(request({ lora: 'b.safetensors' }), 1_765_780_000_001)
      clock.timers.shift()!.fn()
      await vi.waitFor(() => expect(r.pending()).toHaveLength(2))
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      r.stop()
      expect(clock.timers).toHaveLength(0)
    })
    it('a second start changes nothing', async () => {
      const clock = manual()
      const { r } = receiver(clock)
      r.start()
      r.start()
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      r.stop()
    })
    it('after stop() no timer is left and onArrived is not called', async () => {
      const clock = manual()
      const arrived = vi.fn()
      const { r } = receiver(clock, { onArrived: arrived })
      r.start()
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      r.stop()
      leave(request())
      await r.poll()
      expect(arrived).not.toHaveBeenCalled()
      expect(clock.timers).toHaveLength(0)
    })
    it('a look that fails does not stop the timer', async () => {
      const clock = manual()
      const { r } = receiver(clock)
      rmSync(join(root, 'inbox'), { recursive: true })
      r.start()
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      r.stop()
    })
  })
})

describe.runIf(WIN)('a drive that stops answering, and a quitting app', () => {
  /** Real files, except that the check of one path never answers (or answers by the test's hand). */
  function withHung(hungPath: string, clock = manual()) {
    const gate: { resolve?: (v: boolean) => void; reject?: (e: unknown) => void } = {}
    const files = {
      ...nodeFiles,
      isFile: (path: string) =>
        path === hungPath
          ? new Promise<boolean>((resolve, reject) => {
              gate.resolve = resolve
              gate.reject = reject
            })
          : nodeFiles.isFile(path)
    }
    const r = new SendReceiver({ folder: root, now: clock.now, timers: clock.api, files })
    return { r, clock, gate }
  }
  const second = (): string => {
    const f = join(root, 'y.safetensors')
    writeFileSync(f, 'not a real LoRA either')
    return f
  }

  it('the check has a limit; the arrival becomes a problem, and a later LoRA is still taken in the same look', async () => {
    const hung = join(root, 'hung.safetensors')
    writeFileSync(hung, 'x')
    const { r, clock } = withHung(hung)
    leave(request({ paths: [hung], lora: 'a/hung.safetensors' }), 1_765_780_000_001)
    leave(request({ paths: [second()], lora: 'b/y.safetensors' }), 1_765_780_000_002)
    const look = r.poll()
    await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
    expect(clock.timers[0].ms).toBe(FILE_CHECK_MS)
    expect(FILE_CHECK_MS).toBe(4000)
    clock.timers.shift()!.fn() // the 4 seconds are over
    expect(await look).toBe(2)
    expect(r.pending().map((a) => [a.lora, a.problem])).toEqual([
      [undefined, 'RulZ AI Trainer sent the LoRA a/hung.safetensors, but the drive it is on does not answer.'],
      ['b/y.safetensors', undefined]
    ])
    expect(clock.timers).toHaveLength(0) // no timer is left running
    expect(readdirSync(inbox)).toEqual([])
  })

  it('a check that answers in time leaves no timer, and one that fails after the limit rejects nothing', async () => {
    const unhandled: unknown[] = []
    const on = (e: unknown) => unhandled.push(e)
    process.on('unhandledRejection', on)
    try {
      const hung = join(root, 'hung.safetensors')
      writeFileSync(hung, 'x')
      const { r, clock, gate } = withHung(hung)
      leave(request(), 1_765_780_000_001)
      expect(await r.poll()).toBe(1)
      expect(clock.timers).toHaveLength(0)
      leave(request({ paths: [hung], lora: 'a/hung.safetensors' }), 1_765_780_000_002)
      const look = r.poll()
      await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
      clock.timers.shift()!.fn()
      await look
      gate.reject!(new Error('the drive came back, and failed'))
      gate.resolve!(true) // also a second, late answer does nothing
      await new Promise((res) => setTimeout(res, 20))
      expect(unhandled).toEqual([])
      expect(r.pending()).toHaveLength(2)
    } finally {
      process.off('unhandledRejection', on)
    }
  })

  it('stop() during a held-up check ends the wait, clears its timer and takes nothing more', async () => {
    const hung = join(root, 'hung.safetensors')
    writeFileSync(hung, 'x')
    const { r, clock } = withHung(hung)
    leave(request({ paths: [hung], lora: 'a/hung.safetensors' }), 1_765_780_000_001)
    const later = leave(request({ paths: [second()], lora: 'b/y.safetensors' }), 1_765_780_000_002)
    const look = r.poll()
    await vi.waitFor(() => expect(clock.timers).toHaveLength(1))
    r.stop()
    await look // (it does not hang)
    expect(clock.timers).toHaveLength(0)
    expect(existsSync(join(inbox, later))).toBe(true) // never taken
  })

  it('after stop() no further file is taken, also not the second of one look', async () => {
    const clock = manual()
    const files = nodeFiles
    const stopper = new SendReceiver({
      folder: root,
      now: clock.now,
      timers: clock.api,
      files: {
        ...files,
        claim: async (from, to) => {
          await files.claim(from, to)
          stopper.stop() // the app quits while the first file is being taken
        }
      }
    })
    const first = leave(request({ lora: 'a.safetensors' }), 1_765_780_000_001)
    const next = leave(request({ lora: 'b.safetensors' }), 1_765_780_000_002)
    await stopper.poll()
    expect(existsSync(join(inbox, first))).toBe(false)
    expect(existsSync(join(inbox, next))).toBe(true) // left for the next start
    expect(await stopper.poll()).toBe(0) // and a stopped receiver takes nothing at all
    expect(existsSync(join(inbox, next))).toBe(true)
  })

  it('a receiver that was never started still works through poll() (tests)', async () => {
    const { r } = receiver()
    leave(request())
    expect(await r.poll()).toBe(1)
  })
})

describe('with no folder', () => {
  it('reads nothing and sets no timer', async () => {
    const clock = manual()
    const { r } = receiver(clock, { folder: null })
    r.start()
    expect(await r.poll()).toBe(0)
    expect(clock.timers).toHaveLength(0)
    expect(r.pending()).toEqual([])
  })
})

describe('the window calls', () => {
  const make = () => {
    const receiver = { pending: vi.fn(() => []), done: vi.fn() }
    const freshLoras = vi.fn(async () => [])
    return { receiver, freshLoras, h: createSendHandlers({ receiver, freshLoras }) }
  }
  it('has exactly these three, all in the sendTo group', () => {
    expect(Object.keys(make().h).sort()).toEqual(['sendTo.done', 'sendTo.loras', 'sendTo.pending'])
  })
  it('done and loras check what the window sends', async () => {
    const { h, receiver, freshLoras } = make()
    h['sendTo.done']('1765780000000-rulz-trainer-abcdef01')
    expect(receiver.done).toHaveBeenCalledWith('1765780000000-rulz-trainer-abcdef01')
    expect(() => h['sendTo.done'](5)).toThrow()
    expect(() => h['sendTo.done']('')).toThrow()
    await h['sendTo.loras']()
    expect(freshLoras).toHaveBeenLastCalledWith(undefined)
    await h['sendTo.loras']('launcher:5060')
    expect(freshLoras).toHaveBeenLastCalledWith('launcher:5060')
    expect(() => h['sendTo.loras']('http://evil')).toThrow()
    expect(() => h['sendTo.loras'](5)).toThrow()
  })
})

describe('the phone cannot reach it', () => {
  it('none of the window calls or events is open to a phone', () => {
    for (const name of ['sendTo.pending', 'sendTo.done', 'sendTo.loras']) expect(PHONE_INVOKE.has(name)).toBe(false)
    expect(PHONE_EVENTS.has('sendTo')).toBe(false)
  })
  it('the handlers the phone host is given do not hold them (createHandlers is the only set it is handed)', () => {
    const h = createHandlers({} as unknown as IpcDeps)
    expect(Object.keys(h).filter((k) => k.startsWith('sendTo.'))).toEqual([])
  })
  it('the main process hands them to registerIpc only', () => {
    const index = readFileSync(resolve(__dirname, '../src/main/index.ts'), 'utf8')
    const uses = index.split(/\r?\n/).filter((l) => l.includes('sendHandlers'))
    expect(uses).toHaveLength(2) // the declaration, and the spread into registerIpc
    expect(uses.some((l) => l.includes('registerIpc'))).toBe(true)
    expect(index).not.toMatch(/createStudioPhoneHost\(\{[^}]*sendHandlers/s)
  })
})

describe('what the installer ships', () => {
  it('rulz-receive.json says LoRA, as the launcher reads it', () => {
    const data = JSON.parse(readFileSync(resolve(__dirname, '../build/rulz-receive.json'), 'utf8')) as { version: number; kinds: string[] }
    expect(data).toEqual({ version: 1, kinds: ['lora'] })
  })
  it('electron-builder copies it to resources\\rulz-receive.json (extraResources are never inside the asar)', () => {
    const yml = readFileSync(resolve(__dirname, '../electron-builder.yml'), 'utf8').replace(/\r\n/g, '\n')
    expect(yml).toMatch(/extraResources:\n(?:.*\n)*?\s+- from: build\/rulz-receive\.json\n\s+to: rulz-receive\.json\n/)
    // the `files` list is what goes into the asar: the build folder is not in it
    const files = /\nfiles:\n((?:\s+- .*\n)+)/.exec(yml)?.[1] ?? ''
    expect(files).not.toMatch(/build|rulz-receive/)
  })
})
