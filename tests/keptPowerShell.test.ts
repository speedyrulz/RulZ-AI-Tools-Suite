import { spawn, type ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { copyFile, mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { asciiJson, KeptPowerShell, type KeptOptions } from '../src/main/keptPowerShell'
import { keepListing, listProcessesIn, powershell } from '../src/main/process'

/** A stand-in for the PowerShell: it gets each question and says what the test wants. */
class Fake extends EventEmitter {
  stdin = new PassThrough()
  stdout = new PassThrough()
  killed = false
  ended = false
  constructor(answer: (q: { id: string; n?: number }, say: (text: string) => void, self: Fake) => void) {
    super()
    this.stdin.setEncoding('utf8')
    this.stdin.on('data', (t: string) => {
      for (const l of t.split('\n').filter(Boolean)) answer(JSON.parse(l), (text) => this.stdout.write(text), this)
    })
    this.stdin.on('end', () => {
      this.ended = true
      this.emit('exit', 0)
    })
  }
  unref(): void {}
  kill(): boolean {
    this.killed = true
    this.emit('exit', null)
    return true
  }
}

describe('KeptPowerShell', () => {
  let made: Fake[]
  let clock: number
  let answer: ConstructorParameters<typeof Fake>[0]
  const good: typeof answer = (q, say) => say(`<<rulz ${q.id}\r\n{"n":${q.n}}\r\nrulz ${q.id} ok>>\r\n`)
  const kept = (over: Partial<KeptOptions> = {}): KeptPowerShell =>
    new KeptPowerShell({
      body: '', variable: 'X', now: () => clock,
      start: () => {
        const f = new Fake((...a) => answer(...a))
        made.push(f)
        return f as unknown as ChildProcess
      },
      ...over
    })
  beforeEach(() => {
    made = []
    clock = 0
    answer = good
  })
  afterEach(() => void vi.useRealTimers())

  it('starts nothing until it is wanted and asked, then answers all questions with one', async () => {
    const k = kept()
    expect(await k.ask({ n: 1 })).toBe('unusable')
    k.keep(true)
    expect(made.length).toBe(0)
    expect(await k.ask({ n: 1 })).toEqual({ text: '{"n":1}' })
    expect(await k.ask({ n: 2 })).toEqual({ text: '{"n":2}' })
    expect(made.length).toBe(1)
  })

  it('puts an answer together from pieces, and an empty one is an answer', async () => {
    const k = kept()
    k.keep(true)
    answer = (q, say) => {
      const text = `\ufeff<<rulz ${q.id}\r\n{"a":"rulz ${q.id} ok>> is in a path"}\r\nrulz ${q.id} ok>>\r\n`
      ;[...text].forEach((c) => say(c))
    }
    expect(await k.ask({})).toEqual({ text: '{"a":"rulz 1 ok>> is in a path"}' })
    answer = (q, say) => say(`<<rulz ${q.id}\r\nrulz ${q.id} ok>>\r\n`)
    expect(await k.ask({})).toEqual({ text: '' })
  })

  it('a failed answer is unusable, never an empty one, and the next question is asked again', async () => {
    const k = kept()
    k.keep(true)
    answer = (q, say) => say(`rulz ${q.id} failed>>\r\n`)
    expect(await k.ask({})).toBe('unusable')
    answer = good
    expect(await k.ask({ n: 3 })).toEqual({ text: '{"n":3}' })
    expect(made.length).toBe(1)
  })

  it('sees a failed first answer at once, also behind a byte order mark', async () => {
    const k = kept()
    k.keep(true)
    answer = (q, say) => say(`\ufeffrulz ${q.id} failed>>\r\n`)
    expect(await k.ask({})).toBe('unusable')
    expect(made[0].killed).toBe(false)
  })

  it('one that ends during a question is replaced at the next', async () => {
    const k = kept()
    k.keep(true)
    answer = (_q, _say, self) => void self.emit('exit', 1)
    expect(await k.ask({})).toBe('unusable')
    answer = good
    expect(await k.ask({ n: 4 })).toEqual({ text: '{"n":4}' })
    expect(made.length).toBe(2)
  })

  it('one that hangs is ended, and its late answer goes to nobody', async () => {
    const k = kept({ timeoutMs: 30 })
    k.keep(true)
    let late = (): void => undefined
    answer = (q, say) => (late = () => good(q, say, made[0]))
    expect(await k.ask({ n: 5 })).toBe('unusable')
    expect(made[0].killed).toBe(true)
    late()
    answer = good
    expect(await k.ask({ n: 6 })).toEqual({ text: '{"n":6}' })
  })

  it('a second question meanwhile is refused, not mixed in', async () => {
    const k = kept()
    k.keep(true)
    answer = (q, say, self) => void setTimeout(() => good(q, say, self), 10)
    const first = k.ask({ n: 7 })
    expect(await k.ask({ n: 8 })).toBe('unusable')
    expect(await first).toEqual({ text: '{"n":7}' })
  })

  it('rests after three failures in a row, then is tried again', async () => {
    const k = kept({ restMs: 1000 })
    k.keep(true)
    answer = (_q, _say, self) => void self.emit('exit', 1)
    for (let i = 0; i < 5; i++) expect(await k.ask({})).toBe('unusable')
    expect(made.length).toBe(3)
    answer = good
    clock = 1000
    expect(await k.ask({ n: 9 })).toEqual({ text: '{"n":9}' })
  })

  it('a program that cannot be started is a failure like any other', async () => {
    const k = kept({
      start: () => {
        throw new Error('no PowerShell')
      }
    })
    k.keep(true)
    expect(await k.ask({})).toBe('unusable')
  })

  it('makes room for a new one after so many answers', async () => {
    const k = kept({ maxAnswers: 2 })
    k.keep(true)
    for (let n = 0; n < 5; n++) expect(await k.ask({ n })).toEqual({ text: `{"n":${n}}` })
    await new Promise((r) => setTimeout(r, 5))
    expect(made.map((f) => f.ended)).toEqual([true, true, false])
  })

  it('ends a while after it is not wanted any more, but not when it is wanted again before that', async () => {
    const k = kept({ lingerMs: 40 })
    k.keep(true)
    await k.ask({ n: 1 })
    k.keep(false)
    expect(await k.ask({ n: 2 })).toBe('unusable')
    k.keep(true)
    await new Promise((r) => setTimeout(r, 80))
    expect(made[0].ended).toBe(false)
    k.keep(false)
    await vi.waitFor(() => expect(made[0].ended).toBe(true))
    expect(made.length).toBe(1)
  })

  it('writes questions in plain ASCII', () => {
    const v = { dirs: ['C:\\Jösé ’x’ 日本\n'] }
    expect(asciiJson(v)).toMatch(/^[\x20-\x7e]*$/)
    expect(JSON.parse(asciiJson(v))).toEqual(v)
  })
})

describe.runIf(process.platform === 'win32')('the kept listing on this PC', () => {
  const PS = "(Get-CimInstance Win32_Process -Filter \"Name='powershell.exe' AND ParentProcessId=" + process.pid + "\").ProcessId -join ','"
  /** The PowerShells this test process has running, without the one that looks. */
  const open = async (): Promise<number> => ((await powershell(PS)) ?? '').split(',').filter(Boolean).length - 1
  let dir = ''
  afterEach(async () => {
    keepListing(false)
    if (dir) await rm(dir, { recursive: true, force: true })
  })

  it('gives the same programs as a PowerShell of its own, in folders with any letters, with one PowerShell', async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-kept-'))
    const folder = join(dir, "Jösé it’s 日本 'x")
    await mkdir(folder)
    await copyFile(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), join(folder, 'rulzping.exe'))
    const run = (): ChildProcess => spawn(join(folder, 'rulzping.exe'), ['-n', '60', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    const kids = [run(), run()]
    try {
      await new Promise((r) => setTimeout(r, 500))
      const sorted = (l: Awaited<ReturnType<typeof listProcessesIn>>): unknown => l?.sort((a, b) => a.pid - b.pid)
      const own = sorted(await listProcessesIn([folder]))
      expect(own).toHaveLength(2)
      expect(await open()).toBe(0)
      keepListing(true)
      expect(sorted(await listProcessesIn([folder]))).toEqual(own)
      expect(await open()).toBe(1)
      // Nothing there, then the programs again: an empty answer is a list, and answers do not mix.
      expect(await listProcessesIn([join(dir, 'nothing')])).toEqual([])
      expect(sorted(await listProcessesIn([folder]))).toEqual(own)
      expect(await open()).toBe(1)
      kids[0].kill()
      await new Promise((r) => kids[0].once('exit', r))
      expect((await listProcessesIn([folder]))?.map((p) => p.pid)).toEqual([kids[1].pid])
    } finally {
      for (const c of kids) c.kill()
      await Promise.all(kids.map((c) => (c.exitCode === null && c.signalCode === null ? new Promise((r) => c.once('exit', r)) : null)))
    }
  }, 90_000)
})
