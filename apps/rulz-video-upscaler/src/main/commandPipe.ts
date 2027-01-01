// The way in for the command line: a named pipe that only who can read command-line.json gets through (docs/commands.md). The name and
// the key are made anew at every start, and neither ever stands in a message or in a log.
import { createHash, randomBytes, timingSafeEqual } from 'node:crypto'
import { chmodSync, mkdirSync, readdirSync, rmSync } from 'node:fs'
import { createServer, type Server, type Socket } from 'node:net'
import { join } from 'node:path'
import type { Answer } from '@shared/types'
import { codeOf } from './errors'
import { isRecord, writeAtomic } from './files'

export const PIPE_FILE = 'command-line.json'
const NAME = 'rulz-upscaler-'
/** Bytes of one line. */
export const MAX_LINE = 1024 * 1024
/** Somebody who was refused and does not hang up. */
const HANG_UP_MS = 1000
const LF = 0x0a

export interface PipeDeps {
  /** The app's data folder. */
  dataDir: string
  run: (given: { cmd: unknown; args: unknown; only?: unknown }) => Promise<Answer<unknown>>
}

const hash = (text: string): Buffer => createHash('sha256').update(text).digest()

export class CommandPipe {
  private readonly key = randomBytes(32).toString('hex')
  private readonly right = hash(this.key)
  private readonly name = `${NAME}${randomBytes(16).toString('hex')}`
  private readonly file: string
  private server: Server | null = null
  private readonly lines = new Set<Line>()
  private open = false
  private closed = false
  private written = false

  constructor(private readonly d: PipeDeps) {
    this.file = join(d.dataDir, PIPE_FILE)
  }

  /** Opens the pipe, then says in the file where it is. */
  async start(): Promise<void> {
    const windows = process.platform === 'win32'
    const pipe = windows ? `\\\\.\\pipe\\${this.name}` : join(this.d.dataDir, this.name)
    mkdirSync(this.d.dataDir, { recursive: true })
    if (!windows) {
      // A crash leaves its socket behind. Only one copy of the app runs, so each that is there is an old one.
      for (const old of readdirSync(this.d.dataDir).filter((n) => n.startsWith(NAME))) rmSync(join(this.d.dataDir, old), { force: true })
    }
    // Who closes only the own half still gets the answers.
    const server = createServer({ allowHalfOpen: true }, (socket) => this.take(socket))
    this.server = server
    await new Promise<void>((done, failed) => {
      server.once('error', failed)
      server.listen(pipe, done)
    })
    server.on('error', (e) => console.error(`RulZ Video Upscaler: the command line has a problem: ${codeOf(e)}`))
    if (!windows) chmodSync(pipe, 0o600)
    this.open = true
    if (this.closed) return void server.close()
    this.written = true
    await writeAtomic(this.file, `${JSON.stringify({ version: 1, pipe, key: this.key, pid: process.pid })}\n`, 0o600)
    // The app was closed while the file was being written.
    if (this.closed) this.removeFile()
  }

  /** Nobody new gets in. Who still waits for an answer gets it, then the line is closed. Everything that has to be done is done when
   *  this returns. */
  close(): void {
    if (this.closed) return
    this.closed = true
    this.removeFile()
    // `start` closes one that is still being opened.
    if (this.open) this.server?.close()
    for (const line of this.lines) line.finish()
  }

  private removeFile(): void {
    if (!this.written) return
    try {
      rmSync(this.file, { force: true })
    } catch {
      /* The name and the key in it lead nowhere any more. */
    }
  }

  private take(socket: Socket): void {
    const line = new Line(socket, (key) => timingSafeEqual(hash(key), this.right), this.d.run)
    this.lines.add(line)
    socket.once('close', () => this.lines.delete(line))
    if (this.closed) line.finish()
  }
}

/** One program that is connected. */
class Line {
  private chunks: Buffer[] = []
  private size = 0
  private running = 0
  /** Nothing more is read, and the line is closed when the last answer is out. */
  private ending = false
  private readonly decoder = new TextDecoder('utf-8', { fatal: true })

  constructor(
    private readonly socket: Socket,
    private readonly fits: (key: string) => boolean,
    private readonly run: PipeDeps['run']
  ) {
    socket.on('data', (chunk) => this.push(chunk as Buffer))
    socket.on('end', () => this.finish())
    // Somebody left in the middle. What was asked goes on.
    socket.on('error', () => socket.destroy())
  }

  finish(): void {
    this.ending = true
    this.chunks = []
    if (this.running === 0) this.hangUp()
  }

  private push(chunk: Buffer): void {
    for (let at = 0; !this.ending && at < chunk.length; ) {
      const end = chunk.indexOf(LF, at)
      const part = chunk.subarray(at, end < 0 ? chunk.length : end)
      this.size += part.length
      if (this.size > MAX_LINE) return this.cut()
      this.chunks.push(part)
      if (end < 0) return
      at = end + 1
      const whole = Buffer.concat(this.chunks)
      this.chunks = []
      this.size = 0
      this.ask(whole)
    }
  }

  private ask(data: Buffer): void {
    let given: unknown
    try {
      given = JSON.parse(this.decoder.decode(data))
    } catch {
      return this.cut()
    }
    if (!isRecord(given)) return this.cut()
    const id = Number.isSafeInteger(given.id) ? (given.id as number) : null
    if (typeof given.key !== 'string' || !this.fits(given.key)) {
      this.ending = true
      this.say(id, { ok: false, message: 'The key is wrong. Start the command once more.' })
      return this.hangUp()
    }
    if (id === null) return this.cut()
    this.running++
    void this.run({ cmd: given.cmd, args: given.args, ...(given.only === undefined ? {} : { only: given.only }) })
      .catch((): Answer<unknown> => ({ ok: false, message: 'Something unexpected went wrong.' }))
      .then((a) => {
        this.running--
        this.say(id, a)
        if (this.ending && this.running === 0) this.hangUp()
      })
  }

  private say(id: number | null, a: Answer<unknown>): void {
    if (!this.socket.writable) return
    let text = JSON.stringify({ id, ...a })
    if (Buffer.byteLength(text) >= MAX_LINE) text = JSON.stringify({ id, ok: false, message: 'It was done, but the answer is too long to be sent.' })
    this.socket.write(`${text}\n`)
  }

  private hangUp(): void {
    if (this.socket.destroyed) return
    // What the other side still sends is read and thrown away, so that it gets the last answer whole.
    this.socket.end(() => setTimeout(() => this.socket.destroy(), HANG_UP_MS).unref())
  }

  private cut(): void {
    this.ending = true
    this.chunks = []
    this.socket.destroy()
  }
}
