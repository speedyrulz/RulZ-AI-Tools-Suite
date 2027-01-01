// Talks to the running app over its pipe, and starts the app when none runs. docs/commands.md describes the lines.
import { readFile } from 'node:fs/promises'
import { connect } from 'node:net'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { WHYS, type CommandArgs, type CommandName, type Only } from '@shared/commands'
import type { Answer } from '@shared/types'
import { Interrupted, Lost, NotRunning, Refused, Unreachable } from './errors'

const START_MS = 60_000
const LOOK_MS = 250

/** Nobody listens at the pipe: the app does not run, or it ended without deleting its file. */
class NobodyThere extends Error {}

interface Door {
  pipe: string
  key: string
}

async function findDoor(dataDir: string): Promise<Door | null> {
  let read: unknown
  try {
    read = JSON.parse(await readFile(join(dataDir, 'command-line.json'), 'utf8'))
  } catch {
    return null
  }
  const { version, pipe, key } = (read ?? {}) as Record<string, unknown>
  if (typeof pipe !== 'string' || typeof key !== 'string') return null
  if (version !== 1) throw new Unreachable('The app that runs has another version than this program. Close it and try again.')
  return { pipe, key }
}

interface Ask {
  cmd: CommandName
  args: CommandArgs
  only?: Only
}

/** Sends one command and waits for its answer, however long that takes. */
function send(door: Door, { cmd, args, only }: Ask, signal: AbortSignal): Promise<Answer<unknown>> {
  return new Promise((done, fail) => {
    if (signal.aborted) return fail(new Interrupted())
    const socket = connect(door.pipe)
    let sent = false
    let got = ''
    const end = (finish: () => void): void => {
      signal.removeEventListener('abort', stop)
      socket.destroy()
      finish()
    }
    const stop = (): void => end(() => fail(new Interrupted()))
    const lost = (): void => end(() => fail(new Lost()))
    signal.addEventListener('abort', stop)
    socket.setEncoding('utf8')
    socket.on('connect', () => {
      sent = true
      socket.write(`${JSON.stringify({ id: 1, key: door.key, cmd, args, only })}\n`)
    })
    socket.on('data', (text: string) => {
      got += text
      const at = text.includes('\n') ? got.indexOf('\n') : -1
      if (at < 0) return
      let answer: unknown
      try {
        answer = JSON.parse(got.slice(0, at))
      } catch {
        answer = null
      }
      const { ok, value, message, why } = (answer ?? {}) as Record<string, unknown>
      if (ok === true) end(() => done({ ok, value }))
      else if (ok === false && typeof message === 'string') end(() => done({ ok, message, why: WHYS.find((w) => w === why) }))
      else end(() => fail(new Unreachable('The app answered something this program does not understand.')))
    })
    socket.on('error', (e: NodeJS.ErrnoException) => {
      if (sent) return lost()
      if (e.code === 'EPERM' || e.code === 'EACCES') return end(() => fail(new Unreachable('Windows does not let this program talk to the app. Both must run as the same user, and both with or without administrator rights.')))
      end(() => fail(new NobodyThere()))
    })
    socket.on('close', () => (sent ? lost() : end(() => fail(new NobodyThere()))))
  })
}

export interface ClientDeps {
  dataDir: string
  /** Starts the app. Throws a sentence when it cannot. */
  start: () => Promise<void>
  /** Says something to the person. */
  note: (text: string) => void
  signal: AbortSignal
  startMs?: number
}

export class Client {
  constructor(private readonly d: ClientDeps) {}

  /** The value the app answered. What it refuses is thrown. `start`: whether the app is started when it does not run. `only`: what has to hold
   *  for the command to be carried out. */
  async ask<T>(cmd: CommandName, args: CommandArgs = {}, start = false, only?: Only): Promise<T> {
    const ask = { cmd, args, only }
    let answer = await this.tryOnce(ask)
    if (!answer) {
      if (!start) throw new NotRunning()
      answer = await this.startAndTry(ask)
    }
    if (!answer.ok) throw new Refused(answer.message, answer.why)
    return answer.value as T
  }

  private async tryOnce(ask: Ask): Promise<Answer<unknown> | null> {
    const door = await findDoor(this.d.dataDir)
    if (!door) return null
    try {
      return await send(door, ask, this.d.signal)
    } catch (e) {
      if (e instanceof NobodyThere) return null
      throw e
    }
  }

  private async startAndTry(ask: Ask): Promise<Answer<unknown>> {
    this.d.note('Starting RulZ Video Upscaler...')
    await this.d.start()
    const end = Date.now() + (this.d.startMs ?? START_MS)
    while (Date.now() < end) {
      const answer = await this.tryOnce(ask)
      if (answer) return answer
      await sleep(LOOK_MS, undefined, { signal: this.d.signal }).catch(() => {
        throw new Interrupted()
      })
    }
    throw new Unreachable('The app was started but did not answer within a minute. Look at its window. If it was open all the time, close it and try again.')
  }
}
