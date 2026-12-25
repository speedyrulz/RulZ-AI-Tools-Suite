import { createHash } from 'node:crypto'
import { connect, createServer, type Server, type Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

// One runner at a time: the named pipe belongs to one process only, and Windows frees it when that process ends in any
// way. Whoever connects gets one line that says which runner it is. Used by the runner and by the launcher.

export interface RunnerInfo {
  pid: number
  version: string
  folder: string
  /** The apps its workflow uses. */
  apps: string[]
  /** It only ends rented machines now, so whatever else is asked of it still has to be allowed. */
  endsOnly?: true
}

export function pipeName(userData: string): string {
  const hash = createHash('sha256').update(resolve(userData).toLowerCase()).digest('hex').slice(0, 24)
  return process.platform === 'win32' ? `\\\\.\\pipe\\rulz-flow-${hash}` : join(tmpdir(), `rulz-flow-${hash}.sock`)
}

export interface Lock {
  /** Gives the pipe back. */
  release(): Promise<void>
}

/** Takes the pipe; null when another runner holds it. */
function tryLock(pipe: string, info: RunnerInfo): Promise<Lock | null> {
  return new Promise((done, fail) => {
    const open = new Set<Socket>()
    const server: Server = createServer((socket) => {
      open.add(socket)
      socket.on('error', () => undefined)
      socket.on('close', () => open.delete(socket))
      // (whoever connects and never reads is let go)
      socket.setTimeout(2000, () => socket.destroy())
      socket.resume()
      socket.end(`${JSON.stringify(info)}\n`)
    })
    server.once('error', (e: NodeJS.ErrnoException) => (e.code === 'EADDRINUSE' || e.code === 'EACCES' ? done(null) : fail(e)))
    server.listen(pipe, () => {
      server.on('error', () => undefined)
      done({
        release: () =>
          new Promise((closed) => {
            server.close(() => closed())
            for (const s of open) s.destroy()
          })
      })
    })
  })
}

/** Takes the pipe, trying for `waitMs`; null when another runner holds it all that time. */
export async function takeLock(pipe: string, info: RunnerInfo, waitMs: number): Promise<Lock | null> {
  const until = Date.now() + waitMs
  for (;;) {
    const lock = await tryLock(pipe, info)
    if (lock || Date.now() >= until) return lock
    await new Promise((r) => setTimeout(r, 100))
  }
}

/** Which runner is alive: null for none, `unknown` when one holds the pipe and does not say which. */
export function askRunner(pipe: string, waitMs = 1000): Promise<RunnerInfo | 'unknown' | null> {
  return new Promise((done) => {
    let said = ''
    const socket = connect(pipe)
    const finish = (answer: RunnerInfo | 'unknown' | null): void => {
      clearTimeout(timer)
      socket.destroy()
      done(answer)
    }
    const read = (): RunnerInfo | 'unknown' => {
      try {
        const x = JSON.parse(said) as RunnerInfo
        const ok = typeof x.folder === 'string' && Array.isArray(x.apps) && typeof x.pid === 'number'
        return ok ? x : 'unknown'
      } catch {
        return 'unknown'
      }
    }
    const timer = setTimeout(() => finish('unknown'), waitMs)
    socket.setEncoding('utf8')
    socket.on('data', (d: string) => {
      said += d
      if (said.includes('\n')) finish(read())
    })
    socket.on('end', () => finish(read()))
    // Not there, or nobody listens: no runner. Any other error is no proof of that.
    socket.on('error', (e: NodeJS.ErrnoException) => finish(e.code === 'ENOENT' || e.code === 'ECONNREFUSED' ? null : 'unknown'))
  })
}
