import { EventEmitter } from 'node:events'
import { createServer, type Server } from 'node:net'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { requestName } from '@shared/flow/run'
import type { EngineDeps } from '../../src/runner/engine'
import { realDisk } from '../../src/runner/files'
import * as lock from '../../src/runner/lock'
import { EXIT, logLastError, readArgs, serve } from '../../src/runner/service'
import { only } from './world'

/** Called right before the pipe is given back. */
let beforeRelease: (() => void) | null = null
let noPipe = false
vi.mock('../../src/runner/lock', async (original) => {
  const real = await original<typeof lock>()
  return {
    ...real,
    takeLock: async (...a: Parameters<typeof real.takeLock>) => {
      if (noPipe) throw new Error('no pipes today')
      const l = await real.takeLock(...a)
      return l && { release: () => (beforeRelease?.(), l.release()) }
    }
  }
})

let dir: string
let folder: string
let seq = 0
const servers: Server[] = []
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-flow-service-'))
  folder = join(dir, 'run')
  mkdirSync(join(folder, 'requests'), { recursive: true })
  writeFileSync(join(folder, 'workflow.json'), JSON.stringify(only('1-collect')))
  beforeRelease = null
  noPipe = false
})
afterEach(async () => {
  await Promise.all(servers.splice(0).map((s) => new Promise((r) => s.close(r))))
  rmSync(dir, { recursive: true, force: true })
})

const ask = (request: string): void => writeFileSync(join(folder, 'requests', requestName(Date.now(), (++seq).toString(16).padStart(8, '0'))), JSON.stringify({ request }))
const status = (): unknown => (existsSync(join(folder, 'state.json')) ? (JSON.parse(readFileSync(join(folder, 'state.json'), 'utf8')) as { status: string }).status : null)
/** No app is installed, so nothing is ever started. */
const deps: EngineDeps = {
  now: Date.now, sleep: (ms) => new Promise((r) => setTimeout(r, Math.min(ms, 5))), disk: realDisk, app: () => 'Install App crawler first.',
  start: () => { throw new Error('nothing may be started') },
  list: () => Promise.resolve([]), act: () => Promise.resolve([]), cards: () => Promise.resolve([]), freeDisk: () => Promise.resolve(null),
  hash: () => Promise.resolve(''), log: () => undefined
}
const run = (lockMs = 0): Promise<number> => serve({ userData: dir, folder, version: '1', lockMs, deps, log: () => undefined })

describe('the runner from its start to its end', () => {
  it('works on what was asked, and gives the pipe back', async () => {
    ask('start')
    let alive: unknown
    beforeRelease = () => void (alive = lock.askRunner(lock.pipeName(dir)))
    expect(await run()).toBe(EXIT.ok)
    expect(await alive).not.toBeNull()
    expect(status()).toBe('failed')
    expect(await lock.askRunner(lock.pipeName(dir))).toBeNull()
  })

  it('a request written just before the pipe is given back is not lost', async () => {
    ask('start')
    beforeRelease = () => {
      beforeRelease = null
      ask('close')
    }
    expect(await run()).toBe(EXIT.ok)
    expect(status()).toBe('closed')
    expect(readdirSync(join(folder, 'requests'))).toEqual([])
  })

  it('touches nothing while another runner is alive', async () => {
    const other = await lock.takeLock(lock.pipeName(dir), { pid: 1, version: '1', folder: 'D:\\other', apps: ['a'] }, 0)
    expect(await lock.askRunner(lock.pipeName(dir))).toEqual({ pid: 1, version: '1', folder: 'D:\\other', apps: ['a'] })
    ask('start')
    expect(await run(250)).toBe(EXIT.otherRunner)
    expect(status()).toBeNull()
    expect(readdirSync(join(folder, 'requests'))).toHaveLength(1)
    // one that ends in time is waited for
    const waiting = run(5000)
    setTimeout(() => void other!.release(), 100)
    expect(await waiting).toBe(EXIT.ok)
    expect(status()).toBe('failed')
  })

  it('never writes over a state that is damaged or from a newer version', async () => {
    for (const text of ['{"version":1', JSON.stringify({ version: 2, status: 'working' })]) {
      writeFileSync(join(folder, 'state.json'), text)
      ask('close')
      expect(await run()).toBe(EXIT.unreadable)
      expect(readFileSync(join(folder, 'state.json'), 'utf8')).toBe(text)
    }
    rmSync(join(folder, 'workflow.json'))
    expect(await run()).toBe(EXIT.unreadable)
  })

  it('never ends without a word in its log', async () => {
    noPipe = true
    ask('start')
    expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps })).toBe(EXIT.error)
    expect(readFileSync(join(folder, 'runner.log'), 'utf8')).toMatch(/Ended by an error: Error: no pipes today/)
    const from = new EventEmitter()
    const said: unknown[] = []
    logLastError(from, (line) => said.push(line), (code) => said.push(code))
    from.emit('uncaughtException', new Error('one'))
    from.emit('unhandledRejection', 'two')
    expect(said).toEqual([expect.stringMatching(/Error: one/), EXIT.error, 'Ended by an error (unhandledRejection): two', EXIT.error])
  })

  it('takes only whole paths', () => {
    expect(readArgs(['--data', dir, '--folder', folder])).toEqual({ userData: dir, folder })
    for (const argv of [[], ['--data', dir], ['--data', 'x', '--folder', folder], ['--folder', folder, '--data']]) expect(readArgs(argv)).toBeNull()
  })
})

describe('the pipe', () => {
  const listen = (onConnect: Parameters<typeof createServer>[1]): Promise<string> => {
    const pipe = lock.pipeName(dir)
    const s = createServer(onConnect as () => void)
    servers.push(s)
    return new Promise((done) => s.listen(pipe, () => done(pipe)))
  }

  it('is the same for each way to write the folder, and another for another folder', () => {
    expect(lock.pipeName(dir.toUpperCase())).toBe(lock.pipeName(`${dir}\\`))
    expect(lock.pipeName(dir)).not.toBe(lock.pipeName(folder))
  })

  it('one that is held but says nothing, or rubbish, is alive all the same', async () => {
    const pipe = await listen((s) => void s.on('error', () => undefined))
    expect(await lock.askRunner(pipe, 100)).toBe('unknown')
    await new Promise((r) => servers.pop()!.close(r) && setTimeout(r, 50))
    await listen((s) => void s.on('error', () => undefined).end('hello\n'))
    expect(await lock.askRunner(pipe, 500)).toBe('unknown')
  })
})
