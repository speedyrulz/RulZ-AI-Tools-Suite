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
import { only, rented } from './world'

/** Called right before the pipe is given back. */
let beforeRelease: (() => void) | null = null
let noPipe = false
/** What each runner says of itself to whoever asks the pipe. */
let infos: lock.RunnerInfo[] = []
vi.mock('../../src/runner/lock', async (original) => {
  const real = await original<typeof lock>()
  return {
    ...real,
    takeLock: async (...a: Parameters<typeof real.takeLock>) => {
      if (noPipe) throw new Error('no pipes today')
      infos.push(a[1])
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
  infos = []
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

  it('a runner that only ends machines leaves what the user asks to the turn after it', async () => {
    // (what is asked while it works)
    beforeRelease = () => {
      beforeRelease = null
      ask('start')
    }
    expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps, endsOnly: true, log: () => undefined })).toBe(EXIT.ok)
    expect(status()).toBe('failed')
    expect(readdirSync(join(folder, 'requests'))).toEqual([])
    // with nothing asked and nothing to end it does nothing at all
    const before = readFileSync(join(folder, 'state.json'), 'utf8')
    expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps, endsOnly: true, log: () => undefined })).toBe(EXIT.ok)
    expect(readFileSync(join(folder, 'state.json'), 'utf8')).toBe(before)
  })

  it('a request from before a runner that only ends machines is reported, and never carried out by it', async () => {
    ask('start')
    expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps, endsOnly: true, log: () => undefined })).toBe(EXIT.ok)
    expect(status()).toBeNull()
    expect(readdirSync(join(folder, 'requests'))).toEqual([])
    expect(readFileSync(join(folder, 'events.jsonl'), 'utf8')).toMatch(/An older request \(start\) was still waiting\. It was not carried out/)
    // one that the user makes meanwhile is, and only that one
    ask('close')
    beforeRelease = () => {
      beforeRelease = null
      ask('start')
    }
    await serve({ userData: dir, folder, version: '1', lockMs: 0, deps, endsOnly: true, log: () => undefined })
    expect(status()).toBe('closed')
  })

  it('says to whoever asks that it only ends machines', async () => {
    // and no longer once it goes on with what was asked meanwhile
    beforeRelease = () => {
      beforeRelease = null
      ask('start')
    }
    await serve({ userData: dir, folder, version: '1', lockMs: 0, deps, endsOnly: true, log: () => undefined })
    expect(infos.map((i) => i.endsOnly)).toEqual([true, undefined])
  })

  it('ends the machines of a workflow whose state is damaged, and never writes over it', async () => {
    const w = rented('delete') as { steps: object[] }
    writeFileSync(join(folder, 'workflow.json'), JSON.stringify(w))
    const out = join(folder, 'steps', '7-train')
    mkdirSync(out, { recursive: true })
    const rental = {
      key: 'rulz-flow-9f3a51c27be04d18', label: 'rulz-trainer-1a2b3c4d', state: 'running', instance: 5, gpu: 'RTX 4090', pricePerHour: 0.7, diskPerDay: 0.5,
      mostTraffic: 0.5, startedAt: 1_797_780_000_000, timerEndsAt: 1_797_796_200_000
    }
    writeFileSync(join(out, 'job.json'), JSON.stringify({ contract: 1, key: rental.key, state: 'started', programs: [], rentals: [rental] }))
    const asked: string[][] = []
    const vast = { approval: () => undefined, list: () => Promise.resolve({ ok: [] }), gone: () => Promise.resolve(null), seen: () => false }
    const can: EngineDeps = {
      ...deps, rent: vast,
      app: () => ({ name: 'Trainer', dir, program: 'x', args: [], kinds: ['train', 'rental-end'], version: null }),
      start: (spec) => {
        asked.push(spec.args)
        const end = spec.args[spec.args.indexOf('--out') + 1]
        writeFileSync(join(end, 'job.json'), JSON.stringify({ contract: 1, key: 'rulz-flow-0000000000000001', state: 'ended', programs: [], rentals: [{ ...rental, state: 'deleted' }] }))
        writeFileSync(join(end, 'result.json'), JSON.stringify({ contract: 1, kind: 'rental-end', version: '1', items: [], summary: { rentals: [{ key: rental.key, state: 'deleted', missing: [] }] } }))
        return { pid: 1, startedAt: 1, startedBy: 1, ended: Promise.resolve({ code: 0, last: { event: 'done' }, endedAt: 1 }), letGo: () => undefined, kill: () => undefined }
      }
    }
    for (const text of ['{"version":1', JSON.stringify({ version: 2, status: 'working' })]) {
      writeFileSync(join(folder, 'state.json'), text)
      expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps: can, endsOnly: true, log: () => undefined })).toBe(EXIT.unreadable)
      expect(readFileSync(join(folder, 'state.json'), 'utf8')).toBe(text)
    }
    // once: after that the files say that it is gone
    expect(asked.map((a) => a.slice(0, 3))).toEqual([['run', '--kind', 'rental-end']])
    // without any state.json it is no new workflow: the machine is ended, whatever is asked, and nothing is written
    for (const request of [null, 'stop', 'close', 'start']) {
      rmSync(join(folder, 'state.json'), { force: true })
      rmSync(join(folder, 'ends'), { recursive: true })
      rmSync(join(folder, 'spend.jsonl'))
      asked.length = 0
      if (request) ask(request)
      expect(await serve({ userData: dir, folder, version: '1', lockMs: 0, deps: can, endsOnly: request === null, log: () => undefined }), String(request)).toBe(EXIT.unreadable)
      expect(asked.map((a) => a.slice(0, 3)), String(request)).toEqual([['run', '--kind', 'rental-end']])
      expect(status()).toBeNull()
      expect(readdirSync(join(folder, 'requests'))).toEqual([])
    }
    expect(readFileSync(join(folder, 'events.jsonl'), 'utf8')).not.toMatch(/"Stopped\."|was closed|Nothing is running/)
    expect(JSON.parse(readFileSync(join(folder, 'ends', '1.json'), 'utf8'))).toMatchObject({ settings: { then: 'delete', rentals: [{ key: rental.key, steps: [out] }] } })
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
    expect(readArgs(['--data', dir, '--folder', folder, '--rent', '--ends-only'])).toEqual({ userData: dir, folder, rent: true, endsOnly: true })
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
