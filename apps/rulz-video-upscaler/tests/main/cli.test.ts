import { randomBytes } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createServer, type Socket } from 'node:net'
import { join, resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { Command, JobView, ProjectView } from '@shared/commands'
import type { Answer } from '@shared/types'
import { Progress } from '../../src/cli/progress'
import { run, type RunDeps } from '../../src/cli/run'
import { appEnvironment, appProgram, dataFolder, startApp } from '../../src/cli/startApp'
import { jsonLine } from '../../src/cli/text'
import { APP_DIR, later, put, tempFolder } from './helpers'

const KEY = 'k'.repeat(64)
const good = <T>(value: T): Answer<T> => ({ ok: true, value })
const bad = (message: string): Answer<never> => ({ ok: false, message })

const JOB: JobView = { id: 'job-1', file: 'a.mp4', state: 'running', stage: 'Drawing', detail: '', percent: 42.4, elapsed: 0, left: 240, download: null, error: null, note: null, files: [] }
const PROJECT: ProjectView = {
  file: { name: 'a.mp4', kind: 'video', width: 854, height: 480, frames: 120, fps: 24, seconds: 5, hdr: false }, frame: 1,
  mode: 'upscale', speed: 'fast', size: 'fullhd', result: { width: 1920, height: 1088 }, save: 'one', faithful: true,
  shots: [{ number: 1, from: 1, to: 120, seconds: 5, on: true }],
  boxes: [{ id: 'b1', name: 'Änna', text: '', photo: false, shot: 1, x: 40, y: 30.25, width: 20, trust: 70, moves: 'still', places: 1 }],
  skin: { on: false, who: 'man-50' }, taomate: { text: '', repaint: 30, photos: 0 }, problem: null, undo: true, redo: false
}
const status = (job: JobView | null): Answer<unknown> => good({ version: '9.9.9', file: null, engine: { status: 'ready', problem: null, models: 'there', busy: null }, job })

type Reply = Answer<unknown> | 'hang' | 'close' | 'nonsense'

interface FakeApp {
  dataDir: string
  /** What was asked, without status. */
  asked: Command[]
  looks: number
  answer: (command: Command) => Reply
  listen: () => Promise<void>
  end: () => Promise<void>
}

/** An app that answers what the test says, over a real pipe. */
function fakeApp(answer: FakeApp['answer']): FakeApp {
  const dataDir = tempFolder()
  const pipe = process.platform === 'win32' ? `\\\\.\\pipe\\rulz-upscaler-test-${randomBytes(16).toString('hex')}` : join(dataDir, 's')
  const open = new Set<Socket>()
  const server = createServer((socket) => {
    open.add(socket)
    socket.on('close', () => open.delete(socket))
    socket.on('error', () => undefined)
    socket.setEncoding('utf8')
    let got = ''
    socket.on('data', (text: string) => {
      got += text
      if (!got.includes('\n')) return
      const { id, key, cmd, args } = JSON.parse(got) as Command & { id: number; key: string }
      if (cmd === 'status') app.looks++
      else app.asked.push({ cmd, args })
      const reply = key === KEY ? app.answer({ cmd, args }) : bad('The key is wrong.')
      if (reply === 'hang') return
      if (reply === 'close') return void socket.destroy()
      if (reply === 'nonsense') return void socket.write('hello\n')
      // In two pieces, as a long answer comes, with a cut inside a letter.
      const line = Buffer.from(`${JSON.stringify({ id, ...reply })}\n`)
      const cut = Math.max(line.indexOf(0xc3) + 1, 1)
      socket.write(line.subarray(0, cut))
      setTimeout(() => socket.write(line.subarray(cut)), 5)
    })
  })
  const app: FakeApp = {
    dataDir,
    asked: [],
    looks: 0,
    answer,
    listen: async () => {
      await new Promise<void>((done) => server.listen(pipe, done))
      put(join(dataDir, 'command-line.json'), JSON.stringify({ version: 1, pipe, key: KEY, pid: 1 }))
    },
    end: () =>
      new Promise((done) => {
        for (const s of open) s.destroy()
        server.close(() => done())
      })
  }
  later(() => app.end())
  return app
}

interface Ran {
  code: number
  out: string
  err: string
  lines: string[]
}

async function cli(app: { dataDir: string }, words: string[], more: Partial<RunDeps> = {}): Promise<Ran> {
  let out = ''
  let err = ''
  const code = await run(words, {
    cwd: app.dataDir,
    dataDir: app.dataDir,
    version: '9.9.9',
    program: 'rulz-upscale',
    startApp: () => Promise.reject(new Error('The app was to be started.')),
    out: (t) => void (out += t),
    err: (t) => void (err += t),
    terminal: false,
    columns: () => 80,
    signal: new AbortController().signal,
    lookMs: 5,
    ...more
  })
  return { code, out, err, lines: out.split('\n').filter(Boolean) }
}

/** A fake app that renders: each file in `ends` ends as it says there, after two looks. */
function renderer(ends: Record<string, Partial<JobView>>): FakeApp {
  let file = ''
  let count = 0
  let looks = 0
  let job: JobView | null = null
  return fakeApp(({ cmd, args }) => {
    switch (cmd) {
      case 'open':
        file = String(args.path).split(/[\\/]/).pop()!
        return ends[file] ? good({ ...PROJECT, said: 'Opened.' }) : bad(`${file} is not there.`)
      case 'start':
        looks = 0
        job = { ...JOB, id: `job-${++count}`, file, state: 'starting' }
        return good(job)
      case 'status':
        if (job && ++looks > 2) job = { ...job, left: null, percent: 100, ...ends[file] }
        return status(job)
      default:
        return good({ ...PROJECT, said: 'Changed.' })
    }
  })
}

const DONE = (...files: string[]): Partial<JobView> => ({ state: 'done', elapsed: 125, files })

describe('one command', () => {
  it('goes to the app with its values, and its answer comes back as text', async () => {
    const app = fakeApp(() => good({ ...PROJECT, said: 'A box was made.' }))
    await app.listen()
    const r = await cli(app, ['add-box', '--x', '40', '--y', '30.25', '--name', 'Änna'])
    expect(app.asked).toEqual([{ cmd: 'add-box', args: { x: 40, y: 30.25, name: 'Änna' } }])
    expect(r).toMatchObject({ code: 0, err: '' })
    expect(r.lines[0]).toBe('A box was made.')
    expect(r.out).toContain('b1  Änna: shot 1, x 40, y 30.25, width 20')
  })

  it('shows a project, the faces, the results and the status', async () => {
    const answers: Partial<Record<Command['cmd'], unknown>> = {
      show: { ...PROJECT, problem: 'Draw a box.' },
      faces: { frame: 7, faces: [{ number: 1, x: 40.123, y: 30, width: 12 }] },
      results: { results: [{ name: 'a', exists: true, files: ['C:\\a b.mp4', 'C:\\c.mp4'], gone: [] }, { name: 'b', exists: false, files: ['C:\\gone.mp4'], gone: ['C:\\gone.mp4'] }] }
    }
    const app = fakeApp(({ cmd }) => (cmd === 'status' ? status({ ...JOB, download: { name: 'LTX', done: 5e8, total: 43e9 } }) : cmd === 'undo' ? good(null) : good(answers[cmd])))
    await app.listen()
    expect((await cli(app, ['show'])).out).toMatch(/a\.mp4: 854 x 480, 120 frames[^]*mode upscale[^]*1920 x 1088[^]*frames 1 to 120[^]*b1[^]*Cannot start yet: Draw a box\./)
    expect((await cli(app, ['faces'])).out).toContain('--x 40.12 --y 30 --width 12')
    expect((await cli(app, ['results'])).lines).toEqual(['C:\\a b.mp4', 'C:\\c.mp4'])
    // One shot of several was deleted: the others are still listed.
    answers.results = { results: [{ name: 'a', exists: false, files: ['C:\\1.mp4', 'C:\\2.mp4'], gone: ['C:\\1.mp4'] }] }
    expect((await cli(app, ['results'])).lines).toEqual(['C:\\2.mp4'])
    answers.results = { results: [] }
    expect(await cli(app, ['results'])).toMatchObject({ code: 0, out: '', err: 'There are no results yet, or their files are gone.\n' })
    expect((await cli(app, ['status'])).out).toContain('Render: a.mp4: 42 %, Drawing, downloading LTX, 500 MB of 43.0 GB, about 4 min left')
    expect((await cli(app, ['undo'])).out).toBe('Done.\n')
  })

  it('gives the raw answer with --json, in letters every code page has', async () => {
    const app = fakeApp(({ cmd }) => (cmd === 'undo' ? bad('Nichts zurückzunehmen.') : good(PROJECT)))
    await app.listen()
    const r = await cli(app, ['show', '--json'])
    expect(r.lines).toHaveLength(1)
    expect(r.out).toMatch(/^[\x20-\x7e]+\n$/)
    expect(JSON.parse(r.out)).toEqual({ ok: true, value: PROJECT })
    const no = await cli(app, ['undo', '--json'])
    expect(no.code).toBe(1)
    expect(JSON.parse(no.out)).toEqual({ ok: false, message: 'Nichts zurückzunehmen.' })
    expect(JSON.parse((await cli(app, ['fly', '--json'])).out)).toMatchObject({ ok: false })
    expect(JSON.parse(jsonLine('😀\u2028'))).toBe('😀\u2028')
  })

  it('answers with the exit codes of the contract', async () => {
    const app = fakeApp(() => bad('Open a file first.'))
    await app.listen()
    expect(await cli(app, ['show'])).toMatchObject({ code: 1, out: '', err: 'Open a file first.\n' })
    expect(await cli(app, ['show', '--x', '1'])).toMatchObject({ code: 2, out: '' })
    for (const way of ['close', 'nonsense'] as const) {
      app.answer = () => way
      expect(await cli(app, ['show']), way).toMatchObject({ code: 3, out: '' })
    }
    for (const words of [['--version'], ['--help'], ['guide'], ['add-box', '--help']]) expect((await cli(app, words)).code).toBe(0)
    expect((await cli(app, ['--version'])).out).toBe('9.9.9\n')
  })

  it('lets nothing in an answer steer the terminal', async () => {
    const app = fakeApp(() => bad('A name with \x1b[2J and \x9b1m.'))
    await app.listen()
    expect((await cli(app, ['show'])).err).not.toMatch(/[\x1b\x9b]/)
  })
})

describe('an app that does not run', () => {
  it('is started, and the command goes to it when it listens', async () => {
    const app = fakeApp(() => good(PROJECT))
    let starts = 0
    const startIt = async (): Promise<void> => {
      starts++
      setTimeout(() => void app.listen(), 300)
    }
    expect(await cli(app, ['show'], { startApp: startIt })).toMatchObject({ code: 0, err: 'Starting RulZ Video Upscaler...\n' })
    expect(starts).toBe(1)
    expect((await cli(app, ['show'], { startApp: startIt })).err).toBe('')
    expect(starts).toBe(1)
  })

  it('is started too when only the file of a crashed one is there', async () => {
    const app = fakeApp(() => good(PROJECT))
    const gone = process.platform === 'win32' ? '\\\\.\\pipe\\rulz-upscaler-gone' : join(app.dataDir, 'gone')
    for (const left of [JSON.stringify({ version: 1, pipe: gone, key: KEY, pid: 1 }), '{"version":1,"pi', 'null']) {
      put(join(app.dataDir, 'command-line.json'), left)
      let started = false
      const r = await cli(app, ['show'], { startMs: 20, startApp: async () => void (started = true) })
      expect([started, r.code], left).toEqual([true, 3])
    }
    put(join(app.dataDir, 'command-line.json'), JSON.stringify({ version: 1, pipe: gone, key: KEY, pid: 1 }))
    expect((await cli(app, ['show'], { startApp: () => app.listen() })).code).toBe(0)
  })

  it('is not started to stop, to quit or to wait', async () => {
    const app = { dataDir: tempFolder() }
    expect(await cli(app, ['quit'])).toMatchObject({ code: 0, out: 'The app is not running.\n' })
    for (const cmd of ['stop', 'wait']) expect(await cli(app, [cmd])).toMatchObject({ code: 3, out: '', err: 'The app is not running.\n' })
  })

  it('is said to be missing in a sentence', async () => {
    const file = join(tempFolder(), 'RulZ Video Upscaler.exe')
    const r = await cli({ dataDir: tempFolder() }, ['show'], { startApp: () => startApp({ file, args: [] }, {}) })
    expect(r.code).toBe(3)
    expect(r.err).toContain(`not found at ${file}`)
  })

  it('has another version', async () => {
    const dataDir = tempFolder()
    put(join(dataDir, 'command-line.json'), JSON.stringify({ version: 2, pipe: 'x', key: 'y' }))
    expect(await cli({ dataDir }, ['show'])).toMatchObject({ code: 3 })
  })
})

describe('a render', () => {
  it('does one file after the other, and goes on after one that failed', async () => {
    const app = renderer({ 'a.mp4': DONE('C:\\out\\a 1.mp4', 'C:\\out\\a 2.mp4'), 'b.mp4': { state: 'error', error: 'The card is full.' }, 'd.mp4': DONE('C:\\out\\d.mp4') })
    await app.listen()
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4', 'c.mp4', 'd.mp4', '--mode', 'upscale', '--who', 'man-50', '--out', 'x'])
    expect(r.code).toBe(1)
    expect(r.lines).toEqual(['C:\\out\\a 1.mp4', 'C:\\out\\a 2.mp4', 'C:\\out\\d.mp4'])
    expect(r.err).toContain('b.mp4: The card is full.')
    expect(r.err).toContain('\nc.mp4 is not there.')
    expect(r.err).toContain('2 of 4 finished; failed: b.mp4, c.mp4.')
    expect(app.asked.slice(0, 4)).toEqual([
      { cmd: 'open', args: { path: join(app.dataDir, 'a.mp4') } },
      { cmd: 'set', args: { mode: 'upscale' } },
      { cmd: 'skin', args: { on: true, who: 'man-50' } },
      { cmd: 'start', args: { out: join(app.dataDir, 'x') } }
    ])
    expect(app.asked.map((a) => a.cmd)).toEqual(['open', 'set', 'skin', 'start', 'open', 'set', 'skin', 'start', 'open', 'open', 'set', 'skin', 'start'])
  })

  it('changes nothing that was not named, and ends with 0 when all went well', async () => {
    const app = renderer({ 'a.mp4': DONE('C:\\a.mp4') })
    await app.listen()
    expect(await cli(app, ['render', 'a.mp4'])).toMatchObject({ code: 0, out: 'C:\\a.mp4\n' })
    expect(app.asked.map((a) => a.cmd)).toEqual(['open', 'start'])
  })

  it('has one line of JSON for each file and one for all', async () => {
    const app = renderer({ 'a.mp4': DONE('C:\\ä.mp4') })
    await app.listen()
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4', '--json'])
    expect(r.code).toBe(1)
    expect(r.lines.map((l) => JSON.parse(l))).toEqual([
      { file: join(app.dataDir, 'a.mp4'), ok: true, value: expect.objectContaining({ state: 'done', files: ['C:\\ä.mp4'] }) },
      { file: join(app.dataDir, 'b.mp4'), ok: false, message: 'b.mp4 is not there.' },
      { done: 1, failed: 1, notStarted: 0 }
    ])
  })

  it('does not take the card again after somebody stopped it', async () => {
    const app = renderer({ 'a.mp4': { state: 'stopped' }, 'b.mp4': DONE('C:\\b.mp4') })
    await app.listen()
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4'])
    expect(r).toMatchObject({ code: 1, out: '' })
    expect(app.asked.filter((a) => a.cmd === 'open')).toHaveLength(1)
    expect(r.err).toContain('not started: 1')
  })

  it('does not touch the open file while another render runs', async () => {
    const app = fakeApp(() => status(JOB))
    await app.listen()
    const r = await cli(app, ['render', 'a.mp4'])
    expect(r.code).toBe(1)
    expect(r.err).toContain('running already')
    expect(app.asked).toEqual([])
  })

  it('ends when the app is closed', async () => {
    const app = renderer({ 'a.mp4': {}, 'b.mp4': {} })
    await app.listen()
    const answer = app.answer
    app.answer = (c) => (c.cmd === 'status' && app.looks > 3 ? 'close' : answer(c))
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4', '--json'])
    expect(r.code).toBe(3)
    expect(r.err).toContain('closed during the render')
    expect(r.lines.map((l) => JSON.parse(l)).pop()).toEqual({ done: 0, failed: 0, notStarted: 2 })
  })

  it('is waited for with wait and start --wait', async () => {
    const app = renderer({ 'a.mp4': DONE('C:\\a.mp4') })
    await app.listen()
    expect(await cli(app, ['wait'])).toMatchObject({ code: 1, out: '', err: 'There is no render to wait for.\n' })
    await cli(app, ['open', 'a.mp4'])
    expect((await cli(app, ['start'])).code).toBe(0)
    expect(await cli(app, ['wait'])).toMatchObject({ code: 0, out: 'C:\\a.mp4\n' })
    expect((await cli(app, ['start', '--wait'])).err).toContain('a.mp4: finished after 2 min')
    expect(JSON.parse((await cli(app, ['wait', '--json'])).out)).toMatchObject({ ok: true, value: { files: ['C:\\a.mp4'] } })
  })

  it('that did not start because models are missing is no success', async () => {
    const app = fakeApp(({ cmd }) => (cmd === 'status' ? status(null) : good({ said: '43 GB have to be downloaded first.' })))
    await app.listen()
    expect(await cli(app, ['start', '--wait'])).toMatchObject({ code: 1, err: '43 GB have to be downloaded first.\n' })
  })

  it('goes on after Ctrl+C, and no further file is begun', async () => {
    const app = renderer({ 'a.mp4': {}, 'b.mp4': {} })
    await app.listen()
    const stop = new AbortController()
    const answer = app.answer
    app.answer = (c) => {
      if (app.looks === 5) stop.abort()
      return answer(c)
    }
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4'], { signal: stop.signal })
    expect(r.code).toBe(130)
    expect(r.err).toContain('The render goes on in the app')
    expect(app.asked.map((a) => a.cmd)).toEqual(['open', 'start'])
  })

  it('Ctrl+C before a render says nothing of one', async () => {
    const app = fakeApp(() => 'hang')
    await app.listen()
    const stop = new AbortController()
    setTimeout(() => stop.abort(), 50)
    const r = await cli(app, ['open', 'a.mp4'], { signal: stop.signal })
    expect(r).toMatchObject({ code: 130, err: 'Stopped waiting.\n' })
  })
})

describe('a start that takes its time', () => {
  it('says what the app does, and after Ctrl+C that the render still comes', async () => {
    const app = fakeApp(({ cmd }) => (cmd === 'start' ? 'hang' : good({ stops: 0, starting: true, engine: { busy: 'Loading WanGP' }, job: null })))
    await app.listen()
    for (const words of [['start'], ['start', '--wait']]) {
      const stop = new AbortController()
      let told = ''
      const r = await cli(app, words, { signal: stop.signal, hintMs: 10, err: (t) => { told += t; if (told.includes('minutes')) stop.abort() } })
      expect(r.code).toBe(130)
      expect(told).toMatch(/^Loading WanGP\. This can take minutes\.\nThe app goes on and begins the render when it is ready\. Watch it again with: rulz-upscale wait\./)
    }
  })

  it('is waited for with wait, which tells an older render from it', async () => {
    const old = { ...JOB, id: 'old', state: 'done', files: ['C:\\old.mp4'] }
    const app = fakeApp(() => good({ stops: 0, starting: app.looks < 4, engine: { busy: null }, job: app.looks < 4 ? old : { ...old, id: 'new', files: ['C:\\new.mp4'] } }))
    await app.listen()
    expect(await cli(app, ['wait'])).toMatchObject({ code: 0, out: 'C:\\new.mp4\n', err: expect.stringContaining('about to begin') })
    app.looks = 0
    app.answer = () => good({ stops: 0, starting: app.looks < 4, engine: { busy: null }, job: old })
    expect(await cli(app, ['wait'])).toMatchObject({ code: 1, out: '', err: expect.stringContaining('The render did not begin.') })
    app.looks = 0
    expect(await cli(app, ['status'])).toMatchObject({ code: 0, out: expect.stringContaining('Render: about to begin') })
    expect(await cli(app, ['render', 'a.mp4'])).toMatchObject({ code: 1, err: expect.stringContaining('about to begin already') })
    expect(app.asked).toEqual([])
  })
})

describe('a row of files', () => {
  const refusing = (why: string, from: number): FakeApp => {
    const app = renderer({ 'a.mp4': DONE('C:\\a.mp4'), 'b.mp4': DONE('C:\\b.mp4'), 'c.mp4': DONE('C:\\c.mp4') })
    const { answer } = app
    let starts = 0
    app.answer = (c) => (c.cmd === 'start' && ++starts >= from ? { ok: false, message: 'No.', why } as Reply : answer(c))
    return app
  }
  it.each([['app', 1, 1], ['app', 2, 2], ['mode', 1, 1], ['mode', 2, 3], ['stopped', 1, 1]])('knows when %s is the reason at file %i: %i are opened', async (why, from, opens) => {
    const app = refusing(why, from)
    await app.listen()
    const r = await cli(app, ['render', 'a.mp4', 'b.mp4', 'c.mp4'])
    expect(r.code).toBe(1)
    expect(app.asked.filter((c) => c.cmd === 'open')).toHaveLength(opens)
    if (opens < 3) expect(r.err).toContain(`not started: ${3 - opens}`)
  })
})

describe('the progress', () => {
  it('is one line on a terminal, and never as wide as it', () => {
    let text = ''
    const p = new Progress({ write: (t) => void (text += t), terminal: true, columns: () => 30 })
    p.update('a', 'x'.repeat(50))
    p.update('a', 'short')
    p.clear()
    expect(text).toBe(`\r\x1b[2K${'x'.repeat(29)}\r\x1b[2Kshort\r\x1b[2K`)
  })
  it('is a line now and then elsewhere', () => {
    let now = 0
    const lines: string[] = []
    const p = new Progress({ write: (t) => void lines.push(t), terminal: false, columns: () => 80 }, () => now)
    for (now = 0; now < 180_000; now += 1000) p.update(now < 90_000 ? 'one' : 'two', `${now / 1000} s`)
    expect(lines).toEqual(['0 s\n', '60 s\n', '90 s\n', '150 s\n'])
  })
})

describe('where the app is', () => {
  it('uses the folder Electron names after productName', () => {
    const { productName } = JSON.parse(readFileSync(join(APP_DIR, 'package.json'), 'utf8')) as { productName: string }
    expect(dataFolder({ APPDATA: '/roaming' }, 'win32')).toBe(join('/roaming', productName))
    expect(dataFolder({}, 'win32', '/me')).toBe(join('/me', 'AppData', 'Roaming', productName))
    expect(dataFolder({}, 'linux', '/me')).toBe(join('/me', '.config', productName))
    expect(dataFolder({ RULZ_UPSCALER_DATA: 'x' })).toBe(resolve('x'))
  })

  it('starts itself when installed, and the source otherwise', () => {
    const inside = join('/App', 'resources', 'app.asar', 'out', 'main')
    expect(appProgram({}, inside, '/App/app.exe')).toEqual({ file: '/App/app.exe', args: [] })
    const source = tempFolder()
    put(join(source, 'node_modules', 'electron', 'path.txt'), 'electron.exe')
    const program = { file: join(source, 'node_modules', 'electron', 'dist', 'electron.exe'), args: [source] }
    expect(appProgram({}, join(source, 'out', 'main'), 'node')).toEqual(program)
    expect(appProgram({ RULZ_UPSCALER_APP: source }, inside, 'node')).toEqual(program)
    expect(appProgram({ RULZ_UPSCALER_APP: 'my.exe' }, inside, 'node')).toEqual({ file: resolve('my.exe'), args: [] })
  })

  it('gives the app an environment in which it has a window', () => {
    expect(appEnvironment({ Electron_Run_As_Node: '1', ELECTRON_RUN_AS_NODE: '1', PATH: 'p' })).toEqual({ PATH: 'p', ELECTRON_NO_ATTACH_CONSOLE: '1' })
  })

  it('starts the app minimized and lets it go', async () => {
    const folder = tempFolder()
    const script = put(join(folder, 'app.cjs'), "require('fs').writeFileSync(require('path').join(__dirname, 'done'), JSON.stringify([process.argv.slice(2), process.env.ELECTRON_RUN_AS_NODE ?? null]))")
    await startApp({ file: process.execPath, args: [script] }, { ...process.env, ELECTRON_RUN_AS_NODE: '1', RULZ_UPSCALER_DATA: folder })
    await expect.poll(() => { try { return JSON.parse(readFileSync(join(folder, 'done'), 'utf8')) } catch { return null } }, { timeout: 10_000 }).toEqual([[`--user-data-dir=${folder}`, '--minimized'], null])
  })
})

describe('rulz-upscale.cmd', () => {
  const text = readFileSync(join(APP_DIR, 'build', 'rulz-upscale.cmd'), 'latin1')
  it('starts the program in the app with everything that was typed', () => {
    const { productName } = JSON.parse(readFileSync(join(APP_DIR, 'package.json'), 'utf8')) as { productName: string }
    expect(text).toMatch(/^[\x20-\x7e\r\n]+$/)
    expect(text.replaceAll('\r\n', '')).not.toMatch(/[\r\n]/)
    const lines = text.trimEnd().split('\r\n').filter((l) => !l.startsWith('rem'))
    expect(lines).toEqual(['@echo off', 'setlocal DisableDelayedExpansion', 'set ELECTRON_RUN_AS_NODE=1', `"%~dp0${productName}.exe" "%~dp0resources\\app.asar\\out\\main\\cli.js" %*`, 'exit /b %ERRORLEVEL%'])
  })
  it('is built and installed beside the app', () => {
    expect(readFileSync(join(APP_DIR, 'electron-builder.yml'), 'utf8')).toMatch(/extraFiles:\r?\n\s+- from: build\/rulz-upscale\.cmd\r?\n\s+to: rulz-upscale\.cmd/)
    expect(readFileSync(join(APP_DIR, 'electron.vite.config.ts'), 'utf8')).toContain("cli: resolve(__dirname, 'src/cli/index.ts')")
  })
})
