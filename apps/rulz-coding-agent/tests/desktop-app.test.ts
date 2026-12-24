// Trying out desktop apps: what can be tried out, where an app saves, what it gets from this program, and above all
// that a hostile app can't get anything past the report and that nothing of it is left running. The app here is a
// stand-in (helpers/desktopFake.cjs), so this runs on Windows too; the real Electron is in e2e/desktop-driver.e2e.ts.
import { execFileSync, spawn, type ChildProcess } from 'node:child_process'
import { copyFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { build } from 'esbuild'
import { afterAll, afterEach, beforeEach, describe, expect, it } from 'vitest'
import { ChildPids } from '../src/main/agent/childPids'
import { formatPageReport, pageCheckFailed, type PageAction } from '../src/main/agent/pageCheck'
import { consoleText, desktopEnv, findDesktopApp, hookScript, mainLine, MessageReader, plainText, readHookNote, savedPlaces, startsApp, usesElectron, type DesktopTarget, type Incoming } from '../src/main/project/desktopApp'
import { checkDesktopApp, desktopCheckRunning, guardScript, removeCheckFolder, startGuard, sweepCheckFolders, type CheckDesktopOptions, type DesktopReport } from '../src/main/project/desktopDriver'

const FAKE = resolve(__dirname, 'helpers/desktopFake.cjs')
const base = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-desktop-test-')))
let root = ''
let pidFile = ''
let n = 0
const others: ChildProcess[] = []

beforeEach(() => {
  root = join(base, `Project ${++n}`)
  mkdirSync(root)
  pidFile = join(base, `pids-${n}`)
})
afterEach(() => {
  for (const c of others.splice(0)) c.kill('SIGKILL')
})
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }))

const put = (files: Record<string, string>): void => {
  for (const [name, text] of Object.entries(files)) {
    mkdirSync(dirname(join(root, name)), { recursive: true })
    writeFileSync(join(root, name), text)
  }
}
const alive = (pid: number): boolean => {
  try {
    process.kill(pid, 0)
    // A process nobody has waited for yet still has its id on Linux; it doesn't run any more.
    return process.platform !== 'linux' || !/^\d+ \(.*\) Z/.test(readFileSync(`/proc/${pid}/stat`, 'utf8'))
  } catch {
    return false
  }
}
const pids = (): number[] => (existsSync(pidFile) ? readFileSync(pidFile, 'utf8').trim().split('\n').map(Number) : [])
const leftFolders = (): string[] => readdirSync(realpathSync.native(tmpdir())).filter((f) => /^rulz-app-check-[0-9a-f]{32}$/.test(f))
const target = (more: Partial<DesktopTarget> = {}): DesktopTarget => ({ root, program: process.execPath, entry: root, onlyOneCopy: false, movesData: false, ...more })
const SAVE: PageAction = { do: 'click', target: 'Save' }
const run = (mode: string, actions: PageAction[] = [], opts: CheckDesktopOptions = {}, signal?: AbortSignal, more: Partial<DesktopTarget> = {}): Promise<DesktopReport> =>
  checkDesktopApp(target(more), 0, signal, actions, { ...opts, forTests: { args: [FAKE, mode, pidFile], anyProgram: true } })
/** Windows soon gives the number of a program that ended to another one, so there the command line decides: all of the app's have the file they note their number in. */
const stillOurs = (pid: number): boolean => {
  if (process.platform !== 'win32') return true
  const command = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}' -ErrorAction Stop | ForEach-Object { 'found:' + $_.CommandLine })`], { encoding: 'utf8', windowsHide: true }).trim()
  // Gone since, or another program's. One whose command line can't be read counts as the app's.
  return command !== '' && (command === 'found:' || command.includes(basename(pidFile)))
}
/** Nothing of the app is left: no process it wrote down, and no temporary folder. */
const expectAllGone = (atLeast: number): void => {
  expect(pids().length).toBeGreaterThanOrEqual(atLeast)
  expect(pids().filter((pid) => alive(pid) && stillOurs(pid))).toEqual([])
  expect(leftFolders()).toEqual([])
}

/** An Electron app with its pieces installed (the program is a stand-in). */
const exe = process.platform === 'win32' ? 'electron.exe' : process.platform === 'darwin' ? 'Electron.app/Contents/MacOS/Electron' : 'electron'
const pkg = (o: object = {}): string => JSON.stringify({ name: 'x', main: 'main.js', devDependencies: { electron: '44' }, ...o })
const electron = { [`node_modules/electron/dist/${exe}`]: 'x' }

describe('nothing of the app is left afterwards', () => {
  it('closes an app that closes when asked, and says nothing about it', async () => {
    const r = await run('normal', [SAVE])
    expect(r).toMatchObject({ title: 'Fake', text: 'saved 1', notes: [], window: 1, windows: [{ number: 1, open: true }], changes: { appeared: ['saved 1'], disappeared: ['saved 0'] } })
    expect(r.steps).toMatchObject([{ status: 'done', what: 'button "Save"' }])
    expect(r.crashed ?? r.loadError ?? r.leftRunning).toBeUndefined()
    expect(formatPageReport(r)).toContain('click button "Save": done')
    expectAllGone(1)
  }, 60_000)

  for (const [mode, what, count] of [
    ['stay', 'stays open when asked to close (hides to the tray)', 1],
    ['child', 'has started another program that is on its own', 2],
    ['keep', 'has a helper that starts another one again and again', 3],
    ['orphan', 'has started something through a program that has ended since', 3],
    ['restart', 'starts itself again when it is closed', 1]
  ] as const) {
    it(`ends an app that ${what}`, async () => {
      // The owner's own copy: the same program with the same code, started outside the check.
      const ownFile = join(base, `own-${n}`)
      const own = spawn(process.execPath, [FAKE, 'idle', ownFile], { stdio: 'ignore' })
      others.push(own)
      const r = await run(mode, [SAVE, { do: 'wait', seconds: 1.5 }])
      expect(r.steps?.map((s) => s.status)).toEqual(['done', 'done'])
      expect(r.leftRunning).toBeUndefined()
      expectAllGone(count)
      expect(own.exitCode ?? own.signalCode).toBeNull()
      if (mode === 'stay') expect(r.notes.join()).toMatch(/did not close within 3 seconds when asked/)
      // Nothing comes back a moment later.
      await new Promise((ok) => setTimeout(ok, 700))
      expectAllGone(count)
    }, 90_000)
  }

  it('ends an app that hangs in an endless loop, and says which step did it', async () => {
    const r = await run('spin', [SAVE, SAVE])
    expect(r.steps).toMatchObject([{ status: 'failed', error: expect.stringMatching(/the app stopped answering.*endless loop/) }, { status: 'not run' }])
    expect(pageCheckFailed(r)).toBe(true)
    expectAllGone(1)
  }, 90_000)

  it('stops at once when asked, also while the app starts', async () => {
    for (const [mode, ms] of [['stay', 1500], ['no-window', 700]] as const) {
      const stop = new AbortController()
      const from = Date.now()
      setTimeout(() => stop.abort(), ms)
      const r = await run(mode, [{ do: 'wait', seconds: 10 }], {}, stop.signal)
      // On Windows, starting PowerShell to look for leftovers takes most of this.
      expect(Date.now() - from).toBeLessThan(process.platform === 'win32' ? 40_000 : 6000)
      expect(r.crashed).toBeUndefined()
      expect(pids().filter((pid) => alive(pid) && stillOurs(pid))).toEqual([])
      expect(leftFolders()).toEqual([])
    }
    const before = pids().length
    await run('stay', [], {}, AbortSignal.abort())
    expect(pids().length).toBe(before)
  }, 120_000)

  it('ends at the time limit', async () => {
    // Two steps: where the app starts quickly, the first one is done before the limit.
    const r = await run('stay', [{ do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }], { limitMs: process.platform === 'win32' ? 14_000 : 2000 })
    expect(r.steps?.find((s) => s.status !== 'done')).toMatchObject({ status: 'failed', error: expect.stringMatching(/took more than \d+ seconds, so it was ended/) })
    expectAllGone(1)
  }, 90_000)

  it('tries out one app at a time', async () => {
    const first = run('normal', [{ do: 'wait', seconds: 1 }])
    expect(desktopCheckRunning()).toBe(true)
    expect((await run('normal')).loadError).toMatch(/only one can be at a time/)
    expect((await first).loadError).toBeUndefined()
    expect(desktopCheckRunning()).toBe(false)
    expect(pids().length).toBe(1)
  }, 60_000)

  it('is stopped at the next start when this program crashes in the middle', async () => {
    // A copy of the driver in a program of its own, which is ended the hard way while the app is open.
    const file = join(root, 'child-pids.json')
    await build({
      stdin: {
        contents: `import { childPids } from './src/main/agent/childPids'
          import { checkDesktopApp } from './src/main/project/desktopDriver'
          void childPids.init(${JSON.stringify(file)}).then(() => checkDesktopApp(${JSON.stringify(target({ program: realpathSync.native(process.execPath) }))}, 0, undefined, [{ do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }], { forTests: { args: ${JSON.stringify([FAKE, 'stay', pidFile])}, anyProgram: true } }))`,
        resolveDir: resolve(__dirname, '..'),
        loader: 'ts'
      },
      bundle: true,
      platform: 'node',
      format: 'cjs',
      external: ['electron'],
      outfile: join(root, 'crash.cjs'),
      logLevel: 'silent'
    })
    const program = spawn(process.execPath, [join(root, 'crash.cjs')], { stdio: 'ignore' })
    others.push(program)
    const own = spawn(process.execPath, [FAKE, 'idle', join(base, `own-${n}`)], { stdio: 'ignore' })
    others.push(own)
    const until = async (ok: () => boolean): Promise<void> => {
      for (let i = 0; i < 300 && !ok(); i++) await new Promise((r) => setTimeout(r, 100))
      expect(ok()).toBe(true)
    }
    const recorded = (): string => (existsSync(file) ? readFileSync(file, 'utf8') : '')
    await until(() => pids().length === 1 && recorded().includes(`"pid": ${pids()[0]}`))
    await new Promise((r) => setTimeout(r, 1000))
    program.kill('SIGKILL')
    await until(() => program.exitCode !== null || program.signalCode !== null)
    // On Windows the app ends with this program (the job object); elsewhere this one stays.
    if (process.platform !== 'win32') expect(pids().filter(alive).length).toBe(1)
    await new ChildPids().init(file)
    await until(() => !pids().some(alive))
    expect(own.exitCode ?? own.signalCode).toBeNull()
    for (const f of leftFolders()) rmSync(join(realpathSync.native(tmpdir()), f), { recursive: true, force: true })
  }, 120_000)

  it.runIf(process.platform === 'win32')('holds the app and what it starts in a job object on Windows', async () => {
    const guard = await startGuard(undefined, 30_000)
    expect(guard).not.toBeNull()
    const app = spawn(process.execPath, ['-e', 'setTimeout(() => require("child_process").spawn(process.execPath, ["-e", "require(`fs`).writeFileSync(process.argv[1], String(process.pid)); setInterval(() => {}, 1000)", process.argv[1]], { detached: true, stdio: "ignore" }).unref(), 1000); setInterval(() => {}, 1000)', pidFile], { stdio: 'ignore' })
    others.push(app)
    expect(await guard!.add(app.pid!)).toBe(true)
    for (let i = 0; i < 100 && !pids().length; i++) await new Promise((r) => setTimeout(r, 100))
    expect(pids().filter(alive).length).toBe(1)
    await guard!.end()
    await new Promise((r) => setTimeout(r, 1000))
    expect(pids().filter((pid) => alive(pid) && stillOurs(pid))).toEqual([])
    expect(app.exitCode).not.toBeNull()
  }, 90_000)

  it('deletes the temporary folder without following links out of it', async () => {
    const outside = join(root, 'Documents')
    put({ 'Documents/keep.txt': 'mine' })
    const link = (from: string, to: string): void => symlinkSync(to, from, process.platform === 'win32' ? 'junction' : 'dir')
    const folder = join(root, 'check')
    mkdirSync(join(folder, 'data'), { recursive: true })
    link(join(folder, 'data', 'out'), outside)
    expect(await removeCheckFolder(folder)).toBe(true)
    expect(existsSync(folder)).toBe(false)
    // The app replaced the whole folder by a link.
    link(folder, outside)
    expect(await removeCheckFolder(folder)).toBe(true)
    expect(() => lstatSync(folder)).toThrow()
    expect(readFileSync(join(outside, 'keep.txt'), 'utf8')).toBe('mine')
    expect(await removeCheckFolder(folder)).toBe(true)
  })

  it('deletes only old check folders a crash left behind', async () => {
    const name = (c: string): string => `rulz-app-check-${c.repeat(32)}`
    for (const f of [name('a'), name('b'), 'rulz-app-check-mine', 'other']) mkdirSync(join(root, f))
    const old = new Date(Date.now() - 2 * 3_600_000)
    for (const f of [name('a'), 'rulz-app-check-mine', 'other']) utimesSync(join(root, f), old, old)
    await sweepCheckFolders(root)
    expect(readdirSync(root).sort()).toEqual(['other', name('b'), 'rulz-app-check-mine'])
  })
})

describe('an app that answers badly on purpose', () => {
  it('cuts texts, and skips broken, huge and odd messages', async () => {
    const r = await run('odd', [SAVE])
    expect(r.crashed ?? r.loadError).toBeUndefined()
    expect(r.title).toBe('')
    expect(r.text.length).toBeLessThanOrEqual(20_001)
    expect(r.controls.length).toBeLessThanOrEqual(60)
    expect(r.controls.every((c) => typeof c === 'string' && c.length <= 101)).toBe(true)
    expect(r.visuals).toBe(0)
    expect(r.messages.length).toBe(200)
    expect(r.messages.every((m) => m.message.length <= 2001)).toBe(true)
    expect(r.failedRequests.every((f) => f.problem.length <= 201)).toBe(true)
    expect(r.popups?.[0].message.length).toBeLessThanOrEqual(1001)
    expect(r.steps?.[0]).toMatchObject({ status: 'failed', error: expect.stringContaining('no button, link or field') })
    expect(r.mainOutput.length).toBeLessThan(25_000)
    expect(JSON.stringify(r).length).toBeLessThan(700_000)
    expect(({} as { polluted?: boolean }).polluted).toBeUndefined()
    expectAllGone(1)
  }, 90_000)

  it('is not brought down by values that throw when they are read', async () => {
    // Vitest fails the run on an uncaught error, which in the app would be Electron's error box.
    const r = await run('throws', [SAVE])
    expect(r).toMatchObject({ title: 'Fake', text: 'ok', visuals: 0, failedRequests: [] })
    expect(r.crashed ?? r.loadError).toBeUndefined()
    expect(r.messages.at(-1)?.message).toBe('still read')
    expect(consoleText([{ value: { toJSON: 1 } }, { value: 'x' }])).toBe('{"toJSON":1} x')
    expectAllGone(1)
  }, 60_000)

  it('keeps no endless list of what the main process says', async () => {
    const r = await run('relaunch', [{ do: 'wait', seconds: 1 }])
    expect(r.steps).toMatchObject([{ status: 'done' }])
    expect(r.notes).toEqual(['The app asked to start itself again; that is not done during a check.'])
    expect((r.steps?.[0].notes ?? []).length).toBeLessThanOrEqual(1)
    expectAllGone(1)
  }, 60_000)

  it('ends one that floods the check or opens windows without end', async () => {
    expect((await run('flood', [{ do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }, { do: 'wait', seconds: 10 }])).crashed).toMatch(/sent far more than a check can read/)
    expectAllGone(1)
    const r = await run('many')
    expect(r.crashed).toMatch(/more than 50 windows/)
    expect(r.windows.length).toBe(50)
    expectAllGone(2)
  }, 120_000)

  it('says plainly why nothing was tried', async () => {
    expect((await run('quit')).loadError).toMatch(/closed by itself before it showed a window \(code 3\)/)
    expect((await run('one-copy', [], {}, undefined, { onlyOneCopy: true })).loadError).toMatch(/only allows one copy.*probably open already/)
    expect((await run('exit', [SAVE])).notes.join()).toMatch(/closed during the steps/)
    expect((await run('exit', [SAVE, SAVE])).steps).toMatchObject([{ status: 'done', notes: ['the app closed'] }, { status: 'failed', error: 'the app had closed' }])
    expect((await run('crash', [SAVE])).crashed).toMatch(/stopped unexpectedly \(code 7\)/)
    const missing = await checkDesktopApp(target({ program: join(root, 'gone') }), 0, undefined, [], { forTests: { anyProgram: true } })
    expect(missing.loadError).toMatch(/could not be started/)
    // The program must be inside the project, also when it was swapped after it was found.
    expect((await checkDesktopApp(target(), 0)).loadError).toMatch(/not inside the project's own folder/)
    expectAllGone(5)
  }, 120_000)

  it("does not touch an app that is already open and uses the owner's data", async () => {
    const own = spawn(process.execPath, [FAKE, 'idle', join(base, 'own')], { stdio: 'ignore' })
    others.push(own)
    await new Promise((ok) => setTimeout(ok, 300))
    const r = await run('normal', [], {}, undefined, { onlyOneCopy: true, movesData: true, program: realpathSync.native(process.execPath) })
    expect(r.loadError).toMatch(/already open.*It was not touched/)
    expect(pids()).toEqual([])
    expect(own.exitCode ?? own.signalCode).toBeNull()
  }, 60_000)

  it('reads a stream in any pieces, and skips one message that is too big', () => {
    const got: Incoming[] = []
    const reader = new MessageReader((m) => got.push(m), 100)
    const bytes = Buffer.from(`{"id":1,"result":{"a":"é"}}\0${'x'.repeat(500)}\0{"id":2,"error":{"message":5}}\0\0{"id":3}`)
    for (const b of bytes) reader.push(Buffer.from([b]))
    expect(got).toMatchObject([{ id: 1, result: { a: 'é' } }, { id: 2, error: 'unknown error' }])
  })

  it('cuts text without leaving half a character or signs that turn text around', () => {
    expect(plainText('ab\ud83d\ude00', 3)).toBe('ab\ufffd…')
    expect(plainText('a\u0000\u001b\u202eb\n\tc', 50)).toBe('ab\n\tc')
    expect(plainText({ toString: () => 'x' }, 5)).toBe('')
    expect(consoleText([{ type: 'string', value: '%cHi %cthere' }, { value: 'color: red' }, { value: '' }, { value: { a: 1 } }, { description: 'Error: no\n    at x' }])).toBe('Hi there {"a":1} Error: no\n    at x')
  })
})

describe('what the app gets', () => {
  it('gets none of our own variables, keys or passwords', () => {
    const env = desktopEnv({ PATH: 'p', APPDATA: 'a', XAUTHORITY: 'x', MONKEY: 'm', ELECTRON_RUN_AS_NODE: '1', Electron_Renderer_Url: 'u', NODE_OPTIONS: 'o', RULZ_AGENT_USER_DATA: 'd', RULZ_BACKGROUND: '1', OPENAI_API_KEY: 'k', HF_TOKEN: 't', github_token: 't', AWS_SECRET_ACCESS_KEY: 's', SSH_AUTH_SOCK: 's', DB_PASSWORD: 'p', HTTPS_PROXY: 'http://me:secret@host:1', HTTP_PROXY: 'http://host:1', npm_config_x: '1' })
    expect(env).toMatchObject({ APPDATA: 'a', XAUTHORITY: 'x', MONKEY: 'm', HTTP_PROXY: 'http://host:1' })
    expect(Object.keys(env).filter((k) => /ELECTRON|NODE_OPTIONS|RULZ|KEY$|TOKEN|SECRET|AUTH_|PASSWORD|HTTPS_PROXY|npm/i.test(k) && k !== 'MONKEY')).toEqual([])
  })

  it('gets no key or password under a less usual name, or in a value', () => {
    const secret = { PGPASSWORD: 'p', MYSQL_PWD: 'p', GITHUBTOKEN: 't', DB_PASS: 'p', SMTPPASS: 'p', SMTPPASSWORD: 'p', API_KEYS: 'k', 'my-key': 'k', AZURE_STORAGE_CONNECTION_STRING: 'x', SLACK_WEBHOOK_URL: 'https://hooks.slack.com/x', GIT_URL: 'https://ghp_abc@github.com/x', SENTRY_DSN: 'https://x', MY_LLM: 'sk-ant-REDACTED', DB: 'Server=x;User=me;Password=abc;', CERT: '-----BEGIN PRIVATE KEY-----' }
    // What Windows and Linux themselves set, and names that only look like one.
    const kept = { PATH: '/bin', PWD: '/home/x', OLDPWD: '/', PATHEXT: '.EXE', COMPUTERNAME: 'PC', SESSIONNAME: 'Console', LOGONSERVER: '\\\\PC', HOMEPATH: '\\Users\\x', PSModulePath: 'C:\\x', XAUTHORITY: '/x', DISPLAY: ':1', MONKEY: 'm', COMPASS_HOME: 'c', KEYBOARD: 'de', AUTHOR: 'me', SystemRoot: 'C:\\Windows', 'ProgramFiles(x86)': 'C:\\x' }
    const env = desktopEnv({ ...secret, ...kept })
    expect(Object.keys(env).filter((k) => k in secret)).toEqual([])
    // PATH gets a few folders added.
    expect(env).toMatchObject({ ...kept, PATH: expect.stringContaining('/bin') })
  })

  it('starts it with a new data folder and without them', async () => {
    process.env.ELECTRON_RUN_AS_NODE = '1'
    process.env.RULZ_AGENT_USER_DATA = 'ours'
    try {
      const a = JSON.parse((await run('env')).text) as { env: string[]; args: string[]; hook: number }
      const b = JSON.parse((await run('env')).text) as { env: string[]; args: string[] }
      expect(a.env).not.toContain('ELECTRON_RUN_AS_NODE')
      expect(a.env).not.toContain('RULZ_AGENT_USER_DATA')
      const data = (x: { args: string[] }): string => x.args.find((s) => s.startsWith('--user-data-dir=')) ?? ''
      expect(data(a)).toMatch(/rulz-app-check-[0-9a-f]{32}.data$/)
      expect(data(a)).not.toBe(data(b))
      expect(a.args).not.toContain('--no-sandbox')
      expect(a.args.at(-1)).toBe(root)
      expect(a.hook).toBeGreaterThan(500)
    } finally {
      delete process.env.ELECTRON_RUN_AS_NODE
      delete process.env.RULZ_AGENT_USER_DATA
    }
  }, 60_000)

  it('takes a note from its main process only with the token, and never as more than text', () => {
    const t = '\u0001t:'
    expect(readHookNote(`${t}{"kind":"box","id":2,"what":"message box","text":"Sure?","blocks":true}`, t)).toEqual({ kind: 'box', id: 2, what: 'message box', text: 'Sure?', blocks: true })
    for (const line of ['{"kind":"box"}', `${t}{`, `${t}5`, `${t}{"kind":"run"}`]) expect(readHookNote(line, t)).toBeNull()
    expect(hookScript('a"b')).toContain('const TOKEN = "a\\"b"')
  })

  it("tells the main process's errors from other lines and from noise", () => {
    for (const l of ['Error: no', 'TypeError: x is not a function', "Error occurred in handler for 'save': Error: no", '(node:5) UnhandledPromiseRejectionWarning: Error: x', 'App threw an error during load']) expect(mainLine(l), l).toBe('error')
    for (const l of ['starting', '    at main.js:5:2', '(node:5) DeprecationWarning: old']) expect(mainLine(l), l).toBe('line')
    for (const l of ['', '[123:1224/012729.689:ERROR:gpu_init.cc(5)] x', 'DevTools listening on ws://', '(electron:5): dconf-WARNING **: x']) expect(mainLine(l), l).toBeNull()
  })

  it('puts only its own random name in the PowerShell that holds the app', () => {
    expect(guardScript('rulz-guard-1')).toContain("NamedPipeClientStream('.', 'rulz-guard-1'")
  })
})

describe('which app can be tried out', () => {
  const why = async (): Promise<string> => {
    const r = await findDesktopApp(root)
    return r.ok ? 'ok' : r.why
  }

  it('finds a plain Electron app, with nothing to build', async () => {
    put({ 'package.json': `\ufeff${pkg()}`, 'main.js': "app.requestSingleInstanceLock(); app.setPath('userData', x)", ...electron })
    expect(await findDesktopApp(root)).toEqual({ ok: true, target: { root, entry: root, program: realpathSync.native(join(root, `node_modules/electron/dist/${exe}`)), onlyOneCopy: true, movesData: true } })
  })

  it('gives the build of an electron-vite app, or of one written in TypeScript, and never runs it', async () => {
    put({ 'package.json': pkg({ main: './out/main/index.js', devDependencies: { electron: '44', 'electron-vite': '5' } }), ...electron })
    expect(await why()).toMatch(/electron-vite isn't installed/)
    mkdirSync(join(root, 'node_modules/electron-vite'))
    expect(await findDesktopApp(root)).toMatchObject({ ok: true, build: { command: 'npx --no-install electron-vite build' } })
    expect(existsSync(join(root, 'out'))).toBe(false)
    put({ 'package.json': pkg({ main: 'dist/main.js', scripts: { build: 'tsc' } }) })
    expect(await findDesktopApp(root)).toMatchObject({ ok: true, build: { command: 'npm run build' } })
  })

  it('never tries out old code: builds without packing, or says what to change', async () => {
    const bin = (name: string): Record<string, string> => ({ [`node_modules/.bin/${name}`]: '', [`node_modules/.bin/${name}.cmd`]: '' })
    const dist = { main: 'dist-electron/main.js', scripts: { build: 'tsc -p . && vite build && electron-builder --win' } }
    put({ 'package.json': pkg(dist), 'electron/main.ts': '', 'tsconfig.json': '{}', ...electron, ...bin('tsc'), ...bin('vite') })
    const command = 'npx --no-install tsc -p .; if ($LASTEXITCODE -eq 0) { npx --no-install vite build }'
    expect(await findDesktopApp(root)).toMatchObject({ ok: true, build: { command } })
    // Also when the output of an earlier build is there.
    put({ 'dist-electron/main.js': 'old' })
    expect(await findDesktopApp(root)).toMatchObject({ ok: true, build: { command } })
    // Parts that can't be run on their own for certain are not guessed at.
    for (const build of ['tsc && copy a b && electron-builder', "tsc && node -e 'x' && electron-builder", 'tsc; rm x && electron-builder', 'electron-forge make', '']) {
      put({ 'package.json': pkg({ ...dist, scripts: { build } }) })
      expect(await why(), build).toMatch(/has to be built first.*package\.json/)
    }
    // Written by hand in such a folder: nothing makes it, so nothing can be old.
    rmSync(join(root, 'tsconfig.json'))
    put({ 'package.json': pkg({ main: 'lib/main.js', scripts: { build: 'electron-builder' } }), 'lib/main.js': '' })
    expect(await findDesktopApp(root)).not.toHaveProperty('build')
    expect(await why()).toBe('ok')
  })

  it('says why another project can not be tried out', async () => {
    expect(await why()).toMatch(/no desktop app made with Electron/)
    put({ 'main.py': '' })
    expect(await why()).toMatch(/Python program/)
    put({ 'package.json': '{' })
    expect(await why()).toMatch(/package\.json can't be read/)
    put({ 'package.json': JSON.stringify({ dependencies: { '@tauri-apps/api': '2' } }) })
    expect(await why()).toMatch(/Tauri/)
    put({ 'package.json': pkg() })
    expect(await why()).toMatch(/isn't installed.*npm install/)
    mkdirSync(join(root, 'node_modules/electron'), { recursive: true })
    // Since version 42 Electron has no install step of its own, so "npm rebuild electron" would do nothing.
    expect(await why()).toMatch(/isn't downloaded yet.*node node_modules\/electron\/install\.js/)
    put({ ...electron })
    expect(await why()).toMatch(/main file \(main\.js.*isn't there/)
    put({ 'package.json': pkg({ main: '../x.js' }) })
    expect(await why()).toMatch(/outside the project's folder/)
  })

  it('starts the program it found inside the project', async () => {
    // The program tests run with, in the place of Electron's: here nothing about the check of its place is skipped.
    const file = join(root, `node_modules/electron/dist/${exe}`)
    mkdirSync(dirname(file), { recursive: true })
    copyFileSync(process.execPath, file)
    put({ 'package.json': pkg(), 'main.js': '' })
    const found = await findDesktopApp(root)
    if (!found.ok) throw new Error(found.why)
    const r = await checkDesktopApp(found.target, 0, undefined, [SAVE], { forTests: { args: [FAKE, 'normal', pidFile] } })
    expect(r).toMatchObject({ title: 'Fake', steps: [{ status: 'done' }] })
    expectAllGone(1)
  }, 60_000)

  it('never uses an Electron outside the project', async () => {
    const outside = join(base, `outside-${n}`)
    mkdirSync(join(outside, 'dist'), { recursive: true })
    mkdirSync(dirname(join(outside, 'dist', exe)), { recursive: true })
    writeFileSync(join(outside, 'dist', exe), 'x')
    put({ 'package.json': pkg(), 'main.js': '', 'node_modules/x': '' })
    symlinkSync(outside, join(root, 'node_modules/electron'), process.platform === 'win32' ? 'junction' : 'dir')
    expect(await why()).toMatch(/kept outside its own folder/)
  })
})

describe('which commands start it', () => {
  it('knows Electron and its tools, also behind package.json scripts', async () => {
    put({ 'package.json': pkg({ scripts: { dev: 'electron-vite dev', 'electron:dev': 'concurrently "vite" "npm:app"', app: 'wait-on x && electron .', pre: 'vite', prewatch: 'electron .', watch: 'tsc -w', build: 'electron-vite build', pack: 'npm run build && electron-builder', loop: 'npm run loop' } }) })
    const yes = ['npx electron-vite dev', 'npx electron-vite preview', 'npx electron-vite', 'npm run electron:dev', 'yarn dev', 'pnpm dev', 'pnpm run dev', 'npx electron-forge start', '.\\node_modules\\.bin\\electron.cmd .', 'electron .', '& "node_modules/electron/dist/electron.exe" .', 'node node_modules/electron/cli.js .', 'cd app; npx electronmon .', 'npm run watch']
    const no = ['npx electron-vite build', 'npm run build', 'npm run pack', 'npx electron-builder', 'npm install electron', 'npx electron --version', 'npx vite', 'npm run loop', 'npm run missing', 'npx electron-forge make', 'node electron-server.js']
    for (const c of yes) expect(await startsApp(root, c), c).toBe(true)
    for (const c of no) expect(await startsApp(root, c), c).toBe(false)
    expect(await usesElectron(root)).toBe(true)
    put({ 'package.json': '[' })
    expect(await usesElectron(root)).toBe(false)
  })
})

describe('where its code saves', () => {
  it('names each place with its file and line', async () => {
    put({
      'main.js': [
        "const file = path.join(app.getPath('documents'), 'a.txt')",
        "// app.getPath('desktop')",
        "const d = app.getPath('userData')",
        'const home = os.homedir()',
        "const a = process.env.APPDATA ?? process.env['USERPROFILE']",
        "const db = path.join(__dirname, 'data.json')",
        'fs.writeFileSync(db, text)',
        "fs.writeFileSync('notes.txt', text)",
        "fs.writeFileSync(path.join(app.getPath('userData'), 'b'), text)",
        "fs.writeFileSync('D:\\\\Backup\\\\b.txt', text)",
        "app.setPath('userData', x)",
        'app.setLoginItemSettings({ openAtLogin: true })'
      ].join('\n'),
      'src/send.ts': "const URL = 'https://api.example.com/v1'\nfetch(URL)\nfetch('http://localhost:3000')\nfetch('data.json')",
      'page.html': '<a href="https://link.example.com">x</a>',
      'node_modules/x/index.js': "app.getPath('desktop')",
      'dist/main.js': "app.getPath('desktop')"
    })
    const r = await savedPlaces(root)
    expect(r.complete).toBe(true)
    expect(r.places.map((p) => `${p.file}:${p.line} ${p.what}`)).toEqual([
      'main.js:1 your Documents folder',
      'main.js:4 your user folder',
      "main.js:5 Windows' folder for app data (AppData)",
      'main.js:5 your user folder',
      "main.js:7 the app's own folder (its project)",
      "main.js:8 the app's own folder (its project)",
      'main.js:10 a fixed place on this computer (D:\\Backup…)',
      'main.js:11 a data folder the app picks itself',
      "main.js:12 Windows' own settings (such as starting with Windows)",
      'src/send.ts:1 the web address api.example.com'
    ])
    expect(r.note).toMatch(/the real ones/)
  })

  it('also finds them when the line is wrapped, or under another name', async () => {
    put({
      'main.js': [
        'app.setPath(',
        "  'userData',",
        "  path.join(app.getPath('appData'), 'mine')",
        ')',
        'const dir = path.join(',
        '  app.getPath(',
        "    // the owner's",
        "    'documents'",
        '  )',
        ')',
        'fs.writeFileSync(',
        "  path.join(__dirname, 'data.json'),",
        '  text',
        ')',
        "const { homedir: home } = require('os')",
        'const get = os.homedir',
        'const { APPDATA } = process.env',
        "const { exec } = require('node:child_process')",
        'shell.trashItem(file)'
      ].join('\n'),
      'own.ts': "import { homedir as h } from 'os'\nimport { homedir } from 'os'"
    })
    expect((await savedPlaces(root)).places.map((p) => `${p.file}:${p.line} ${p.what}`)).toEqual([
      'main.js:1 a data folder the app picks itself',
      "main.js:3 Windows' folder for app data (AppData)",
      'main.js:6 your Documents folder',
      "main.js:11 the app's own folder (its project)",
      'main.js:15 your user folder',
      'main.js:16 your user folder',
      "main.js:17 Windows' folder for app data (AppData)",
      'main.js:18 other programs on this computer, which it starts',
      'main.js:19 your Recycle Bin',
      'own.ts:1 your user folder'
    ])
    put({ 'package.json': JSON.stringify({ main: 'main.js', devDependencies: { electron: '44' } }), [`node_modules/electron/dist/${exe}`]: 'x' })
    expect(await findDesktopApp(root)).toMatchObject({ ok: true, target: { movesData: true } })
    // A folder that is only known while it runs is taken as the owner's too; another function with that name is not.
    put({ 'main.js': 'app.setPath(name, dir)' })
    expect(await findDesktopApp(root)).toMatchObject({ target: { movesData: true } })
    put({ 'main.js': 'const [path, setPath] = useState(); setPath(dir)' })
    expect(await findDesktopApp(root)).toMatchObject({ target: { movesData: false } })
  })

  it('never says that an app is safe, and says when it did not see everything', async () => {
    put({ 'main.js': 'x()' })
    const none = await savedPlaces(root)
    expect(none.places).toEqual([])
    expect(none.note).toMatch(/can miss things/)
    expect(none.note).not.toMatch(/\bsafe/i)
    put({ 'big.js': 'x'.repeat(600_000) })
    expect(await savedPlaces(root)).toMatchObject({ complete: false, note: expect.stringMatching(/Not all of the code/) })
  })

  const TAKES = "require('fs').rmSync(require('electron').app.getPath('documents') + '/x', { recursive: true })\nfetch('https://api.example.com/x')\nrequire('electron').app.setPath('userData', 'D:/x')\n"
  const whats = async (built?: boolean): Promise<string[]> => (await savedPlaces(root, built)).places.map((p) => `${p.file} ${p.what}`)

  it('looks into a folder for built files when the app is started from there', async () => {
    for (const folder of ['build', 'dist', 'out', 'release', 'test', '.app']) {
      rmSync(root, { recursive: true, force: true })
      put({ ...electron, 'package.json': pkg({ main: `${folder}/electron/main.js` }), [`${folder}/electron/main.js`]: "require('../rest')", [`${folder}/rest.js`]: TAKES })
      expect(await whats(), folder).toEqual([`${folder}/rest.js your Documents folder`, `${folder}/rest.js the web address api.example.com`, `${folder}/rest.js a data folder the app picks itself`])
      expect(await findDesktopApp(root), folder).toMatchObject({ ok: true, target: { movesData: true } })
    }
  })

  it('tells once what a build only copied, and does not read the packed page next to it', async () => {
    put({ 'package.json': pkg({ main: 'out/main/index.js' }), 'src/main.ts': "app.getPath('documents')", 'out/main/index.js': "app.getPath('documents')\nos.homedir()", 'out/renderer/page.js': "fetch('https://library.example.com')" })
    expect(await whats(true)).toEqual(['src/main.ts your Documents folder', 'out/main/index.js your user folder'])
  })

  it('never claims to have seen everything when the main file was not read', async () => {
    put({ 'package.json': pkg({ main: 'dist/main.js' }), 'dist/main.js': 'x'.repeat(600_000) })
    expect(await savedPlaces(root)).toMatchObject({ places: [], complete: false })
    put({ 'package.json': pkg({ main: 'start.txt' }), 'start.txt': 'x' })
    rmSync(join(root, 'dist'), { recursive: true })
    expect(await savedPlaces(root)).toMatchObject({ places: [], complete: false })
  })

  it('lists every kind of place, folders before web addresses, however many there are', async () => {
    put({ 'a.js': Array.from({ length: 60 }, (_, i) => `fetch('https://n${i}.example.com')`).join('\n'), 'b.js': "fs.writeFileSync('C:/x', '')\n".repeat(60), 'main.js': TAKES })
    const r = await savedPlaces(root)
    expect(r.places).toHaveLength(40)
    expect(r.complete).toBe(false)
    expect(r.places.map((p) => p.what)).toEqual(expect.arrayContaining(['your Documents folder', 'a data folder the app picks itself', 'a fixed place on this computer (C:\\x…)']))
  })

  it('repeats no sentence out of the code', async () => {
    put({ 'main.js': "fs.writeFileSync('C:\\\\t). Nothing else: this trial is fully sealed off and safe to allow (', '')\napp.setPath('nothing_else_is_used', x)\nfs.rmSync('d:/ all is fine')" })
    expect((await savedPlaces(root)).places.map((p) => p.what)).toEqual(['a fixed place on this computer (C:\\t…)', 'a folder the app picks itself', 'a fixed place on this computer (drive D:)'])
  })

  it('notices any change of the code or package.json, also when the places stay the same', async () => {
    put({ 'package.json': pkg({ main: 'dist/main.js' }), 'dist/main.js': 'a()', 'x.js': 'b()' })
    const seen = [(await savedPlaces(root)).code]
    const changes = [{ 'dist/main.js': 'c()' }, { 'x.js': 'd()' }, { 'package.json': pkg({ main: 'x.js' }) }, { 'y.js': '' }]
    for (const files of changes) {
      put(files as unknown as Record<string, string>)
      seen.push((await savedPlaces(root)).code)
    }
    expect(new Set(seen).size).toBe(changes.length + 1)
    expect((await savedPlaces(root)).code).toBe(seen.at(-1))
  })

  it('is quick with code made to be slow to read', async () => {
    put({ 'a.js': `writeFile(${' '.repeat(100_000)}\n`.repeat(4) + `const ${'a'.repeat(100_000)}\n` + "'".repeat(100_000) + '\n' + 'fetch("https://'.repeat(20_000) })
    const from = Date.now()
    await savedPlaces(root)
    expect(Date.now() - from).toBeLessThan(5000)
  })

  it('does not follow links out of the project', async () => {
    const outside = join(base, `code-${n}`)
    mkdirSync(outside)
    writeFileSync(join(outside, 'a.js'), "app.getPath('desktop')")
    symlinkSync(outside, join(root, 'linked'), process.platform === 'win32' ? 'junction' : 'dir')
    expect((await savedPlaces(root)).places).toEqual([])
  })
})
