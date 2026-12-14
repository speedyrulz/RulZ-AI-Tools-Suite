import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import {
  assignProcesses,
  browserUrl,
  busyFromStatus,
  chooseBrowserPort,
  descendantsOf,
  dirDepth,
  excludeSelf,
  gb,
  gpuErrorText,
  gpuNote,
  insideDir,
  isBusyGpu,
  leftRunningText,
  memoryText,
  parseBusy,
  parseNvidiaCsv,
  parseProcessLines,
  parseProcessTable,
  portFromCommandLine,
  portFromProcesses,
  portFromSettings,
  readStatusAnswer,
  statusPageAnswers,
  stillThere,
  stopTargets,
  stopWarning,
  targetUsable,
  usableDir,
  type ProcInfo,
  type RunTarget
} from '@shared/running'
import { tileMenu } from '@shared/tileMenu'
import type { AppView, GpuStatus } from '@shared/types'
import { likePattern, listingScript, psString } from '../src/main/process'

const proc = (pid: number, ppid: number, path: string, cmd = '', window = false, created = ''): ProcInfo => ({
  pid,
  ppid,
  path,
  cmd,
  window,
  created
})
const D = 'C:\\Apps\\RulzTrainer'
const managed = (id: string, dir: string): RunTarget => ({ id, dir, managed: true, exe: null })
const external = (id: string, dir: string, exe: string | null): RunTarget => ({ id, dir, managed: false, exe })

describe('ports from command lines', () => {
  it('reads --port N, --port=N and -Port N', () => {
    expect(portFromCommandLine('pythonw.exe rulz_tray.py --name "x" --port 7870 --log a')).toBe(7870)
    expect(portFromCommandLine('python.exe webui.py --port=7871 --open')).toBe(7871)
    expect(portFromCommandLine('powershell.exe -File start_app.ps1 -Port 8001 -Hidden')).toBe(8001)
    expect(portFromCommandLine('x --port 8775')).toBe(8775)
  })
  it('ignores a missing, odd or out-of-range port', () => {
    expect(portFromCommandLine('python.exe webui.py --open')).toBeNull()
    expect(portFromCommandLine('python.exe webui.py --port abc')).toBeNull()
    expect(portFromCommandLine('python.exe webui.py --port 0')).toBeNull()
    expect(portFromCommandLine('python.exe webui.py --port 70000')).toBeNull()
    expect(portFromCommandLine('python.exe webui.py --portal 7000')).toBeNull()
  })
  it('takes the port from the tray program, then from its server, and from nothing else', () => {
    const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7871')
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7872 -- python.exe webui.py')
    expect(portFromProcesses([server, tray])).toBe(7872)
    // Without a port of its own the tray's server (its direct child) is asked.
    const quiet = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    expect(portFromProcesses([server, quiet])).toBe(7871)
    expect(portFromProcesses([proc(3, 0, `${D}\\x.exe`, 'x.exe')])).toBeNull()
  })
  it('ignores a --port on a training run, a helper or any other program of the folder', () => {
    const quiet = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py')
    const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m train --port 29500')
    const stray = proc(4, 99, `${D}\\venv\\Scripts\\python.exe`, 'python.exe other.py --port 9999')
    expect(portFromProcesses([quiet, server, run, stray])).toBeNull()
  })
  it('started with --console (no tray): the server is the program nothing else in the folder started', () => {
    const server = proc(2, 99, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7871')
    const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m train --port 29500')
    expect(portFromProcesses([run, server])).toBe(7871)
    // The run is the server's child: only the server's own port counts, even when it names none.
    expect(portFromProcesses([run, { ...server, cmd: 'python.exe webui.py' }])).toBeNull()
  })
  it('a program from outside the folder never names the port', () => {
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    expect(portFromProcesses([tray, { ...proc(5, 1, 'C:\\Chrome\\chrome.exe', 'chrome --port 1234'), outside: true }])).toBeNull()
  })
  it('port order: command line, then saved setting, then the default', () => {
    expect(chooseBrowserPort(7872, 9000, 7870)).toBe(7872)
    expect(chooseBrowserPort(null, 9000, 7870)).toBe(9000)
    expect(chooseBrowserPort(null, null, 7870)).toBe(7870)
  })
  it('reads the saved port only when it is a valid whole number', () => {
    expect(portFromSettings('{"port": 8800, "x": 1}')).toBe(8800)
    expect(portFromSettings('{"port": "8800"}')).toBeNull()
    expect(portFromSettings('{"port": 99999}')).toBeNull()
    expect(portFromSettings('not json')).toBeNull()
    expect(portFromSettings(null)).toBeNull()
  })
  it('only ever builds a 127.0.0.1 address', () => {
    expect(browserUrl(7870)).toBe('http://127.0.0.1:7870/')
  })
  it('every default port in the catalog is the one the app starts on', () => {
    const ports = Object.fromEntries(CATALOG.filter((a) => a.webui).map((a) => [a.id, a.webui!.port]))
    expect(ports).toEqual({
      'rulz-trainer': 7870,
      'music-trainer': 7880,
      'llm-trainer': 7890,
      'trainer-optimizer': 8775,
      'model-library': 8785,
      'rulz-image-crawler': 8000,
      'hf-manager': 8765
    })
  })
})

describe('the process listing', () => {
  it('parses JSON lines and skips anything else', () => {
    const out = [
      '{"p":10,"q":1,"x":"C:\\\\a\\\\b.exe","c":"b.exe --port 5","w":1,"d":"2026-12-14T10:00:00.0000000Z"}',
      'garbage',
      '{"p":"x"}',
      '{"p":11,"q":10,"x":"C:\\\\a\\\\c.exe","c":null,"w":0}'
    ].join('\r\n')
    expect(parseProcessLines(out)).toEqual([
      { pid: 10, ppid: 1, path: 'C:\\a\\b.exe', cmd: 'b.exe --port 5', window: true, created: '2026-12-14T10:00:00.0000000Z' },
      { pid: 11, ppid: 10, path: 'C:\\a\\c.exe', cmd: '', window: false, created: '' }
    ])
    expect(parseProcessLines(null)).toEqual([])
  })
  it('reads the table of all programs and finds what the app started outside its folder', () => {
    const table = parseProcessTable(['T\t20\t10\t2026-12-14T10:00:01Z\tC:\\Chrome\\chrome.exe', 'T\t21\t20\t\tC:\\Chrome\\gpu.exe', 'T\tx\t1\t\tC:\\bad.exe', 'T\t30\t1\t\t', 'noise'].join('\r\n'))
    expect(table.map((p) => [p.pid, p.ppid, p.created])).toEqual([
      [20, 10, '2026-12-14T10:00:01Z'],
      [21, 20, '']
    ])
    const inside = [proc(10, 1, 'C:\\a\\b.exe')]
    expect(descendantsOf(inside, [...table, proc(40, 99, 'C:\\other.exe')]).map((p) => p.pid)).toEqual([20, 21])
    expect(descendantsOf(inside, [])).toEqual([])
  })
  it('matches folders ignoring case and slashes, and not a sibling with the same start', () => {
    expect(insideDir('c:/apps/rulztrainer/venv/python.exe', D)).toBe(true)
    expect(insideDir('C:\\Apps\\RulzTrainer2\\x.exe', D)).toBe(false)
    expect(insideDir('C:\\Apps\\RulzTrainer.exe', D)).toBe(false)
  })
  it('gives each program to the deepest app folder', () => {
    const by = assignProcesses(
      [proc(1, 0, 'C:\\A\\B\\x.exe'), proc(2, 0, 'C:\\A\\B\\inner\\y.exe'), proc(3, 0, 'C:\\Other\\z.exe')],
      [managed('outer', 'C:\\A\\B'), managed('inner', 'C:\\A\\B\\inner')]
    )
    expect(by.get('outer')?.map((p) => p.pid)).toEqual([1])
    expect(by.get('inner')?.map((p) => p.pid)).toEqual([2])
    expect(by.size).toBe(2)
  })
  it('does not look in a drive root', () => {
    expect(usableDir('C:\\')).toBe(false)
    expect(usableDir('C:')).toBe(false)
    expect(usableDir(null)).toBe(false)
    expect(usableDir('C:\\Apps\\x')).toBe(true)
  })
  it('a launcher-installed folder must lie two levels below a drive', () => {
    expect(dirDepth('C:\\')).toBe(0)
    expect(dirDepth('C:\\Apps')).toBe(1)
    expect(dirDepth('c:/Apps/Trainer/')).toBe(2)
    expect(dirDepth('\\\\pc\\share\\Apps')).toBe(1)
    expect(targetUsable(managed('a', 'C:\\Apps'))).toBe(false)
    expect(targetUsable(managed('a', 'C:\\Apps\\Trainer'))).toBe(true)
    expect(targetUsable(external('a', 'C:\\Apps', 'C:\\Apps\\a.exe'))).toBe(true)
    expect(assignProcesses([proc(1, 0, 'C:\\Apps\\x.exe')], [managed('a', 'C:\\Apps')]).size).toBe(0)
  })
  it('builds the same script for every folder: the folders go in the environment, as JSON', () => {
    expect(likePattern("C:\\It's [x]\\100%\\")).toBe("C:\\\\It\\'s _x]\\\\100_\\\\%")
    const script = listingScript(false)
    expect(script).toBe(listingScript(false))
    expect(script.match(/Get-CimInstance/g)).toHaveLength(1)
    expect(script).toContain('$env:RULZ_DIRS | ConvertFrom-Json')
    expect(script).toContain(' OR ')
    expect(script).not.toContain('Get-Process')
    expect(script).not.toMatch(/C:/)
    const detailed = listingScript(true)
    expect(detailed).toContain('Get-Process')
    expect(detailed.match(/Get-CimInstance/g)).toHaveLength(2)
  })
  it('doubles every quote character PowerShell reads as a single quote', () => {
    const q = String.fromCharCode(0x2018, 0x2019, 0x201a, 0x201b)
    expect(psString("it's")).toBe("'it''s'")
    expect(psString(`a${q}b`)).toBe(`'a${q[0]}${q[0]}${q[1]}${q[1]}${q[2]}${q[2]}${q[3]}${q[3]}b'`)
    const evil = `x${String.fromCharCode(0x2019)}; Write-Host pwned; ${String.fromCharCode(0x2019)}`
    // Every typographic quote is doubled, so none ends the string.
    expect(psString(evil)).toBe(`'x${String.fromCharCode(0x2019)}${String.fromCharCode(0x2019)}; Write-Host pwned; ${String.fromCharCode(0x2019)}${String.fromCharCode(0x2019)}'`)
  })
})

describe('whose programs they are', () => {
  const exe = 'C:\\Program Files\\Tool\\tool.exe'
  const t = external('tool', 'C:\\Program Files\\Tool', exe)
  it('an install made outside the launcher owns its own program file and its in-folder descendants only', () => {
    const procs = [
      proc(1, 0, exe),
      proc(2, 1, 'C:\\Program Files\\Tool\\helper.exe'),
      proc(3, 2, 'C:\\Program Files\\Tool\\bin\\deep.exe'),
      proc(4, 0, 'C:\\Program Files\\Tool\\updater.exe'),
      proc(5, 4, 'C:\\Program Files\\Tool\\child-of-updater.exe'),
      proc(6, 1, 'C:\\Elsewhere\\started-by-tool.exe')
    ]
    expect(assignProcesses(procs, [t]).get('tool')?.map((p) => p.pid)).toEqual([1, 2, 3])
  })
  it('the program file matches ignoring case and slash direction', () => {
    expect(assignProcesses([proc(1, 0, 'c:/program files/tool/TOOL.EXE')], [t]).get('tool')?.map((p) => p.pid)).toEqual([1])
  })
  it('an outside install that starts from a batch file owns nothing', () => {
    expect(assignProcesses([proc(1, 0, 'C:\\Program Files\\Tool\\python.exe')], [external('tool', 'C:\\Program Files\\Tool', null)]).size).toBe(0)
  })
  it('a launcher-installed app owns everything under its folder', () => {
    const procs = [proc(1, 0, 'D:\\Apps\\T\\venv\\python.exe'), proc(2, 0, 'D:\\Apps\\T2\\python.exe')]
    expect(assignProcesses(procs, [managed('t', 'D:\\Apps\\T')]).get('t')?.map((p) => p.pid)).toEqual([1])
  })
  it('never counts the launcher, what it started, or any program of its own file', () => {
    const own = 'C:\\Apps\\RulZ\\RulZ AI Tools.exe'
    const procs = [
      proc(100, 1, own),
      proc(101, 100, 'C:\\Apps\\RulZ\\helper.exe'),
      proc(102, 101, 'C:\\Apps\\RulZ\\grandchild.exe'),
      proc(103, 5, own),
      proc(200, 1, 'C:\\Apps\\RulZ\\other-app.exe')
    ]
    expect(excludeSelf(procs, { pid: 100, exe: own }).map((p) => p.pid)).toEqual([200])
    // An app the launcher started on purpose stays, with what it started.
    procs.push(proc(104, 100, 'C:\\Apps\\RulZ\\app.exe'), proc(105, 104, 'C:\\Apps\\RulZ\\app-child.exe'))
    expect(excludeSelf(procs, { pid: 100, exe: own, keep: [104] }).map((p) => p.pid)).toEqual([200, 104, 105])
  })
})

describe('what Stop touches', () => {
  const tray = proc(1, 99, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7870 --')
  const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7870')
  const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m rulztrainer.train')
  it('a browser app: every program of the folder, one by one, the tray first (no taskkill /T)', () => {
    expect(stopTargets('browser', [server, run, tray], false)).toEqual({ close: [], kill: [1, 2, 3] })
  })
  it('a browser app started with --console: the same, without a tray', () => {
    expect(stopTargets('browser', [server, run], false)).toEqual({ close: [], kill: [2, 3] })
  })
  it('a window app: close the programs with windows; force ends every program of the folder', () => {
    const main = proc(10, 99, 'C:\\E\\app.exe', 'app.exe', true)
    const helper = proc(11, 10, 'C:\\E\\app.exe', 'app.exe --type=gpu')
    expect(stopTargets('window', [main, helper], false)).toEqual({ close: [10], kill: [] })
    expect(stopTargets('window', [main, helper], true)).toEqual({ close: [], kill: [10, 11] })
  })
  it('a window app with no window of its own is asked through its roots', () => {
    expect(stopTargets('window', [proc(5, 99, 'C:\\E\\a.exe')], false).close).toEqual([5])
  })
  it('never plans a program from outside the folder', () => {
    const chrome = { ...proc(50, 1, 'C:\\Chrome\\chrome.exe'), outside: true }
    expect(stopTargets('browser', [tray, chrome], false).kill).toEqual([1])
    expect(stopTargets('window', [proc(5, 99, 'C:\\E\\a.exe', '', true), chrome], true).kill).toEqual([5])
  })
  it('ends only a program that is still the one found: same id, program file and start time', () => {
    const was = [proc(1, 0, 'C:\\E\\a.exe', '', false, 't1'), proc(2, 0, 'C:\\E\\b.exe', '', false, 't1'), proc(3, 0, 'C:\\E\\c.exe', '', false, 't1'), proc(4, 0, 'C:\\E\\d.exe', '', false, 't1')]
    const now = [
      proc(1, 0, 'c:\\e\\A.EXE', '', false, 't1'), // the same
      proc(2, 0, 'C:\\E\\b.exe', '', false, 't2'), // the id was handed out again
      proc(3, 0, 'C:\\Other\\c.exe', '', false, 't1') // another program under the same id
      // 4 has ended
    ]
    expect(stillThere([1, 2, 3, 4, 5], was, now)).toEqual([1])
  })
  it('names what was left running', () => {
    expect(leftRunningText(['chrome.exe', 'ollama.exe', 'chrome.exe'])).toBe('left running: chrome.exe, ollama.exe')
    expect(leftRunningText([])).toBeNull()
  })
})

describe('the status page', () => {
  it('reads a JSON answer', () => {
    expect(readStatusAnswer(200, '{"busy": true, "what": "Training"}')).toEqual({ status: 200, json: true, busy: 'Training' })
    expect(readStatusAnswer(200, '{"busy": false}')).toEqual({ status: 200, json: true, busy: null })
    expect(readStatusAnswer(200, '<html>hi</html>')).toEqual({ status: 200, json: false, busy: null })
    expect(readStatusAnswer(404, '[1]').json).toBe(false)
  })
  it('a guessed port counts as the app only when the status page is 200 with JSON', () => {
    expect(statusPageAnswers(readStatusAnswer(200, '{"busy": false}'))).toBe(true)
    expect(statusPageAnswers(readStatusAnswer(404, '{"busy": false}'))).toBe(false)
    expect(statusPageAnswers(readStatusAnswer(200, 'ok'))).toBe(false)
    expect(statusPageAnswers(null)).toBe(false)
  })
  it('on a port from the command line a missing route is idle; on a guessed port it is unknown', () => {
    const none = readStatusAnswer(404, 'Not found')
    const text = readStatusAnswer(200, 'ok')
    expect(busyFromStatus(none, true)).toEqual({ busy: null, unknown: false })
    expect(busyFromStatus(text, true)).toEqual({ busy: null, unknown: false })
    expect(busyFromStatus(none, false)).toEqual({ busy: null, unknown: true })
    expect(busyFromStatus(text, false)).toEqual({ busy: null, unknown: true })
    expect(busyFromStatus(null, true)).toEqual({ busy: null, unknown: true })
    expect(busyFromStatus(readStatusAnswer(500, 'oops'), true).unknown).toBe(true)
    expect(busyFromStatus(readStatusAnswer(200, '{"busy": true, "what": "Training"}'), false)).toEqual({ busy: 'Training', unknown: false })
  })
})

describe('the Stop question', () => {
  const trainer = CATALOG.find((a) => a.id === 'rulz-trainer')!
  const grid = CATALOG.find((a) => a.id === 'image-grid')!
  it('reads the status page: busy only on {"busy": true}', () => {
    expect(parseBusy('{"busy": true, "what": "Training run"}')).toBe('Training run')
    expect(parseBusy('{"busy": true}')).toBe('Work')
    expect(parseBusy('{"busy": false, "what": "x"}')).toBeNull()
    expect(parseBusy('<html>404</html>')).toBeNull()
    expect(parseBusy(null)).toBeNull()
  })
  it('a busy trainer says the run ends and work since the checkpoint is lost', () => {
    const w = stopWarning(trainer, { kind: 'browser', busy: 'Training', statusUnknown: false })
    expect(w.work).toMatch(/Training is still running/)
    expect(w.work).toMatch(/last saved checkpoint is lost/)
  })
  it('an idle browser app has no work warning; one whose status is unknown warns if it is a long-job app', () => {
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: false }).work).toBeNull()
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: true }).work).toMatch(/did not say/)
  })
  it('the force warning is stronger for long-job and GPU apps', () => {
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: false }).force).toMatch(/current step/)
    expect(stopWarning(grid, { kind: 'window', busy: null, statusUnknown: false }).force).not.toMatch(/current step/)
  })
})

describe('nvidia-smi', () => {
  it('parses the cards', () => {
    const csv = '0, NVIDIA GeForce RTX 5090, 14540, 32607, 37\r\n1, NVIDIA RTX 4090, 100, 24564, 0\r\n'
    expect(parseNvidiaCsv(csv)).toEqual([
      { index: 0, name: 'NVIDIA GeForce RTX 5090', usedMb: 14540, totalMb: 32607, load: 37 },
      { index: 1, name: 'NVIDIA RTX 4090', usedMb: 100, totalMb: 24564, load: 0 }
    ])
  })
  it('turns [N/A] into null and keeps a name with a comma', () => {
    const [a, b] = parseNvidiaCsv('0, Card, [N/A], 8192, [N/A]\n1, Big, Card, 100, 200, 5')
    expect(a).toEqual({ index: 0, name: 'Card', usedMb: null, totalMb: 8192, load: null })
    expect(b.name).toBe('Big, Card')
  })
  it('gives no cards for nothing, an error text or a failure line', () => {
    expect(parseNvidiaCsv('')).toEqual([])
    expect(parseNvidiaCsv(null)).toEqual([])
    expect(parseNvidiaCsv('NVIDIA-SMI has failed because it could not communicate with the driver.')).toEqual([])
  })
  it('the error text: a missing tool, or the first line, kept short', () => {
    expect(gpuErrorText(true, '')).toBe('No NVIDIA GPU found')
    expect(gpuErrorText(false, '\nFailed to initialize NVML\nmore')).toBe('Failed to initialize NVML')
    expect(gpuErrorText(false, 'x'.repeat(300)).length).toBeLessThan(125)
  })
  it('writes memory as GB with one decimal', () => {
    expect(gb(14540)).toBe('14.2')
    expect(memoryText({ index: 0, name: 'c', usedMb: 14540, totalMb: 32768, load: 1 })).toBe('14.2 / 32.0 GB')
    expect(memoryText({ index: 0, name: 'c', usedMb: null, totalMb: 8192, load: null })).toBe('? / 8.0 GB')
  })
})

describe('the launch note', () => {
  const card = (index: number, used: number | null, total = 32768) => ({ index, name: 'c', usedMb: used, totalMb: total, load: 0 })
  const status = (...gpus: GpuStatus['gpus']): GpuStatus => ({ gpus, error: null })
  it('shows only above half full (exactly half is fine)', () => {
    expect(isBusyGpu(card(0, 16384))).toBe(false)
    expect(isBusyGpu(card(0, 16385))).toBe(true)
    expect(gpuNote(status(card(0, 16384)), [])).toBeNull()
  })
  it('names the card and the running GPU app', () => {
    expect(gpuNote(status(card(0, 14540, 20000)), ['RulZ AI Trainer'])).toBe('GPU 0 has 14.2 GB in use; RulZ AI Trainer is running.')
    expect(gpuNote(status(card(0, 14540, 20000)), ['A', 'B'])).toBe('GPU 0 has 14.2 GB in use; A and B are running.')
    expect(gpuNote(status(card(0, 14540, 20000)), [])).toBe('GPU 0 has 14.2 GB in use.')
  })
  it('lists every busy card and skips unreadable ones', () => {
    expect(gpuNote(status(card(0, 30000), card(1, 1000), card(2, 30000)), [])).toBe('GPU 0 has 29.3 GB in use and GPU 2 has 29.3 GB in use.')
    expect(gpuNote(status(card(0, null)), [])).toBeNull()
  })
  it('says nothing without a reading or on an error', () => {
    expect(gpuNote(null, [])).toBeNull()
    expect(gpuNote({ gpus: [], error: 'No NVIDIA GPU found' }, [])).toBeNull()
  })
})

describe('the tile menu of a running app', () => {
  const view = (over: Partial<AppView>): AppView =>
    ({
      app: CATALOG[0],
      icon: '',
      screenshots: [],
      installed: {
        dir: 'C:\\x',
        launchPath: 'C:\\x\\a.bat',
        launchArgs: [],
        version: 'v1',
        method: 'zip',
        managed: true,
        installedAt: '',
        shortcuts: { desktop: null, startMenu: null },
        components: [],
        needsSetup: false
      },
      missing: false,
      latest: null,
      latestError: null,
      updateAvailable: false,
      running: false,
      job: null,
      isNew: false,
      lastUsed: null,
      ...over
    }) as AppView
  it('offers Stop while running, and Open in browser only when the page answers', () => {
    expect(tileMenu(view({ running: true }), null, true)).toEqual(['open', 'stop', 'folder', 'separator', 'remove'])
    expect(tileMenu(view({ running: true, browserUrl: 'http://127.0.0.1:7870/' }), null, true)).toEqual([
      'open',
      'browser',
      'stop',
      'folder',
      'separator',
      'remove'
    ])
    expect(tileMenu(view({}), null, true)).not.toContain('stop')
  })
})
