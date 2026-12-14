import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import {
  assignProcesses,
  browserUrl,
  busyFromStatus,
  checkConfirm,
  CONFIRM_TTL_MS,
  chooseBrowserPort,
  descendantsOf,
  dirDepth,
  excludeSelf,
  gb,
  gpuErrorText,
  gpuNote,
  foldersAround,
  insideDir,
  isBusyGpu,
  isServerEntry,
  launchTarget,
  isTray,
  leftAlone,
  leftRunningText,
  memoryText,
  parseActLines,
  parseArgs,
  parseBusy,
  parseNvidiaCsv,
  parseProcessLines,
  parseProcessTable,
  portFromCommandLine,
  portFromProcesses,
  portFromSettings,
  readStatusAnswer,
  remainingOf,
  rootProcesses,
  statusPageAnswers,
  startedBy,
  stopTargets,
  stopWarning,
  targetUsable,
  usableDir,
  type ConfirmRecord,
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
  it('takes the port from the tray program only (its server is not asked while there is a tray)', () => {
    const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7871')
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7872 -- python.exe webui.py')
    expect(portFromProcesses([server, tray], 'webui.py', [D])).toBe(7872)
    const quiet = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    expect(portFromProcesses([server, quiet], 'webui.py', [D])).toBeNull()
    expect(portFromProcesses([proc(3, 0, `${D}\\x.exe`, 'x.exe')], 'webui.py', [D])).toBeNull()
  })
  it('ignores a --port on a training run, a helper or any other program of the folder', () => {
    const quiet = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py')
    const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m train --port 29500')
    const stray = proc(4, 99, `${D}\\venv\\Scripts\\python.exe`, 'python.exe other.py --port 9999')
    expect(portFromProcesses([quiet, server, run, stray], 'webui.py', [D])).toBeNull()
  })
  it('started with --console (no tray): only the recognised server root names the port', () => {
    const server = proc(2, 99, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7871')
    const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m train --port 29500')
    const stray = proc(4, 98, `${D}\\venv\\Scripts\\python.exe`, 'python.exe other.py --port 9999')
    expect(portFromProcesses([run, server, stray], 'webui.py', [D])).toBe(7871)
    // A root that is not the app's server (not its entry) is not asked.
    expect(portFromProcesses([run, stray], 'webui.py', [D])).toBeNull()
    expect(portFromProcesses([server], undefined, [D])).toBeNull()
  })
  it('reads --port as a standalone argument only, the way Windows splits a command line', () => {
    expect(parseArgs('"C:\\a b\\py.exe" x.py --name "My --port 5 App" --port 7000')).toEqual(['C:\\a b\\py.exe', 'x.py', '--name', 'My --port 5 App', '--port', '7000'])
    expect(parseArgs('a "b \\" c" d\\\\ "e\\\\"')).toEqual(['a', 'b " c', 'd\\\\', 'e\\'])
    expect(portFromCommandLine('py.exe x.py --name "My --port 5 App"')).toBeNull()
    expect(portFromCommandLine('py.exe x.py --port=7000 --other')).toBe(7000)
    expect(portFromCommandLine('py.exe x.py --name=--port=5')).toBeNull()
  })
  it('two different ports are ambiguous: none is taken from the command line', () => {
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7870 -- python.exe webui.py --port 7999')
    expect(portFromCommandLine(tray.cmd)).toBeNull()
    expect(portFromProcesses([tray], 'webui.py', [D])).toBeNull()
    // The same port twice is not ambiguous.
    const same = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7870 -- python.exe webui.py --port=7870')
    expect(portFromProcesses([same], 'webui.py', [D])).toBe(7870)
  })
  it('a program from outside the folder never names the port', () => {
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --')
    expect(portFromProcesses([tray, { ...proc(5, 1, 'C:\\Chrome\\chrome.exe', 'chrome --port 1234'), outside: true }], 'webui.py', [D])).toBeNull()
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
  it('what runs under another install nested inside an app folder never goes to the outer app, even when the nested one cannot be recognised', () => {
    const outer = managed('outer', 'D:\\Apps\\Suite')
    const procs = [proc(1, 0, 'D:\\Apps\\Suite\\venv\\python.exe'), proc(2, 0, 'D:\\Apps\\Suite\\sub\\tool\\x.exe')]
    // The nested install is only a folder (a located .bat install): it is in `installs`, not in `targets`.
    const installs = [
      { id: 'outer', dirs: ['D:\\Apps\\Suite'] },
      { id: 'nested', dirs: ['D:\\Apps\\Suite\\sub\\tool'] }
    ]
    expect(assignProcesses(procs, [outer], installs).get('outer')?.map((p) => p.pid)).toEqual([1])
    // Without the reservation it would have both.
    expect(assignProcesses(procs, [outer]).get('outer')?.map((p) => p.pid)).toEqual([1, 2])
    expect(foldersAround(outer, installs)).toEqual({ shared: false, nested: ['D:\\Apps\\Suite\\sub\\tool'] })
  })
  it('the real folder must be deep enough too: a link in a deep place that points at a drive top is refused', () => {
    expect(targetUsable({ dir: 'D:\\Apps\\Link\\App', managed: true, canonical: 'D:\\Real\\App' })).toBe(true)
    expect(targetUsable({ dir: 'D:\\Apps\\Link\\App', managed: true, canonical: 'D:\\Apps' })).toBe(false)
    expect(targetUsable({ dir: 'D:\\Apps\\Link\\App', managed: true, canonical: 'D:\\' })).toBe(false)
    expect(targetUsable({ dir: 'D:\\Tool', managed: false, canonical: 'D:\\' })).toBe(false)
    expect(targetUsable({ dir: 'D:\\Tool', managed: false, canonical: 'D:\\Real' })).toBe(true)
  })
  it('two installs in one folder cannot be told apart: neither gets a program', () => {
    const a = managed('a', 'D:\\Apps\\One')
    const b = external('b', 'D:\\Apps\\One', 'D:\\Apps\\One\\b.exe')
    const installs = [
      { id: 'a', dirs: ['D:\\Apps\\One'] },
      { id: 'b', dirs: ['d:/apps/one/'] }
    ]
    expect(foldersAround(a, installs).shared).toBe(true)
    expect(foldersAround(b, installs).shared).toBe(true)
    expect(assignProcesses([proc(1, 0, 'D:\\Apps\\One\\b.exe'), proc(2, 0, 'D:\\Apps\\One\\x.exe')], [a, b], installs).size).toBe(0)
  })
  it('a program is matched under either spelling of the folder (a link and its real path)', () => {
    const t: RunTarget = { ...managed('a', 'D:\\Link\\App'), aliases: ['E:\\Real\\App'], canonical: 'E:\\Real\\App' }
    const procs = [proc(1, 0, 'D:\\Link\\App\\x.exe'), proc(2, 0, 'E:\\Real\\App\\y.exe'), proc(3, 0, 'E:\\Real\\Other\\z.exe')]
    expect(assignProcesses(procs, [t]).get('a')?.map((p) => p.pid)).toEqual([1, 2])
    const ext: RunTarget = { ...external('e', 'D:\\Link\\Tool', 'D:\\Link\\Tool\\t.exe'), aliases: ['E:\\Real\\Tool'], exeAliases: ['E:\\Real\\Tool\\t.exe'] }
    expect(assignProcesses([proc(5, 0, 'E:\\Real\\Tool\\t.exe'), proc(6, 5, 'E:\\Real\\Tool\\h.exe')], [ext]).get('e')?.map((p) => p.pid)).toEqual([5, 6])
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
  const stray = proc(9, 99, `${D}\\venv\\Scripts\\python.exe`, 'python.exe other_tool.py')
  const pids = (list: ProcInfo[]): number[] => list.map((p) => p.pid)

  it('a browser app with a tray: the tray and what it started in the folder, tray first (no taskkill /T)', () => {
    const plan = stopTargets('browser', [server, run, tray, stray], false, 'webui.py', [D])
    expect(pids(plan.kill)).toEqual([1, 2, 3])
    expect(pids(plan.scope)).toEqual([1, 2, 3])
    expect(plan.close).toEqual([])
    // Independent programs of the folder are left alone, and named.
    expect(pids(plan.others)).toEqual([9])
  })
  it('without a tray: only the recognised server and what it started', () => {
    const plan = stopTargets('browser', [server, run, stray], false, 'webui.py', [D])
    expect(pids(plan.kill)).toEqual([2, 3])
    expect(pids(plan.others)).toEqual([9])
    // An app whose server is not recognised by its entry: nothing is planned.
    expect(stopTargets('browser', [server, run, stray], false, '-m something_else', [D]).scope).toEqual([])
    expect(stopTargets('browser', [server, run, stray], false, undefined, [D]).kill).toEqual([])
  })
  it('a -m entry is exactly the module after -m, and a script entry the first script argument in the install folder', () => {
    const py = `${D}\\venv\\Scripts\\python.exe`
    const lib = proc(4, 99, py, 'python.exe -m rulz_model_library --port 8785')
    expect(isServerEntry(lib, '-m rulz_model_library', [D])).toBe(true)
    expect(isServerEntry(lib, '-m rulz_model', [D])).toBe(false)
    expect(isServerEntry(proc(4, 99, py, 'python.exe x.py -m rulz_model_library'), '-m rulz_model_library', [D])).toBe(false)
    // A bare name counts when the program itself runs from the install folder; a path must be <folder>\entry.
    expect(isServerEntry(proc(5, 99, py, 'python.exe webui.py --x'), 'webui.py', [D])).toBe(true)
    expect(isServerEntry(proc(5, 99, py, `python.exe "${D}\\webui.py" --x`), 'webui.py', [D])).toBe(true)
    expect(isServerEntry(proc(5, 99, py, 'python.exe "C:\\Other\\webui.py" --x'), 'webui.py', [D])).toBe(false)
    expect(isServerEntry(proc(5, 99, 'C:\\Python\\python.exe', 'python.exe webui.py'), 'webui.py', [D])).toBe(false)
    expect(isServerEntry(proc(5, 99, py, 'python.exe notwebui.py'), 'webui.py', [D])).toBe(false)
    expect(isServerEntry(proc(5, 99, py, 'python.exe x.py --name webui.py.bak'), 'webui.py', [D])).toBe(false)
    // Only the first script argument is the program: another argument holding the name is not.
    expect(isServerEntry(proc(5, 99, py, 'python.exe other.py webui.py'), 'webui.py', [D])).toBe(false)
    expect(isServerEntry(proc(5, 99, py, 'python.exe --input webui.py'), 'webui.py', [D])).toBe(false)
    // A PowerShell start file (-File).
    const ps = proc(6, 99, 'C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe', `powershell.exe -ExecutionPolicy Bypass -File "${D}\\start_app.ps1" -Hidden`)
    expect(isServerEntry(ps, 'start_app.ps1', [D])).toBe(true)
  })
  it('the tray is a Python program whose first script argument is the app\'s own rulz_tray.py', () => {
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7870 --')
    expect(isTray(tray, [D])).toBe(true)
    // The full path must be <folder>\rulz_tray.py; any other folder is not this app's tray.
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, `"pythonw.exe" "${D}\\rulz_tray.py" --name x`), [D])).toBe(true)
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe "C:\\Elsewhere\\rulz_tray.py" --name x'), [D])).toBe(false)
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, `pythonw.exe "${D}\\sub\\rulz_tray.py"`), [D])).toBe(false)
    // A bare name only from a program that runs from inside the folder (its working folder is not known).
    expect(isTray(proc(1, 0, 'C:\\Python312\\pythonw.exe', 'pythonw.exe rulz_tray.py --name x'), [D])).toBe(false)
    expect(isTray(tray)).toBe(false)
    // Not Python, or only mentioning the file.
    expect(isTray(proc(1, 0, `${D}\\x.exe`, 'x.exe rulz_tray.py'), [D])).toBe(false)
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\python.exe`, 'python.exe notes.py --about rulz_tray.py'), [D])).toBe(false)
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\python.exe`, 'python.exe my_rulz_tray.py.bak'), [D])).toBe(false)
    expect(isTray(proc(1, 0, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -c "import rulz_tray.py"'), [D])).toBe(false)
  })
  it('reads the program a command line starts', () => {
    expect(launchTarget('python.exe -u webui.py --x')).toEqual({ kind: 'script', value: 'webui.py' })
    expect(launchTarget('python.exe -W ignore -m pkg.mod')).toEqual({ kind: 'module', value: 'pkg.mod' })
    expect(launchTarget('powershell.exe -File a.ps1')).toEqual({ kind: 'script', value: 'a.ps1' })
    expect(launchTarget('python.exe -c "print(1)"')).toBeNull()
    expect(launchTarget('python.exe --input webui.py')).toBeNull()
    expect(launchTarget('python.exe')).toBeNull()
  })
  it('a parent link counts only when the child did not start before the program holding the parent id', () => {
    const a = { ...proc(1, 0, 'C:\\E\\a.exe'), created: '2026-12-14T10:00:00.0000000Z' }
    const later = { ...proc(2, 1, 'C:\\E\\b.exe'), created: '2026-12-14T10:00:05.0000000Z' }
    const older = { ...proc(3, 1, 'C:\\E\\c.exe'), created: '2026-12-14T09:00:00.0000000Z' } // its real parent is gone: id 1 was reused
    const grand = { ...proc(4, 2, 'C:\\E\\d.exe'), created: '2026-12-14T10:00:09.0000000Z' }
    expect(startedBy(later, a)).toBe(true)
    expect(startedBy(older, a)).toBe(false)
    expect(startedBy(grand, a)).toBe(false) // not its parent at all
    expect(descendantsOf([a], [later, older, grand]).map((p) => p.pid)).toEqual([2, 4])
    expect(rootProcesses([a, later, older]).map((p) => p.pid)).toEqual([1, 3])
  })
  it('a window app: close the programs with windows; force ends every program of the folder', () => {
    const main = proc(10, 99, 'C:\\E\\app.exe', 'app.exe', true)
    const helper = proc(11, 10, 'C:\\E\\app.exe', 'app.exe --type=gpu')
    const clean = stopTargets('window', [main, helper], false)
    expect(pids(clean.close)).toEqual([10])
    expect(clean.kill).toEqual([])
    expect(clean.canClose).toBe(true)
    expect(pids(stopTargets('window', [main, helper], true).kill)).toEqual([10, 11])
  })
  it('a window app with no window owner has no clean close (Force stop is offered straight away)', () => {
    const plan = stopTargets('window', [proc(5, 99, 'C:\\E\\a.exe')], false)
    expect(plan.canClose).toBe(false)
    expect(plan.close).toEqual([])
  })
  it('never plans a program from outside the folder', () => {
    const chrome = { ...proc(50, 1, 'C:\\Chrome\\chrome.exe'), outside: true }
    expect(pids(stopTargets('browser', [tray, chrome], false, undefined, [D]).kill)).toEqual([1])
    expect(pids(stopTargets('window', [proc(5, 99, 'C:\\E\\a.exe', '', true), chrome], true).kill)).toEqual([5])
  })
  it('what is still running is decided by exact identity: id, program file and start time', () => {
    const planned = [proc(1, 0, 'C:\\E\\a.exe', '', false, 't1'), proc(2, 0, 'C:\\E\\b.exe', '', false, 't1'), proc(3, 0, 'C:\\E\\c.exe', '', false, 't1'), proc(4, 0, 'C:\\E\\d.exe', '', false, 't1')]
    const listing = [
      proc(1, 0, 'c:\\e\\A.EXE', '', false, 't1'), // the same
      proc(2, 0, 'C:\\E\\b.exe', '', false, 't2'), // the id was handed out again
      proc(3, 0, 'C:\\Other\\c.exe', '', false, 't1') // another program under the same id
      // 4 has ended
    ]
    expect(pids(remainingOf(planned, listing))).toEqual([1])
    // A survivor whose parent exited is still the same program.
    expect(pids(remainingOf([proc(7, 1, 'C:\\E\\w.exe', '', false, 'x')], [proc(7, 999, 'C:\\E\\w.exe', '', false, 'x')]))).toEqual([7])
  })
  it('names what was left running', () => {
    expect(leftRunningText(['chrome.exe', 'ollama.exe', 'chrome.exe'])).toBe('left running: chrome.exe, ollama.exe')
    expect(leftRunningText([])).toBeNull()
  })
})

describe('the question a Stop goes ahead on', () => {
  const a = proc(1, 0, 'C:\\E\\a.exe', '', false, 't1')
  const b = proc(2, 0, 'C:\\E\\b.exe', '', false, 't2')
  const rec = (over: Partial<ConfirmRecord> = {}): ConfirmRecord => ({ at: 1000, ids: [a], busy: null, closeTried: false, ...over })
  const facts = (over: Partial<Parameters<typeof checkConfirm>[2]> = {}): Parameters<typeof checkConfirm>[2] => ({
    scope: [a],
    busy: null,
    force: false,
    kind: 'browser',
    canClose: false,
    ...over
  })
  it('needs a question, answered in the last two minutes', () => {
    expect(checkConfirm(undefined, 2000, facts())).toBe('none')
    expect(checkConfirm(rec(), 1000 + CONFIRM_TTL_MS, facts())).toBe('ok')
    expect(checkConfirm(rec(), 1001 + CONFIRM_TTL_MS, facts())).toBe('old')
    expect(checkConfirm(rec(), 500, facts())).toBe('old')
  })
  it('asks again when something new runs in its scope, but not when programs have ended', () => {
    expect(checkConfirm(rec(), 2000, facts({ scope: [a, b] }))).toBe('changed')
    expect(checkConfirm(rec({ ids: [a, b] }), 2000, facts({ scope: [a] }))).toBe('ok')
    expect(checkConfirm(rec(), 2000, facts({ scope: [{ ...a, created: 'other' }] }))).toBe('changed')
  })
  it('asks again when the app is busy now and was not at the question', () => {
    expect(checkConfirm(rec(), 2000, facts({ busy: 'Training' }))).toBe('busy')
    expect(checkConfirm(rec({ busy: 'Training' }), 2000, facts({ busy: 'Training' }))).toBe('ok')
  })
  it('a Force stop of a window app follows a clean close, unless there is no window to ask', () => {
    const w = facts({ kind: 'window', canClose: true, force: true })
    expect(checkConfirm(rec(), 2000, w)).toBe('force-first')
    expect(checkConfirm(rec({ closeTried: true }), 2000, w)).toBe('ok')
    expect(checkConfirm(rec(), 2000, { ...w, canClose: false })).toBe('ok')
    // Browser apps have no clean close: their one question is the confirmation.
    expect(checkConfirm(rec(), 2000, facts({ force: true }))).toBe('ok')
  })
})

describe('what an act answers', () => {
  it('reads the lines of the act script and skips anything else', () => {
    expect(parseActLines('{"p":4,"s":"done"}\r\nnoise\r\n{"p":5,"s":"mismatch"}\n{"p":6,"s":"weird"}\n{"p":"x","s":"done"}')).toEqual([
      { pid: 4, status: 'done' },
      { pid: 5, status: 'mismatch' }
    ])
    expect(parseActLines(null)).toEqual([])
  })
  it('a program that was not verified is left alone', () => {
    expect(['mismatch', 'unverified', 'error', 'nowindow'].every((s) => leftAlone(s as never))).toBe(true)
    expect(leftAlone('done')).toBe(false)
    expect(leftAlone('gone')).toBe(false)
  })
})

describe('the status page', () => {
  it('reads a status answer: JSON with a boolean busy', () => {
    expect(readStatusAnswer(200, '{"busy": true, "what": "Training"}')).toEqual({ status: 200, json: true, busy: 'Training' })
    expect(readStatusAnswer(200, '{"busy": false}')).toEqual({ status: 200, json: true, busy: null })
    expect(readStatusAnswer(200, '<html>hi</html>')).toEqual({ status: 200, json: false, busy: null })
    expect(readStatusAnswer(404, '[1]').json).toBe(false)
    // An object without a boolean busy is not a status page.
    expect(readStatusAnswer(200, '{"ok": true}').json).toBe(false)
    expect(readStatusAnswer(200, '{"busy": "yes"}').json).toBe(false)
  })
  it('a guessed port counts as the app only when the status page is 200 with a status object', () => {
    expect(statusPageAnswers(readStatusAnswer(200, '{"busy": false}'))).toBe(true)
    expect(statusPageAnswers(readStatusAnswer(404, '{"busy": false}'))).toBe(false)
    expect(statusPageAnswers(readStatusAnswer(200, 'ok'))).toBe(false)
    expect(statusPageAnswers(readStatusAnswer(200, '{"hello": 1}'))).toBe(false)
    expect(statusPageAnswers(null)).toBe(false)
  })
  it('only a status object is known: no answer, a 404, text or any other object is unknown', () => {
    for (const a of [null, readStatusAnswer(404, 'Not found'), readStatusAnswer(200, 'ok'), readStatusAnswer(200, '{"hello": 1}'), readStatusAnswer(500, 'oops')]) {
      expect(busyFromStatus(a)).toEqual({ busy: null, unknown: true })
    }
    expect(busyFromStatus(readStatusAnswer(200, '{"busy": true, "what": "Training"}'))).toEqual({ busy: 'Training', unknown: false })
    expect(busyFromStatus(readStatusAnswer(200, '{"busy": false}'))).toEqual({ busy: null, unknown: false })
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
