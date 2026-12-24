import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import {
  assignProcesses,
  browserUrl,
  busyFromStatus,
  checkConfirm,
  CONFIRM_TTL_MS,
  descendantsOf,
  dirDepth,
  excludeSelf,
  gb,
  gpuErrorText,
  gpuNote,
  foldersAround,
  insideDir,
  isBusyGpu,
  leftAlone,
  leftRunningText,
  memoryText,
  parseActLines,
  parseBusy,
  parseNvidiaCsv,
  parseProcessLines,
  parseTrayLines,
  portFromSettings,
  readStatusAnswer,
  remainingOf,
  statusPageAnswers,
  startedBy,
  stopTexts,
  stopWarning,
  targetUsable,
  TRAY_WAIT_MS,
  trayNames,
  workLine,
  workText,
  trayPortCandidates,
  trayPresent,
  trayToken,
  usableDir,
  windowPlan,
  windowStopClass,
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
const app = (id: string) => CATALOG.find((a) => a.id === id)!

describe('the tray of a browser app', () => {
  it('names its mutex and events exactly as rulz_tray.py does (re.sub(r"[^A-Za-z0-9_.-]+", "_", name))', () => {
    expect(trayToken('RulZ AI Trainer')).toBe('RulZ_AI_Trainer')
    expect(trayToken('a  b--c.d_e/\\f')).toBe('a_b--c.d_e_f')
    expect(trayToken('Café ü')).toBe('Caf_')
    expect(trayNames('RulZ AI Trainer', 7870)).toEqual({
      mutex: 'Local\\RulZTray-RulZ_AI_Trainer-7870',
      quitAsk: 'Local\\RulZTrayQuitAsk-RulZ_AI_Trainer-7870'
    })
  })
  it('every browser app has the tray name and default port its start file gives rulz_tray.py', () => {
    const apps = Object.fromEntries(CATALOG.filter((a) => a.webui).map((a) => [a.id, [a.webui!.trayName, a.webui!.port]]))
    expect(apps).toEqual({
      'rulz-trainer': ['RulZ AI Trainer', 7870],
      'music-trainer': ['RulZ Music Trainer', 7880],
      'llm-trainer': ['RulZ LLM Trainer', 7890],
      'trainer-optimizer': ['RulZ AI Trainer Optimizer', 8775],
      'model-library': ['RulZ Model Library', 8785],
      'rulz-image-crawler': ['RulZ Image Crawler', 8000],
      'hf-manager': ['RulZ Huggingface Manager', 8765]
    })
  })
  it('the ports to look on: every --port of a rulz_tray.py command line, then the saved port, then the default, once each', () => {
    const tray = 'pythonw.exe rulz_tray.py --name "RulZ AI Trainer" --port 7875 --log x -- python.exe webui.py --port=7876 --open'
    expect(trayPortCandidates([tray], 9000, 7870)).toEqual([7875, 7876, 9000, 7870])
    // A program that is not the tray (a training run, a helper) adds nothing.
    expect(trayPortCandidates(['python.exe -m train --port 29500', 'python.exe webui.py --port 7999'], null, 7870)).toEqual([7870])
    // Repeats, odd and out-of-range ports are dropped; --portal is not --port.
    expect(trayPortCandidates(['pythonw.exe rulz_tray.py --port 7870 --portal 5 --port 0 --port 70000 --port abc'], 7870, 7870)).toEqual([7870])
    expect(trayPortCandidates([], null, 8000)).toEqual([8000])
  })
  it('reads the saved port only when it is a valid whole number', () => {
    expect(portFromSettings('{"port": 8800, "x": 1}')).toBe(8800)
    expect(portFromSettings('{"port": "8800"}')).toBeNull()
    expect(portFromSettings('{"port": 99999}')).toBeNull()
    expect(portFromSettings('not json')).toBeNull()
    expect(portFromSettings(null)).toBeNull()
  })
  it('reads the tray probe lines, and only a mutex that opens counts as present', () => {
    const lines = parseTrayLines('{"i":0,"s":"gone"}\r\nnoise\r\n{"i":1,"s":"ready"}\n{"i":2,"s":"old"}\n{"i":3,"s":"weird"}\n{"i":"x","s":"ready"}')
    expect([...lines]).toEqual([
      [0, 'gone'],
      [1, 'ready'],
      [2, 'old']
    ])
    expect(['ready', 'old'].every((s) => trayPresent(s as never))).toBe(true)
    expect(['gone', 'error', undefined].some((s) => trayPresent(s as never))).toBe(false)
  })
  it('has one quit event only (the tray always decides about a running job): no RulZTrayQuit- name', () => {
    const n = trayNames('X', 1)
    expect(Object.keys(n).sort()).toEqual(['mutex', 'quitAsk'])
    expect(Object.values(n).some((v) => v.startsWith('Local\\RulZTrayQuit-'))).toBe(false)
  })
  it('waits long enough for a tray that waits 30 s for its app and then falls back', () => {
    expect(TRAY_WAIT_MS).toBe(60_000)
  })
  it('only ever builds a 127.0.0.1 address', () => {
    expect(browserUrl(7870)).toBe('http://127.0.0.1:7870/')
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
    // Only the programs in the folders: no table of every program on the PC.
    expect(detailed.match(/Get-CimInstance/g)).toHaveLength(1)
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

describe('whose programs they are (the Running dot)', () => {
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
  it('a parent link counts only when the child did not start before the program holding the parent id', () => {
    const a = { ...proc(1, 0, 'C:\\E\\a.exe'), created: '2026-12-14T10:00:00.0000000Z' }
    const later = { ...proc(2, 1, 'C:\\E\\b.exe'), created: '2026-12-14T10:00:05.0000000Z' }
    const older = { ...proc(3, 1, 'C:\\E\\c.exe'), created: '2026-12-14T09:00:00.0000000Z' } // its real parent is gone: id 1 was reused
    const grand = { ...proc(4, 2, 'C:\\E\\d.exe'), created: '2026-12-14T10:00:09.0000000Z' }
    expect(startedBy(later, a)).toBe(true)
    expect(startedBy(older, a)).toBe(false)
    expect(startedBy(grand, a)).toBe(false) // not its parent at all
    expect(descendantsOf([a], [later, older, grand]).map((p) => p.pid)).toEqual([2, 4])
  })
})

describe('what a Stop of a window app works on', () => {
  const pids = (list: ProcInfo[]): number[] => list.map((p) => p.pid)
  it('an app that is its own .exe: Force stop only when the launcher installed it; a .bat or pythonw.exe app never', () => {
    expect(windowStopClass(app('image-grid'), true)).toEqual({ exe: true, force: true })
    expect(windowStopClass(app('image-grid'), false)).toEqual({ exe: true, force: false })
    expect(windowStopClass(app('llm-suite'), true)).toEqual({ exe: true, force: true })
    // .venv\Scripts\pythonw.exe ends in .exe but is a Python interpreter, not the app.
    expect(windowStopClass(app('training-captioner'), true)).toEqual({ exe: false, force: false })
    expect(windowStopClass(app('image-preparer'), true)).toEqual({ exe: false, force: false })
    expect(windowStopClass(app('pose-match'), true)).toEqual({ exe: false, force: false })
  })
  it('its own .exe: exactly the processes of that file (an Electron app\'s helpers too), nothing else of the folder', () => {
    const main = proc(10, 99, 'C:\\E\\app.exe', 'app.exe', true)
    const helper = proc(11, 10, 'C:\\E\\app.exe', 'app.exe --type=gpu')
    const child = proc(12, 10, 'C:\\E\\tools\\ffmpeg.exe', 'ffmpeg', false)
    const other = proc(13, 99, 'C:\\E\\updater.exe', 'updater', true)
    const plan = windowPlan([main, helper, child, other], (p) => p.path === 'C:\\E\\app.exe')
    expect(pids(plan.targets)).toEqual([10, 11])
    expect(pids(plan.others)).toEqual([12, 13])
    expect(plan.canClose).toBe(true)
  })
  it('any other app: only the programs that own a window; with none there is no clean close', () => {
    const win = proc(10, 99, 'C:\\E\\.venv\\Scripts\\pythonw.exe', 'pythonw.exe main.py', true)
    const server = proc(11, 10, 'C:\\E\\llama\\llama-server.exe', 'llama-server', false)
    const plan = windowPlan([win, server], null)
    expect(pids(plan.targets)).toEqual([10])
    expect(pids(plan.others)).toEqual([11])
    expect(windowPlan([server], null)).toEqual({ targets: [], others: [server], canClose: false })
    // An .exe app whose processes have no window: targets, but no clean close.
    expect(windowPlan([proc(5, 0, 'C:\\E\\a.exe')], () => true).canClose).toBe(false)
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
  it('names what was left running, and says to close it', () => {
    expect(leftRunningText(['helper.exe', 'ollama.exe', 'helper.exe'])).toBe('Left running: helper.exe, ollama.exe. Close them yourself.')
    expect(leftRunningText(['a.exe'])).toBe('Left running: a.exe. Close it yourself.')
    expect(leftRunningText([])).toBeNull()
  })
})

describe('the question a Stop goes ahead on', () => {
  const a = proc(1, 0, 'C:\\E\\a.exe', '', false, 't1')
  const b = proc(2, 0, 'C:\\E\\b.exe', '', false, 't2')
  const rec = (over: Partial<ConfirmRecord> = {}): ConfirmRecord => ({ id: 'q1', at: 1000, kind: 'window', ids: [a], port: null, closeTried: false, ...over })
  const facts = (over: Partial<Parameters<typeof checkConfirm>[2]> = {}): Parameters<typeof checkConfirm>[2] => ({
    kind: 'window',
    targets: [a],
    port: null,
    force: false,
    canClose: true,
    ...over
  })
  it('needs a question, answered in the last two minutes', () => {
    expect(checkConfirm(undefined, 2000, facts())).toBe('none')
    expect(checkConfirm(rec(), 1000 + CONFIRM_TTL_MS, facts())).toBe('ok')
    expect(checkConfirm(rec(), 1001 + CONFIRM_TTL_MS, facts())).toBe('old')
    expect(checkConfirm(rec(), 500, facts())).toBe('old')
  })
  it('asks again when something new is among a window app\'s targets, but not when programs have ended', () => {
    expect(checkConfirm(rec(), 2000, facts({ targets: [a, b] }))).toBe('changed')
    expect(checkConfirm(rec({ ids: [a, b] }), 2000, facts({ targets: [a] }))).toBe('ok')
    expect(checkConfirm(rec(), 2000, facts({ targets: [{ ...a, created: 'other' }] }))).toBe('changed')
  })
  it('a browser app: the tray must be on the port that was asked about', () => {
    const r = rec({ kind: 'browser', ids: [], port: 7870 })
    expect(checkConfirm(r, 2000, facts({ kind: 'browser', targets: [], port: 7870 }))).toBe('ok')
    expect(checkConfirm(r, 2000, facts({ kind: 'browser', targets: [], port: 7871 }))).toBe('changed')
    expect(checkConfirm(rec(), 2000, facts({ kind: 'browser', targets: [], port: 7870 }))).toBe('changed')
  })
  it('a Force stop of a window app follows a clean close, unless there is no window to ask', () => {
    const w = facts({ canClose: true, force: true })
    expect(checkConfirm(rec(), 2000, w)).toBe('force-first')
    expect(checkConfirm(rec({ closeTried: true }), 2000, w)).toBe('ok')
    expect(checkConfirm(rec(), 2000, { ...w, canClose: false })).toBe('ok')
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
  it('reads a status answer: a JSON object, and whether it holds a boolean busy', () => {
    expect(readStatusAnswer(200, '{"busy": true, "what": "Training"}')).toEqual({ status: 200, object: true, busyKnown: true, busy: 'Training' })
    expect(readStatusAnswer(200, '{"busy": false}')).toEqual({ status: 200, object: true, busyKnown: true, busy: null })
    expect(readStatusAnswer(200, '<html>hi</html>')).toEqual({ status: 200, object: false, busyKnown: false, busy: null })
    expect(readStatusAnswer(404, '[1]').object).toBe(false)
    expect(readStatusAnswer(200, '{"ok": true}')).toEqual({ status: 200, object: true, busyKnown: false, busy: null })
    expect(readStatusAnswer(200, '{"busy": "yes"}').busyKnown).toBe(false)
  })
  it('the page is the app\'s own as is_our_app tells: 200 with any JSON object', () => {
    expect(statusPageAnswers(readStatusAnswer(200, '{"busy": false}'))).toBe(true)
    expect(statusPageAnswers(readStatusAnswer(200, '{"hello": 1}'))).toBe(true)
    expect(statusPageAnswers(readStatusAnswer(404, '{"busy": false}'))).toBe(false)
    expect(statusPageAnswers(readStatusAnswer(200, 'ok'))).toBe(false)
    expect(statusPageAnswers(readStatusAnswer(200, '[1]'))).toBe(false)
    expect(statusPageAnswers(null)).toBe(false)
  })
  it('busy is known only from a boolean busy: no answer, a 404, text or any other object is unknown', () => {
    for (const a of [null, readStatusAnswer(404, 'Not found'), readStatusAnswer(200, 'ok'), readStatusAnswer(200, '{"hello": 1}'), readStatusAnswer(500, 'oops')]) {
      expect(busyFromStatus(a)).toEqual({ busy: null, unknown: true })
    }
    expect(busyFromStatus(readStatusAnswer(200, '{"busy": true, "what": "Training"}'))).toEqual({ busy: 'Training', unknown: false })
    expect(busyFromStatus(readStatusAnswer(200, '{"busy": false}'))).toEqual({ busy: null, unknown: false })
  })
})

describe('the Stop question', () => {
  const trainer = app('rulz-trainer')
  const library = app('model-library')
  const grid = app('image-grid')
  it('reads the status page: busy only on {"busy": true}', () => {
    expect(parseBusy('{"busy": true, "what": "Training run"}')).toBe('Training run')
    expect(parseBusy('{"busy": true}')).toBe('Work')
    expect(parseBusy('{"busy": false, "what": "x"}')).toBeNull()
    expect(parseBusy('<html>404</html>')).toBeNull()
    expect(parseBusy(null)).toBeNull()
  })
  it('a browser app is stopped through its tray icon', () => {
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: false }).lead).toMatch(/through its tray icon/)
  })
  it('a running job is only information: the app asks you itself before it ends it', () => {
    const w = stopWarning(trainer, { kind: 'browser', busy: 'Training', statusUnknown: false })
    expect(w.work).toBe('A job is running: Training. RulZ AI Trainer will ask you to confirm before it ends it.')
  })
  it('an idle browser app says nothing of a job; one whose status is unknown says the app will ask, whatever the app', () => {
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: false }).work).toBeNull()
    expect(stopWarning(trainer, { kind: 'browser', busy: null, statusUnknown: true }).work).toMatch(/did not say whether a job is running.*will ask you to confirm/)
    expect(stopWarning(library, { kind: 'browser', busy: null, statusUnknown: true }).work).toMatch(/did not say/)
  })
  it('the force warning is stronger for long-job and GPU apps', () => {
    expect(stopWarning(trainer, { kind: 'window', busy: null, statusUnknown: false }).force).toMatch(/current step/)
    expect(stopWarning(grid, { kind: 'window', busy: null, statusUnknown: false }).force).not.toMatch(/current step/)
  })
  it('says what follows in plain words', () => {
    const t = stopTexts('RulZ AI Trainer')
    expect(t.stillRunning).toBe('RulZ AI Trainer is still running: it may still be stopping, waiting for an answer on its tray icon, or you chose not to quit it there.')
    expect(t.unknown).toBe("Couldn't check whether RulZ AI Trainer closed.")
    expect(t.oldTray).toBe("RulZ AI Trainer can't be stopped from here: it is an older version, or its tray couldn't set this up. Update it, or use Quit on its tray icon.")
    expect(t.didntClose).toBe("RulZ AI Trainer didn't close. Close it yourself.")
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

describe('the line about an app\'s work', () => {
  const app = CATALOG.find((a) => a.webui)!
  const view = (over: object) => ({ app, running: true, ...over }) as unknown as Parameters<typeof workLine>[0]

  it('puts the name on one line of at most 80 characters', () => {
    expect(workText('  Training\n  run  ')).toBe('Training run')
    expect(workText('a'.repeat(80))).toHaveLength(80)
    expect(workText('a'.repeat(81))).toBe(`${'a'.repeat(77)}...`)
  })

  it('says what is known, never "Idle"', () => {
    expect(workLine(view({ work: { state: 'busy', what: 'Crawl' } }))).toBe('Working: Crawl')
    expect(workLine(view({ work: { state: 'none' } }))).toBe('No job reported')
    expect(workLine(view({ work: { state: 'unknown' } }))).toBe("Can't tell whether a job is running")
  })

  it('says nothing when it does not run, has no page or nothing is known', () => {
    expect(workLine(view({ running: false, work: { state: 'none' } }))).toBeNull()
    expect(workLine(view({ app: CATALOG.find((a) => !a.webui), work: { state: 'none' } }))).toBeNull()
    expect(workLine(view({ work: null }))).toBeNull()
    expect(workLine(view({}))).toBeNull()
  })
})
