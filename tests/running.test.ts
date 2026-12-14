import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import {
  assignProcesses,
  browserUrl,
  chooseBrowserPort,
  gb,
  gpuErrorText,
  gpuNote,
  insideDir,
  isBusyGpu,
  memoryText,
  parseBusy,
  parseNvidiaCsv,
  parseProcessLines,
  portFromCommandLine,
  portFromProcesses,
  portFromSettings,
  stopTargets,
  stopWarning,
  usableDir,
  type ProcInfo
} from '@shared/running'
import { tileMenu } from '@shared/tileMenu'
import type { AppView, GpuStatus } from '@shared/types'
import { likeClause, listingScript } from '../src/main/process'

const proc = (pid: number, ppid: number, path: string, cmd = '', window = false): ProcInfo => ({ pid, ppid, path, cmd, window })
const D = 'C:\\Apps\\RulzTrainer'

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
  it('prefers the tray program, then any program that names a port', () => {
    const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7871')
    const tray = proc(1, 0, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7872 -- python.exe webui.py')
    expect(portFromProcesses([server, tray])).toBe(7872)
    expect(portFromProcesses([server])).toBe(7871)
    expect(portFromProcesses([proc(3, 0, `${D}\\x.exe`, 'x.exe')])).toBeNull()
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
      '{"p":10,"q":1,"x":"C:\\\\a\\\\b.exe","c":"b.exe --port 5","w":1}',
      'garbage',
      '{"p":"x"}',
      '{"p":11,"q":10,"x":"C:\\\\a\\\\c.exe","c":null,"w":0}'
    ].join('\r\n')
    expect(parseProcessLines(out)).toEqual([
      { pid: 10, ppid: 1, path: 'C:\\a\\b.exe', cmd: 'b.exe --port 5', window: true },
      { pid: 11, ppid: 10, path: 'C:\\a\\c.exe', cmd: '', window: false }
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
      [proc(1, 0, 'C:\\A\\x.exe'), proc(2, 0, 'C:\\A\\inner\\y.exe'), proc(3, 0, 'C:\\Other\\z.exe')],
      [
        { id: 'outer', dir: 'C:\\A' },
        { id: 'inner', dir: 'C:\\A\\inner' }
      ]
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
  it('builds one query for all folders, with quotes and wildcards made safe', () => {
    expect(likeClause("C:\\It's [x]\\100%\\")).toBe("ExecutablePath LIKE 'C:\\\\It\\'s _x]\\\\100_\\\\%'")
    const script = listingScript(['C:\\A', 'D:\\B'], false)
    expect(script.match(/Get-CimInstance/g)).toHaveLength(1)
    expect(script).toContain("LIKE ''C:\\\\A\\\\%''")
    expect(script).toContain(' OR ')
    expect(script).not.toContain('Get-Process')
    expect(listingScript(['C:\\A'], true)).toContain('Get-Process')
  })
})

describe('what Stop touches', () => {
  const tray = proc(1, 99, `${D}\\venv\\Scripts\\pythonw.exe`, 'pythonw.exe rulz_tray.py --port 7870 --')
  const server = proc(2, 1, `${D}\\venv\\Scripts\\python.exe`, 'python.exe webui.py --port 7870')
  const run = proc(3, 2, `${D}\\venv\\Scripts\\python.exe`, 'python.exe -m rulztrainer.train')
  it('a browser app: the tray program only (taskkill /T takes the server and the run with it)', () => {
    expect(stopTargets('browser', [tray, server, run], false)).toEqual({ close: [], kill: [1] })
  })
  it('a browser app started with --console: the programs nothing else in the folder started', () => {
    expect(stopTargets('browser', [server, run], false)).toEqual({ close: [], kill: [2] })
  })
  it('a window app: close the programs with windows; force ends the roots', () => {
    const main = proc(10, 99, 'C:\\E\\app.exe', 'app.exe', true)
    const helper = proc(11, 10, 'C:\\E\\app.exe', 'app.exe --type=gpu')
    expect(stopTargets('window', [main, helper], false)).toEqual({ close: [10], kill: [] })
    expect(stopTargets('window', [main, helper], true)).toEqual({ close: [], kill: [10] })
  })
  it('a window app with no window of its own is asked through its roots', () => {
    expect(stopTargets('window', [proc(5, 99, 'C:\\E\\a.exe')], false).close).toEqual([5])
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
