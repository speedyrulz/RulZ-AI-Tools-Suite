import { describe, expect, it } from 'vitest'
import { updateCount } from '@shared/arrange'
import { CATALOG } from '@shared/catalog'
import { jumpListGroups, MY_APPS_GROUP, RECENT_GROUP } from '@shared/jumpList'
import { isTrayData, parseTrayArg, trayStart } from '@shared/launchRequest'
import { TRAY_MEMORY_MB, trayMenu, trayTooltip, type TrayMenuLine } from '@shared/tray'
import type { AppView, InstalledInfo } from '@shared/types'
import { askAgain, closeDecision, hotkeyAllowed, loginItemPlan, quitDecision, quitQuestion, systemMode } from '../src/main/tray'

describe('quitDecision (a quit while installs may run)', () => {
  const base = { quitting: false, hasJobs: true, sessionEnding: false, cancelling: false, asking: false, destroying: false }
  it('quits at once with no jobs, or once the jobs were stopped', () => {
    expect(quitDecision({ ...base, hasJobs: false })).toBe('quit')
    expect(quitDecision({ ...base, quitting: true })).toBe('quit')
    // Jobs gone during the cancel wait: nothing left to wait for.
    expect(quitDecision({ ...base, hasJobs: false, cancelling: true })).toBe('quit')
  })
  it('asks while an install runs', () => {
    expect(quitDecision(base)).toBe('ask')
  })
  it('a second quit while the question is open, or while the jobs are being stopped, waits', () => {
    expect(quitDecision({ ...base, asking: true })).toBe('wait')
    expect(quitDecision({ ...base, cancelling: true })).toBe('wait')
  })
  it('Windows ending the session never waits or asks', () => {
    expect(quitDecision({ ...base, sessionEnding: true })).toBe('stop-and-quit')
    expect(quitDecision({ ...base, sessionEnding: true, cancelling: true })).toBe('stop-and-quit')
    expect(quitDecision({ ...base, sessionEnding: true, asking: true })).toBe('stop-and-quit')
  })

  it('asks while a Destroy runs, alone or with an install', () => {
    expect(quitDecision({ ...base, hasJobs: false, destroying: true })).toBe('ask-destroy')
    expect(quitDecision({ ...base, destroying: true })).toBe('ask')
    expect(quitDecision({ ...base, hasJobs: false, destroying: true, asking: true })).toBe('wait')
  })

  it('never asks once the quit is certain, whatever still runs: installs are closed for good by then', () => {
    const flags = [false, true]
    for (const hasJobs of flags)
      for (const sessionEnding of flags)
        for (const asking of flags)
          for (const destroying of flags) {
            const o = { hasJobs, sessionEnding, asking, destroying }
            // Agreed to, or past before-quit: it goes through.
            for (const cancelling of flags) expect(quitDecision({ ...o, quitting: true, cancelling }), JSON.stringify(o)).toBe('quit')
            // The installs are being stopped: the quit that follows comes by itself, with or without a Destroy.
            const waits = hasJobs ? (sessionEnding ? 'stop-and-quit' : 'wait') : 'quit'
            expect(quitDecision({ ...o, quitting: false, cancelling: true }), JSON.stringify(o)).toBe(waits)
          }
  })

  it('a yes counts for what the question was about: something newer is asked about before anything is closed', () => {
    // (nothing new; or what it was about has ended meanwhile)
    expect(askAgain({ decision: 'ask', destroyRun: 0 }, { hasJobs: true, destroyRun: 0 })).toBe(false)
    expect(askAgain({ decision: 'ask', destroyRun: 3 }, { hasJobs: false, destroyRun: 0 })).toBe(false)
    expect(askAgain({ decision: 'ask-destroy', destroyRun: 3 }, { hasJobs: false, destroyRun: 3 })).toBe(false)
    // A Destroy that began while the question was open.
    expect(askAgain({ decision: 'ask', destroyRun: 0 }, { hasJobs: true, destroyRun: 1 })).toBe(true)
    expect(askAgain({ decision: 'ask-destroy', destroyRun: 3 }, { hasJobs: false, destroyRun: 4 })).toBe(true)
    // An install that began while only a Destroy was asked about.
    expect(askAgain({ decision: 'ask-destroy', destroyRun: 3 }, { hasJobs: true, destroyRun: 3 })).toBe(true)
  })

  it('a Destroy never holds up the end of the Windows session', () => {
    for (const asking of [false, true]) {
      expect(quitDecision({ ...base, hasJobs: false, destroying: true, sessionEnding: true, asking })).toBe('quit')
      expect(quitDecision({ ...base, destroying: true, sessionEnding: true, asking })).toBe('stop-and-quit')
    }
  })

  it('the question says what quitting costs; the first button is the one that stays', () => {
    // (the text for installs alone is the one it always was)
    expect(quitQuestion(['RulZ AI Trainer'], false)).toEqual({
      message: 'RulZ AI Trainer is still being installed or updated.',
      detail: 'Quitting now cancels it. You can install or repair it again later.',
      buttons: ['Keep installing', 'Cancel install and quit']
    })
    expect(quitQuestion(['A', 'B'], false).message).toBe('A, B are still being installed or updated.')
    const destroy = quitQuestion([], true)
    expect(destroy.message).toBe('A vast.ai instance is still being destroyed.')
    expect(destroy.buttons).toEqual(['Keep waiting', 'Quit anyway'])
    const both = quitQuestion(['A'], true)
    expect(both.message).toBe('A is still being installed or updated. A vast.ai instance is still being destroyed.')
    expect(both.detail).toContain('cancels the install')
    for (const q of [destroy, both]) {
      expect(q.detail).toContain('may already have been sent')
      expect(q.detail).toContain('its result will not be shown')
      expect(q.detail).toContain('check vast.ai')
    }
  })
})

const INSTALLED: InstalledInfo = {
  dir: 'C:\\Apps\\x',
  launchPath: 'C:\\Apps\\x\\x.exe',
  launchArgs: [],
  version: 'v1.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-11-01T00:00:00Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false
}

function views(installed: string[], used: Record<string, number> = {}, updates: string[] = []): AppView[] {
  return CATALOG.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: installed.includes(app.id) ? INSTALLED : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: updates.includes(app.id),
    running: false,
    job: null,
    isNew: false,
    lastUsed: used[app.id] ?? null
  }))
}

const ALL = CATALOG.map((a) => a.id)
const nameOf = (id: string): string => CATALOG.find((a) => a.id === id)!.name

const ACTIONS: TrayMenuLine[] = [
  { kind: 'action', action: 'open', label: 'Open launcher' },
  { kind: 'action', action: 'check', label: 'Check for updates' },
  { kind: 'separator' },
  { kind: 'action', action: 'quit', label: 'Quit' }
]

describe('trayMenu', () => {
  it('with nothing installed: only the launcher lines', () => {
    expect(trayMenu(views([]), undefined, [])).toEqual(ACTIONS)
  })

  it('holds the jump list groups: the same apps, order and limits, then the launcher lines', () => {
    const installed = ALL.slice(0, 14)
    const used = { [ALL[3]]: 300, [ALL[1]]: 200 }
    const v = views(installed, used)
    const order = [...installed].reverse()
    const groups = jumpListGroups(v, order, [])
    expect(groups.map((g) => g.name)).toEqual([RECENT_GROUP, MY_APPS_GROUP])
    const lines = trayMenu(v, order, [])
    const expected: TrayMenuLine[] = []
    for (const g of groups) {
      if (expected.length) expected.push({ kind: 'separator' })
      expected.push({ kind: 'group', label: g.name })
      for (const id of g.ids) expected.push({ kind: 'app', id, label: nameOf(id) })
    }
    expect(lines).toEqual([...expected, { kind: 'separator' }, ...ACTIONS])
    expect(lines[0]).toEqual({ kind: 'group', label: 'Recently used' })
    expect(lines[1]).toEqual({ kind: 'app', id: ALL[3], label: nameOf(ALL[3]) })
    expect(lines.filter((l) => l.kind === 'group').map((l) => (l as { label: string }).label)).toEqual(['Recently used', 'My apps'])
  })

  it('leaves out the apps removed from the jump list', () => {
    const installed = ALL.slice(0, 3)
    const lines = trayMenu(views(installed, { [ALL[0]]: 5 }), undefined, [ALL[0], ALL[2]])
    const ids = lines.flatMap((l) => (l.kind === 'app' ? [l.id] : []))
    expect(ids).toEqual([ALL[1]])
    // No Recently used group left: its only app was removed.
    expect(lines[0]).toEqual({ kind: 'group', label: 'My apps' })
  })
})

describe('trayTooltip', () => {
  it('names the launcher and the number of updates', () => {
    expect(trayTooltip(0)).toBe('RulZ AI Tools Suite')
    expect(trayTooltip(1)).toBe('RulZ AI Tools Suite: 1 update')
    expect(trayTooltip(3)).toBe('RulZ AI Tools Suite: 3 updates')
    expect(trayTooltip(Number.NaN)).toBe('RulZ AI Tools Suite')
  })

  it('counts the installed apps with an update, as the Updates chip does', () => {
    // An app that is not installed does not count, even if it has a newer release.
    const v = views([ALL[0], ALL[1], ALL[2]], {}, [ALL[0], ALL[2], ALL[5]])
    expect(updateCount(v)).toBe(2)
    expect(trayTooltip(updateCount(v))).toBe('RulZ AI Tools Suite: 2 updates')
  })
})

describe('closeDecision', () => {
  it('hides only with the tray icon there and no real quit', () => {
    expect(closeDecision({ trayActive: true, realQuit: false })).toBe('hide')
    expect(closeDecision({ trayActive: true, realQuit: true })).toBe('close')
    expect(closeDecision({ trayActive: false, realQuit: false })).toBe('close')
    expect(closeDecision({ trayActive: false, realQuit: true })).toBe('close')
  })
})

describe('Start with Windows', () => {
  it('is on only with the tray and the setting both on, with the same switch either way', () => {
    expect(loginItemPlan({ trayMode: true, startWithWindows: true })).toEqual({ openAtLogin: true, args: ['--rulz-tray'] })
    expect(loginItemPlan({ trayMode: false, startWithWindows: true })).toEqual({ openAtLogin: false, args: ['--rulz-tray'] })
    expect(loginItemPlan({ trayMode: true, startWithWindows: false })).toEqual({ openAtLogin: false, args: ['--rulz-tray'] })
    expect(loginItemPlan({ trayMode: undefined, startWithWindows: undefined })).toEqual({ openAtLogin: false, args: ['--rulz-tray'] })
  })

  it('is set for real only by the installed launcher on its own profile', () => {
    expect(systemMode('real')).toBe('real')
    for (const m of ['test', 'preview'] as const) expect(systemMode(m)).toBe('preview')
    // Maybe the owner's real profile: no preview files there either.
    expect(systemMode('off')).toBe('off')
  })

  it('the shortcut is registered only there, or with RULZ_TEST_HOTKEY=1', () => {
    expect(hotkeyAllowed('real', undefined)).toBe(true)
    expect(hotkeyAllowed('preview', undefined)).toBe(false)
    expect(hotkeyAllowed('test', undefined)).toBe(false)
    expect(hotkeyAllowed('off', '0')).toBe(false)
    expect(hotkeyAllowed('preview', '1')).toBe(true)
    expect(hotkeyAllowed('off', '1')).toBe(false)
  })
})

describe('--rulz-tray', () => {
  it('is found anywhere on the command line', () => {
    expect(parseTrayArg(['C:\\RulZ\\RulZ AI Tools Suite.exe', '--rulz-tray'])).toBe(true)
    expect(parseTrayArg(['electron.exe', '.', '--rulz-tray', '--disable-gpu'])).toBe(true)
    expect(parseTrayArg(['x.exe', '--user-data-dir=C:\\t', '--RULZ-TRAY'])).toBe(true)
    expect(parseTrayArg(['x.exe'])).toBe(false)
    expect(parseTrayArg(['x.exe', '--rulz-tray=1', '--rulz-trayx'])).toBe(false)
  })

  it('is honoured only with the tray on and its icon made', () => {
    expect(trayStart({ trayArg: true, trayMode: true, trayOk: true })).toBe(true)
    expect(trayStart({ trayArg: true, trayMode: true, trayOk: false })).toBe(false)
    expect(trayStart({ trayArg: true, trayMode: false, trayOk: true })).toBe(false)
    expect(trayStart({ trayArg: true, trayMode: undefined, trayOk: true })).toBe(false)
    expect(trayStart({ trayArg: false, trayMode: true, trayOk: true })).toBe(false)
  })

  it("a second copy's tray start is recognised and asks for nothing", () => {
    expect(isTrayData({ tray: true })).toBe(true)
    for (const d of [null, {}, { tray: 'yes' }, [true], { launch: 'x' }]) expect(isTrayData(d)).toBe(false)
  })
})

describe('TRAY_MEMORY_MB', () => {
  it('is a whole number for the Settings hint', () => {
    expect(Number.isInteger(TRAY_MEMORY_MB)).toBe(true)
    expect(TRAY_MEMORY_MB).toBeGreaterThan(0)
  })
})
