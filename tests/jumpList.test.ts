import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { homeOrder } from '@shared/arrange'
import { CATALOG } from '@shared/catalog'
import { cleanRemovedIds, jumpListGroups, MY_APPS_GROUP, RECENT_GROUP } from '@shared/jumpList'
import { launchIdInArgs } from '@shared/launchRequest'
import type { AppView, InstalledInfo } from '@shared/types'
import {
  cleanTestAumid,
  hasUserDataDir,
  JumpList,
  jumpListItem,
  jumpListArgsPrefix,
  jumpListMode,
  LAUNCHER_AUMID,
  tasksFallback,
  type JumpListOptions
} from '../src/main/jumpList'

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

/** The real catalog: `installed` apps installed, `used` maps an app to its last start time. */
function views(installed: string[], used: Record<string, number> = {}): AppView[] {
  return CATALOG.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: installed.includes(app.id) ? INSTALLED : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: false,
    running: false,
    job: null,
    isNew: false,
    lastUsed: used[app.id] ?? null
  }))
}

const ALL = CATALOG.map((a) => a.id)

describe('jumpListGroups', () => {
  it('needs enough catalog apps for these tests', () => {
    expect(ALL.length).toBeGreaterThanOrEqual(14)
  })

  it('has no groups without installed apps', () => {
    expect(jumpListGroups(views([]), undefined, [])).toEqual([])
  })

  it('lists My apps alone when nothing was started yet, in the saved order', () => {
    const installed = ALL.slice(0, 4)
    const order = [installed[2], installed[0], installed[3], installed[1]]
    expect(jumpListGroups(views(installed), order, [])).toEqual([{ name: MY_APPS_GROUP, ids: order }])
  })

  it('takes 5 recent and 7 more, without duplicates', () => {
    const installed = ALL.slice(0, 14)
    const used: Record<string, number> = {}
    installed.slice(0, 6).forEach((id, i) => (used[id] = 1000 + i))
    const groups = jumpListGroups(views(installed, used), undefined, [])
    expect(groups.map((g) => g.name)).toEqual([RECENT_GROUP, MY_APPS_GROUP])
    // Most recent first; the sixth started app falls to My apps.
    expect(groups[0].ids).toEqual(installed.slice(1, 6).reverse())
    expect(groups[1].ids).toHaveLength(7)
    const all = [...groups[0].ids, ...groups[1].ids]
    expect(new Set(all).size).toBe(all.length)
    expect(groups[1].ids).toContain(installed[0])
    // My apps follows the home page's order.
    const home = homeOrder(views(installed, used)).filter((id) => !groups[0].ids.includes(id))
    expect(groups[1].ids).toEqual(home.slice(0, 7))
  })

  it('leaves out apps that are not installed, also when they have a start time', () => {
    const installed = ALL.slice(0, 2)
    const groups = jumpListGroups(views(installed, { [ALL[5]]: 5000, [ALL[0]]: 10 }), undefined, [])
    expect(groups).toEqual([
      { name: RECENT_GROUP, ids: [ALL[0]] },
      { name: MY_APPS_GROUP, ids: [ALL[1]] }
    ])
  })

  it('leaves out removed apps, and the next ones fill their place', () => {
    const installed = ALL.slice(0, 10)
    const used = { [ALL[0]]: 3, [ALL[1]]: 2 }
    const groups = jumpListGroups(views(installed, used), undefined, [ALL[0], ALL[5]])
    expect(groups[0]).toEqual({ name: RECENT_GROUP, ids: [ALL[1]] })
    expect(groups[1].ids).not.toContain(ALL[0])
    expect(groups[1].ids).not.toContain(ALL[5])
    expect(groups[1].ids).toHaveLength(7)
  })

  it('keeps apps whose setup did not finish or whose files are missing', () => {
    const v = views(ALL.slice(0, 2))
    v[0] = { ...v[0], installed: { ...INSTALLED, needsSetup: true } }
    v[1] = { ...v[1], missing: true }
    expect(jumpListGroups(v, undefined, [])[0].ids).toEqual([ALL[0], ALL[1]])
  })
})

describe('cleanRemovedIds', () => {
  it('keeps distinct catalog ids only', () => {
    expect(cleanRemovedIds([ALL[0], ALL[0], 'nope', 3, null, ALL[1]])).toEqual([ALL[0], ALL[1]])
    for (const bad of [null, {}, 'x', 3]) expect(cleanRemovedIds(bad)).toEqual([])
  })
})

describe('jumpListMode', () => {
  const mode = (packaged: boolean, given: boolean, value: string, testAumid: unknown) =>
    jumpListMode({ packaged, userDataDirGiven: given, userDataDirValue: value, testAumid })

  it('sets the real list only in the installed launcher on its own profile', () => {
    expect(mode(true, false, '', undefined)).toEqual({ mode: 'real', aumid: LAUNCHER_AUMID })
    expect(mode(false, false, '', undefined).mode).toBe('preview')
    expect(mode(true, true, 'C:\\t', undefined).mode).toBe('preview')
    // The test name alone is not enough: a profile of its own is needed too.
    expect(mode(true, false, '', 'rulz.test').mode).toBe('real')
    expect(mode(false, false, '', 'rulz.test').mode).toBe('preview')
  })

  it('uses the test AppUserModelID with a profile folder Chromium takes', () => {
    expect(mode(true, true, 'C:\\t', 'rulz.jumplist.test')).toEqual({ mode: 'test', aumid: 'rulz.jumplist.test' })
    expect(mode(false, true, 'C:\\t', 'rulz.jumplist.test').mode).toBe('test')
  })

  it('does nothing at all with a --user-data-dir that names no folder (it may be the owner’s profile)', () => {
    // A bare switch, or the folder after a space: Chromium's value is empty.
    expect(mode(true, true, '', 'rulz.jumplist.test')).toEqual({ mode: 'off', aumid: LAUNCHER_AUMID })
    expect(mode(true, true, '   ', 'rulz.jumplist.test').mode).toBe('off')
    expect(mode(false, true, '', undefined).mode).toBe('off')
    expect(mode(true, true, '', undefined).mode).toBe('off')
  })

  it('never takes the launcher’s own id or an odd one as the test id', () => {
    for (const bad of ['', '  ', LAUNCHER_AUMID, 'COM.RULZ.AITOOLSSUITE', 'a b', 'x;y', '-x', 3, null]) {
      expect(cleanTestAumid(bad), String(bad)).toBeNull()
      expect(mode(true, true, 'C:\\t', bad).mode).toBe('preview')
    }
  })

  it('sees --user-data-dir on the command line in any form', () => {
    expect(hasUserDataDir(['x.exe', '--user-data-dir=C:\\t'])).toBe(true)
    expect(hasUserDataDir(['x.exe', '--user-data-dir', 'C:\\t'])).toBe(true)
    expect(hasUserDataDir(['x.exe', '--user-data-directory=x', '--rulz-launch=a'])).toBe(false)
  })
})

describe('items', () => {
  it('starts the app through the launcher, with a short enough description', () => {
    const view = views([ALL[0]])[0]
    const long = { ...view, app: { ...view.app, tagline: 'x'.repeat(400) } }
    const item = jumpListItem(long, { program: 'C:\\L\\launcher.exe', argsPrefix: '"C:\\dev" ', iconPath: 'C:\\i.ico' })
    expect(item).toMatchObject({
      type: 'task',
      program: 'C:\\L\\launcher.exe',
      args: `"C:\\dev" --rulz-launch=${ALL[0]}`,
      title: view.app.name,
      iconPath: 'C:\\i.ico',
      iconIndex: 0
    })
    expect(item.description!.length).toBeLessThan(260)
    expect(jumpListItem(view, { program: 'p', argsPrefix: '', iconPath: 'i' }).description).toBe(view.app.tagline)
  })

  it('quotes the app folder and the profile as Windows reads them back', () => {
    expect(jumpListArgsPrefix({ appPath: null, userDataDir: null })).toBe('')
    expect(jumpListArgsPrefix({ appPath: 'D:\\', userDataDir: 'D:\\' })).toBe('D:\\ --user-data-dir=D:\\ ')
    expect(jumpListArgsPrefix({ appPath: 'C:\\dev\\my launcher', userDataDir: 'C:\\t p\\' })).toBe(
      '"C:\\dev\\my launcher" "--user-data-dir=C:\\t p\\\\" '
    )
    // The item's own switch is still found behind them.
    const args = `${jumpListArgsPrefix({ appPath: 'C:\\a b', userDataDir: 'D:\\x y\\' })}--rulz-launch=${ALL[0]}`
    expect(launchIdInArgs(args)).toBe(ALL[0])
  })

  it('falls back to one Tasks list with the same items', () => {
    const a = { type: 'task' as const, title: 'a' }
    const b = { type: 'task' as const, title: 'b' }
    expect(tasksFallback([{ type: 'custom', name: 'x', items: [a] }, { type: 'custom', name: 'y', items: [b] }])).toEqual([
      { type: 'tasks', items: [a, b] }
    ])
  })
})

describe('JumpList', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  function setup(mode: JumpListOptions['mode'], o: { removedFile?: string; removedArgs?: unknown[]; answers?: string[] } = {}) {
    const files = new Map<string, string>()
    if (o.removedFile !== undefined) files.set('removed', o.removedFile)
    const sets: unknown[] = []
    const answers = [...(o.answers ?? [])]
    let source = { views: views(ALL.slice(0, 3), { [ALL[1]]: 5 }), installedOrder: undefined as string[] | undefined }
    let removedArgs = o.removedArgs ?? []
    const logs: string[] = []
    const list = new JumpList({
      mode,
      source: () => source,
      item: (v) => jumpListItem(v, { program: 'launcher.exe', argsPrefix: '', iconPath: 'i.ico' }),
      setJumpList: (c) => {
        sets.push(c)
        const answer = answers.shift() ?? 'ok'
        // As Windows: removals are reported until the next successful set.
        if (answer === 'ok') removedArgs = []
        return answer
      },
      removedArgs: () => removedArgs,
      removedFile: 'removed',
      previewFile: 'preview',
      resultFile: 'result',
      log: (m) => logs.push(m),
      writeFile: (p, t) => void files.set(p, t),
      readFile: (p) => {
        const t = files.get(p)
        if (t === undefined) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' })
        return t
      }
    })
    return {
      list,
      files,
      sets,
      logs,
      setSource: (s: typeof source) => (source = s),
      setRemovedArgs: (a: unknown[]) => (removedArgs = a)
    }
  }

  it('in preview mode only writes the preview, never calling Windows', () => {
    const t = setup('preview', { removedArgs: [`--rulz-launch=${ALL[0]}`] })
    t.list.update()
    expect(t.sets).toEqual([])
    const preview = JSON.parse(t.files.get('preview')!)
    expect(preview.mode).toBe('preview')
    expect(preview.categories.map((c: { name: string }) => c.name)).toEqual([RECENT_GROUP, MY_APPS_GROUP])
    expect(preview.categories[0].items[0].args).toBe(`--rulz-launch=${ALL[1]}`)
    // The removed items are not even read in preview mode.
    expect(t.list.removedIds()).toEqual([])
  })

  it('sets the list, and not again while it is unchanged', () => {
    const t = setup('real')
    t.list.update()
    t.list.update()
    expect(t.sets).toHaveLength(1)
    expect(t.files.has('preview')).toBe(false)
  })

  it('debounces, and flush sets a waiting update at once', () => {
    const t = setup('real')
    t.list.schedule()
    t.list.schedule()
    expect(t.sets).toHaveLength(0)
    t.list.flush()
    expect(t.sets).toHaveLength(1)
    vi.advanceTimersByTime(1000)
    expect(t.sets).toHaveLength(1)
    t.list.flush()
    expect(t.sets).toHaveLength(1)
  })

  it('clears the list when nothing is installed', () => {
    const t = setup('real')
    t.setSource({ views: views([]), installedOrder: undefined })
    t.list.update()
    expect(t.sets).toEqual([null])
  })

  it('falls back to one Tasks list when custom categories are refused', () => {
    const t = setup('test', { answers: ['customCategoryAccessDeniedError', 'ok'] })
    t.list.update()
    expect(t.sets).toHaveLength(2)
    expect((t.sets[1] as { type: string }[]).map((c) => c.type)).toEqual(['tasks'])
    expect(JSON.parse(t.files.get('result')!)).toEqual({ result: 'customCategoryAccessDeniedError', fallback: 'ok' })
    // Set: the same list is not set again.
    t.list.update()
    expect(t.sets).toHaveLength(2)
  })

  it('tries again after a failed set and says so', () => {
    const t = setup('real', { answers: ['error'] })
    t.list.update()
    t.list.update()
    expect(t.sets).toHaveLength(2)
    expect(t.logs.join('\n')).toContain('error')
  })

  it('keeps removed apps out, saved before the set, until cleared', () => {
    const t = setup('real', { removedArgs: [`--rulz-launch=${ALL[1]}`, 'junk', undefined] })
    t.list.update()
    expect(t.files.get('removed')).toBe(JSON.stringify([ALL[1]]))
    const args = JSON.stringify(t.sets[0])
    expect(args).not.toContain(`--rulz-launch=${ALL[1]}`)
    // Windows reports them only once; the file keeps them.
    t.setRemovedArgs([])
    t.list.update()
    expect(t.list.removedIds()).toEqual([ALL[1]])
    t.list.clearRemoved()
    expect(t.files.get('removed')).toBe('[]')
    t.list.update()
    expect(JSON.stringify(t.sets.at(-1))).toContain(`--rulz-launch=${ALL[1]}`)
  })

  it('a removal Windows has not seen a set since does not survive a clear', () => {
    const t = setup('real')
    t.list.update()
    const a = `--rulz-launch=${ALL[0]}`
    expect(JSON.stringify(t.sets.at(-1))).toContain(a)
    // The user takes app A off the list in Windows, then clears the history before any update.
    t.setRemovedArgs([a])
    t.list.clearRemoved()
    t.list.update()
    // The set right after leaves A out (Windows would drop the group), without saving it...
    expect(JSON.stringify(t.sets.at(-2))).not.toContain(a)
    expect(t.files.get('removed')).toBe('[]')
    expect(t.list.removedIds()).toEqual([])
    // ...and once that set went through, the list is set again with A back.
    expect(JSON.stringify(t.sets.at(-1))).toContain(a)
    expect(t.sets).toHaveLength(3)
    // From now on a removal is saved again.
    t.setRemovedArgs([a])
    t.setSource({ views: views(ALL.slice(0, 4), { [ALL[1]]: 5 }), installedOrder: undefined })
    t.list.update()
    expect(t.list.removedIds()).toEqual([ALL[0]])
  })

  it('after a clear, a failed set keeps the unsaved removals out until one goes through', () => {
    const t = setup('real', { answers: ['ok', 'error'] })
    t.list.update()
    const a = `--rulz-launch=${ALL[0]}`
    t.setRemovedArgs([a])
    t.list.clearRemoved()
    t.list.update()
    expect(JSON.stringify(t.sets.at(-1))).not.toContain(a)
    expect(t.list.removedIds()).toEqual([])
    t.list.update()
    expect(t.sets).toHaveLength(4)
    expect(JSON.stringify(t.sets.at(-2))).not.toContain(a)
    expect(JSON.stringify(t.sets.at(-1))).toContain(a)
  })

  it('in off mode never calls Windows and writes nothing', () => {
    const t = setup('off', { removedArgs: [`--rulz-launch=${ALL[0]}`] })
    t.list.update()
    t.list.schedule()
    t.list.flush()
    expect(t.sets).toEqual([])
    expect([...t.files.keys()]).toEqual([])
  })

  it('reads the removed apps saved by an earlier run, tolerating a bad file', () => {
    expect(setup('real', { removedFile: JSON.stringify([ALL[2], 'nope']) }).list.removedIds()).toEqual([ALL[2]])
    expect(setup('real', { removedFile: '{not json' }).list.removedIds()).toEqual([])
  })

  it('never throws', () => {
    const t = setup('real')
    t.setSource(null as never)
    expect(() => t.list.update()).not.toThrow()
    expect(t.logs.join('\n')).toContain('Jump list not updated')
  })
})
