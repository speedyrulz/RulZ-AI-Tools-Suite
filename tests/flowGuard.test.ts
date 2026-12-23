import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { InstalledInfo } from '@shared/types'
import type { AppSpec, RestoreChoice } from '../src/shared/settingsBackup'
import type { AppView } from '../src/shared/types'
import type { CleanupContext } from '@shared/maintenance'
import { CleanupSession } from '../src/main/cleanup'
import { SettingsBackup, type SettingsBackupDeps } from '../src/main/settingsBackup'
import { Store } from '../src/main/store'

// The launcher's Clean up, its restore (and undo) of settings, and its Stop leave alone an app that a running workflow
// uses, and say which workflow (stage 3). Checked in the main process, not only on the page.

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
const { AppManager } = await import('../src/main/apps')

const REASON = 'The workflow mira is running and uses RulZ AI Trainer. Stop it or wait until it is finished, then try again.'

let dir = ''
beforeEach(() => (dir = mkdtempSync(join(tmpdir(), 'rulz-flowguard-'))))
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('Stop', () => {
  async function manager(workflowBlocks: (id: string) => Promise<string | null>): Promise<InstanceType<typeof AppManager>> {
    const store = new Store(join(dir, 'store'))
    await store.init()
    const info: InstalledInfo = {
      dir: join(dir, 'trainer'), launchPath: join(dir, 'trainer', 'x.exe'), launchArgs: [], version: 'v1.2.0', method: 'zip', managed: true,
      installedAt: '2026-11-13T00:00:00.000Z', shortcuts: { desktop: null, startMenu: null }, components: [], needsSetup: false
    }
    await store.setInstalled('rulz-trainer', info)
    const at = { catalogDir: join(dir, 'catalog'), downloadsDir: join(dir, 'downloads'), iconsDir: join(dir, 'icons') }
    return new AppManager({ store, ...at, emitApps: () => undefined, emitJob: () => undefined, emitLog: () => undefined, workflowBlocks })
  }

  it('refuses an app a running workflow uses, naming the workflow, also when asked without the question', async () => {
    const asked: string[] = []
    const m = await manager(async (id) => {
      asked.push(id)
      return id === 'rulz-trainer' ? REASON : null
    })
    await expect(m.stopInfo('rulz-trainer')).rejects.toThrow(REASON)
    await expect(m.stop('rulz-trainer')).rejects.toThrow(REASON)
    await expect(m.stop('rulz-trainer', true, 'some-confirm-id')).rejects.toThrow(REASON)
    expect(asked).toEqual(['rulz-trainer', 'rulz-trainer', 'rulz-trainer'])
  })

  it('asks, and goes on as before, for an app no workflow uses', async () => {
    const asked: string[] = []
    const m = await manager(async (id) => {
      asked.push(id)
      return null
    })
    await m.stop('rulz-trainer').catch((e: Error) => expect(e.message).not.toBe(REASON))
    expect(asked).toEqual(['rulz-trainer'])
  })
})

describe('Clean up', () => {
  const app = (n: string): string => join(dir, 'Apps', n)
  const pip = (): string => join(dir, 'Local', 'pip', 'Cache')
  const put = (file: string, bytes: number): void => {
    mkdirSync(join(file, '..'), { recursive: true })
    writeFileSync(file, Buffer.alloc(bytes))
  }

  it('leaves the folders of an app a running workflow uses, and says why; the others are moved', async () => {
    const installs = [
      { appId: 'rulz-trainer', dir: app('T'), managed: true },
      { appId: 'other', dir: app('O'), managed: true }
    ]
    put(join(app('T'), 'keep.txt'), 1)
    put(join(app('O'), 'keep.txt'), 1)
    put(join(app('T.rulz-new'), 'new.bin'), 30)
    put(join(app('O.rulz-new'), 'new.bin'), 40)
    put(join(pip(), 'x', 'wheel.whl'), 20)
    const trash = vi.fn(async (_p: string) => undefined)
    const asked: string[] = []
    const session = new CleanupSession({
      trash,
      realpath: async (p) => p,
      blocks: async (id) => {
        asked.push(id)
        return id === 'rulz-trainer' ? REASON : null
      }
    })
    const ctx = (): CleanupContext => ({ installs, realDirs: [], pipCache: pip(), anyBusy: () => false })
    const l = await session.list(ctx(), { LOCALAPPDATA: join(dir, 'Local') }, join(dir, 'home'), (id) => id)
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.failed).toEqual([{ path: app('T.rulz-new'), reason: REASON }])
    expect(r.moved).toEqual([app('O.rulz-new'), pip()])
    expect(trash.mock.calls.map((c) => c[0])).toEqual(r.moved)
    // (asked right before each move; the pip cache is no app's)
    expect(asked).toEqual(['rulz-trainer', 'other'])
  })
})

describe('Restoring settings', () => {
  const SPEC: AppSpec[] = [
    {
      appId: 'alpha',
      stores: [
        {
          id: 'settings', label: 'Settings', format: 'json', place: { base: 'appData', rel: 'Alpha/settings.json' }, missing: 'startOnce',
          fields: [{ path: ['theme'], kind: { t: 'enum', values: ['dark', 'light'] }, cls: 'auto', label: 'theme' }], secrets: []
        }
      ],
      notIncluded: ''
    }
  ]
  const at = (...p: string[]): string => join(dir, ...p)
  const LIVE = (): string => at('roaming', 'Alpha', 'settings.json')
  let blocked: string | null
  const asked: string[] = []

  function engine(more: Partial<SettingsBackupDeps> = {}): SettingsBackup {
    return new SettingsBackup({
      spec: SPEC,
      env: {},
      home: at('home'),
      appData: at('roaming'),
      localAppData: at('localapp'),
      registry: { read: async () => new Map(), write: async () => undefined },
      userData: at('launcher'),
      launcherVersion: '1.53.0',
      now: () => Date.now(),
      views: () => [{ app: { id: 'alpha', name: 'ALPHA' }, missing: false, installed: { dir: at('apps', 'alpha'), version: 'v1.0.0' } } as unknown as AppView],
      runsNow: async (ids) => new Map(ids.map((id) => [id, false])),
      anyBusy: () => false,
      setLock: () => undefined,
      holdLaunch: () => undefined,
      saveDialog: async () => null,
      openDialog: async () => at('in', 'backup.json'),
      log: () => undefined,
      stepMs: 3000,
      workflowBlocks: async (id) => {
        asked.push(id)
        return blocked
      },
      ...more
    })
  }

  beforeEach(() => {
    for (const d of ['roaming', 'localapp', 'home', 'launcher', 'in', join('apps', 'alpha')]) mkdirSync(at(d), { recursive: true })
    mkdirSync(at('roaming', 'Alpha'), { recursive: true })
    writeFileSync(LIVE(), '{"theme": "dark"}')
    const backup = { format: 'rulz-settings-backup', version: 1, createdAt: '2026-12-15T10:00:00.000Z', launcher: '1.53.0', apps: [{ id: 'alpha', version: 'v1.0.0', stores: { settings: { fields: { theme: 'light' } } } }] }
    writeFileSync(at('in', 'backup.json'), JSON.stringify(backup))
    blocked = null
    asked.length = 0
  })

  async function restore(e: SettingsBackup, closedByOwner = false) {
    const p = await e.preview()
    if (!p.ok) throw new Error(p.message)
    const choice: RestoreChoice = { appId: 'alpha', rows: [], newerOk: false, closedByOwner }
    return e.restore(p.preview.confirmId, [choice])
  }

  it('leaves the settings of an app a running workflow uses as they are, whatever the owner said about closing it', async () => {
    blocked = REASON
    const r = await restore(engine(), true)
    expect(r.apps[0]).toMatchObject({ appId: 'alpha', changed: 0, message: REASON })
    expect(readFileSync(LIVE(), 'utf8')).toBe('{"theme": "dark"}')
    expect(asked).toEqual(['alpha'])
  })

  it('restores, and undoes, as before when no workflow uses it; an undo is refused while one does', async () => {
    const e = engine()
    const r = await restore(e)
    expect(r.apps[0]).toMatchObject({ appId: 'alpha', changed: 1 })
    expect(readFileSync(LIVE(), 'utf8')).toContain('light')
    blocked = REASON
    const v = (await e.undoView())!
    const u = await e.undo(v.confirmId, ['alpha'])
    expect(u.apps[0]).toMatchObject({ appId: 'alpha', message: REASON })
    expect(readFileSync(LIVE(), 'utf8')).toContain('light')
    blocked = null
    const v2 = (await e.undoView())!
    expect((await e.undo(v2.confirmId, [])).apps[0]).toMatchObject({ ok: true, changed: 1 })
    expect(readFileSync(LIVE(), 'utf8')).toBe('{"theme": "dark"}')
  })

  it('counts a question that is not answered in time as a workflow that uses it', async () => {
    const r = await restore(engine({ stepMs: 20, workflowBlocks: () => new Promise(() => undefined) }))
    expect(r.apps[0].message).toMatch(/cannot tell whether a workflow uses it/)
    expect(readFileSync(LIVE(), 'utf8')).toBe('{"theme": "dark"}')
  })
})
