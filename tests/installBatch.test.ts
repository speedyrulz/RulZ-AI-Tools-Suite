import { beforeEach, describe, expect, it, vi } from 'vitest'
import { INSTALL_BLOCKS_UPDATE_ALL, UPDATE_ALL_BLOCKS_INSTALL, type BatchItem, type BatchResult } from '../src/shared/backupInstall'
import type { RestorePreview } from '../src/shared/settingsBackup'
import type { AppView, InstalledInfo, InstallOptions, JobState } from '../src/shared/types'
import { installBatch, progressText, queueRows, type BatchPorts } from '../src/renderer/src/lib/installBatch'

// The queue with made-up calls, and the store's actions with a made-up window: nothing is installed.

const warned = vi.hoisted(() => {
  const list: string[] = []
  Object.assign(globalThis, { location: { search: '' } })
  return list
})
vi.mock('sonner', () => ({
  toast: Object.assign(() => undefined, { success: () => undefined, error: () => undefined, info: () => undefined, warning: (text: string) => void warned.push(text) })
}))

const info = (more: Partial<InstalledInfo> = {}): InstalledInfo => ({
  dir: 'D:\\x',
  launchPath: 'D:\\x\\a.exe',
  launchArgs: [],
  version: 'v9.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-12-01T00:00:00.000Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false,
  ...more
})
const item = (appId: string, more: Partial<BatchItem> = {}): BatchItem => ({ appId, name: appId.toUpperCase(), components: [], shortcuts: { desktop: true, startMenu: false }, target: null, note: null, ...more })
const target = { tag: 't-v1.0.0', version: 'v1.0.0', sha: null }

/**
 * A PC: `ends` says how the next jobs of an app end ('done' unless said). A first install writes a record unless it fails;
 * `setupFails` leaves the record of a source app whose setup did not finish.
 */
function pc(o: { ends?: Record<string, JobState['phase'][]>; installed?: Record<string, InstalledInfo>; setupFails?: string[] } = {}) {
  const records: Record<string, InstalledInfo> = { ...o.installed }
  const jobs: Record<string, JobState> = {}
  const calls: string[] = []
  const options: InstallOptions[] = []
  const flag = { cancelled: false }
  const run = (id: string, action: JobState['action'], done: () => void): void => {
    const phase = o.ends?.[id]?.shift() ?? 'done'
    if (phase === 'done') done()
    else if (o.setupFails?.includes(id)) records[id] = info({ needsSetup: true, ...(action === 'install-version' ? { version: 'v1.0.0', held: true } : {}) })
    jobs[id] = { appId: id, action, phase, label: '', progress: null, ...(phase === 'error' ? { error: 'The disk is full.' } : {}) }
  }
  const ports: BatchPorts = {
    views: async () => ['a', 'b', 'c', 'd', 'e'].map((id) => ({ app: { id }, installed: records[id] ?? null, missing: false, job: null }) as unknown as AppView),
    job: (id) => jobs[id],
    dismissJob: (id) => void delete jobs[id],
    defaultDir: async (id) => `D:\\Apps\\${id}`,
    install: async (id, opts) => {
      calls.push(`install ${id}`)
      options.push(opts)
      run(id, 'install', () => (records[id] = info()))
    },
    installVersion: async (id, tag) => {
      calls.push(`version ${id} ${tag}`)
      run(id, 'install-version', () => (records[id] = info({ version: 'v1.0.0', held: true })))
    },
    hold: async (id) => {
      calls.push(`hold ${id}`)
      records[id] = { ...records[id], held: true }
    },
    cancel: async (id) => void calls.push(`cancel ${id}`),
    wait: async (id) => jobs[id].phase,
    cancelled: () => flag.cancelled
  }
  return { ports, calls, options, records, jobs, flag }
}
const outcomes = (results: BatchResult[]) => results.map((r) => [r.appId, r.outcome])

describe('installing the apps of a backup', () => {
  it('installs one after the other, into the default folder, and holds the held ones at their version', async () => {
    const w = pc()
    const results = await installBatch([item('a', { components: ['llama-cpp'] }), item('b', { target })], w.ports)
    expect(w.calls).toEqual(['install a', 'install b', 'version b t-v1.0.0', 'hold b'])
    expect(w.options[0]).toEqual({ dir: 'D:\\Apps\\a', desktopShortcut: true, startMenuShortcut: false, components: ['llama-cpp'], launchAfter: false, installPrerequisites: true })
    expect(results).toEqual([{ appId: 'a', name: 'A', outcome: 'done', tried: true, reason: null }, { appId: 'b', name: 'B', outcome: 'done', tried: true, reason: null }])
  })
  it('only holds when the install gave the saved version', async () => {
    const w = pc()
    await installBatch([item('a', { target: { ...target, version: 'v9.0.0' }, note: null })], w.ports)
    expect(w.calls).toEqual(['install a', 'hold a'])
    // A source install is at a commit, which the release's source tag names.
    const s = pc()
    s.ports.install = async () => void (s.records['a'] = info({ version: 'abcdef1'.padEnd(40, '0') }))
    s.ports.wait = async () => 'done'
    await installBatch([item('a', { target: { ...target, sha: 'abcdef1'.padEnd(40, '0') } })], s.ports)
    expect(s.calls).toEqual(['hold a'])
  })
  it('says when the version is not the saved one though all went well', async () => {
    const w = pc()
    expect(await installBatch([item('a', { note: 'Installed at the newest version and not held.' })], w.ports)).toMatchObject([{ outcome: 'offSaved', reason: 'Installed at the newest version and not held.' }])
  })
  it('leaves an app at the newest, not held, when the second step fails, and goes on', async () => {
    const w = pc({ ends: { a: ['done', 'error'] } })
    const results = await installBatch([item('a', { target }), item('b')], w.ports)
    expect(w.calls).toEqual(['install a', 'version a t-v1.0.0', 'install b'])
    expect(results[0]).toMatchObject({ outcome: 'offSaved', reason: 'It is installed at the newest version and is not held, because it could not be switched to v1.0.0. The disk is full.' })
    expect(w.records['a'].held).toBeUndefined()

    // Refused before there is a job.
    const r = pc()
    r.ports.installVersion = async () => {
      throw new Error('Close A first')
    }
    expect((await installBatch([item('a', { target })], r.ports))[0].reason).toContain('could not be switched to v1.0.0. Close A first.')
    // A hold that fails is said too.
    const h = pc()
    h.ports.hold = async () => {
      throw new Error('Wait')
    }
    expect(await installBatch([item('a', { target })], h.ports)).toMatchObject([{ outcome: 'offSaved', reason: 'It is at v1.0.0 but is not held. Wait.' }])
  })
  it('names a failed setup, of the install and of the switch, and goes on', async () => {
    const w = pc({ ends: { a: ['error'], b: ['done', 'error'] }, setupFails: ['a', 'b'] })
    const results = await installBatch([item('a', { target }), item('b', { target }), item('c')], w.ports)
    expect(outcomes(results)).toEqual([['a', 'setup'], ['b', 'setup'], ['c', 'done']])
    expect(results[0].reason).toBe('The disk is full. Its setup did not finish. Use Finish setup. It is not held at v1.0.0 yet: do that under Other versions on its page afterwards.')
    expect(results[1].reason).toContain('while being switched to v1.0.0, and is held there. Use Finish setup.')
    expect(w.calls).toEqual(['install a', 'install b', 'version b t-v1.0.0', 'install c'])
  })
  it('gives the job\'s reason for an install that failed', async () => {
    const w = pc({ ends: { a: ['error'] } })
    expect(await installBatch([item('a'), item('b')], w.ports)).toMatchObject([{ outcome: 'notInstalled', reason: 'The disk is full.' }, { outcome: 'done' }])
  })
  it('stops when an app is cancelled, and names the rest', async () => {
    const w = pc({ ends: { a: ['cancelled'] } })
    const results = await installBatch([item('a', { target }), item('b')], w.ports)
    expect(w.calls).toEqual(['install a'])
    expect(results).toMatchObject([{ outcome: 'notInstalled', reason: 'Cancelled while it was being installed.' }, { outcome: 'notInstalled', reason: 'Cancelled before its turn.' }])
  })
  it('does not switch versions after Cancel, also when the install was already done', async () => {
    const w = pc()
    w.ports.wait = async (id) => {
      w.flag.cancelled = true
      return w.jobs[id].phase
    }
    const results = await installBatch([item('a', { target }), item('b')], w.ports)
    // (cancelled right after the job was started: it is cancelled there too)
    expect(w.calls).toEqual(['install a'])
    expect(outcomes(results)).toEqual([['a', 'offSaved'], ['b', 'notInstalled']])
  })
  it('cancels a job that started after Cancel was clicked, and starts none before its turn', async () => {
    const w = pc()
    const install = w.ports.install
    w.ports.install = async (id, opts) => {
      w.flag.cancelled = true
      await install(id, opts)
    }
    await installBatch([item('a'), item('b')], w.ports)
    expect(w.calls).toEqual(['install a', 'cancel a'])

    const before = pc()
    before.ports.defaultDir = async () => {
      before.flag.cancelled = true
      return 'D:\\x'
    }
    expect((await installBatch([item('a')], before.ports))[0]).toMatchObject({ outcome: 'notInstalled', reason: 'Cancelled before its turn.' })
    expect(before.calls).toEqual([])
  })
  it('does not install again what was installed meanwhile, or is being installed', async () => {
    const w = pc({ installed: { a: info(), b: info(), c: info({ version: 'v1.0.0', held: true }), d: info({ needsSetup: true }) } })
    w.jobs['e'] = { appId: 'e', action: 'install', phase: 'downloading', label: '', progress: 0 }
    const results = await installBatch([item('a'), item('b', { target }), item('c', { target }), item('d'), item('e')], w.ports)
    expect(w.calls).toEqual([])
    expect(outcomes(results)).toEqual([['a', 'leftOut'], ['b', 'offSaved'], ['c', 'leftOut'], ['d', 'setup'], ['e', 'notInstalled']])
    expect(results[4].reason).toContain('already being installed')
  })
  it('reports the step it is at', async () => {
    const w = pc()
    const steps: string[] = []
    w.ports.onStep = (p) => void steps.push(`${p.appId} ${p.step} ${p.number}/${p.total}`)
    await installBatch([item('a', { target }), item('b')], w.ports)
    expect(steps).toEqual(['a installing 1/2', 'a switching 1/2', 'a holding 1/2', 'b installing 2/2'])
  })
})

describe('the queue as it is shown', () => {
  it('says in one line where it is', () => {
    expect(progressText(null, false)).toBe('Getting ready…')
    expect(progressText({ appId: 'a', name: 'A', step: 'switching', number: 1, total: 2 }, false)).toBe('Switching to your held version of A, app 1 of 2.')
    expect(progressText({ appId: 'a', name: 'A', step: 'installing', number: 1, total: 2 }, true)).toBe('Cancelling…')
  })
  it('lists every app of the batch in its order, with how it ended or that it waits', () => {
    const results: BatchResult[] = [{ appId: 'a', name: 'A', outcome: 'notInstalled', tried: true, reason: 'No.' }]
    const rows = queueRows([item('a'), item('b'), item('c')], results, { appId: 'b', name: 'B', step: 'installing', number: 2, total: 3 })
    expect(rows.map((r) => [r.appId, r.word])).toEqual([['a', 'Not installed'], ['b', 'In progress'], ['c', 'Waiting']])
  })
})

// ---------- The store ----------

interface Store {
  useApps: {
    getState(): {
      backupInstall: { running: boolean; cancelling: boolean; preview: RestorePreview | null; results: BatchResult[] } | null
      updatingAll: boolean
      updateAll(): Promise<void>
      openBackup(): Promise<{ ok: boolean; preview?: RestorePreview }>
      installFromBackup(preview: RestorePreview, items: BatchItem[], left: BatchResult[]): Promise<void>
      cancelBackupInstall(): void
      closeBackup(backupId: string): void
    }
    setState(state: Record<string, unknown>): void
  }
}

const preview = (confirmId: string): RestorePreview => ({ confirmId, backupId: 'b1', fileName: 'f', createdAt: null, launcher: null, apps: [], installs: [], unknownInstalls: [] })

describe('the store', () => {
  let store: Store['useApps']
  let calls: string[]
  /** Lets the running install end. */
  let release: () => void

  beforeEach(async () => {
    calls = []
    warned.length = 0
    const gate = new Promise<void>((resolve) => (release = resolve))
    const invoke = async (channel: string, ...args: unknown[]): Promise<unknown> => {
      calls.push(channel)
      if (channel === 'apps:list') return []
      if (channel === 'apps:defaultDir') return 'D:\\x'
      if (channel === 'apps:install') {
        await gate
        store.setState({ jobs: { [args[0] as string]: { appId: args[0], action: 'install', phase: 'done', label: '', progress: 1 } } })
      }
      if (channel === 'settingsBackup:again') return preview('new')
      if (channel === 'settingsBackup:open') return { ok: true, preview: preview('file') }
      return undefined
    }
    Object.assign(globalThis, { window: { rulz: { invoke, on: () => () => undefined } } })
    store = (await vi.importActual<Store>('../src/renderer/src/stores/apps')).useApps
    store.setState({ backupInstall: null, updatingAll: false, batchRunning: false, checkingAll: false, updateAllPlan: null, jobs: {} })
  })

  it.each([
    ['runs here', { updatingAll: true }],
    ['runs in the main process', { batchRunning: true }],
    ['looks at which apps are open', { checkingAll: true }],
    ['asks its question', { updateAllPlan: { id: 'p' } }]
  ])('refuses while Update all %s, in words', async (_name, busy) => {
    store.setState(busy)
    await store.getState().installFromBackup(preview('old'), [item('a')], [])
    expect(warned).toEqual([UPDATE_ALL_BLOCKS_INSTALL])
    expect(calls).toEqual([])
    expect(store.getState().backupInstall).toBeNull()
  })
  it('keeps the queue and its progress without the dialog, and makes the preview anew at the end', async () => {
    const run = store.getState().installFromBackup(preview('old'), [item('a')], [{ appId: 'z', name: 'Z', outcome: 'leftOut', tried: false, reason: 'Not ticked.' }])
    // Update all and a second batch are refused meanwhile.
    await store.getState().updateAll()
    await store.getState().installFromBackup(preview('old'), [item('b')], [])
    expect(warned).toEqual([INSTALL_BLOCKS_UPDATE_ALL, 'Apps are already being installed from a backup.'])
    expect(store.getState().updatingAll).toBe(false)
    // Not even the look at which apps are open.
    expect(calls).not.toContain('apps:updateAllInfo')
    // Closing the dialog does not end it, and opening a backup shows it instead of asking for a file.
    store.getState().closeBackup('b1')
    expect(store.getState().backupInstall).toMatchObject({ running: true })
    expect(await store.getState().openBackup()).toMatchObject({ ok: true, preview: { confirmId: 'old' } })
    expect(calls).not.toContain('settingsBackup:open')
    expect(calls).not.toContain('settingsBackup:close')
    release()
    await run
    expect(store.getState().backupInstall).toMatchObject({ running: false, preview: { confirmId: 'new' } })
    expect(store.getState().backupInstall!.results.map((r) => r.appId)).toEqual(['z', 'a'])
    // The end is shown until the dialog that shows it is closed; then a file is asked for again.
    expect(await store.getState().openBackup()).toMatchObject({ preview: { confirmId: 'new' } })
    store.getState().closeBackup('b1')
    expect(store.getState().backupInstall).toBeNull()
    expect(await store.getState().openBackup()).toMatchObject({ preview: { confirmId: 'file' } })
  })
  it('cancels the app being installed', async () => {
    const run = store.getState().installFromBackup(preview('old'), [item('a'), item('b')], [])
    await vi.waitFor(() => expect(calls).toContain('apps:install'))
    store.getState().cancelBackupInstall()
    expect(store.getState().backupInstall).toMatchObject({ cancelling: true })
    expect(calls).toContain('apps:cancel')
    release()
    await run
    expect(calls.filter((c) => c === 'apps:install')).toHaveLength(1)
    expect(store.getState().backupInstall).toMatchObject({ running: false, cancelling: false })
  })
})
