import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { getFetch, setFetch } from '../src/main/github'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')

const original = getFetch()
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-lock-'))
  setFetch(async () => {
    throw new TypeError('offline')
  })
})
afterEach(async () => {
  setFetch(original)
  await rm(dir, { recursive: true, force: true })
})

describe('the cleanup lock', () => {
  it('refuses every job start while Clean up is moving folders, and not after', async () => {
    const store = new Store(join(dir, 'data'))
    await store.init()
    const m = new AppManager({
      store,
      catalogDir: join(dir, 'catalog'),
      downloadsDir: join(dir, 'downloads'),
      iconsDir: join(dir, 'icons'),
      emitApps: () => undefined,
      emitJob: () => undefined,
      emitLog: () => undefined
    })
    const opts = { dir: join(dir, 'Apps', 'Grid'), desktopShortcut: false, startMenuShortcut: false, components: [], launchAfter: false, installPrerequisites: false }
    m.setLock('cleanup', true)
    await expect(m.install('image-grid', opts)).rejects.toThrow(/moving leftover folders to the Recycle Bin/)
    await expect(m.update('image-grid')).rejects.toThrow()
    await expect(m.repair('image-grid')).rejects.toThrow()
    expect(m.hasActiveJobs()).toBe(false)
    // Its own lock does not make Clean up stop; a settings restore would wait for it, and can't take or give back its lock.
    expect(m.busyFor('cleanup')).toBe(false)
    expect(m.busyFor('settings')).toBe(true)
    m.setLock('settings', true)
    m.setLock('settings', false)
    expect(m.busyFor('settings')).toBe(true)
    m.setLock('cleanup', false)
    // Without the lock the same call gets as far as its own checks (the app is not installed), not the lock message.
    await expect(m.update('image-grid')).rejects.not.toThrow(/moving leftover folders/)
  })

  it('a settings restore refuses jobs and the start of its apps, and not after', async () => {
    const store = new Store(join(dir, 'data'))
    await store.init()
    const m = new AppManager({
      store,
      catalogDir: join(dir, 'catalog'),
      downloadsDir: join(dir, 'downloads'),
      iconsDir: join(dir, 'icons'),
      emitApps: () => undefined,
      emitJob: () => undefined,
      emitLog: () => undefined
    })
    // A program that is not there: without the hold the start stops at "is missing", so nothing can run here.
    await store.setInstalled('image-grid', { version: '1.0.0', dir, launchPath: join(dir, 'gone.exe'), launchArgs: [], managed: true } as never)
    m.setLock('settings', true)
    m.holdLaunch(['image-grid'])
    await expect(m.repair('image-grid')).rejects.toThrow(/restoring settings/)
    await expect(m.launch('image-grid')).rejects.toThrow(/restoring .* settings/)
    expect(m.busyFor('cleanup')).toBe(true)
    m.setLock('settings', false)
    m.holdLaunch(null)
    await expect(m.launch('image-grid')).rejects.toThrow(/is missing/)
  })
})
