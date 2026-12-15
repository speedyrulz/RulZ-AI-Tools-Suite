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
    m.setCleanupLock(true)
    await expect(m.install('image-grid', opts)).rejects.toThrow(/moving leftover folders to the Recycle Bin/)
    await expect(m.update('image-grid')).rejects.toThrow()
    await expect(m.repair('image-grid')).rejects.toThrow()
    expect(m.hasActiveJobs()).toBe(false)
    m.setCleanupLock(false)
    // Without the lock the same call gets as far as its own checks (the app is not installed), not the lock message.
    await expect(m.update('image-grid')).rejects.not.toThrow(/moving leftover folders/)
  })
})
