import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { tileMenu } from '@shared/tileMenu'
import type { AppView, InstalledInfo, JobState } from '@shared/types'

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

function view(over: Partial<AppView> = {}, installed: Partial<InstalledInfo> | null = {}): AppView {
  return {
    app: CATALOG[0],
    icon: '',
    screenshots: [],
    installed: installed ? { ...INSTALLED, ...installed } : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: false,
    running: false,
    job: null,
    isNew: false,
    lastUsed: null,
    ...over
  }
}

const job = (action: JobState['action']): JobState => ({ appId: 'x', action, phase: 'downloading', label: 'x', progress: 0.4 })

describe('tileMenu', () => {
  it('an installed app that is ready: open, open folder, then remove last', () => {
    expect(tileMenu(view(), null, true)).toEqual(['open', 'folder', 'separator', 'remove'])
  })

  it('offers Update only while a newer release is waiting', () => {
    expect(tileMenu(view({ updateAvailable: true }), null, true)).toEqual(['open', 'update', 'folder', 'separator', 'remove'])
  })

  it('unfinished setup: Finish setup, and no Update even when a release is waiting', () => {
    expect(tileMenu(view({ updateAvailable: true }, { needsSetup: true }), null, true)).toEqual(['open', 'finish', 'folder', 'separator', 'remove'])
  })

  it('files missing in an install the launcher did not make: Locate', () => {
    expect(tileMenu(view({ missing: true }, { managed: false }), null, true)).toEqual(['open', 'locate', 'folder', 'separator', 'remove'])
    expect(tileMenu(view({ missing: true }, { managed: false, needsSetup: true }), null, true)).toEqual(['open', 'locate', 'folder', 'separator', 'remove'])
  })

  it('files missing in a launcher-made install: no Locate (Uninstall cleans up)', () => {
    expect(tileMenu(view({ missing: true }, { managed: true }), null, true)).toEqual(['open', 'folder', 'separator', 'remove'])
  })

  it('a running job: open and Cancel, and no Cancel for an uninstall', () => {
    expect(tileMenu(view(), job('update'), true)).toEqual(['open', 'cancel'])
    expect(tileMenu(view({}, null), job('install'), true)).toEqual(['open', 'cancel'])
    expect(tileMenu(view(), job('uninstall'), true)).toEqual(['open'])
  })

  it('not installed: open and Install, and no Install when it cannot start', () => {
    expect(tileMenu(view({}, null), null, true)).toEqual(['open', 'install'])
    expect(tileMenu(view({}, null), null, false)).toEqual(['open'])
  })
})
