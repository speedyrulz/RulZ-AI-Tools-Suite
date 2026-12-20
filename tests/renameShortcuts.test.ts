import { existsSync, writeFileSync } from 'node:fs'
import { mkdir, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG, findApp } from '@shared/catalog'
import type { InstalledInfo } from '@shared/types'
import { Store } from '../src/main/store'

const where = vi.hoisted(() => ({ home: '' }))
vi.mock('electron', () => ({
  // writeShortcutLink makes an empty file, which is all these tests look for.
  shell: { writeShortcutLink: (lnk: string): boolean => (writeFileSync(lnk, ''), true) },
  app: { getPath: (name: string) => (name === 'desktop' ? `${where.home}/desktop` : where.home) }
}))

const { AppManager, parseUninstallEntries, setupShortcutNames, uninstallerFileName, uninstallListNames } = await import('../src/main/apps')

type Installer = Extract<(typeof CATALOG)[number]['install'], { kind: 'installer' }>
const installerApps = CATALOG.filter((a) => a.install.kind === 'installer')

describe('the uninstaller and setup names of an installer app', () => {
  it('names the uninstaller as before for every installer app except the renamed one', () => {
    expect(installerApps.length).toBeGreaterThan(1)
    for (const a of installerApps) {
      if (a.id === 'rulz-studio') continue
      expect(uninstallerFileName(a), a.id).toBe(`Uninstall ${(a.install as Installer).uninstallName}.exe`)
    }
  })

  it('names the renamed app\'s uninstaller after its program file, which kept the old name', () => {
    expect(uninstallerFileName(findApp('rulz-studio')!)).toBe('Uninstall RulZ Studio.exe')
  })

  it('looks for the current names first, then the former ones, and only the former ones are extra', () => {
    const spec = findApp('rulz-studio')!.install as Installer
    expect(uninstallListNames(spec)).toEqual(['RulZ Render', 'RulZ Studio'])
    expect(setupShortcutNames(spec)).toEqual(['RulZ Render', 'RulZ Studio'])
    for (const a of installerApps) {
      const s = a.install as Installer
      if (a.id !== 'rulz-studio') {
        expect(uninstallListNames(s), a.id).toEqual([s.uninstallName])
        expect(setupShortcutNames(s), a.id).toEqual([s.shortcutName])
      }
    }
  })
})

describe('parseUninstallEntries with names', () => {
  const entry = (n: string, l: string, v: string): string => JSON.stringify({ n, l, u: '', v })
  it('prefers the entry under the earlier name, whatever the order of the lines', () => {
    const out = [entry('RulZ Studio', 'C:\\old', '0.14.0'), entry('RulZ Render', 'C:\\new', '0.15.0')].join('\r\n')
    expect(parseUninstallEntries(out, ['RulZ Render', 'RulZ Studio'])).toEqual({ location: 'C:\\new', version: '0.15.0' })
  })
  it('finds a copy of 0.14.0 that is listed only under the former name', () => {
    const out = entry('RulZ Studio', 'C:\\old', '0.14.0')
    expect(parseUninstallEntries(out, ['RulZ Render', 'RulZ Studio'])).toEqual({ location: 'C:\\old', version: '0.14.0' })
  })
  it('ignores entries under other names', () => {
    expect(parseUninstallEntries(entry('Other', 'C:\\x', '1'), ['RulZ Render'])).toBeNull()
  })
})

describe('the launcher\'s own shortcuts follow the app\'s name', () => {
  let dir: string
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), 'rulz-rename-'))
    where.home = dir
    process.env.APPDATA = join(dir, 'appdata')
    await mkdir(join(dir, 'desktop'), { recursive: true })
  })
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true })
  })

  it('makes shortcuts under the new name and deletes the recorded ones under the old name', async () => {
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
    const appDir = join(dir, 'app')
    await mkdir(appDir, { recursive: true })
    const oldDesktop = join(dir, 'desktop', 'RulZ Studio.lnk')
    const oldStart = join(dir, 'appdata', 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'RulZ AI Tools Suite', 'RulZ Studio.lnk')
    await mkdir(join(oldStart, '..'), { recursive: true })
    writeFileSync(oldDesktop, '')
    writeFileSync(oldStart, '')
    const info: InstalledInfo = {
      dir: appDir,
      launchPath: join(appDir, 'RulZ Studio.exe'),
      launchArgs: [],
      version: 'v0.14.0',
      method: 'installer',
      managed: true,
      installedAt: '2026-12-01T00:00:00.000Z',
      shortcuts: { desktop: oldDesktop, startMenu: oldStart },
      components: [],
      needsSetup: false
    }
    await store.setInstalled('rulz-studio', info)

    await m.setShortcuts('rulz-studio', { desktop: true, startMenu: true })

    const now = store.getInstalled('rulz-studio')!.shortcuts
    expect(now.desktop?.endsWith('RulZ Render.lnk')).toBe(true)
    expect(now.startMenu?.endsWith('RulZ Render.lnk')).toBe(true)
    expect(existsSync(now.desktop!)).toBe(true)
    expect(existsSync(now.startMenu!)).toBe(true)
    expect(existsSync(oldDesktop)).toBe(false)
    expect(existsSync(oldStart)).toBe(false)
  })
})
