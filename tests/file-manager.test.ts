import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { CATALOG, CATEGORIES, findApp } from '@shared/catalog'

const ROOT = join(__dirname, '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')

describe('RulZ File Manager', () => {
  const app = findApp('file-manager')!
  const appDir = join(ROOT, 'apps', 'rulz-file-manager')

  it('is in the catalog as an installer, alone in the Files category, which is listed last', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ File Manager')
    expect(app.id).toBe('file-manager')
    expect(app.path).toBe('apps/rulz-file-manager')
    expect(app.tagPrefix).toBe('file-manager-v')
    expect(app.category).toBe('Files')
    expect(CATEGORIES[CATEGORIES.length - 1].name).toBe('Files')
    expect(CATALOG.filter((a) => a.category === 'Files').map((a) => a.id)).toEqual(['file-manager'])
    if (app.install.kind !== 'installer') throw new Error('not an installer')
    const re = new RegExp(app.install.asset)
    expect(re.test('RulZ-File-Manager-Setup-0.1.0.exe')).toBe(true)
    expect(re.test('RulZ-File-Manager-Setup-0.1.0.exe.blockmap')).toBe(false)
    expect(app.install.uninstallName).toBe('RulZ File Manager')
    expect(app.install.shortcutName).toBe('RulZ File Manager')
    expect(app.launch.target).toBe('RulZ File Manager.exe')
    expect(app.folderName).toBe('RulZ File Manager')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('needs no Python, Git or GPU, and does not work with another app yet', () => {
    expect(app.requirements).toEqual([])
    expect(app.gpuHeavy).toBeFalsy()
    expect(app.worksWith ?? []).toEqual([])
  })

  it('says what it cannot do yet', () => {
    const text = [app.description, ...(app.notes ?? [])].join(' ')
    expect(text).toMatch(/does not replace File Explorer/i)
    expect(text).toMatch(/drag and drop/i)
    expect(text).toMatch(/tabs/i)
    expect(text).toMatch(/permanent delete/i)
  })

  it('names its installer the way electron-builder writes it', () => {
    const cfg = read('apps/rulz-file-manager/electron-builder.yml')
    expect(cfg).toContain('artifactName: RulZ-File-Manager-Setup-${version}.${ext}')
    expect(cfg).toContain('productName: RulZ File Manager')
    expect(cfg).toContain('shortcutName: RulZ File Manager')
    expect(cfg).toContain('uninstallDisplayName: RulZ File Manager')
  })

  it('is built by the release workflow and described in ship.json', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'file-manager-v*'")
    expect(workflow).toContain('[file-manager]=rulz-file-manager')
    expect(workflow).toMatch(/'file-manager'\s+= @\{ dir = 'rulz-file-manager'; name = 'RulZ File Manager'; kind = 'electron' \}/)
    expect(workflow).toMatch(/'rulz-studio', 'file-manager' \} \{ \(Get-Content/)
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string; paths: string[]; release: { expectAssets: string[] } }[] }
    const c = ship.components.find((x) => x.id === 'file-manager')!
    expect(c.paths).toEqual(['apps/rulz-file-manager/**'])
    expect(c.release.expectAssets).toContain('RulZ-File-Manager-Setup-*.exe')
    const pkg = JSON.parse(read('apps/rulz-file-manager/package.json')) as { version: string }
    expect(pkg.version).toMatch(/^\d+\.\d+\.\d+$/)
    const lock = JSON.parse(read('apps/rulz-file-manager/package-lock.json')) as { version: string; packages: { '': { version: string } } }
    expect(lock.version).toBe(pkg.version)
    expect(lock.packages[''].version).toBe(pkg.version)
  })

  it('carries the icon, a license, its README and the catalog copy, and the tools sync it', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'build/icon.png', 'build/icon.ico']) {
      expect(existsSync(join(appDir, f)), f).toBe(true)
    }
    for (const f of ['README.md', 'icon.png', 'icon.ico']) {
      expect(existsSync(join(ROOT, 'catalog', 'file-manager', f)), f).toBe(true)
    }
    expect(read('tools/sync_catalog.py')).toContain('"file-manager"')
    expect(read('tools/make_app_icons.py')).toContain('"file-manager"')
  })

  it('has the screenshots the catalog page shows, the first one being the card thumbnail', () => {
    for (const f of ['01-details.png', '02-icons.png', '03-search.png', '04-light.png']) {
      expect(existsSync(join(ROOT, 'catalog', 'file-manager', 'screenshots', f)), f).toBe(true)
    }
  })

  it('is listed in the suite README with its tag, and its README links the wiki', () => {
    expect(read('README.md')).toContain('[RulZ File Manager](apps/rulz-file-manager)')
    expect(read('README.md')).toContain('`file-manager-v`')
    expect(read('apps/rulz-file-manager/README.md')).toContain('/wiki/File-Manager')
  })

  it('has its wiki pages and a sidebar section', () => {
    for (const f of ['wiki/File-Manager.md', 'wiki/File-Manager-Keys-and-File-Safety.md']) expect(existsSync(join(ROOT, f)), f).toBe(true)
    const sidebar = read('wiki/_Sidebar.md')
    expect(sidebar).toContain('<summary>RulZ File Manager</summary>')
    expect(sidebar).toContain('[[Overview|File-Manager]]')
    expect(sidebar).toContain('File-Manager-Keys-and-File-Safety')
    expect(read('wiki/Home.md')).toContain('[RulZ File Manager](File-Manager)')
  })
})
