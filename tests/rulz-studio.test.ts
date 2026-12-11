import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const ROOT = join(__dirname, '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')

describe('RulZ Studio', () => {
  const app = findApp('rulz-studio')!
  const appDir = join(ROOT, 'apps', 'rulz-studio')

  it('is in the catalog as an installer in the ComfyUI category, after Model Merger', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Studio')
    expect(app.path).toBe('apps/rulz-studio')
    expect(app.tagPrefix).toBe('rulz-studio-v')
    expect(app.category).toBe('ComfyUI')
    if (app.install.kind !== 'installer') throw new Error('not an installer')
    const re = new RegExp(app.install.asset)
    expect(re.test('RulZ-Studio-Setup-0.5.0.exe')).toBe(true)
    expect(re.test('RulZ-Studio-Setup-0.5.0.exe.blockmap')).toBe(false)
    expect(app.install.uninstallName).toBe('RulZ Studio')
    expect(app.install.shortcutName).toBe('RulZ Studio')
    expect(app.launch.target).toBe('RulZ Studio.exe')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('names its installer the way electron-builder writes it', () => {
    const cfg = read('apps/rulz-studio/electron-builder.yml')
    expect(cfg).toContain('artifactName: RulZ-Studio-Setup-${version}.${ext}')
    expect(cfg).toContain('productName: RulZ Studio')
    expect(cfg).toContain('shortcutName: RulZ Studio')
    expect(cfg).toContain('uninstallDisplayName: RulZ Studio')
  })

  it('is built by the release workflow and described in ship.json', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'rulz-studio-v*'")
    expect(workflow).toMatch(/'rulz-studio'\s+= @\{ dir = 'rulz-studio'; name = 'RulZ Studio'; kind = 'electron' \}/)
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string; release: { expectAssets: string[] } }[] }
    const c = ship.components.find((x) => x.id === 'rulz-studio')!
    expect(c.release.expectAssets).toContain('RulZ-Studio-Setup-*.exe')
    const pkg = JSON.parse(read('apps/rulz-studio/package.json')) as { version: string }
    expect(pkg.version).toMatch(/^\d+\.\d+\.\d+$/)
  })

  it('carries the icon, a license, its README and the catalog copy, and the catalog tool syncs it', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'build/icon.png', 'build/icon.ico']) {
      expect(existsSync(join(appDir, f)), f).toBe(true)
    }
    for (const f of ['README.md', 'icon.png', 'icon.ico']) {
      expect(existsSync(join(ROOT, 'catalog', 'rulz-studio', f)), f).toBe(true)
    }
    expect(read('tools/sync_catalog.py')).toContain('"rulz-studio"')
    expect(read('tools/make_app_icons.py')).toContain('"rulz-studio"')
  })

  it('is listed in the suite README with its tag', () => {
    expect(read('README.md')).toContain('[RulZ Studio](apps/rulz-studio)')
    expect(read('README.md')).toContain('`rulz-studio-v`')
  })

  it('works with ComfyUI Launcher and LLM Suite, and they link back', () => {
    expect((app.worksWith ?? []).map((l) => l.id).sort()).toEqual(['comfyui-launcher', 'llm-suite'])
    for (const id of ['comfyui-launcher', 'llm-suite']) {
      expect((findApp(id)!.worksWith ?? []).some((l) => l.id === 'rulz-studio'), id).toBe(true)
    }
  })
})
