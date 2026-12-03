import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const ROOT = join(__dirname, '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')

describe('RulZ Model Library', () => {
  const app = findApp('model-library')!
  const appDir = join(ROOT, 'apps', 'RulZ-Model-Library')

  it('is in the catalog as a source app in the AI Training category', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Model Library')
    expect(app.path).toBe('apps/RulZ-Model-Library')
    expect(app.tagPrefix).toBe('model-library-v')
    expect(app.branch).toBe('app/model-library')
    expect(app.category).toBe('AI Training')
    expect(app.install.kind).toBe('source')
    expect(app.launch.target).toBe('start-windows.bat')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('is built by the release workflow and split into its own branch', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'model-library-v*'")
    expect(workflow).toContain('[model-library]=RulZ-Model-Library')
    expect(workflow).toMatch(/'model-library'\s+= @\{ dir = 'RulZ-Model-Library'; name = 'RulZ Model Library'; kind = 'source' \}/)
    expect(workflow).toContain("env.APP == 'model-library'")
    const branches = read('.github/workflows/app-branches.yml')
    expect(branches).toContain("'apps/RulZ-Model-Library/**'")
    expect(branches).toContain('RulZ-Model-Library:model-library')
  })

  it('has the same version in __init__.py and pyproject.toml, as ship.json reads them', () => {
    const init = read('apps/RulZ-Model-Library/rulz_model_library/__init__.py').match(/^__version__\s*=\s*'([^']+)'/m)
    const project = read('apps/RulZ-Model-Library/pyproject.toml').match(/^version\s*=\s*"([^"]+)"/m)
    expect(init?.[1]).toMatch(/^\d+\.\d+\.\d+$/)
    expect(project?.[1]).toBe(init?.[1])
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string }[] }
    expect(ship.components.some((c) => c.id === 'model-library')).toBe(true)
  })

  it('carries the RulZ icon, a license, a logo notice, its README and the catalog copy', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'requirements.txt', 'start-windows.bat', 'assets/icon.png', 'assets/icon.ico'])
      expect(existsSync(join(appDir, f)), f).toBe(true)
    for (const f of ['README.md', 'icon.png', 'icon.ico'])
      expect(existsSync(join(ROOT, 'catalog', 'model-library', f)), f).toBe(true)
    expect(read('apps/RulZ-Model-Library/README.md')).toContain('/wiki/Model-Library')
  })

  it('is listed in the suite README and the icon and catalog tools', () => {
    expect(read('README.md')).toContain('[RulZ Model Library](apps/RulZ-Model-Library)')
    expect(read('README.md')).toContain('`model-library-v`')
    expect(read('tools/make_app_icons.py')).toContain('"model-library"')
    expect(read('tools/sync_catalog.py')).toContain('"model-library"')
  })
})
