import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const ROOT = join(__dirname, '..')
// Line endings normalized: a Windows checkout has CRLF (text=auto).
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8').replace(/\r\n/g, '\n')

describe('RulZ Workflow to Bucket Helper', () => {
  const app = findApp('workflow-to-bucket')!
  const appDir = join(ROOT, 'apps', 'RulZ-Workflow-to-Bucket-Helper')

  it('is in the catalog as a source app in the ComfyUI category', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Workflow to Bucket Helper')
    expect(app.path).toBe('apps/RulZ-Workflow-to-Bucket-Helper')
    expect(app.tagPrefix).toBe('workflow-to-bucket-v')
    expect(app.branch).toBe('app/workflow-to-bucket')
    expect(app.category).toBe('ComfyUI')
    expect(app.install.kind).toBe('source')
    if (app.install.kind === 'source') expect(app.install.setup.map((s) => s.run[0])).toEqual(['setup.bat'])
    expect(app.launch.target).toBe('start-windows.bat')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('is built by the release workflow, tested on Linux and split into its own branch', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'workflow-to-bucket-v*'")
    expect(workflow).toContain('[workflow-to-bucket]=RulZ-Workflow-to-Bucket-Helper')
    expect(workflow).toMatch(
      /'workflow-to-bucket' = @\{ dir = 'RulZ-Workflow-to-Bucket-Helper'; name = 'RulZ Workflow to Bucket Helper'; kind = 'source' \}/
    )
    expect(workflow).toContain("contains(fromJSON(needs.plan.outputs.apps), 'workflow-to-bucket')")
    const branches = read('.github/workflows/app-branches.yml')
    expect(branches).toContain("'apps/RulZ-Workflow-to-Bucket-Helper/**'")
    expect(branches).toContain("'workflow-to-bucket-v*'")
    expect(branches).toContain('RulZ-Workflow-to-Bucket-Helper:workflow-to-bucket:workflow-to-bucket-v')
  })

  it('has a version in wf2bucket/__init__.py, as ship.json reads it', () => {
    const init = read('apps/RulZ-Workflow-to-Bucket-Helper/wf2bucket/__init__.py').match(/^__version__\s*=\s*"([^"]+)"/m)
    expect(init?.[1]).toMatch(/^\d+\.\d+\.\d+$/)
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string }[] }
    expect(ship.components.some((c) => c.id === 'workflow-to-bucket')).toBe(true)
  })

  it('starts inside WSL from Windows, with paths that survive a trailing backslash', () => {
    for (const bat of ['start-windows.bat', 'setup.bat']) {
      const text = read(`apps/RulZ-Workflow-to-Bucket-Helper/${bat}`)
      expect(text, bat).toContain('wsl.exe %DISTRO% --cd "%~dp0." -e bash ./run.sh')
    }
    expect(read('apps/RulZ-Workflow-to-Bucket-Helper/setup.bat')).toContain('run.sh --setup')
    expect(read('apps/RulZ-Workflow-to-Bucket-Helper/.gitattributes')).toMatch(/^\*\.bat text eol=crlf$/m)
  })

  it('names no personal folder as the default ComfyUI folder', () => {
    for (const f of ['wf2bucket/config.py', 'wf2bucket/__main__.py', 'README.md'])
      expect(read(`apps/RulZ-Workflow-to-Bucket-Helper/${f}`), f).not.toMatch(/\/home\/[a-z]+\/|\/mnt\/c\//)
  })

  it('carries the RulZ icon, a license, a logo notice, its README, the catalog copy and screenshots', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'requirements.txt', 'run.sh', 'start-windows.bat', 'setup.bat', 'assets/icon.png', 'assets/icon.ico', 'static/icon.png'])
      expect(existsSync(join(appDir, f)), f).toBe(true)
    for (const f of ['README.md', 'icon.png', 'icon.ico'])
      expect(existsSync(join(ROOT, 'catalog', 'workflow-to-bucket', f)), f).toBe(true)
    const shots = readdirSync(join(ROOT, 'catalog', 'workflow-to-bucket', 'screenshots'))
    expect(shots.some((f) => f.startsWith('01-'))).toBe(true)
    expect(read('apps/RulZ-Workflow-to-Bucket-Helper/README.md')).toContain('/wiki/Workflow-to-Bucket')
    expect(read('catalog/workflow-to-bucket/README.md')).toBe(read('apps/RulZ-Workflow-to-Bucket-Helper/README.md'))
  })

  it('is listed in the suite README and the icon and catalog tools', () => {
    expect(read('README.md')).toContain('[RulZ Workflow to Bucket Helper](apps/RulZ-Workflow-to-Bucket-Helper)')
    expect(read('README.md')).toContain('`workflow-to-bucket-v`')
    expect(read('tools/make_app_icons.py')).toContain('"workflow-to-bucket"')
    expect(read('tools/sync_catalog.py')).toContain('"workflow-to-bucket"')
  })
})
