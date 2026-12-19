import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'
import { SETTINGS_SPEC } from '@shared/settingsSpec'

const ROOT = join(__dirname, '..')
// Line endings normalized: a Windows checkout has CRLF (text=auto).
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8').replace(/\r\n/g, '\n')
const DIR = 'apps/RulZ-Model-Quantization-Optimizer'

describe('RulZ Model Quantization Optimizer', () => {
  const app = findApp('quantization-optimizer')!

  it('is in the catalog as a source app in the Models category', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Model Quantization Optimizer')
    expect(app.path).toBe(DIR)
    expect(app.tagPrefix).toBe('quantization-optimizer-v')
    expect(app.branch).toBe('app/quantization-optimizer')
    expect(app.category).toBe('Models')
    expect(app.install.kind).toBe('source')
    // Nothing to set up: jobs run with the ComfyUI venv's Python, and the app itself is standard library only.
    if (app.install.kind === 'source') expect(app.install.setup).toEqual([])
    expect(app.launch.target).toBe('start-windows.bat')
    expect(app.launch.icon).toBe('assets\\icon.ico')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
    expect(app.gpuHeavy).toBe(true)
    expect(app.longJob).toBe(true)
  })

  it('is tested by the release workflow and split into its own branch', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'quantization-optimizer-v*'")
    expect(workflow).toContain('[quantization-optimizer]=RulZ-Model-Quantization-Optimizer')
    expect(workflow).toMatch(
      /'quantization-optimizer' = @\{ dir = 'RulZ-Model-Quantization-Optimizer'; name = 'RulZ Model Quantization Optimizer'; kind = 'source' \}/
    )
    expect(workflow).toContain("if: env.APP == 'quantization-optimizer'")
    expect(workflow).toContain('python -m unittest -v tests.test_app')
    expect(workflow).toContain('node --test tests/tools_bridge.test.js tests/dashboard_verify.test.js tests/dashboard_optimizer.test.js')
    const branches = read('.github/workflows/app-branches.yml')
    expect(branches).toContain("'apps/RulZ-Model-Quantization-Optimizer/**'")
    expect(branches).toContain("'quantization-optimizer-v*'")
    expect(branches).toContain('RulZ-Model-Quantization-Optimizer:quantization-optimizer:quantization-optimizer-v')
  })

  it('has a version in mqo/__init__.py, as ship.json and apps.yml read it', () => {
    const init = read(`${DIR}/mqo/__init__.py`).match(/^__version__\s*=\s*"([^"]+)"/m)
    expect(init?.[1]).toMatch(/^\d+\.\d+\.\d+$/)
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string; paths: string[] }[] }
    const component = ship.components.find((c) => c.id === 'quantization-optimizer')
    expect(component?.paths).toEqual([`${DIR}/**`])
  })

  it('starts with the ComfyUI venv when there is one, and keeps Windows line endings in its start file', () => {
    const bat = read(`${DIR}/start-windows.bat`)
    expect(bat).toContain('-m mqo app')
    expect(bat).toContain('C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe')
    expect(read(`${DIR}/.gitattributes`)).toMatch(/^\*\.bat text eol=crlf$/m)
  })

  it('names no personal folder', () => {
    for (const f of ['README.md', 'mqo/pipeline.py', 'mqo/app/jobs.py', 'mqo/app/server.py', 'dashboard/index.html'])
      expect(read(`${DIR}/${f}`), f).not.toMatch(/\/home\/(?!me\/|<)[a-z]+\/|C:\\Users\\[A-Za-z]/)
  })

  it('backs up only its two settings, and never a key', () => {
    const spec = SETTINGS_SPEC.find((a) => a.appId === 'quantization-optimizer')!
    expect(spec.stores.map((s) => s.id)).toEqual(['settings'])
    expect(spec.stores[0].fields.map((f) => f.path.join('.'))).toEqual(['python', 'max_local'])
    const jobs = read(`${DIR}/mqo/app/jobs.py`)
    expect(jobs).toContain('s.setdefault("python", default_python())')
    expect(jobs).toContain('s.setdefault("max_local", 1)')
  })

  it('carries the RulZ icon, a license, a logo notice, its README, the catalog copy and screenshots', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'start-windows.bat', 'assets/icon.png', 'assets/icon.ico', 'mqo/app/static/icon.png'])
      expect(existsSync(join(ROOT, DIR, f)), f).toBe(true)
    for (const f of ['README.md', 'icon.png', 'icon.ico'])
      expect(existsSync(join(ROOT, 'catalog', 'quantization-optimizer', f)), f).toBe(true)
    const shots = readdirSync(join(ROOT, 'catalog', 'quantization-optimizer', 'screenshots'))
    expect(shots.some((f) => f.startsWith('01-'))).toBe(true)
    expect(read(`${DIR}/README.md`)).toContain('/wiki/Model-Quantization-Optimizer')
    expect(read('catalog/quantization-optimizer/README.md')).toBe(read(`${DIR}/README.md`))
    expect(read(`${DIR}/mqo/app/static/index.html`)).toContain('<link rel="icon" href="icon.png">')
  })

  it('is listed in the suite README and the icon and catalog tools', () => {
    expect(read('README.md')).toContain('[RulZ Model Quantization Optimizer](apps/RulZ-Model-Quantization-Optimizer)')
    expect(read('README.md')).toContain('`quantization-optimizer-v`')
    expect(read('tools/make_app_icons.py')).toContain('"quantization-optimizer"')
    expect(read('tools/sync_catalog.py')).toContain('"quantization-optimizer"')
  })
})
