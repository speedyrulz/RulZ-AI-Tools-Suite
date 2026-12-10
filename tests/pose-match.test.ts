import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const ROOT = join(__dirname, '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')

describe('RulZ Pose and Body Match', () => {
  const app = findApp('pose-match')!

  it('is in the catalog as a source app in the Images category', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Pose and Body Match')
    expect(app.path).toBe('apps/RulZ-Pose-and-Body-Match')
    expect(app.tagPrefix).toBe('pose-match-v')
    expect(app.branch).toBe('app/pose-match')
    expect(app.category).toBe('Images')
    expect(app.install.kind).toBe('source')
    if (app.install.kind === 'source') expect(app.install.setup.map((s) => s.run)).toEqual([['install.bat']])
    expect(app.launch.target).toBe('start-windows.bat')
    expect(app.launch.icon).toBe('assets\\icon.ico')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('needs Python 3.12, and an NVIDIA card only for the NLF engine', () => {
    const req = (id: string) => app.requirements.find((r) => r.id === id)
    expect(req('python')?.note).toContain('3.12')
    expect(req('nvidia')?.optional).toBe(true)
  })

  it('tells the user about the model download and the model licenses', () => {
    const notes = (app.notes ?? []).join('\n')
    expect(notes).toContain('Setup models.bat')
    expect(notes).toContain('1.01 GB')
    expect(notes).toContain('noncommercial research use only')
    expect(notes).toContain('%LOCALAPPDATA%\\RulZ Pose and Body Match')
  })

  it('is built by the release workflow, tested on CI and split into its own branch', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("'pose-match-v*'")
    expect(workflow).toContain('[pose-match]=RulZ-Pose-and-Body-Match')
    expect(workflow).toMatch(/'pose-match'\s+= @\{ dir = 'RulZ-Pose-and-Body-Match'; name = 'RulZ Pose and Body Match'; kind = 'source' \}/)
    expect(workflow).toContain('posematch/__init__.py')
    expect(workflow).toContain("env.APP == 'pose-match'")
    expect(workflow).toContain("QT_QPA_PLATFORM: offscreen")
    const branches = read('.github/workflows/app-branches.yml')
    expect(branches).toContain("'apps/RulZ-Pose-and-Body-Match/**'")
    expect(branches).toContain('RulZ-Pose-and-Body-Match:pose-match')
  })

  it('has the same version in __init__.py and pyproject.toml, as ship.json reads them', () => {
    const init = read('apps/RulZ-Pose-and-Body-Match/posematch/__init__.py').match(/^__version__\s*=\s*"([^"]+)"/m)
    const project = read('apps/RulZ-Pose-and-Body-Match/pyproject.toml').match(/^version\s*=\s*"([^"]+)"/m)
    expect(init?.[1]).toMatch(/^\d+\.\d+\.\d+$/)
    expect(project?.[1]).toBe(init?.[1])
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string }[] }
    expect(ship.components.some((c) => c.id === 'pose-match')).toBe(true)
  })

  it('is listed in the suite README and the catalog tool', () => {
    expect(read('README.md')).toContain('[RulZ Pose and Body Match](apps/RulZ-Pose-and-Body-Match)')
    expect(read('README.md')).toContain('`pose-match-v`')
    expect(read('tools/sync_catalog.py')).toContain('"pose-match"')
  })
})
