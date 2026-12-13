import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const root = join(__dirname, '..')
describe('RulZ Music Trainer', () => {
  it('registers the source app and its entry points', () => {
    const app = findApp('music-trainer')!
    expect(app.name).toBe('RulZ Music Trainer')
    expect(app.path).toBe('apps/rulz-music-trainer')
    expect(app.branch).toBe('app/music-trainer')
    expect(app.tagPrefix).toBe('music-trainer-v')
    expect(app.folderName).toBe('RulzMusicTrainer')
    expect(app.category).toBe('Training')
    expect(app.install.kind).toBe('source')
    if (app.install.kind !== 'source') throw new Error('not a source app')
    expect(app.install.setup[0].run).toEqual(['install.bat'])
    expect(app.launch.target).toBe('run_webui.bat')
    expect((app.launch.options ?? []).map((o) => o.id)).toEqual(['console'])
    for (const file of ['install.bat', 'run_webui.bat']) expect(existsSync(join(root, app.path, file))).toBe(true)
    for (const file of ['README.md', 'icon.png', 'icon.ico']) expect(existsSync(join(root, 'catalog/music-trainer', file))).toBe(true)
  })
  it('is configured for releases and source branch updates', () => {
    const workflow = readFileSync(join(root, '.github/workflows/apps.yml'), 'utf8')
    expect(workflow).toContain("'music-trainer-v*'")
    expect(workflow).toContain('[music-trainer]=rulz-music-trainer')
    expect(workflow).toContain("name = 'RulZ Music Trainer'; kind = 'source'")
    expect(readFileSync(join(root, '.github/workflows/app-branches.yml'), 'utf8')).toContain('rulz-music-trainer:music-trainer')
  })
})
