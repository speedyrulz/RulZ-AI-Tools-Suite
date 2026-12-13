import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'

const root = join(__dirname, '..')
describe('RulZ LLM Trainer', () => {
  it('registers the source app and its entry points', () => {
    const app = findApp('llm-trainer')!
    expect(app.name).toBe('RulZ LLM Trainer')
    expect(app.path).toBe('apps/rulz-llm-trainer')
    expect(app.branch).toBe('app/llm-trainer')
    expect(app.tagPrefix).toBe('llm-trainer-v')
    expect(app.folderName).toBe('RulzLlmTrainer')
    expect(app.category).toBe('Training')
    expect(app.install.kind).toBe('source')
    if (app.install.kind !== 'source') throw new Error('not a source app')
    expect(app.install.setup[0].run).toEqual(['install.bat'])
    expect(app.launch.target).toBe('run_webui.bat')
    expect((app.launch.options ?? []).map((o) => o.id)).toEqual(['console'])
    for (const file of ['install.bat', 'run_webui.bat']) expect(existsSync(join(root, app.path, file))).toBe(true)
    for (const file of ['README.md', 'icon.png', 'icon.ico']) expect(existsSync(join(root, 'catalog/llm-trainer', file))).toBe(true)
  })
  it('is configured for releases and source branch updates', () => {
    const workflow = readFileSync(join(root, '.github/workflows/apps.yml'), 'utf8')
    expect(workflow).toContain("'llm-trainer-v*'")
    expect(workflow).toContain('[llm-trainer]=rulz-llm-trainer')
    expect(workflow).toContain("name = 'RulZ LLM Trainer'; kind = 'source'")
    expect(readFileSync(join(root, '.github/workflows/app-branches.yml'), 'utf8')).toContain('rulz-llm-trainer:llm-trainer')
  })
})
