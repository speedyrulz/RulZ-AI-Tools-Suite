// The audit fixes of 4.107.0 that are plain rules rather than pages: the run's settings group title, old place names in
// the new UI's text, and the datasets folder path that wraps.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { runSectionTitle, settingRows } from './RunSettingsView'
import type { ConfigAnswer } from './runTypes'

const here = __dirname
const read = (name: string) => readFileSync(join(here, name), 'utf8')

describe("a run's settings view", () => {
  const schema = {
    settings: [
      { key: 'job_name', label: 'Job name', section: 'Summary panel', section_order: 10, order: 1, default: '' },
      { key: 'output_dir', label: 'Output folder', section: 'Summary panel', section_order: 10, order: 2, default: 'output' },
      { key: 'steps', label: 'Steps', section: 'Training', section_order: 3, order: 1, default: 1000 }
    ]
  }
  const cfg = { config: { job_name: 'my_run', output_dir: 'out', steps: 500 }, changed: ['job_name', 'steps'], missing: [] } as unknown as ConfigAnswer

  it('calls the Train layout group "Summary panel" Job and output folder', () => {
    expect(runSectionTitle('Summary panel')).toBe('Job and output folder')
    expect(runSectionTitle('Training')).toBe('Training')
    const rows = settingRows(cfg, schema)
    expect(rows.map((r) => [r.key, r.section])).toEqual([['steps', 'Training'], ['job_name', 'Job and output folder'], ['output_dir', 'Job and output folder']])
    expect(rows.some((r) => r.section === 'Summary panel')).toBe(false)
  })
})

describe('old place names in the new UI', () => {
  it('has no "Previous Runs" or "Fleet tab" in what a page says (comments aside)', () => {
    const files = readdirSync(here).filter((f) => /\.(ts|tsx)$/.test(f) && !/\.test\./.test(f))
    const bad: string[] = []
    for (const f of files) {
      read(f).split(/\r?\n/).forEach((line, i) => {
        const t = line.trim()
        if (t.startsWith('//') || t.startsWith('*') || t.startsWith('/*')) return
        if (/Previous Runs|Fleet tab|classic Fleet/.test(line)) bad.push(`${f}:${i + 1}`)
      })
    }
    expect(bad).toEqual([])
  })
})

describe('the datasets folder path', () => {
  it('wraps instead of running off the edge of a phone', () => {
    expect(read('DatasetsPage.tsx')).toMatch(/className="rz-lede ds-wrap"/)
    expect(read('datasets.css')).toMatch(/\.ds-wrap \{[^}]*overflow-wrap: anywhere/)
  })
})
