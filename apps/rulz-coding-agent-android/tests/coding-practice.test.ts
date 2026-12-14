// Coding practice on the phone is read only: the scoreboard lines, the run going now, an older computer, and that the
// sheet only ever reads (coding:state, coding:kit) and never starts, stops or deletes a run.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { CodingKit, CodingRun, CodingState } from '@shared/types'
import { activeRunLine, CODING_PHONE_CHANNELS, isOldCodingError, phoneScoreLines, taskTitle } from '../src/lib/codingLogic'

const item = (family: 'build' | 'fix', status: CodingRun['items'][number]['status'], extra: Partial<CodingRun['items'][number]> = {}) => ({ taskId: family === 'build' ? 'build-counter' : 'fix-cart-total', family, tier: 1, attempt: 1, status, ...extra })
const run = (id: string, model: string, fingerprint: string, kitVersion: string, items: CodingRun['items'], extra: Partial<CodingRun> = {}): CodingRun => ({
  id,
  createdAt: 1,
  status: 'done',
  selection: { kind: 'all' },
  attempts: 1,
  minutesPerTask: 15,
  identity: { model, fingerprint, settings: `temperature ${fingerprint}`, contextSize: 65536, kitVersion, appVersion: '1' },
  items,
  ...extra
})
const KIT: CodingKit = {
  v: 1,
  version: '1.0.0',
  tasks: [
    { id: 'build-counter', family: 'build', tier: 1, title: 'Counter', prompt: 'p', starter: null, checks: [] },
    { id: 'fix-cart-total', family: 'fix', tier: 2, title: 'Fix the cart total', prompt: 'p', starter: 'fix-cart-total', checks: [] }
  ]
}

describe('coding practice scoreboard on the phone', () => {
  it('shows a line per model, settings and kit version, best first, with solved / tried per family', () => {
    const lines = phoneScoreLines(
      [
        run('1', 'C:\\models\\Qwen3-Coder.gguf', '0.7', '1.0.0', [item('build', 'works'), item('fix', 'broken')]),
        run('2', 'C:\\models\\Qwen3-Coder.gguf', '0.7', '1.0.0', [item('build', 'works'), item('build', 'could-not-run')]),
        run('3', 'C:\\models\\Qwen3-Coder.gguf', '0.7', '0.9.0', [item('build', 'works')]),
        run('4', 'Other', '0.2', '1.0.0', [item('fix', 'error')], { identity: { model: 'Other', fingerprint: '0.2', settings: '', contextSize: null, kitVersion: '1.0.0', appVersion: '1', cloud: true } })
      ],
      '1.0.0'
    )
    expect(lines.map((l) => [l.model, l.kit, l.build, l.fix, l.all, l.note, l.oldKit])).toEqual([
      ['Qwen3-Coder.gguf', '0.9.0', '1/1', '—', '1/1', '1 run', true],
      ['Qwen3-Coder.gguf', '1.0.0', '2/2', '0/1', '2/3', '2 runs', false],
      ['Other', '1.0.0', '—', '—', '—', '1 run · OpenRouter', false]
    ])
    expect(lines[1].settings).toBe('temperature 0.7')
    expect(lines[2].settings).toBe('—')
  })

  it('says which task the run going now is on', () => {
    const r = run('a', 'M', 'f', '1.0.0', [item('build', 'works'), item('fix', 'running'), item('fix', 'pending')], { status: 'running' })
    const state: CodingState = { runs: [r], activeId: 'a', stopping: 'after', kitVersion: '1.0.0' }
    expect(activeRunLine(state, KIT)).toEqual({ text: 'Task 2 of 3: Fix the cart total · stopping after this task', done: 1, total: 3 })
    expect(activeRunLine({ ...state, activeId: null }, KIT)).toBeNull()
    expect(activeRunLine(null, KIT)).toBeNull()
    expect(taskTitle(null, 'build-counter')).toBe('build-counter')
  })

  it('knows an older computer that has no coding practice', () => {
    expect(isOldCodingError(new Error('Unknown request "coding:state".'))).toBe(true)
    expect(isOldCodingError(new Error('The link dropped.'))).toBe(false)
  })

  it('only reads: the sheet asks for the state and the kit, never starts, stops or deletes', () => {
    expect([...CODING_PHONE_CHANNELS].sort()).toEqual(['coding:kit', 'coding:state'])
    const src = readFileSync(join(__dirname, '..', 'src', 'components', 'CodingSheet.tsx'), 'utf8')
    const asked = [...src.matchAll(/invoke\('([^']+)'/g)].map((m) => m[1])
    expect(asked.sort()).toEqual(['coding:kit', 'coding:state'])
    expect(src).not.toMatch(/coding:(start|stop|delete)/)
  })
})
