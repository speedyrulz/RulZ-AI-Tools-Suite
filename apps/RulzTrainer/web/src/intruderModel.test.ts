// Intruder reduction's plain functions (parity release, slice A): the first pick, the kept file, the poll, the start body
// and the hand-off into the tester's form (the classic it_apply_prefill).
import { describe, expect, it } from 'vitest'
import { FILLED, Handoff, ItRun, ItRunOption, NOT_LISTED, PC_FIRST, applyHandoff, firstPick, keepFile, optionOf, pct, pollMs, startBody, stateUrl } from './intruderModel'
import { OptFile, PanelState, TestOptions, initialState } from './testsModel'

const f = (opt: string, name: string): OptFile => ({ key: `${opt}::${name}`, label: name, name, step: null, size: 1, unavailable: null })
const RUNS: ItRunOption[] = [
  { key: 'run:a', label: 'Run A', files: [{ key: 'run:a::a_000500.safetensors', label: '000500', name: 'a_000500.safetensors' }, { key: 'run:a::a.safetensors', label: 'final', name: 'a.safetensors' }] },
  { key: 'dir:c', label: 'c', files: [{ key: 'dir:c::c.safetensors', label: 'final', name: 'c.safetensors' }] }
]

function options(target = 'pc'): TestOptions {
  return {
    target, targets: [{ id: 'pc', label: 'This PC' }],
    runs: [
      { id: 'history:a', run_id: 'a', label: 'Run A', ok: true, reason: null, files: [f('run:a', 'a.safetensors'), f('run:a', 'a_intruders-l0.75.safetensors'), f('run:a', 'a_intruders-l0.5.safetensors')], default: 'run:a::a.safetensors' },
      { id: 'history:b', run_id: 'b', label: 'Run B', ok: true, reason: null, files: [f('run:b', 'b.safetensors')], default: 'run:b::b.safetensors' }
    ],
    others: [{ key: 'dir:c', label: 'c', run_id: null, reason: null, files: [f('dir:c', 'c.safetensors'), f('dir:c', 'c_intruders-l0.5.safetensors')] }],
    presets: [{ key: 'f', label: 'Face', kind: 'face', text: 'a face' }], trigger_found: true,
    defaults: { name: 'LoRA test', seeds: [1, 2], strengths: [0.8, 1, 1.2], devices: ['cuda:0'] },
    gpus: [{ id: 'cuda:0', label: 'GPU 0', busy: null }], live: null, contact: null, on_instance: false
  }
}

const H: Handoff = {
  error: null, option: 'run:a', strengths: '1.0',
  picks: [{ key: 'run:a::a.safetensors', label: 'Run A · final · original' }, { key: 'run:a::a_intruders-l0.75.safetensors', label: 'Run A · lambda 0.75' }, { key: 'run:a::a_intruders-l0.5.safetensors', label: 'Run A · lambda 0.5' }],
  prompts: [{ text: 'face of ohwx', kind: 'face' }, { text: 'body of ohwx', kind: 'body' }, { text: 'odd', kind: 'weird' }]
}

function withSoup(): PanelState {
  const s = initialState(options())
  return { ...s, soups: [[1, 2]], ticks: [1], strengths: '0.8, 1.2' }
}

describe('intruder model', () => {
  it('names the state url, the option of a key, the progress and the poll', () => {
    expect(stateUrl('pc', null)).toBe('/api/v1/intruders?target=pc')
    expect(stateUrl('pc', '20261212-101010-a')).toBe('/api/v1/intruders?target=pc&reduction=20261212-101010-a')
    expect(optionOf('run:a::x.safetensors')).toBe('run:a')
    expect(optionOf('cfg:x|run:a::y.safetensors')).toBe('cfg:x|run:a')
    const run = { active: true, progress: 0.256 } as ItRun
    expect(pct(run)).toBe(26)
    expect(pct(null)).toBe(0)
    expect(pollMs(false, run)).toBe(2000)
    expect(pollMs(true, { ...run, active: false })).toBe(5000)
    expect(pollMs(false, { ...run, active: false })).toBeNull()
    expect(pollMs(false, null)).toBeNull()
  })

  it('starts on the first of the tester\'s picks it lists, and keeps a file while it is there', () => {
    expect(firstPick(RUNS, ['run:b::b.safetensors', 'run:a::a.safetensors'])).toEqual({ run: 'run:a', file: 'run:a::a.safetensors' })
    expect(firstPick(RUNS, ['run:b::b.safetensors'])).toEqual({ run: '', file: '' })
    expect(keepFile(RUNS, 'run:a', 'run:a::a.safetensors')).toBe('run:a::a.safetensors')
    expect(keepFile(RUNS, 'run:a', 'run:a::gone.safetensors')).toBe('run:a::a_000500.safetensors')
    expect(keepFile(RUNS, 'run:x', 'run:a::a.safetensors')).toBe('')
  })

  it('sends the fields as typed, with confirm', () => {
    expect(startBody({ target: 'pc', file: 'run:a::a.safetensors', lambdas: '0.75, 0.5', top_k: '10', threshold: '0.5', lowrank: false, device: '' })).toEqual({
      confirm: true, target: 'pc', file: 'run:a::a.safetensors', lambdas: '0.75, 0.5', top_k: '10', threshold: '0.5', lowrank: false, device: 'cpu'
    })
  })

  it('fills the form: the original and the new files, soups cleared, the prompts and strength 1.0', () => {
    const r = applyHandoff(withSoup(), options(), H)
    if (!('state' in r)) throw new Error(r.refusal)
    expect(r.state.rows.map((x) => [x.group, x.key])).toEqual(H.picks.map((p) => ['history:a', p.key]))
    expect(r.state.soups).toEqual([])
    expect(r.state.ticks).toEqual([])
    expect(r.state.strengths).toBe('1.0')
    expect(r.state.prompts.map((p) => [p.text, p.kind])).toEqual([['face of ohwx', 'face'], ['body of ohwx', 'body'], ['odd', 'both']])
    const uids = [...r.state.rows.map((x) => x.uid), ...r.state.prompts.map((p) => p.uid)]
    expect(new Set(uids).size).toBe(uids.length)
    expect(Math.min(...uids)).toBeGreaterThanOrEqual(withSoup().uid)
    expect(r.state.uid).toBeGreaterThan(Math.max(...uids))
    expect(FILLED).toContain('Press Start when ready.')
  })

  it('adds a run that is not compared as a file from another run', () => {
    const h: Handoff = { ...H, option: 'dir:c', picks: [{ key: 'dir:c::c.safetensors', label: 'c' }, { key: 'dir:c::c_intruders-l0.5.safetensors', label: 'c 0.5' }] }
    const r = applyHandoff(initialState(options()), options(), h)
    if (!('state' in r)) throw new Error(r.refusal)
    expect(r.state.extras.map((g) => g.id)).toEqual(['dir:c'])
    expect(r.state.rows.map((x) => x.group)).toEqual(['dir:c', 'dir:c'])
  })

  it('refuses as the classic does', () => {
    expect(applyHandoff(initialState(options('4242')), options('4242'), H)).toEqual({ refusal: PC_FIRST })
    expect(applyHandoff(initialState(options()), options(), { ...H, error: 'That run or file is not in the tester\'s list any more.' })).toEqual({ refusal: 'That run or file is not in the tester\'s list any more.' })
    const missing = { ...H, picks: [...H.picks, { key: 'run:a::a_intruders-l0.25.safetensors', label: 'x' }] }
    expect(applyHandoff(initialState(options()), options(), missing)).toEqual({ refusal: NOT_LISTED })
    expect(applyHandoff(initialState(options()), options(), { ...H, picks: H.picks.slice(0, 1) })).toEqual({ refusal: NOT_LISTED })
  })
})
