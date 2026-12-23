import { describe, expect, it } from 'vitest'
import { compareOption, labelFlags, tableData } from './compareChart'
import { chartLines, KINDS, runLine } from './compareLines'
import {
  addEntry, cellAt, checkpoints, configLabel, configStateText, defaultStep, expandRace, isRaceAnswer, joinedName, lastStep, neighbourStep, notAddedText,
  parsePartsOf, parseRuns, personPrompt, pictureKey, pictureRows, preselect, probeSteps, promptNote, removeEntry, runsSearch, slotLook, splitConfigId, voteKey
} from './compareModel'
import { compareHref } from './route'
import { keepSlices, liveSignature, stillChanging } from './useCompare'
import { identitySpecs, likenessSpecs, lossSpecs, raceGapSpecs, raceHeldSpecs, sweepRegionSpecs } from './chartsModel'
import { dashType } from './chartOptions'
import { CHART_TOKENS } from './chartColors'
import { readFileSync } from 'node:fs'
import type { Pictures, SavedAnswer, StatusAnswer } from './runTypes'

const ids = (s: string) => parseRuns(s).entries.map((e) => `${e.id}:${e.slot}`)

describe('the runs in the address', () => {
  it('reads plain ids as slots 1, 2 ... and keeps given slots', () => {
    expect(ids('?runs=history%3Aa,local%3Ab')).toEqual(['history:a:1', 'local:b:2'])
    expect(ids('?runs=history%3Aa:3,local%3Ab:1')).toEqual(['local:b:1', 'history:a:3'])
    expect(ids('?runs=history%3Aa:2,local%3Ab')).toEqual(['local:b:1', 'history:a:2'])
  })
  it('repairs duplicates, a slot used twice, bad slots and more than 12 runs', () => {
    expect(ids('?runs=history%3Aa:2,history%3Aa:5')).toEqual(['history:a:2'])
    expect(ids('?runs=history%3Aa:2,history%3Ab:2')).toEqual(['history:b:1', 'history:a:2'])
    expect(ids('?runs=history%3Aa:99')).toEqual(['history:a:1'])
    const many = Array.from({ length: 14 }, (_, n) => `history%3Ar${n}`).join(',')
    const p = parseRuns(`?runs=${many}`)
    expect(p.entries).toHaveLength(12)
    expect(p.over).toBe(2)
    expect(new Set(p.entries.map((e) => e.slot)).size).toBe(12)
  })
  it('writes ids encoded and slots after a literal colon, and reads that back', () => {
    const e = [{ id: 'history:a b', slot: 4 }, { id: 'local:x', slot: 9 }]
    expect(runsSearch(e)).toBe('?runs=history%3Aa%20b:4,local%3Ax:9')
    expect(parseRuns(runsSearch(e)).entries).toEqual(e)
    expect(runsSearch([])).toBe('')
  })
  it('gives a removed run\'s slot to the next added run', () => {
    let e = parseRuns('?runs=history%3Aa,history%3Ab,history%3Ac').entries
    e = removeEntry(e, 'history:b')
    expect(e.map((x) => x.slot)).toEqual([1, 3])
    e = addEntry(e, 'history:d')
    expect(e.find((x) => x.id === 'history:d')?.slot).toBe(2)
    expect(addEntry(e, 'history:d')).toBe(e)
    const full = parseRuns(`?runs=${Array.from({ length: 12 }, (_, n) => `history%3Ar${n}`).join(',')}`).entries
    expect(addEntry(full, 'history:z')).toBe(full)
  })
})

describe('race configurations', () => {
  it('splits a configuration id on its last ~ and only for a legal name', () => {
    expect(splitConfigId('history:abc~fast-lr')).toEqual({ parent: 'history:abc', name: 'fast-lr' })
    expect(splitConfigId('history:abc~a+b.c')).toEqual({ parent: 'history:abc', name: 'a+b.c' })
    expect(splitConfigId('history:abc')).toBeNull()
    expect(splitConfigId('history:abc~')).toBeNull()
    expect(splitConfigId('history:abc~bad name')).toBeNull()
    expect(splitConfigId('~x')).toBeNull()
  })
  it('keeps a name like a+b.c through the address and back', () => {
    const e = [{ id: 'history:r~a+b.c', slot: 2 }]
    expect(runsSearch(e)).toBe('?runs=history%3Ar~a%2Bb.c:2')
    expect(parseRuns(runsSearch(e)).entries).toEqual(e)
    expect(parseRuns('?runs=history%3Ar~a+b.c').entries[0].id).toBe('history:r~a+b.c')
    expect(compareHref(['history:r~a+b.c'])).toBe('/app/compare?runs=history%3Ar~a%2Bb.c')
  })
  it('writes and reads the split a page was opened for', () => {
    expect(runsSearch([{ id: 'history:a', slot: 1 }], 'history:p')).toBe('?runs=history%3Aa:1&partsof=history%3Ap')
    expect(runsSearch([], 'history:p')).toBe('?partsof=history%3Ap')
    expect(parsePartsOf('?runs=history%3Aa:1&partsof=history%3Ap')).toBe('history:p')
    expect(parsePartsOf('?runs=history%3Aa:1')).toBeNull()
    expect(parseRuns('?runs=history%3Aa:1&partsof=history%3Ap').entries).toEqual([{ id: 'history:a', slot: 1 }])
    expect(compareHref([], 'history:p')).toBe('/app/compare?partsof=history%3Ap')
    expect(compareHref(['x~y'], 'history:p')).toBe('/app/compare?runs=x~y&partsof=history%3Ap')
  })
  it('puts a race\'s configurations in the free slots, in their order, skipping ones already there', () => {
    const alone = expandRace(parseRuns('?runs=history%3Arace').entries, 'history:race', ['r~x', 'r~y', 'r~z'])
    expect(alone.entries.map((e) => `${e.id}:${e.slot}`)).toEqual(['r~x:1', 'r~y:2', 'r~z:3'])
    const start = parseRuns('?runs=history%3Aa,history%3Arace,history%3Ab').entries
    const r = expandRace(start, 'history:race', ['r~x', 'r~y', 'history:a'])
    expect(r.notAdded).toBe(0)
    expect(r.entries.map((e) => `${e.id}:${e.slot}`)).toEqual(['history:a:1', 'r~x:2', 'history:b:3', 'r~y:4'])
  })
  it('stops at 12 columns and counts what was left out', () => {
    const start = parseRuns(`?runs=${Array.from({ length: 10 }, (_, n) => `history%3Ao${n}`).join(',')},history%3Arace`).entries
    const r = expandRace(start, 'history:race', ['r~a', 'r~b', 'r~c', 'r~d', 'r~e'])
    expect(r.entries).toHaveLength(12)
    expect(r.entries.filter((e) => e.id.startsWith('r~')).map((e) => e.id)).toEqual(['r~a', 'r~b'])
    expect(r.notAdded).toBe(3)
    expect(notAddedText(3)).toBe('3 more not added (12 columns at most)')
  })
  it('says a configuration\'s state in a few words, and which one goes on after the race', () => {
    const c = (state: string, extra: object = {}) => ({ id: 'i', name: 'n', state, dropped_at: null, winner: false, ...extra }) as never
    expect(configStateText(c('dropped', { dropped_at: 1200 }))).toBe('dropped at step 1,200')
    expect(configStateText(c('winner', { winner: true }))).toBe('winner')
    expect(configStateText(c('stopped'))).toBe('stopped')
    expect(configStateText(c('alive'))).toBe('')
    expect(configStateText(undefined)).toBe('')
    expect(configLabel('My race', 'fast')).toBe('My race: fast')
    expect(joinedName({ configs: [], after_race: 'joined:slow', note: null })).toBe('slow')
    expect(joinedName({ configs: [], after_race: 'unattributed', note: null })).toBeNull()
    expect(joinedName(null)).toBeNull()
  })
  it('files a configuration\'s votes under its own id, not the parent\'s record id', () => {
    const a = { canonical: 'history:r~x', record: { id: 'parent-rec' }, race_config: { key: 'history:r~x', parent: 'history:r', name: 'x', state: 'alive' } } as unknown as StatusAnswer
    expect(voteKey('history:r~x', a)).toBe('history:r~x')
    expect(voteKey('history:r~x', { record: { id: 'parent-rec' } } as unknown as StatusAnswer)).toBe('history:r~x')
    expect(voteKey('history:a', { record: { id: 'rec-a' } } as unknown as StatusAnswer)).toBe('rec-a')
    expect(voteKey('history:a', null)).toBeNull()
  })
  it('says a configuration with no folder has an unknown state', () => {
    expect(configStateText({ id: 'i', name: 'n', state: 'unknown', dropped_at: null, winner: false })).toBe('state unknown')
  })
  it('keeps a refused slice final, and a phone layout puts the not-added note after Add run', () => {
    const slice = (over: object) => ({ answer: null, pictures: null, error: 'x', notFound: false, loaded: true, ...over }) as never
    expect(stillChanging(slice({ refused: 'Not for a race configuration' }))).toBe(false)
    expect(stillChanging(slice({}))).toBe(true)
    const css = readFileSync(new URL('./compare.css', import.meta.url), 'utf8')
    expect(css).toMatch(/\.cp-over \{[^}]*order: 5/)
    expect(css).toMatch(/\.cp-notes\.cp-parts \{[^}]*margin: var\(--space-2\) var\(--space-5\)/)
  })
  it('keeps pictures that carry a racer: a configuration column\'s own', () => {
    const p = pics([{ step: 100, images: [{ ...img('face', 1, 'u100'), racer: 'fast' } as never] }])
    expect(pictureRows([p]).map((r) => r.key)).toEqual(['face|1|'])
    expect(cellAt(p, pictureRows([p])[0], 100)).toMatchObject({ state: 'at', shown: 100 })
  })
})

describe('slots', () => {
  it('slots 1-6 and 7-12 use the same six colours and patterns; 7-12 sit in the second row', () => {
    expect(slotLook(1)).toMatchObject({ index: 0, row: 0, dash: 'solid', token: 'var(--chart-1)' })
    expect(slotLook(6)).toMatchObject({ index: 5, row: 0, dash: 'longdashdot', token: 'var(--chart-6)' })
    expect(slotLook(7)).toMatchObject({ index: 0, row: 1, dash: 'solid' })
    expect(slotLook(12)).toMatchObject({ index: 5, row: 1 })
    expect([1, 2, 3, 4, 5, 6].map((s) => slotLook(s).dash)).toEqual(['solid', 'long', 'short', 'dotted', 'dashdot', 'longdashdot'])
  })
  it('turns every pattern into a line style', () => {
    expect(dashType('solid')).toBe('solid')
    expect(dashType('dotted')).toBe('dotted')
    expect(new Set(['long', 'short', 'dashdot', 'longdashdot'].map((d) => JSON.stringify(dashType(d as never)))).size).toBe(4)
  })
})

describe('steps', () => {
  const a = { last: 300, probes: [0, 100, 200, 300] }
  const b = { last: 400, probes: [50, 100, 150, 200, 250, 300, 350, 400] }
  it('defaults to the newest step every run has a probe at', () => expect(defaultStep([a, b])).toBe(300))
  it('else the smallest run\'s last step', () => expect(defaultStep([a, { last: 250, probes: [10, 20] }])).toBe(250))
  it('does not let a run with no step at all pin the default to 0', () => {
    expect(defaultStep([a, b, { last: 0, probes: [] }])).toBe(300)
    expect(defaultStep([{ last: 0, probes: [] }])).toBe(0)
  })
  it('moves between probe steps', () => {
    expect(neighbourStep([a, b], 100, 1)).toBe(150)
    expect(neighbourStep([a, b], 100, -1)).toBe(50)
    expect(neighbourStep([a, b], 400, 1)).toBe(400)
  })
  it('finds a run\'s probe steps in its status, its record, and its pictures', () => {
    const rec = { status: null, record: { step: 90, probes: { combined: [[10, 1], [20, 2]] } } } as unknown as StatusAnswer
    expect(probeSteps(rec, null)).toEqual([10, 20])
    expect(lastStep(rec, { probes: [{ step: 95, summary: '', images: [] }] } as unknown as Pictures)).toBe(95)
  })
})

const img = (kind: string, seed: number, url: string, extra: { person?: string } = {}) => ({ url, kind, seed, ...extra })
const pics = (probes: { step: number; images: ReturnType<typeof img>[] }[]): Pictures => ({ rev: '', source: 'folder', probes: probes.map((p) => ({ ...p, summary: '' })), samples: [], newest: [] })

describe('the picture grid', () => {
  const p1 = pics([{ step: 100, images: [img('face', 1, 'a100'), img('body', 1, 'b100')] }, { step: 200, images: [img('face', 1, 'a200')] }])
  const p2 = pics([{ step: 50, images: [img('face', 1, 'c50'), img('face', 2, 'c50b')] }])
  it('makes one row per probe, face before body, by seed', () => {
    expect(pictureRows([p1, p2, null]).map((r) => r.key)).toEqual(['face|1|', 'face|2|', 'body|1|'])
    expect(pictureRows([p1])[0].label).toBe('Face probe, seed 1')
  })
  it('shows the picture at the step, else the latest before it labelled, else none', () => {
    const row = pictureRows([p1])[0]
    expect(cellAt(p1, row, 200)).toMatchObject({ state: 'at', shown: 200 })
    expect(cellAt(p1, row, 150)).toMatchObject({ state: 'from', shown: 100, note: 'from step 100' })
    expect(cellAt(p1, row, 50)).toMatchObject({ state: 'none', image: null, note: 'No picture yet' })
    expect(cellAt(null, row, 50).state).toBe('none')
    const bodyRow = pictureRows([p1])[1]
    expect(cellAt(p1, bodyRow, 200)).toMatchObject({ state: 'from', shown: 100 })
  })
  it('flags a row whose probe prompts differ', () => {
    const row = pictureRows([p1])[0]
    const run = (name: string, prompt: string, pictures: Pictures) => ({ name, pictures, answer: { record: { config: { probe_face_prompt: prompt } } } as unknown as StatusAnswer })
    expect(promptNote(row, [run('A', 'a portrait', p1), run('B', '  a portrait ', p2)]).differs).toBe(false) // ends trimmed
    expect(promptNote(row, [run('A', 'a portrait', p1), run('B', 'a  PORTRAIT', p2)]).differs).toBe(true) // case and inner spaces count
    const n = promptNote(row, [run('A', 'a portrait', p1), run('B', 'a photo', p2)])
    expect(n.differs).toBe(true)
    expect(n.prompts.map((x) => x[0])).toEqual(['A', 'B'])
    expect(promptNote(row, [run('A', 'a portrait', p1), run('B', '', p2)]).differs).toBe(false)
  })
})

describe('per-person prompts, race answers and picture keys', () => {
  it('finds a person\'s own prompt in the dataset settings', () => {
    const cfg = { probe_face_prompt: 'run', datasets: [{ path: 'D:/x/anna', probe_face_prompt: 'anna prompt' }, { path: 'D:/x/bob', trigger: 'bobz', probe_face_prompt: '  ' }] }
    expect(personPrompt(cfg, 'Anna', 'probe_face_prompt')).toBe('anna prompt')
    expect(personPrompt(cfg, 'bobz', 'probe_face_prompt')).toBeNull() // empty: the run's
    expect(personPrompt(cfg, '', 'probe_face_prompt')).toBeNull()
    expect(personPrompt({}, 'anna', 'probe_face_prompt')).toBeNull()
  })
  it('compares the person\'s prompt on a person row', () => {
    const p = pics([{ step: 1, images: [{ ...img('face', 1, 'u'), person: 'anna' }] }])
    const row = pictureRows([p])[0]
    const mk = (name: string, face: string) => ({ name, pictures: p, answer: { record: { config: { probe_face_prompt: 'same', datasets: [{ path: '/d/anna', probe_face_prompt: face }] } } } as unknown as StatusAnswer })
    expect(promptNote(row, [mk('A', 'one'), mk('B', 'two')]).differs).toBe(true)
    expect(promptNote(row, [mk('A', 'one'), mk('B', 'one')]).differs).toBe(false)
  })
  it('knows a race from its own answer', () => {
    expect(isRaceAnswer({ record: { config: { race: true } } } as unknown as StatusAnswer)).toBe(true)
    expect(isRaceAnswer({ record: { config: {} } } as unknown as StatusAnswer)).toBe(false)
    expect(isRaceAnswer(null)).toBe(false)
  })
  it('keys a picture by run, row and the step it was made at, not by position', () => {
    expect(pictureKey('r', 'face|1|', 100)).toBe(pictureKey('r', 'face|1|', 100))
    expect(pictureKey('r', 'face|1|', 100)).not.toBe(pictureKey('r', 'face|1|', 200))
    expect(pictureKey('r', 'face|1|', 100)).not.toBe(pictureKey('q', 'face|1|', 100))
  })
})

describe('reading runs again', () => {
  const ok = (state: string) => ({ answer: { state } as unknown as StatusAnswer, pictures: null, error: null, notFound: false, loaded: true })
  it('retries a run that is running, never read, or failed to load; not a finished one or a real 404', () => {
    expect(stillChanging(undefined)).toBe(true)
    expect(stillChanging(ok('running'))).toBe(true)
    expect(stillChanging(ok('finished'))).toBe(false)
    expect(stillChanging({ answer: null, pictures: null, error: 'boom', notFound: false, loaded: true })).toBe(true)
    expect(stillChanging({ answer: null, pictures: null, error: 'gone', notFound: true, loaded: true })).toBe(false)
  })
  it('drops the slices of runs taken off, so a run added again is read afresh', () => {
    const cur = { a: 1, b: 2 }
    expect(keepSlices(cur, ['a'])).toEqual({ a: 1 })
    expect(keepSlices(cur, ['a', 'b'])).toBe(cur)
    expect(keepSlices(keepSlices(cur, ['a']), ['a', 'b'])).toEqual({ a: 1 })
  })
  it('changes the scale signature when a live run gets a new step', () => {
    const s = (step: number) => ({ a: { answer: { state: 'running', status: { step } } as unknown as StatusAnswer, pictures: null, error: null, notFound: false, loaded: true } })
    expect(liveSignature(s(10), ['a'])).not.toBe(liveSignature(s(20), ['a']))
    expect(liveSignature(s(10), ['a'])).toBe(liveSignature(s(10), ['a']))
  })
})

describe('Pick this file', () => {
  const f = (name: string, step: number | null, best = false) => ({ name, url: `/f/${name}`, size: 1, modified: 1, step, kind: 'lora', likeness: null, best })
  const saved: SavedAnswer = {
    groups: [{ title: 'A', files: [f('r_000100.safetensors', 100)] }, { title: 'B', files: [f('r_000250.safetensors', 250)] }, { title: 'pair', files: [f('hi.safetensors', 300), f('lo.safetensors', 300)] }, { title: 'C', files: [f('r.safetensors', null)] }],
    states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: true
  }
  const list = checkpoints(saved)
  it('lists single files and an expert pair as one entry, the final file last', () => {
    expect(list.map((c) => c.title)).toEqual(['r_000100.safetensors', 'r_000250.safetensors', 'pair', 'r.safetensors'])
    expect(list[2].files).toHaveLength(2)
  })
  it('picks the file at the step, else the newest saved before it, else nothing', () => {
    expect(preselect(list, 250)).toMatchObject({ exact: true, pick: { title: 'r_000250.safetensors' } })
    expect(preselect(list, 280)).toMatchObject({ exact: false, nearest: 250, pick: { title: 'r_000250.safetensors' } })
    expect(preselect(list, 50)).toEqual({ pick: null, exact: false, nearest: null })
    expect(preselect([], 10).pick).toBeNull()
  })
})

// ---------- the lines: one copy of the maths ----------

const status = {
  step: 300, total: 400,
  probes: [
    { step: 100, face: 40, body: 30, combined: 35, face_ema: 41, body_ema: 31, combined_ema: 36 },
    { step: 200, face: 50, body: 40, combined: 45, face_ema: 49, body_ema: 39, combined_ema: 44 },
    { step: 300, face: 60, body: 50, combined: 55, face_ema: 58, body_ema: 48, combined_ema: 53 }
  ],
  losses: [0.9, 0.8, 0.7, 0.6, 0.5, 0.45],
  face_scores: [
    { step: 100, prompt_index: 0, combined_percent: 40, percent: 42, body_percent: 38 },
    { step: 100, prompt_index: 1, combined_percent: 50, percent: 52, body_percent: 48 },
    { step: 300, prompt_index: 0, combined_percent: 60, percent: 62, body_percent: 58 }
  ],
  region_sweep: { history: [{ step: 100, train: { subject: 0.2 }, held: { subject: 0.1 } }, { step: 300, train: { subject: 0.5 }, held: { subject: 0.4 } }], best: [0.4, 300] }
}
const answer = (st: unknown, record: unknown = null): StatusAnswer => ({ id: 'x', canonical: 'history:x', kind: 'history', state: 'finished', interrupted: false, where: '', files: true, status: st, record, activity: null, notes: {} }) as unknown as StatusAnswer

describe('a race\'s sweep lines', () => {
  it('held-out scores: one line per racer, also without training sweeps', () => {
    const configs = [
      { index: 0, config: 'a', dropped: true, history: [{ step: 10, train: { subject: 0.3 }, held: { subject: 0.1 } }, { step: 20, held: { subject: 0.254 } }] },
      { index: 1, config: 'b', history: [{ step: 10, train: null, held: { subject: -0.02 } }, { step: 20, held: { subject: null } }] },
      { index: 2, config: 'c', history: [{ step: 10, train: { subject: 0.2 }, held: null }] }
    ]
    expect(raceHeldSpecs(configs).map((s) => [s.name, s.group, s.data])).toEqual([['a (dropped)', 'a', [[10, 10], [20, 25.4]]], ['b', 'b', [[10, -2]]]])
    expect(raceGapSpecs(configs).map((s) => s.data)).toEqual([[[10, 20]]])
    expect([raceHeldSpecs(configs)[0].tone, raceGapSpecs(configs)[0].tone]).toEqual(['text', 'faint'])
    expect(raceHeldSpecs([])).toEqual([])
  })
})

describe('Compare lines are the run page\'s lines', () => {
  const a = answer(status)
  const input = { id: 'history:x', name: 'X', slot: 1, answer: a }
  const find = (specs: { name: string; data: number[][] }[], n: string) => specs.find((s) => s.name === n)!.data
  it('likeness is the run page\'s combined line', () => {
    expect(runLine('likeness', input, 0.8).data).toEqual(find(likenessSpecs(status as never, null, new Set(['combined']), false), 'combined'))
    expect(runLine('likeness', input, 0.8).data).toEqual([[100, 36], [200, 44], [300, 53]])
  })
  it('loss is the smoothed loss line, at the same smoothing', () => {
    for (const s of [0, 0.5, 0.8]) expect(runLine('loss', input, s).data).toEqual(find(lossSpecs(status as never, s, 'step'), 'smoothed'))
    expect(runLine('loss', input, 0.5).data.length).toBe(6)
  })
  it('identity is the mean combined line', () => {
    expect(runLine('identity', input, 0.8).data).toEqual(find(identitySpecs(status as never), 'mean combined'))
  })
  it('regions is the held-out subject line', () => {
    expect(runLine('regions', input, 0.8).data).toEqual(find(sweepRegionSpecs(status.region_sweep.history as never, 'subject', status.region_sweep.best as never, null), 'held-out'))
  })
  it('a gone folder has the kept record\'s likeness, no loss line (with a note), and Pick-less data', () => {
    const gone = answer(null, { probes: { combined: [[100, 30], [200, 40]] }, sweeps: [{ step: 100, train: { subject: 0.2 }, held: { subject: 0.1 } }] })
    const g = { id: 'history:g', name: 'G', slot: 2, answer: gone }
    expect(runLine('likeness', g, 0.8).data).toEqual([[100, 30], [200, 40]])
    expect(runLine('loss', g, 0.8)).toMatchObject({ data: [], missing: expect.stringContaining('No loss line') })
    expect(runLine('regions', g, 0.8).data).toEqual([[100, 10]])
  })
  it('on one scale uses the server\'s rescored series', () => {
    const r = runLine('likeness', { ...input, rescored: { combined: [[100, 5], [300, 9]] } }, 0.8)
    expect(r.data).toEqual([[100, 5], [300, 9]])
    expect(runLine('likeness', { ...input, rescored: {} }, 0.8).data).toEqual([[100, 36], [200, 44], [300, 53]])
  })
  it('a run that is not loaded says so', () => {
    expect(runLine('likeness', { ...input, answer: null }, 0.8)).toMatchObject({ data: [], missing: 'Not loaded' })
  })
})

describe('the Compare chart', () => {
  const colors = {
    text: 'T', muted: 'M', faint: 'F', border: 'B', borderStrong: 'BS', ok: 'O', warn: 'W', panel: 'P', panel2: 'P2', font: 'x', textSize: 14,
    chart: ['c1', 'c2', 'c3', 'c4', 'c5', 'c6']
  }
  const lines = [
    { id: 'a', name: 'Alpha', slot: 1, data: [[0, 10], [100, 50]], missing: '' },
    { id: 'b', name: 'Beta', slot: 2, data: [[0, 12], [100, 20]], missing: '' },
    { id: 'c', name: 'Gamma', slot: 3, data: [[0, 11], [100, 51]], missing: '' }
  ]
  it('draws each run in its slot colour and pattern with a marker at the step', () => {
    const o = compareOption({ kind: KINDS[0], lines, step: 60, maxStep: 100 }, colors) as { series: { name: string; lineStyle: { color: string; type: unknown }; markLine?: { data: { xAxis: number }[] } }[] }
    expect(o.series.map((s) => s.lineStyle.color)).toEqual(['c1', 'c2', 'c3'])
    expect(o.series.map((s) => JSON.stringify(s.lineStyle.type))).toEqual(['"solid"', JSON.stringify(dashType('long')), JSON.stringify(dashType('short'))])
    expect(o.series[0].markLine?.data[0].xAxis).toBe(60)
    expect(o.series.filter((s) => s.markLine)).toHaveLength(1)
  })
  it('names a line at its end only when the ends are apart', () => {
    expect(labelFlags(lines.map((l) => ({ ...l, data: l.data.map((p) => [...p]) })))).toEqual([false, true, false])
    expect(labelFlags([{ ...lines[0] }, { ...lines[1] }])).toEqual([true, true])
  })
  it('compares name boxes in pixels: the Identity case (ends near 85% and 80% at the same step) drops both names', () => {
    const idn = [
      { id: 'a', name: 'Finished with probes', slot: 1, data: [[100, 56], [300, 85]], missing: '' },
      { id: 'b', name: 'Finished, probes every 50', slot: 2, data: [[200, 64], [300, 80]], missing: '' },
      { id: 'c', name: 'Live', slot: 3, data: [[0, 41], [120, 49]], missing: '' }
    ]
    const o = compareOption({ kind: KINDS[2], lines: idn, step: 100, maxStep: 400 }, colors) as { series: { endLabel?: unknown }[] }
    expect(o.series.map((s) => !!s.endLabel)).toEqual([false, false, true])
    // far apart in height: both are named; same height but far apart along x: both are named
    expect(labelFlags([{ ...idn[0], data: [[0, 10], [300, 85]] }, { ...idn[1], data: [[0, 10], [300, 20]] }], { plotH: 170, plotW: 260, fontSize: 11, yMin: 0, maxX: 400 })).toEqual([true, true])
    expect(labelFlags([{ ...idn[0], data: [[0, 10], [40, 50]] }, { ...idn[2], name: 'x', data: [[0, 10], [400, 50]] }], { plotH: 170, plotW: 260, fontSize: 11, yMin: 0, maxX: 400 })).toEqual([true, true])
    // ends closer than a label's height (about 15 px at an 11 px font) collide; further apart they do not
    const two = (gap: number) => [{ ...idn[0], data: [[0, 50], [100, 50]] }, { ...idn[1], data: [[0, 50], [100, 50 + gap]] }]
    expect(labelFlags(two(3),{ plotH: 170, plotW: 260, fontSize: 11, yMin: 0, maxX: 100 })).toEqual([false, false])
    expect(labelFlags(two(15), { plotH: 170, plotW: 260, fontSize: 11, yMin: 0, maxX: 100 })).toEqual([true, true])
  })
  it('lists the values at or before each step, the slider\'s row marked', () => {
    const t = tableData(lines, 60, 0)
    expect(t.names).toEqual(['Alpha', 'Beta', 'Gamma'])
    expect(t.rows.find((r) => r.current)).toMatchObject({ step: 0, cells: ['10', '12', '11'] })
    expect(t.rows[t.rows.length - 1].cells).toEqual(['50', '20', '51'])
  })
  it('never lists more than 40 rows, the slider\'s row included', () => {
    const many = [{ id: 'a', name: 'A', slot: 1, missing: '', data: Array.from({ length: 500 }, (_, n) => [n, n]) }]
    for (const step of [0, 7, 250, 499, 1000]) {
      const t = tableData(many, step, 0)
      expect(t.rows.length).toBeLessThanOrEqual(40)
      expect(t.rows.filter((r) => r.current)).toHaveLength(1)
    }
    expect(tableData(many, 250, 0).rows.find((r) => r.current)?.step).toBe(250)
    expect(tableData(lines, 60, 0).rows.length).toBe(2)
  })
  it('reads the six colours from the guide tokens, in both themes', () => {
    const css = readFileSync(new URL('./guide/tokens.css', import.meta.url), 'utf8')
    expect(CHART_TOKENS).toHaveLength(6)
    for (const t of CHART_TOKENS) expect(css.split(`${t}:`).length - 1).toBe(2) // dark and light
    const hex = (n: number) => `#${n.toString(16).padStart(6, '0')}`
    const dark = [0x338ced, 0xe76624, 0x00a888, 0x9887ef, 0xd28e05, 0xe24d8b].map(hex)
    const light = [0x257de0, 0xf47230, 0x00b894, 0x6a4ce2, 0xf2a600, 0xee7fac].map(hex)
    CHART_TOKENS.forEach((t, i) => {
      const found = [...css.matchAll(new RegExp(`${t}:\\s*(#[0-9a-f]{6})`, 'gi'))].map((m) => m[1].toLowerCase())
      expect(found).toEqual([dark[i], light[i]])
    })
  })
  it('puts runs of slots 7-12 into their own chart row set', () => {
    const lns = chartLines('likeness', [{ id: 'z', name: 'Z', slot: 9, answer: answer(status) }], 0.8)
    expect(slotLook(lns[0].slot).row).toBe(1)
    expect(slotLook(lns[0].slot).index).toBe(2)
  })
})
