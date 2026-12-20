import { describe, expect, it } from 'vitest'
import {
  applyDiff, applyStatusEvent, banners, ema, gpuLines, keyNumbers, likenessChart, likenessNow, lossSeries, probeRacer, raceNote,
  racerRows, timestepStageText, workingRate
} from './statusModel'
import type { ProbeRec, RaceState, RunStatusData, StatusAnswer } from './runTypes'
import type { Machine } from './types'

const answer = (status: RunStatusData | null, extra: Partial<StatusAnswer> = {}): StatusAnswer => ({
  id: 'history:a', canonical: 'history:a', kind: 'history', state: 'running', interrupted: false, where: 'this PC', files: true,
  status, record: null, activity: null, notes: { near_duplicates: '', working_rate: '', region_watch: '', second_gpu: null }, ...extra
})

describe('applyDiff', () => {
  it('sets, drops and slides', () => {
    const out = applyDiff({ step: 1, loss: 0.5, error: 'x', losses: [1, 2, 3] }, { set: { step: 2 }, drop: ['error'], slide: { losses: { drop: 1, append: [4, 5] } } })
    expect(out).toEqual({ step: 2, loss: 0.5, losses: [2, 3, 4, 5] })
  })
  it('does not change its input and slides a missing list from empty', () => {
    const before = { losses: [1] }
    applyDiff(before, { slide: { losses: { drop: 0, append: [2] } } })
    expect(before).toEqual({ losses: [1] })
    expect(applyDiff(null, { slide: { step_times: { drop: 3, append: [1] } } })).toEqual({ step_times: [1] })
  })
  it('a drop of more than the list leaves only the appended items', () => {
    expect(applyDiff({ losses: [1, 2] }, { slide: { losses: { drop: 9, append: [7] } } }).losses).toEqual([7])
  })
})

describe('applyStatusEvent', () => {
  it('applies rest members with a diff and handles a missing run', () => {
    const ids = new Set(['history:a'])
    const a0 = answer({ step: 5 })
    const b = applyStatusEvent(a0, { id: 'history:a', diff: { set: { step: 6 } }, rest: { state: 'finished', interrupted: true } }, ids)
    expect(b?.state).toBe('finished')
    expect(b?.interrupted).toBe(true)
    expect(b?.status).toEqual({ step: 6 })
    const c = applyStatusEvent(a0, { id: 'history:a', missing: true }, ids)
    expect(c?.status).toBeNull()
    expect(applyStatusEvent(a0, { id: 'history:zzz', missing: true }, ids)).toBe(a0)
  })
  const ids = new Set(['history:a'])
  it('a full answer replaces everything, a diff changes the status only', () => {
    const full = answer({ step: 5 })
    const a = applyStatusEvent(null, { id: 'history:a', full }, ids)
    expect(a).toBe(full)
    const b = applyStatusEvent(a, { id: 'history:a', diff: { set: { step: 6 } } }, ids)
    expect(b?.status?.step).toBe(6)
    expect(b?.state).toBe('running')
    expect(a?.status?.step).toBe(5)
  })
  it('ignores events of another run and events with nothing to apply', () => {
    const a = answer({ step: 5 })
    expect(applyStatusEvent(a, { id: 'history:other', diff: { set: { step: 9 } } }, ids)).toBe(a)
    expect(applyStatusEvent(a, { id: 'history:other', full: answer({ step: 9 }, { id: 'history:other', canonical: 'history:other' }) }, ids)).toBe(a)
    expect(applyStatusEvent(a, null, ids)).toBe(a)
    expect(applyStatusEvent(null, { id: 'history:a', diff: { set: { step: 1 } } }, ids)).toBeNull()
  })
  it('takes the canonical id of an address that was local', () => {
    const full = answer({ step: 5 }, { id: 'local:t', canonical: 'history:a' })
    expect(applyStatusEvent(null, { id: 'history:a', full }, new Set(['local:t']))).toBe(full)
  })
})

describe('loss', () => {
  it('numbers the retained losses backward from the step and skips unusable points', () => {
    const s = lossSeries({ step: 10, losses: [1, null, 3] }, 0)
    expect(s.raw).toEqual([[8, 1], [10, 3]])
    expect(lossSeries({ step: 2, losses: [1, 2, 3, 4] }, 0).raw[0][0]).toBe(1)
  })
  it('smooths like the classic: the first value, then a * previous + (1 - a) * value', () => {
    expect(ema([[1, 1], [2, 0]], 0.8)).toEqual([[1, 1], [2, 0.8]])
    const s = lossSeries({ step: 2, losses: [1, 0], id_losses: [[1, 2], [2, 0]] }, 0.5)
    expect(s.smooth[1][1]).toBeCloseTo(0.5)
    expect(s.id[1][1]).toBeCloseTo(1)
    expect(lossSeries(null, 0.8)).toEqual({ raw: [], smooth: [], id: [] })
  })
})

const probe = (step: number, extra: Partial<ProbeRec> = {}): ProbeRec => ({ step, combined_ema: 40 + step / 100, face_ema: 50, body_ema: 30, face_norm_ema: 55, body_norm_ema: 33, face: 52, body: 29, ...extra })

describe('likeness', () => {
  it('uses the normalized smoothed scores, falling back to the raw ones', () => {
    const c = likenessChart({ probes: [probe(200), probe(400, { face_norm_ema: null, body_norm_ema: null })] }, null)
    expect(c.face).toEqual([[200, 55], [400, 50]])
    expect(c.body).toEqual([[200, 33], [400, 30]])
    expect(c.combined.map((p) => p[1])).toEqual([42, 44])
    expect(c.faceDots).toEqual([[200, 52], [400, 52]])
    expect(c.best).toEqual({ step: 400, score: 44 })
  })
  it('takes the controller best when it has one', () => {
    const c = likenessChart({ probes: [probe(200), probe(400)], likeness: { best: 60, best_step: 200 } }, null)
    expect(c.best).toEqual({ step: 200, score: 60 })
  })
  it('splits a race by the configuration name in the image names', () => {
    const names = ['a', 'b']
    const p = (step: number, name: string) => probe(step, { images: [`probes/${name}_step${String(step).padStart(6, '0')}_face_1.png`] })
    expect(probeRacer(p(200, 'a'), names)).toBe('a')
    expect(probeRacer(probe(200, { images: ['probes/step000200_face_1.png'] }), names)).toBe('')
    const c = likenessChart({ probes: [p(200, 'a'), p(200, 'b'), probe(400, { images: ['probes/step000400_face_1.png'] })], race: { names } }, null)
    expect(c.racers.map((r) => r.name)).toEqual(['a', 'b', 'winner'])
  })
  it('draws a record\'s kept series when the folder is gone', () => {
    const c = likenessChart(null, { probes: { combined: [[200, 40], [400, 52]], face: [[200, 50]], body: [] } })
    expect(c.combined).toEqual([[200, 40], [400, 52]])
    expect(c.best).toEqual({ step: 400, score: 52 })
    expect(likenessChart(null, null).combined).toEqual([])
  })
  it('the numbers: latest smoothed scores, best, and the scale', () => {
    const n = likenessNow({ probes: [probe(200), probe(400)], likeness: { best: 61.5, best_step: 200 } }, null)
    expect(n).toMatchObject({ has: true, combined: 44, face: 55, body: 33, best: 61.5, bestStep: 200, normalized: true })
    const r = likenessNow(null, { probes: { combined: [[200, 40], [400, 52]], face: [[400, 60]], body: [[400, 40]] }, identity: { normalized: false } })
    expect(r).toMatchObject({ has: true, combined: 52, face: 60, body: 40, best: 52, bestStep: 400, normalized: false })
    expect(likenessNow(null, null).has).toBe(false)
  })
})

describe('key numbers', () => {
  it('formats like the classic tiles', () => {
    const n = keyNumbers({ step: 1200, total: 3000, loss: 0.08123, avg_loss: 0.09, lr: 1e-4, stage: 'training', resolution: '512' }, { since: 1260, frac: 0.4 }, '')
    expect(n).toMatchObject({ step: '1,200', of: 'of 3,000', pct: 40, loss: '0.0812', lossSub: 'average 0.0900', lr: '1.00e-04', stage: 'training' })
    expect(n.stageSub).toBe('for 21 min · 40% done · resolution 512')
    expect(keyNumbers(null, null, '')).toMatchObject({ step: '0', of: '', pct: null, loss: '-', lr: '-', stage: '-' })
  })
  it('the working rate: the server note, else built from the status', () => {
    expect(workingRate({}, 'working 1.2e-04')).toBe('working 1.2e-04')
    expect(workingRate({ lr_working: 1.2e-4, braked_share: 0.18 }, '')).toBe('working 1.20e-04 (18% braked)')
    expect(workingRate({}, '')).toBe('')
  })
})

describe('banners', () => {
  const machine = (level: Machine['level']): Machine => ({ free_gb: 40, level, rows: [{ label: 'runs', free: 40, total: 1000, path: 'C:/runs' }, { label: 'models', free: 400, total: 1000 }] })
  const base = { status: null, rowError: null, notes: null, machine: machine('ok'), bucket: null, live: true }
  it('says nothing when all is well', () => {
    expect(banners(base)).toEqual([])
  })
  it('lists the error first, then the notices the Monitor shows', () => {
    const out = banners({ ...base, status: { error: 'boom', resume_notice: ' resumed ', likeness_notice: ' no face scores ', merge_notice: ' half a fit ', slowdown: { message: 'slow' }, likeness: { stopped: true } }, notes: { near_duplicates: 'dups' }, machine: machine('warning') })
    expect(out.map((b) => b.id)).toEqual(['error', 'resume', 'likeness', 'merge', 'slowdown', 'disk', 'earlystop', 'dup'])
    expect(out[0].text).toBe('Error: boom')
    expect(out[1].text).toBe('resumed')
    expect(out[2].text).toBe('no face scores')
    expect(out[3].text).toBe('half a fit')
    expect(out[5].text).toContain('40 GB free on runs (C:/runs)')
  })
  it('says which timestep type a Keel run is in, and what its pulls follow', () => {
    expect(banners({ ...base, status: { timestep_stage: null } })).toEqual([])
    const two = banners({ ...base, status: { timestep_stage: { stage: 2, count: 3, sampling: 'logit_normal', since: 1200, source: 'held-out' } } })
    expect(two).toEqual([{ id: 'timestep', tone: 'info', text: 'Timesteps: logit_normal (type 2 of 3, since step 1,200) · pulls follow the held-out photos' }])
    expect(timestepStageText({ stage: 1, count: 1, sampling: 'style', source: 'probes' })).toBe('Timesteps: style · pulls follow the probes')
  })
  it('the disk and download notices belong to the live job only; a failed record shows its row error', () => {
    expect(banners({ ...base, live: false, machine: machine('critical'), bucket: { state: 'running', gb: 3 } })).toEqual([])
    expect(banners({ ...base, live: false, rowError: 'OOM' })[0].text).toBe('Error: OOM')
    expect(banners({ ...base, bucket: { state: 'running', gb: 3.14 } })[0].text).toContain('3.1 GB')
    expect(banners({ ...base, bucket: { state: 'failed' } })[0].tone).toBe('error')
  })
})

describe('race strip', () => {
  const race: RaceState = {
    names: ['a', 'b', 'c', 'd'], round: 2, alive: ['a', 'b'], dropped: { c: 1, d: 1 }, manual: ['d'], drifted: ['c'], active: 'a',
    scores: { a: 55.5, b: null, c: 20, d: 10 }, estimate: { total: 4000 }, settings: { a: 'rank 16' }
  }
  it('words each configuration like the classic table', () => {
    const rows = racerRows(race, true)
    expect(rows.map((r) => r.state)).toEqual(['Training', 'Waiting its turn', 'Out after round 1 (left its prompts\' frame)', 'Dropped by you in round 1'])
    expect(rows.map((r) => r.canDrop)).toEqual([true, true, false, false])
    expect(rows[0]).toMatchObject({ score: 55.5, tone: 'live', settings: 'rank 16' })
    expect(racerRows(race, false).some((r) => r.canDrop)).toBe(false)
    expect(racerRows(null, true)).toEqual([])
  })
  it('a relay pick: Continue from on the alive ones, no Drop', () => {
    const rows = racerRows({ ...race, follow: true, awaiting: 'a' }, true)
    expect(rows[0]).toMatchObject({ canPick: true, canDrop: false, state: 'Waiting for your pick (highest score)' })
    expect(rows[1].state).toBe('Waiting for your pick')
    expect(rows[2].canPick).toBe(false)
  })
  it('the winner', () => {
    expect(racerRows({ ...race, winner: 'a' }, true)[0]).toMatchObject({ state: 'Winner', tone: 'win', canDrop: false })
    expect(raceNote({ ...race, winner: 'a' })).toBe('a won; it trains on to the end.')
    expect(raceNote(race)).toBe('Round 2: 2 of 4 configurations left, about 4,000 steps in all.')
    expect(raceNote({ ...race, follow: true, leader: 'b' })).toContain('everyone continues from b')
  })
})

describe('gpus', () => {
  it('reads gigabytes, or megabytes when the card total is over 2,048', () => {
    const [a, b] = gpuLines({ gpus: [{ index: 0, name: 'RTX 5090', vram_used: 21914, vram_total: 32768, load: 97 }, { index: 1, name: 'RTX 3090', vram_used: 12288, vram_total: 24576, load: 5 }] })
    expect(a).toMatchObject({ label: 'GPU 0 RTX 5090', vram: '21.4 / 32 GB', load: '97%' })
    expect(b).toMatchObject({ vram: '12.0 / 24 GB' })
    expect(a.vramFrac).toBeCloseTo(0.669, 2)
    expect(gpuLines(null)).toEqual([])
  })
})
