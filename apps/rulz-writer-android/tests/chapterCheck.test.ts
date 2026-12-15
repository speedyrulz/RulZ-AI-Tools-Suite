import { describe, expect, it } from 'vitest'
import type { WritingJob } from '../src/shared/phone'
import {
  advance,
  findingsKey,
  runScope,
  countOutcomes,
  findAdoptable,
  isActive,
  jobState,
  newRun,
  progressLine,
  pruneStored,
  sceneDecision,
  storeFindings,
  summary,
  type SceneFacts
} from '../src/lib/chapterCheck'

function job(id: string, extra: Partial<WritingJob> = {}, sceneId = 's1', hash = 'h1'): WritingJob {
  return {
    id,
    folder: 'F',
    request: { folder: 'F', action: 'checkScene', sceneId, baseHash: hash, cursor: 0, selection: null, note: '' },
    label: 'Check',
    status: 'writing',
    alt: 1,
    of: 1,
    progress: null,
    partial: '',
    result: null,
    error: null,
    warnings: [],
    startedAt: 1,
    endedAt: null,
    ...extra
  }
}
const done = (id: string, count = 1, sceneId = 's1', hash = 'h1', startedAt = 1): WritingJob =>
  job(
    id,
    {
      status: 'done',
      startedAt,
      result: { kind: 'check', sceneId, findings: Array.from({ length: count }, (_, i) => ({ type: 'other' as const, quote: `q${i}`, problem: 'p', conflictsWith: '', suggestion: '' })) }
    },
    sceneId,
    hash
  )
const map = (...jobs: WritingJob[]): Record<string, WritingJob> => Object.fromEntries(jobs.map((j) => [j.id, j]))

const facts = (extra: Partial<SceneFacts> = {}): SceneFacts => ({ hasDraft: false, blocked: null, text: 'Some text.', hash: 'h1', storedHash: undefined, ...extra })

describe('sceneDecision', () => {
  it('checks a scene with text that has no stored findings', () => {
    expect(sceneDecision(facts())).toEqual({ kind: 'check' })
  })
  it('skips a scene with a phone draft, before anything else', () => {
    expect(sceneDecision(facts({ hasDraft: true, blocked: 'x', text: '' }))).toMatchObject({ kind: 'skip', reason: expect.stringContaining('unsaved') })
  })
  it('skips the open scene while it is unsaved or in conflict', () => {
    expect(sceneDecision(facts({ blocked: 'still has unsaved text' }))).toEqual({ kind: 'skip', reason: 'still has unsaved text' })
  })
  it('skips an empty scene', () => {
    expect(sceneDecision(facts({ text: '  \n ' }))).toMatchObject({ kind: 'skip', reason: 'has no text' })
  })
  it('skips a scene whose findings are stored for the same hash, and checks it again when the hash changed', () => {
    expect(sceneDecision(facts({ storedHash: 'h1' }))).toMatchObject({ kind: 'skip' })
    expect(sceneDecision(facts({ storedHash: 'old' }))).toEqual({ kind: 'check' })
  })
})

describe('findAdoptable', () => {
  it('finds a running or finished check of the same scene and text', () => {
    expect(findAdoptable(map(job('a')), 'F', 's1', 'h1')?.id).toBe('a')
    expect(findAdoptable(map(done('b')), 'F', 's1', 'h1')?.id).toBe('b')
  })
  it('ignores other scenes, other texts, other projects, other actions, failed and stopped jobs', () => {
    const other = job('o')
    other.request = { ...other.request, action: 'updateState' }
    const jobs = map(job('s', {}, 's2'), job('t', {}, 's1', 'h2'), { ...job('f'), folder: 'G' }, other, job('e', { status: 'error' }), job('x', { status: 'stopped' }))
    expect(findAdoptable(jobs, 'F', 's1', 'h1')).toBeNull()
  })
  it('does not adopt a finished job that has no check result', () => {
    expect(findAdoptable(map(job('a', { status: 'done', result: null })), 'F', 's1', 'h1')).toBeNull()
  })
  it('prefers a running job, then the newest', () => {
    expect(findAdoptable(map(done('d', 1, 's1', 'h1', 9), job('r', { startedAt: 1 })), 'F', 's1', 'h1')?.id).toBe('r')
    expect(findAdoptable(map(done('old', 1, 's1', 'h1', 1), done('new', 1, 's1', 'h1', 5)), 'F', 's1', 'h1')?.id).toBe('new')
  })
})

describe('jobState (resume reconciliation)', () => {
  it('waits for a running job', () => {
    expect(jobState(map(job('a', { status: 'waiting' })), 'a').kind).toBe('waiting')
  })
  it('takes the findings of a finished job', () => {
    const s = jobState(map(done('a', 2)), 'a')
    expect(s.kind).toBe('done')
    if (s.kind === 'done') expect(s.findings).toHaveLength(2)
  })
  it('reports an error and a stop as failures', () => {
    expect(jobState(map(job('a', { status: 'error', error: 'No model.' })), 'a')).toMatchObject({ kind: 'failed', message: 'No model.' })
    expect(jobState(map(job('a', { status: 'stopped' })), 'a').kind).toBe('failed')
  })
  it('says gone for a job the computer no longer holds', () => {
    expect(jobState({}, 'a')).toEqual({ kind: 'gone' })
  })
})

describe('run bookkeeping', () => {
  const run = newRun({ folder: 'F', computerId: 'pc', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1', 's2', 's3'], now: 5 })

  it('starts running at the first scene', () => {
    expect(run).toMatchObject({ status: 'running', index: 0, jobId: null })
    expect(isActive(run)).toBe(true)
    expect(isActive({ ...run, status: 'finished' })).toBe(false)
    expect(isActive(null)).toBe(false)
  })
  it('advance records the outcome and clears the job', () => {
    const r = advance({ ...run, jobId: 'j', jobHash: 'h', ownsJob: true }, { kind: 'skipped', reason: 'has no text' })
    expect(r).toMatchObject({ index: 1, jobId: null, jobHash: null, ownsJob: false })
    expect(r.outcomes.s1).toEqual({ kind: 'skipped', reason: 'has no text' })
  })
  it('shows "Scene n of m" and never goes past the last scene', () => {
    expect(progressLine({ ...run, index: 2 })).toBe('Scene 3 of 3')
    expect(progressLine({ ...run, index: 3 })).toBe('Scene 3 of 3')
  })
  it('counts outcomes and writes one summary', () => {
    let r = advance(run, { kind: 'checked', jobId: 'a', hash: 'h', findings: 2 })
    r = advance(r, { kind: 'skipped', reason: 'has no text' })
    r = { ...r, status: 'finished' }
    expect(countOutcomes(r)).toEqual({ checked: 1, skipped: 1, failed: 0, left: 1, findings: 2 })
    const s = summary({ ...r, outcomes: { ...r.outcomes, s3: { kind: 'failed', message: 'x' } } }, 'Book')
    expect(s.title).toBe('Chapter check is done · One · Book')
    expect(s.body).toBe('1 scene checked, 2 possible problems found, 1 skipped, 1 didn’t finish.')
    expect(summary({ ...run, status: 'stopped' }).title).toContain('stopped')
  })
})

describe('stored findings', () => {
  it('keeps the newest check of a scene and drops scenes the outline lost', () => {
    let all = storeFindings({}, 'F', 's1', { hash: 'a', findings: [], at: 1 })
    all = storeFindings(all, 'F', 's1', { hash: 'b', findings: [], at: 2 })
    all = storeFindings(all, 'F', 's2', { hash: 'c', findings: [], at: 3 })
    expect(all.F.s1.hash).toBe('b')
    const pruned = pruneStored(all, 'F', new Set(['s1']))
    expect(Object.keys(pruned.F)).toEqual(['s1'])
    expect(pruneStored(pruned, 'F', new Set(['s1']))).toBe(pruned)
  })
})

describe('where a run belongs', () => {
  const run = newRun({ folder: 'F', computerId: 'pc1', chapterId: 'c1', chapterTitle: 'One', sceneIds: ['s1'], now: 1 })
  it('is here only for the same project on the same computer', () => {
    expect(runScope(run, 'F', 'pc1')).toBe('here')
    expect(runScope(run, 'G', 'pc1')).toBe('elsewhere')
    expect(runScope(run, 'F', 'pc2')).toBe('elsewhere')
    expect(runScope(null, 'F', 'pc1')).toBe('none')
  })
  it('keys findings by computer and folder', () => {
    expect(findingsKey('pc1', 'F')).not.toBe(findingsKey('pc2', 'F'))
  })
})
