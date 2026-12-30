import { describe, expect, it } from 'vitest'
import { boxesToDo, downloadNote, endText, hdrProblem, jobLeft, jobPlace, jobTitle, missingBytes, percent, resultSize, startCheck, summary } from '@renderer/lib/jobtext'
import { app, box, engine, info, job, picture, project, source } from './make'

describe('what a render will do', () => {
  it('counts shots and boxes that are not left out, and tells the real size', () => {
    const boxes = [box(), box({ id: 'b2', keys: { '70': [1, 1] } })]
    expect(summary(info(), project({ boxes }))).toBe('3 shots, 2 boxes, 1920 x 1088')
    expect(summary(info(), project({ boxes, skipped: [60] }))).toBe('2 shots, 1 box, 1920 x 1088')
    expect(summary(info(), project({ skipped: [0, 60], size: '2k' }))).toBe('1 shot, no boxes, 2048 x 1152')
    expect(summary(picture(), project({ cuts: [0] }))).toBe('1 picture, no boxes, 1920 x 1088')
  })
  it('keeps the size of the source when only the boxes are redrawn', () => {
    expect(resultSize(info(), project({ mode: 'objects', size: '2k' }))).toEqual({ width: 1280, height: 720 })
  })
  it('does not count boxes for HDR', () => {
    expect(boxesToDo(info(), project({ mode: 'hdr', boxes: [box()] }))).toBe(0)
    expect(summary(info(), project({ mode: 'hdr', boxes: [box()] }))).toBe('3 shots, 1920 x 1088')
  })
})

describe('whether Start can be pressed', () => {
  const check = (a: Parameters<typeof app>[0], p = project()) => startCheck(app(a), p)
  it('is ready when everything is there', () => {
    expect(check({})).toEqual({ ok: true })
    expect(check({ job: job({ state: 'done' }) })).toEqual({ ok: true })
  })
  it('sends to the Engine page when there is no engine', () => {
    for (const status of ['missing', 'installing', 'broken'] as const) expect(check({ engine: engine({ status }) })).toMatchObject({ ok: false, fix: 'engine' })
  })
  it('says what is in the way', () => {
    expect(startCheck(app({ source: null }), null)).toMatchObject({ ok: false, reason: expect.stringContaining('Open a video') })
    expect(check({ job: job() })).toMatchObject({ ok: false, reason: expect.stringContaining('Another render') })
    expect(check({ source: source({ looking: true }) })).toMatchObject({ ok: false, reason: expect.stringContaining('cuts') })
    expect(check({}, project({ skipped: [0, 60, 108] }))).toMatchObject({ ok: false, reason: expect.stringContaining('Tick') })
    expect(check({ source: source({ info: info({ hdr: true }) }) }, project({ mode: 'hdr' }))).toMatchObject({ ok: false, reason: expect.stringContaining('already HDR') })
  })
  it('needs a box for "Refine objects"', () => {
    expect(check({}, project({ mode: 'objects' }))).toMatchObject({ ok: false, fix: 'box' })
    expect(check({}, project({ mode: 'objects', boxes: [box()], skipped: [0] }))).toMatchObject({ ok: false, fix: 'box', reason: expect.stringContaining('left out') })
    expect(check({}, project({ mode: 'objects', boxes: [box()] }))).toEqual({ ok: true })
  })
  it('has no HDR for pictures', () => {
    expect(hdrProblem(picture())).toContain('videos only')
    expect(hdrProblem(info())).toBeNull()
  })
})

describe('what is downloaded first', () => {
  it('adds the sizes up when all are known', () => {
    const modelsMissing = [{ name: 'a', bytes: 19.5e9 }, { name: 'b', bytes: 1.3e9 }]
    expect(missingBytes({ modelsMissing })).toBe(20.8e9)
    expect(downloadNote({ models: 'partial', modelsMissing })).toContain('20.8 GB')
    expect(downloadNote({ models: 'partial', modelsMissing: [{ name: 'a', bytes: null }] })).not.toContain('GB')
    expect(downloadNote({ models: 'missing', modelsMissing: [] })).toContain('about 43 GB')
    expect(downloadNote({ models: 'ready', modelsMissing: [] })).toBeNull()
  })
})

describe('a running render', () => {
  it('tells where it is', () => {
    expect(jobPlace({ shot: { n: 1, of: 2 }, part: { n: 1, of: 3 } })).toBe('Shot 1 of 2, part 1 of 3')
    expect(jobPlace({ shot: { n: 1, of: 1 }, part: { n: 2, of: 3 } })).toBe('Part 2 of 3')
    expect(jobPlace({ shot: null, part: null })).toBe('')
  })
  it('never says 100 before it is done', () => {
    expect([percent(0), percent(0.29), percent(0.999), percent(1), percent(1.2)]).toEqual([0, 29, 99, 100, 100])
  })
  it('names its state', () => {
    expect(jobTitle(job({ state: 'starting', stage: '' }))).toBe('Starting the engine')
    expect(jobTitle(job({ state: 'stopping' }))).toBe('Stopping')
    expect(jobTitle(job({ stage: 'Making shot 1 bigger' }))).toBe('Making shot 1 bigger')
    expect(jobLeft(job({ left: 200 }))).toBe('about 3 minutes left')
    expect(jobLeft(job({ left: null }))).toBe('working out the time')
    expect(jobLeft(job({ left: null, download: { name: 'a', done: 1, total: 2, speed: 1 } }))).toBe('')
    expect(jobLeft(job({ left: 200, state: 'stopping' }))).toBe('')
  })
  it('says how it ended', () => {
    expect(endText(job({ state: 'error', error: 'The disk is full.' }))).toBe('The disk is full.')
    expect(endText(job({ state: 'error' }))).toContain('log')
    expect(endText(job({ state: 'stopped' }))).toContain('kept')
  })
})
