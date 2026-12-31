import { describe, expect, it } from 'vitest'
import { boxesToDo, downloadNote, endText, hdrProblem, jobLeft, jobPlace, jobTitle, missingBytes, percent, resultSize, smallerNote, startCheck, summary, withSkin } from '@renderer/lib/jobtext'
import { NO_SKIN } from '@shared/types'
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
  it('says when the result is smaller than the file', () => {
    const big = info({ width: 3840, height: 2160 })
    expect(smallerNote(big, project())).toBe('This is smaller than your file (3840 x 2160). Refine objects keeps the size it has.')
    expect(smallerNote(big, project({ mode: 'hdr' }))).toBe('This is smaller than your file (3840 x 2160).')
    expect(smallerNote(big, project({ mode: 'objects' }))).toBeNull()
    for (const [width, height] of [[1280, 720], [1920, 1080], [1080, 1920]] as const) expect(smallerNote(info({ width, height }), project())).toBeNull()
  })
  it('takes the whole video for HDR', () => {
    expect(boxesToDo(info(), project({ mode: 'hdr', boxes: [box()] }))).toBe(0)
    expect(summary(info(), project({ mode: 'hdr', boxes: [box()] }))).toBe('The whole video, 1920 x 1088')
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
  it('leaves no shot out of HDR, but has a limit there', () => {
    expect(check({}, project({ mode: 'hdr', skipped: [0, 60, 108] }))).toEqual({ ok: true })
    const long = source({ info: info({ frames: 2994, seconds: 124.75 }) })
    expect(check({ source: long }, project({ mode: 'hdr' }))).toEqual({ ok: false, fix: null, reason: 'HDR takes videos of up to 2993 frames, 2:05 for this one. Shorten it in another program first.' })
    const short = source({ info: info({ frames: 16, seconds: 0.7 }) })
    expect(check({ source: short }, project({ mode: 'hdr' }))).toMatchObject({ ok: false, reason: 'HDR needs a video of at least 17 frames.' })
    expect(check({ source: long })).toEqual({ ok: true })
  })
  it('has no HDR for pictures', () => {
    expect(hdrProblem(picture())).toContain('videos only')
    expect(hdrProblem(info())).toBeNull()
  })
})

describe('what is downloaded first', () => {
  it('adds the sizes up when all are known', () => {
    const modelsMissing = [{ name: 'a', bytes: 19.5e9 }, { name: 'b', bytes: 1.3e9 }]
    expect(missingBytes(modelsMissing)).toBe(20.8e9)
    expect(downloadNote(engine({ models: 'partial', modelsMissing }), 'upscale')).toContain('20.8 GB')
    expect(downloadNote(engine({ models: 'partial', modelsMissing: [{ name: 'a', bytes: null }] }), 'upscale')).not.toContain('GB')
    expect(downloadNote(engine({ models: 'missing', modelsMissing: [] }), 'upscale')).toContain('about 43 GB')
    expect(downloadNote(engine(), 'hdr')).toBeNull()
  })
  it('names the model that only HDR needs', () => {
    const hdrMissing = [{ name: 'h', bytes: 1.3e9 }]
    expect(downloadNote(engine({ hdrMissing }), 'hdr')).toBe('The model for HDR is downloaded first: 1.3 GB, only this one time.')
    expect(downloadNote(engine({ hdrMissing }), 'upscale')).toBeNull()
    expect(downloadNote(engine({ hdrMissing, models: 'partial', modelsMissing: [{ name: 'a', bytes: 2e9 }] }), 'hdr')).toContain('3.3 GB')
    expect(downloadNote(engine({ hdrMissing: null }), 'hdr')).toBeNull()
    expect(downloadNote(engine({ models: 'missing' }), 'taomate')).toBeNull()
    const own = { engine: engine({ taomateFits: false, taomateMissing: null }), source: source(), job: null }
    expect(startCheck(own, project({ mode: 'taomate' }))).toMatchObject({ ok: false, fix: 'engine', reason: expect.stringContaining('no TaoMate that fits') })
    expect(startCheck(own, project())).toEqual({ ok: true })
    expect(downloadNote(engine({ taomateMissing: [{ name: 't', bytes: 41.7e9 }] }), 'taomate')).toBe('The models for TaoMate are downloaded first: 41.7 GB, only this one time.')
    expect(downloadNote(engine({ taomateMissing: null }), 'taomate')).toContain('about 42 GB, unless')
  })
})

describe('Real skin', () => {
  const on = { ...NO_SKIN, on: true }
  const zero = { ...on, sharp: 0, strength: 0 }
  it('is named in what Start does', () => {
    expect(summary(info(), project({ skin: on }))).toBe('3 shots, no boxes, Real skin, 1920 x 1088')
    expect(summary(info(), project({ mode: 'skin' }))).toBe('3 shots, 1280 x 720')
    expect(withSkin(project({ mode: 'hdr', skin: on }))).toBe(false)
    expect(withSkin(project({ skin: zero }))).toBe(false)
  })
  it('needs no download, and something to do', () => {
    const own = { engine: engine({ models: 'missing', taomateFits: false }), source: source(), job: null }
    expect(downloadNote(own.engine, 'skin')).toBeNull()
    expect(startCheck(own, project({ mode: 'skin' }))).toEqual({ ok: true })
    expect(startCheck(own, project({ mode: 'skin', skin: zero }))).toMatchObject({ ok: false, reason: expect.stringContaining('Every slider') })
    expect(startCheck(own, project({ skin: zero }))).toEqual({ ok: true })
    const hdr = { ...own, source: source({ info: info({ hdr: true }) }) }
    expect(startCheck(hdr, project({ mode: 'skin' }))).toMatchObject({ ok: false, reason: expect.stringContaining('switch Real skin on there') })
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
