import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { finalNoter, jobNoteFor, type FinalEntry } from '../src/main/finalNote'
import { eventsDir, postJobNote, type JobNote } from '../src/main/rulzEvents'

const T0 = 1_765_780_000_000
const job = (over: Record<string, unknown> = {}) => ({ id: 'j1', status: 'done', createdAt: T0, finishedAt: T0 + 90_000, error: null, ...over })

const merge = (over = {}): FinalEntry => ({ kind: 'merge', job: { ...job(), recipe: { outputName: 'my-merge' }, ...over } } as unknown as FinalEntry)
const lora = (over = {}): FinalEntry => ({ kind: 'loraMerge', job: { ...job(), recipe: { outputName: 'merged-lora' }, ...over } } as unknown as FinalEntry)
const extract = (over = {}): FinalEntry => ({ kind: 'extract', job: { ...job(), recipe: { outputName: 'extracted-lora' }, ...over } } as unknown as FinalEntry)
const combine = (over = {}): FinalEntry => ({ kind: 'combine', job: { ...job(), recipe: { outputName: 'combined-model' }, ...over } } as unknown as FinalEntry)
const quant = (over = {}): FinalEntry => ({ kind: 'quantize', job: { ...job(), recipe: { outputName: 'flux-int8' }, ...over } } as unknown as FinalEntry)
const measure = (target: string | undefined, over = {}): FinalEntry =>
  ({ kind: 'quantMeasure', job: { ...job(), request: { source: 'flux/model.safetensors', prompts: ['a secret prompt'], target }, ...over } } as unknown as FinalEntry)
const verify = (over = {}): FinalEntry =>
  ({ kind: 'quantVerify', job: { ...job(), request: { target: 'quantized/flux-int8.safetensors', prompts: ['p'] }, ...over } } as unknown as FinalEntry)

describe('jobNoteFor', () => {
  it('done is done, error is failed, cancelled and running write nothing', () => {
    expect(jobNoteFor(merge())?.result).toBe('done')
    expect(jobNoteFor(merge({ status: 'error', error: 'C:\\secret\\path failed' }))?.result).toBe('failed')
    expect(jobNoteFor(merge({ status: 'cancelled' }))).toBeNull()
    expect(jobNoteFor(merge({ status: 'running' }))).toBeNull()
    expect(jobNoteFor(merge({ status: 'verifying' }))).toBeNull()
    expect(jobNoteFor(lora({ status: 'saving' }))).toBeNull()
    expect(jobNoteFor(combine({ status: 'checking' }))).toBeNull()
  })

  it('titles with the output or recipe name, never a prompt or an error', () => {
    expect(jobNoteFor(merge())?.title).toBe('my-merge')
    expect(jobNoteFor(lora())?.title).toBe('merged-lora')
    expect(jobNoteFor(extract())?.title).toBe('extracted-lora')
    expect(jobNoteFor(combine())?.title).toBe('combined-model')
    expect(jobNoteFor(quant())?.title).toBe('flux-int8')
    expect(jobNoteFor(measure('local'))?.title).toBe('flux/model.safetensors')
    expect(jobNoteFor(verify())?.title).toBe('quantized/flux-int8.safetensors')
    const text = JSON.stringify(jobNoteFor(measure('vast', { status: 'error', error: 'boom at C:\\x' })))
    expect(text).not.toContain('secret prompt')
    expect(text).not.toContain('boom')
    expect(text).not.toContain('C:')
  })

  it('says vast only for a measuring run on a rental', () => {
    expect(jobNoteFor(measure('vast'))?.where).toBe('vast')
    expect(jobNoteFor(measure('local'))?.where).toBe('pc')
    expect(jobNoteFor(measure(undefined))?.where).toBe('pc')
    expect(jobNoteFor(merge())?.where).toBe('pc')
    expect(jobNoteFor(extract())?.where).toBe('pc')
    expect(jobNoteFor(combine())?.where).toBe('pc')
    expect(jobNoteFor(quant())?.where).toBe('pc')
  })

  it('takes seconds from createdAt to finishedAt and the end time from finishedAt', () => {
    const n = jobNoteFor(merge()) as JobNote
    expect(n.seconds).toBe(90)
    expect(n.at).toBe(T0 + 90_000)
    expect(jobNoteFor(merge({ finishedAt: null }))).toMatchObject({ seconds: undefined, at: undefined })
    expect(jobNoteFor(merge({ finishedAt: T0 - 5 }))?.seconds).toBeUndefined()
  })

  it('has a key that is the same for the same job and differs by kind and id', () => {
    const k = jobNoteFor(merge())?.key
    expect(k).toMatch(/^[0-9a-f]{32}$/)
    expect(jobNoteFor(merge({ status: 'error' }))?.key).toBe(k)
    expect(jobNoteFor(merge({ id: 'j2' }))?.key).not.toBe(k)
    expect(jobNoteFor(lora())?.key).not.toBe(k)
  })
})

const cell = (status: string) => ({ col: 0, row: 0, status })
const grid = (over: Record<string, unknown> = {}, request: Record<string, unknown> = {}): FinalEntry =>
  ({
    kind: 'grid',
    job: {
      ...job(),
      templateName: 'secret-workflow.json',
      request: { axis: { kind: 'ratio' }, recipe: { a: 'flux\\sub/base.v2.safetensors' }, prompts: ['a secret prompt'], templatePath: 'C:\\secret\\w.json', ...request },
      cells: [cell('done'), cell('done'), cell('error'), cell('cancelled')],
      ...over
    }
  } as unknown as FinalEntry)

describe('sweeps', () => {
  it('done is done, error is failed, cancelled and running write nothing', () => {
    expect(jobNoteFor(grid())).toMatchObject({ result: 'done', done: 2, failed: 1, seconds: 90, at: T0 + 90_000, where: 'pc' })
    expect(jobNoteFor(grid({ status: 'error', error: 'Every cell failed.' }))?.result).toBe('failed')
    expect(jobNoteFor(grid({ status: 'cancelled' }))).toBeNull()
    expect(jobNoteFor(grid({ status: 'running', finishedAt: null }))).toBeNull()
    expect(jobNoteFor(grid({ finishedAt: null }))).toBeNull()
  })

  it('titles with the file name of model A, never a prompt, a path or an error', () => {
    expect(jobNoteFor(grid())?.title).toBe('Sweep base.v2')
    expect(jobNoteFor(grid({}, { recipe: { a: 'D:\\models\\dev.sft' } }))?.title).toBe('Sweep dev')
    expect(jobNoteFor(grid({}, { axis: { kind: 'modelFile' } }))?.title).toBe('Sweep of model files')
    expect(JSON.stringify(jobNoteFor(grid({ status: 'error', error: 'boom' })))).not.toMatch(/secret|boom|flux|sub/)
  })

  it('a running sweep does not use up its end, and each end is noted once', () => {
    const notes: JobNote[] = []
    const noter = finalNoter((n) => notes.push(n), () => T0 + 100_000)
    noter(grid({ status: 'running', finishedAt: null }))
    noter(grid({ status: 'running' }))
    noter(grid())
    noter(grid({ favourites: [{ col: 0, row: 0 }] }))
    expect(notes.length).toBe(1)
    // The same sweep finished again later: another end, another key.
    noter(grid({ finishedAt: T0 + 95_000 }))
    expect(notes.length).toBe(2)
    expect(notes[1].key).not.toBe(notes[0].key)
    noter(grid({ id: 'j2', status: 'cancelled' }))
    noter(grid({ id: 'j2', finishedAt: T0 + 99_000 }))
    expect(notes.length).toBe(3)
  })

  it('starring an old sweep writes nothing', () => {
    const notes: JobNote[] = []
    const noter = finalNoter((n) => notes.push(n), () => T0 + 100_000)
    noter(grid({ createdAt: T0 - 3_700_000, finishedAt: T0 - 3_600_000, favourites: [{ col: 0, row: 0 }] }))
    expect(notes).toEqual([])
  })
})

describe('finalNoter', () => {
  const clock = (): number => T0 + 100_000
  const run = (): { notes: JobNote[]; noter: (e: FinalEntry) => void } => {
    const notes: JobNote[] = []
    return { notes, noter: finalNoter((n) => notes.push(n), clock) }
  }

  it('notes only the first final state of each kind and id', () => {
    const { notes, noter } = run()
    noter(merge())
    noter(merge({ output: { movedTo: '/models/x' } })) // Move into models: the same job again
    noter(merge({ status: 'error' }))
    expect(notes.length).toBe(1)
    noter(merge({ id: 'j2' }))
    noter(lora()) // same id, other kind
    expect(notes.length).toBe(3)
  })

  it('a cancelled first state writes nothing and uses up the job', () => {
    const { notes, noter } = run()
    noter(merge({ status: 'cancelled' }))
    noter(merge())
    expect(notes).toEqual([])
  })

  it('writes nothing for an old job edited after a restart', () => {
    const { notes, noter } = run()
    noter(merge({ finishedAt: T0 - 3_600_000, createdAt: T0 - 3_700_000 }))
    expect(notes).toEqual([])
  })

  it('a failing poster does not throw', () => {
    const noter = finalNoter(() => {
      throw new Error('disk')
    }, clock)
    expect(() => noter(merge())).not.toThrow()
  })
})

describe('writing for real', () => {
  const dirs: string[] = []
  afterEach(() => {
    for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  })

  it('tests write nowhere by default', () => {
    expect(process.env.RULZ_EVENTS_DIR).toBe('')
    expect(eventsDir()).toBeNull()
  })

  it('leaves one file in a temp folder, with no error text', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mm-notes-'))
    dirs.push(dir)
    const end = Date.now() - 1000
    const entry = merge({ status: 'error', error: 'C:\\Users\\me\\x broke', createdAt: end - 120_000, finishedAt: end })
    const noter = finalNoter((n) => postJobNote(n, dir))
    noter(entry)
    noter(entry)
    const files = readdirSync(dir)
    expect(files.length).toBe(1)
    const raw = readFileSync(join(dir, files[0]), 'utf8')
    expect(JSON.parse(raw)).toMatchObject({ app: 'model-merger', result: 'failed', title: 'my-merge', where: 'pc', seconds: 120 })
    expect(raw).not.toContain('broke')
  })
})
