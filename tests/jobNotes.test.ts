import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { JOB_APPS, parseJobNote, type JobNote } from '../src/shared/jobNews'
import { jobKey, postJobNote } from '../apps/rulz-studio/src/main/rulzEvents'

// The job note contract (docs/job-notes-contract.md): the launcher's parser against the shared fixture, the writers'
// copies against each other, and a real writer's output read back by the parser. Nothing here touches the real folder:
// the writer is always given a folder of its own.

interface Case {
  why: string
  file: string
  body: string
  expect: JobNote | null
}

const ROOT = resolve(__dirname, '..')
const fixture = JSON.parse(await readFile(join(__dirname, 'fixtures', 'job-notes.json'), 'utf8')) as Case[]

describe('parseJobNote against the shared fixture', () => {
  for (const c of fixture) {
    it(c.why, () => {
      expect(parseJobNote(c.file, c.body)).toEqual(c.expect)
    })
  }
})

describe('the writers', () => {
  const normalized = async (rel: string): Promise<string> => (await readFile(join(ROOT, rel), 'utf8')).replace(/\r\n/g, '\n')

  it('has the same Python module in all four apps', async () => {
    const files = [
      'apps/RulzTrainer/rulz_events.py',
      'apps/rulz-music-trainer/rulz_events.py',
      'apps/rulz-llm-trainer/rulz_events.py',
      'apps/Rulz-Training-Captioner/rulz_events.py'
    ]
    const [first, ...rest] = await Promise.all(files.map(normalized))
    expect(first.length).toBeGreaterThan(500)
    for (const other of rest) expect(other).toBe(first)
  })

  it('has the same TypeScript module in all three apps', async () => {
    const files = [
      'apps/rulz-studio/src/main/rulzEvents.ts',
      'apps/rulz-model-merger/src/main/rulzEvents.ts',
      'apps/rulz-video-upscaler/src/main/rulzEvents.ts'
    ]
    const [first, ...rest] = await Promise.all(files.map(normalized))
    expect(first.length).toBeGreaterThan(500)
    for (const other of rest) expect(other).toBe(first)
  })

  it('knows the seven writing apps by their catalog ids', () => {
    expect([...JOB_APPS].sort()).toEqual([
      'llm-trainer', 'model-merger', 'music-trainer', 'rulz-studio', 'rulz-trainer', 'rulz-video-upscaler', 'training-captioner'
    ])
  })
})

describe("the TypeScript writer's output", () => {
  let folder: string
  beforeEach(async () => {
    folder = await mkdtemp(join(tmpdir(), 'rulz-notes-'))
  })
  afterEach(async () => {
    await rm(folder, { recursive: true, force: true })
  })

  const readBack = async (): Promise<Array<{ name: string; note: JobNote | null }>> => {
    const names = await readdir(folder)
    return Promise.all(names.map(async (name) => ({ name, note: parseJobNote(name, await readFile(join(folder, name), 'utf8')) })))
  }

  it('is read back by the parser, field for field', async () => {
    const at = Date.now() - 5000
    const key = jobKey('run', 42)
    expect(postJobNote({ app: 'rulz-studio', result: 'failed', title: 'a render', key, where: 'vast', at, seconds: 5400, done: 12, failed: 1 }, folder)).toBe(true)
    const got = await readBack()
    expect(got).toHaveLength(1)
    expect(got[0].name).toMatch(/^\d{13}-rulz-studio-[0-9a-f]{8}\.json$/)
    expect(got[0].note).toEqual({ app: 'rulz-studio', key, result: 'failed', title: 'a render', where: 'vast', at, seconds: 5400, done: 12, failed: 1 })
  })

  it('writes the smallest note and a note with a path as its title', async () => {
    const key = jobKey('x')
    expect(postJobNote({ app: 'model-merger', result: 'done', title: 'C:\\models\\merged\\my-merge', key }, folder)).toBe(true)
    const [one] = await readBack()
    expect(one.note).toMatchObject({ app: 'model-merger', key, result: 'done', title: 'my-merge', where: 'pc', seconds: null, done: null, failed: null })
  })

  it('writes nothing for a job under a minute, and nothing without a folder', async () => {
    expect(postJobNote({ app: 'rulz-studio', result: 'done', title: 't', key: jobKey('s'), seconds: 59 }, folder)).toBe(false)
    expect(postJobNote({ app: 'rulz-studio', result: 'done', title: 't', key: jobKey('s') }, null)).toBe(false)
    expect(await readdir(folder)).toEqual([])
  })
})
