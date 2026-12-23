// The workflow the set-up screen builds is one the launcher accepts, with settings its jobs accept.
import { describe, expect, it } from 'vitest'
import { requestOk } from '../src/shared/flow/contract'
import { readWorkflow, type JobStep } from '../src/shared/flow/run'
import { answersFromWorkflow, buildWorkflow, defaultAnswers, fieldProblems, nameProblem, parseStrengths, type Answers } from '../src/renderer/src/flow/workflow'

const GPU = 'GPU-11111111-2222-3333-4444-555555555555'
const saved = (name: string): { name: string; value: unknown } => ({ name, value: { name } })

function answers(over: Partial<Answers> = {}): Answers {
  return {
    ...defaultAnswers(), name: 'mira_v1', trigger: 'mira_v1', website: 'https://example.com/gallery', gpu: GPU,
    prompt: saved('Character, short'), config: saved('Character'), prompts: saved('Set'), ...over
  }
}

/** A job's settings as the launcher's own contract reads them (the check form of a request). */
function accepted(w: ReturnType<typeof buildWorkflow>, step: JobStep): boolean {
  const input = step.input === null ? null : 'later'
  return requestOk('check', { contract: 1, kind: step.kind, workflow: w.name, input, where: step.where, settings: step.settings })
}

describe('buildWorkflow', () => {
  it('with both looks: eight steps in order', () => {
    const w = buildWorkflow(answers())
    expect(w.steps.map((s) => s.id)).toEqual(['collect', 'look-pictures', 'prepare', 'caption', 'look-captions', 'check', 'train', 'test'])
    expect(readWorkflow(JSON.parse(JSON.stringify(w)))).not.toBeNull()
  })
  it('with no looks: six steps', () => {
    const w = buildWorkflow(answers({ lookAfterCollect: false, lookAfterCaption: false }))
    expect(w.steps.map((s) => s.id)).toEqual(['collect', 'prepare', 'caption', 'check', 'train', 'test'])
    expect(readWorkflow(JSON.parse(JSON.stringify(w)))).not.toBeNull()
  })
  it('only one look', () => {
    expect(buildWorkflow(answers({ lookAfterCaption: false })).steps.map((s) => s.id)).toContain('look-pictures')
    expect(buildWorkflow(answers({ lookAfterCaption: false })).steps.map((s) => s.id)).not.toContain('look-captions')
    expect(buildWorkflow(answers({ lookAfterCollect: false })).steps.map((s) => s.id)).not.toContain('look-pictures')
  })
  it('a website source and a folder source', () => {
    const a = buildWorkflow(answers()).steps[0] as JobStep
    expect(a.settings.source).toEqual({ website: 'https://example.com/gallery' })
    const b = buildWorkflow(answers({ source: 'folder', folder: { token: 'tok1', label: 'Pictures' } })).steps[0] as JobStep
    expect(b.settings.source).toEqual({ folder: { folderToken: 'tok1' } })
  })
  it('puts the card on every job but the check', () => {
    const jobs = buildWorkflow(answers()).steps.filter((s): s is JobStep => s.type === 'job')
    for (const j of jobs) expect(j.where).toEqual({ place: 'this-pc', gpu: j.kind === 'dataset-check' ? null : GPU })
  })
  it('the settings of each kind are the ones the contract names', () => {
    const w = buildWorkflow(answers({ references: [{ token: 't', label: 'x' }] }))
    const byId = (id: string): JobStep => w.steps.find((s) => s.id === id) as JobStep
    expect(Object.keys(byId('prepare').settings).sort()).toEqual(['cleanUp', 'cropAround', 'notFound'])
    expect(Object.keys(byId('caption').settings).sort()).toEqual(['prompt', 'trigger'])
    expect(Object.keys(byId('check').settings).sort()).toEqual(['flaggedPercent', 'fewest', 'trigger'].sort())
    expect(Object.keys(byId('train').settings).sort()).toEqual(['config', 'name', 'trigger'])
    expect(Object.keys(byId('test').settings).sort()).toEqual(['prompts', 'references', 'strengths', 'trigger'])
    expect(byId('test').settings.strengths).toEqual([0.6, 0.8, 1])
    expect(byId('test').settings.references).toEqual([{ folderToken: 't' }])
  })
  it('the launcher contract takes the settings of the jobs', () => {
    const w = buildWorkflow(answers())
    for (const id of ['prepare', 'caption', 'check', 'train', 'test']) expect(accepted(w, w.steps.find((s) => s.id === id) as JobStep)).toBe(true)
  })
  it('refuses a bad name', () => {
    for (const name of ['', '-a', 'a b', 'a/b', '.x', 'x'.repeat(65)]) {
      expect(nameProblem(name)).not.toBeNull()
      expect(readWorkflow(JSON.parse(JSON.stringify(buildWorkflow(answers({ name }))))), name).toBeNull()
    }
    for (const name of ['a', 'mira_v1', 'A-1', 'x'.repeat(64)]) expect(nameProblem(name)).toBeNull()
  })
})

describe('the answers', () => {
  it('a built workflow gives its answers back', () => {
    const a = answers({ most: '120', strengths: '0.5, 1', lookAfterCaption: false })
    const b = answersFromWorkflow(buildWorkflow(a))
    expect(b.name).toBe('mira_v1')
    expect(b.trigger).toBe('mira_v1')
    expect(b.most).toBe('120')
    expect(b.lookAfterCaption).toBe(false)
    expect(b.lookAfterCollect).toBe(true)
    expect(parseStrengths(b.strengths)).toEqual([0.5, 1])
  })
  it('strengths: numbers above 0 and up to 2', () => {
    expect(parseStrengths('0.6, 0.8 1.0')).toEqual([0.6, 0.8, 1])
    for (const bad of ['', '0', '2.5', 'a', '1,,x', '-1']) expect(parseStrengths(bad), bad).toBeNull()
  })
  it('says what is wrong with an empty set-up, field by field', () => {
    const p = fieldProblems(defaultAnswers())
    expect(Object.keys(p).length).toBeGreaterThan(0)
    expect(Object.keys(fieldProblems(answers()))).toEqual([])
  })
})
