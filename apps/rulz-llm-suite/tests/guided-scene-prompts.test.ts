// S3 engine phase 2: the scene prompts, schemas and parsers (src/shared/guidedScenePrompts.ts, design 11.4).
import { describe, expect, it } from 'vitest'
import type { GuidedRound } from '../src/shared/guidedScene'
import {
  answeredQuestions,
  answerText,
  changeTask,
  extractJson,
  keptNewEntities,
  knownNames,
  newEntitiesTask,
  parseChange,
  parseNewEntities,
  parsePlan,
  parseQa,
  planAsText,
  planChangeTask,
  planFromRoundsTask,
  PLAN_SCHEMA,
  QA_SCHEMA,
  qaMoreTask,
  qaTask
} from '../src/shared/guidedScenePrompts'

const round = (over: Partial<GuidedRound> = {}): GuidedRound =>
  ({
    id: 'r-aaaaaaaaaa',
    at: '2026-12-10T00:00:00.000Z',
    jobId: 'j',
    modelId: 'm1',
    recap: 'Mara rows out.',
    questions: [
      { question: 'Who waits at the light?', suggestions: ['Oskar', 'Nobody'] },
      { question: 'How does it end?', suggestions: ['A storm', 'Calm'] }
    ],
    answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }],
    extra: 'Keep it short.',
    submittedAt: '2026-12-10T00:01:00.000Z',
    submittedFor: 'plan',
    basis: [],
    warnings: [],
    ...over
  }) as GuidedRound

const plan = {
  beats: ['Mara rows out', 'She finds the light dark', 'Oskar waits'],
  pov: 'Mara',
  present: ['Mara', 'Oskar'],
  where: 'The lighthouse',
  mood: 'tense',
  mustInclude: ['the red lamp'],
  avoid: ['ending early'],
  targetWords: 1500,
  ending: 'The lamp comes on.'
}

describe('JSON replies', () => {
  it('reads JSON from a fenced or wrapped reply and refuses non-JSON', () => {
    expect(extractJson('```json\n{"a": 1}\n```')).toEqual({ ok: true, value: { a: 1 } })
    expect(extractJson('Here it is: {"a": 2} done')).toMatchObject({ ok: true, value: { a: 2 } })
    expect(extractJson('no json here').ok).toBe(false)
  })
})

describe('Questions (11.4)', () => {
  it('asks for at most the given number of questions and its schema says so', () => {
    expect(qaTask(5)).toContain('up to 5 questions')
    expect((QA_SCHEMA(5) as { properties: { questions: { maxItems: number } } }).properties.questions.maxItems).toBe(5)
  })
  it('parses a reply and refuses one with too many questions, an empty recap or one suggestion', () => {
    const ok = parseQa(JSON.stringify({ recap: 'R', questions: [{ question: 'Q?', suggestions: ['a', 'b'] }] }))
    expect(ok).toEqual({ ok: true, value: { recap: 'R', questions: [{ question: 'Q?', suggestions: ['a', 'b'] }] } })
    const six = Array.from({ length: 6 }, (_, i) => ({ question: `Q${i}`, suggestions: ['a', 'b'] }))
    expect(parseQa(JSON.stringify({ recap: 'R', questions: six })).ok).toBe(false)
    expect(parseQa(JSON.stringify({ recap: '', questions: [] })).ok).toBe(false)
    expect(parseQa(JSON.stringify({ recap: 'R', questions: [{ question: 'Q', suggestions: ['a'] }] })).ok).toBe(false)
  })
  it('Ask me more lists the questions already asked with their answers', () => {
    const t = qaMoreTask([round()])
    expect(t).toContain('Questions already asked')
    expect(t).toContain('Who waits at the light?')
    expect(t).toContain('Oskar')
    expect(t).toContain('(left to you)')
  })
  it('answers read as typed text, (left to you) or (no answer)', () => {
    expect(answerText({ kind: 'text', text: ' x ' })).toBe('x')
    expect(answerText({ kind: 'youDecide' })).toBe('(left to you)')
    expect(answerText({ kind: 'blank' })).toBe('(no answer)')
    expect(answerText(undefined)).toBe('(no answer)')
    const a = answeredQuestions([round(), round({ id: 'r-bbbbbbbbbb', answers: null, extra: '' })])
    expect(a.answers).toHaveLength(2)
    expect(a.extras).toEqual(['Keep it short.'])
  })
})

describe('The scene plan (11.4)', () => {
  it('plans from the answers, says so when no questions were asked, and keeps Anything else', () => {
    const t = planFromRoundsTask([round()])
    expect(t).toContain('Answer: Oskar')
    expect(t).toContain('Anything else: Keep it short.')
    expect(planFromRoundsTask([])).toContain('No questions were asked')
  })
  it('Change something gives the current plan and the note', () => {
    const text = planAsText({ ...plan, pov: 'e-mara', present: ['e-mara'], missingPov: null, missingPresent: ['Oskar'] }, (id) => (id === 'e-mara' ? 'Mara' : id))
    expect(text).toContain('POV: Mara')
    expect(text).toContain('Present: Mara; Oskar')
    const t = planChangeTask(text, ' make it night ')
    expect(t).toContain('The current plan:')
    expect(t).toContain('Change only what this note asks: make it night')
  })
  it('parses a plan and refuses beats out of 3..7 and a length out of range', () => {
    expect(parsePlan(JSON.stringify(plan))).toEqual({ ok: true, value: plan })
    expect(parsePlan(JSON.stringify({ ...plan, beats: ['a', 'b'] })).ok).toBe(false)
    expect(parsePlan(JSON.stringify({ ...plan, targetWords: 50 })).ok).toBe(false)
    expect(parsePlan(JSON.stringify({ ...plan, targetWords: 10000 })).ok).toBe(true)
    expect((PLAN_SCHEMA.properties.targetWords as { maximum: number }).maximum).toBe(10000)
  })
})

describe('New entities (11.5)', () => {
  const bible = [{ name: 'Mara', aliases: ['the rower'] }]
  it('names every known name and alias in the task', () => {
    expect(knownNames(bible)).toEqual(['Mara', 'the rower'])
    expect(newEntitiesTask(knownNames(bible))).toContain('Mara; the rower')
  })
  it('parses, then drops names in the bible (named for the note), repeats and empty descriptions', () => {
    const p = parseNewEntities(
      JSON.stringify({
        newEntities: [
          { name: 'Oskar', kind: 'character', aliases: [], description: 'The ferryman.' },
          { name: 'Mara', kind: 'character', aliases: [], description: 'Known.' },
          { name: 'Ghost', kind: 'character', aliases: ['the rower'], description: 'An alias of Mara.' },
          { name: 'oskar', kind: 'character', aliases: [], description: 'Again.' },
          { name: 'Fog', kind: 'item', aliases: [], description: '' },
          { name: 'Lighthouse', kind: 'place', aliases: [], description: 'Red lamp.' }
        ]
      })
    )
    expect(p.ok).toBe(true)
    const r = keptNewEntities(p.ok ? p.value : [], bible)
    expect(r.kept.map((e) => e.name)).toEqual(['Oskar', 'Lighthouse'])
    expect(r.inBible).toEqual(['Mara', 'Ghost'])
    expect(parseNewEntities(JSON.stringify({ newEntities: [{ name: 'X', kind: 'animal', aliases: [], description: 'd' }] })).ok).toBe(false)
  })
})

describe('Tracked changes (11.4)', () => {
  it('numbers the paragraphs and refuses a paragraph out of range or twice', () => {
    expect(changeTask(['One.', 'Two.'], 'shorter')).toContain('[2] Two.')
    expect(parseChange(JSON.stringify({ changes: [{ paragraph: 2, newText: 'Deux.' }] }), 2)).toEqual({ ok: true, value: { changes: [{ paragraph: 2, newText: 'Deux.' }] } })
    expect(parseChange(JSON.stringify({ changes: [{ paragraph: 3, newText: 'x' }] }), 2).ok).toBe(false)
    expect(parseChange(JSON.stringify({ changes: [{ paragraph: 1, newText: 'x' }, { paragraph: 1, newText: 'y' }] }), 2).ok).toBe(false)
  })
})
