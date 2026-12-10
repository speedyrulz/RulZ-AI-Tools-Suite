import { describe, expect, it } from 'vitest'
import type { GuidedAssistKind, GuidedAssistRequest } from '@shared/guided'
import {
  assistSchema,
  buildAssistPrompt,
  emptyFieldsOf,
  packStoryContext,
  parseAssistReply,
  parseDescribeStyleReply,
  parseFillReply,
  parseInterviewReply,
  parseOptionsReply,
  parseSampleReply,
  parseSuggestReply,
  storyContextParts,
  takenNames,
  type ContextPart
} from '@shared/guidedPrompts'
import type { BibleEntry, BibleKind } from '@shared/novel'

function entry(id: string, kind: BibleKind, body: string, aliases: string[] = [], name = id): BibleEntry {
  return { id, name, kind, aliases, triggers: [], priority: 50, always: false, body, problems: [] }
}

function ok(r: ReturnType<typeof parseFillReply>): { result: unknown; warnings: string[] } {
  if (!r.ok) throw new Error(`not ok: ${r.error}`)
  return r
}

function req(over: Partial<GuidedAssistRequest> & { kind: GuidedAssistKind }): GuidedAssistRequest {
  return { folder: 'f', template: 'character', values: {}, ...over }
}

describe('story context parts and the packer', () => {
  const words = (n: number, w = 'word'): string => Array.from({ length: n }, () => w).join(' ')
  const count = (t: string): number => t.split(/\s+/).filter(Boolean).length

  it('builds overview, style, then every other entry with name, kind and first lines', () => {
    const body = Array.from({ length: 20 }, (_, i) => `line ${i + 1}`).join('\n')
    const parts = storyContextParts({
      overview: entry('story-overview', 'lore', '## Premise\nA storm.'),
      style: 'Plain prose.',
      povTense: 'Close third, past',
      entries: [entry('story-overview', 'lore', 'x'), entry('mara', 'character', body, [], 'Mara Venn'), entry('me', 'character', 'self')],
      excludeId: 'me'
    })
    expect(parts.map((p) => p.id)).toEqual(['overview', 'style', 'mara'])
    expect(parts[0]).toMatchObject({ protect: true })
    expect(parts[1].levels[0]).toContain('Close third, past')
    expect(parts[2].protect).toBe(false)
    expect(parts[2].levels[0]).toContain('### Mara Venn (character)')
    expect(parts[2].levels[0]).toContain('line 12')
    expect(parts[2].levels[0]).not.toContain('line 13')
    expect(parts[2].levels[1]).toContain('line 3')
    expect(parts[2].levels[1]).not.toContain('line 4')
    expect(parts[2].levels.at(-1)).toBe('### Mara Venn (character)')
  })

  it('skips an empty overview and style', () => {
    const parts = storyContextParts({ overview: null, style: ' ', entries: [entry('a', 'place', '')] })
    expect(parts.map((p) => p.id)).toEqual(['a'])
    expect(parts[0].levels).toEqual(['### a (place)'])
  })

  it('keeps everything when it fits', async () => {
    const parts: ContextPart[] = [
      { id: 'overview', levels: ['## Overview ' + words(10)], protect: true },
      { id: 'a', levels: [words(10), words(3)], protect: false }
    ]
    const r = await packStoryContext(parts, count, 100)
    expect(r.shortened).toEqual([])
    expect(r.dropped).toEqual([])
    expect(r.fits).toBe(true)
    expect(r.text).toBe(parts[0].levels[0] + '\n\n' + parts[1].levels[0])
  })

  it('shortens the largest entry first, then the next, in file order', async () => {
    const parts: ContextPart[] = [
      { id: 'overview', levels: [words(20)], protect: true },
      { id: 'small', levels: [words(10, 's'), words(2, 's')], protect: false },
      { id: 'big', levels: [words(40, 'b'), words(15, 'b'), words(1, 'b')], protect: false }
    ]
    const r = await packStoryContext(parts, count, 50)
    // 70 tokens -> big to 15 (45) fits.
    expect(r.shortened).toEqual(['big'])
    expect(r.tokens).toBe(45)
    expect(r.text.split('\n\n')).toEqual([words(20), words(10, 's'), words(15, 'b')])
    const tighter = await packStoryContext(parts, count, 34)
    // 45 -> big is 15 and small 10: largest is big, to 1 (31).
    expect(tighter.shortened.sort()).toEqual(['big'])
    expect(tighter.tokens).toBe(31)
    const tightest = await packStoryContext(parts, count, 25)
    // 31 -> small is 10, big is 1: small to 2 (23).
    expect(tightest.shortened.sort()).toEqual(['big', 'small'])
    expect(tightest.tokens).toBe(23)
    expect(tightest.dropped).toEqual([])
  })

  it('drops the largest entry that is not protected when shortening is not enough, never the overview or style', async () => {
    const parts: ContextPart[] = [
      { id: 'overview', levels: [words(30)], protect: true },
      { id: 'style', levels: [words(20)], protect: true },
      { id: 'a', levels: [words(10)], protect: false },
      { id: 'b', levels: [words(5)], protect: false }
    ]
    const r = await packStoryContext(parts, count, 55)
    expect(r.dropped).toEqual(['a'])
    expect(r.tokens).toBe(55)
    expect(r.fits).toBe(true)
    const over = await packStoryContext(parts, count, 10)
    expect(over.dropped).toEqual(['a', 'b'])
    expect(over.fits).toBe(false)
    expect(over.text).toBe(words(30) + '\n\n' + words(20))
  })

  it('accepts an async counter and counts each text once', async () => {
    const seen: string[] = []
    const parts: ContextPart[] = [
      { id: 'a', levels: ['one two three four', 'one'], protect: false },
      { id: 'b', levels: ['x y', 'x'], protect: false }
    ]
    const r = await packStoryContext(
      parts,
      async (t) => {
        seen.push(t)
        await Promise.resolve()
        return count(t)
      },
      5
    )
    expect(r.tokens).toBe(3)
    expect(new Set(seen).size).toBe(seen.length)
  })

  it('handles no parts', async () => {
    expect(await packStoryContext([], count, 10)).toEqual({ text: '', tokens: 0, shortened: [], dropped: [], fits: true })
  })
})

describe('prompts', () => {
  const values = { summary: 'A smuggler.', role: '', look: 'Tall.' }

  it('fill lists only the empty fields and names the filled ones as off limits', () => {
    const p = buildAssistPrompt({ req: req({ kind: 'fill', values, name: 'Joss' }), context: '## Story overview\nA storm.' })
    expect(p.user).toContain('A storm.')
    expect(p.user).toContain('"Joss"')
    expect(p.user).toContain('Look: Tall.')
    expect(p.user).toContain('Role: (empty)')
    const listed = p.user.slice(p.user.indexOf('Fill in these empty fields'))
    expect(listed).toContain('- role (Role')
    expect(listed).not.toContain('- look (')
    expect(listed).not.toContain('- summary (')
    expect(p.maxTokens).toBe(1024)
    const schema = p.schema as { properties: { values: { required: string[]; properties: Record<string, unknown> } } }
    expect(schema.properties.values.required).toContain('role')
    expect(schema.properties.values.required).not.toContain('look')
    expect(Object.keys(schema.properties.values.properties)).toEqual(schema.properties.values.required)
  })

  it('counts a field saved in `before` as filled', () => {
    const fields = emptyFieldsOf({ template: 'character', values: { role: '' }, before: { role: 'Keeper' } }).map((f) => f.id)
    expect(fields).not.toContain('role')
    expect(fields).toContain('look')
  })

  it('shows the extra sections of the file to the model', () => {
    const p = buildAssistPrompt({
      req: req({ kind: 'fill', values, extra: [{ heading: 'Secrets', text: 'She sank the ship.' }] }),
      context: ''
    })
    expect(p.user).toContain('### Secrets')
    expect(p.user).toContain('She sank the ship.')
    expect(p.user).toContain('Story notes: none yet.')
  })

  it('options asks for three options for the one field and fails on an unknown field', () => {
    const p = buildAssistPrompt({ req: req({ kind: 'options', fieldId: 'voice', values }), context: 'ctx' })
    expect(p.user).toContain('3 different options for the field "Voice"')
    expect((p.schema as { properties: { options: { minItems: number; maxItems: number } } }).properties.options).toMatchObject({ minItems: 3, maxItems: 3 })
    expect(() => buildAssistPrompt({ req: req({ kind: 'options', fieldId: 'nope', values }), context: '' })).toThrow()
  })

  it('interview asks for 3 to 5 questions and uses a 1,024 budget; interviewFill carries the answers and 2,048', () => {
    const i = buildAssistPrompt({ req: req({ kind: 'interview', values }), context: '' })
    expect(i.user).toContain('3 to 5 short questions')
    expect(i.maxTokens).toBe(1024)
    expect(JSON.stringify(i.schema)).toContain('"maxItems":5')
    const f = buildAssistPrompt({
      req: req({ kind: 'interviewFill', values, questions: ['Who does she fear?', 'Where was she born?'], answers: ['The harbour master', ''] }),
      context: ''
    })
    expect(f.user).toContain('Question: Who does she fear?\nAnswer: The harbour master')
    expect(f.user).toContain('Answer: (no answer)')
    expect(f.maxTokens).toBe(2048)
    expect(JSON.stringify(f.schema)).toContain('"role"')
  })

  it('suggest names the kind of card and lists the names already taken', () => {
    const p = buildAssistPrompt({ req: req({ kind: 'suggest', template: 'place', values: {} }), context: 'ctx', taken: ['Harbour', 'Mara'] })
    expect(p.user).toContain('up to 6 places')
    expect(p.user).toContain('do not suggest them: Harbour, Mara.')
    expect(JSON.stringify(p.schema)).toContain('"maxItems":6')
    expect(buildAssistPrompt({ req: req({ kind: 'suggest', template: 'character', values: {} }), context: '' }).user).not.toContain('already in the story')
  })

  it('sample is prose without a schema; describeStyle caps the pasted text at 3,000 words and gets 2,048', () => {
    const s = buildAssistPrompt({ req: req({ kind: 'sample', template: 'style', values: { prose: 'Plain.' } }), context: 'ctx' })
    expect(s.schema).toBeNull()
    expect(s.system).toContain('Write only the story text')
    expect(s.user).toContain('about 150 words')
    const long = Array.from({ length: 4000 }, (_, i) => `w${i}`).join(' ')
    const d = buildAssistPrompt({ req: req({ kind: 'describeStyle', template: 'style', values: {}, pasted: long }), context: '' })
    expect(d.user).toContain('w2999')
    expect(d.user).not.toContain('w3000')
    expect(d.maxTokens).toBe(2048)
    expect(JSON.stringify(d.schema)).toContain('"avoid"')
  })

  it('asks for JSON only and never asks the model to think', () => {
    const kinds: GuidedAssistKind[] = ['fill', 'options', 'interview', 'interviewFill', 'suggest', 'sample', 'describeStyle']
    for (const kind of kinds) {
      const p = buildAssistPrompt({ req: req({ kind, fieldId: 'role', values, questions: ['q'], answers: ['a'], pasted: 'text' }), context: 'ctx', taken: [] })
      expect(`${p.system}\n${p.user}`).not.toMatch(/think|step by step|reason/i)
      if (kind !== 'sample') expect(p.system).toMatch(/only with JSON/)
      expect(assistSchema(kind, 'character') === null).toBe(kind === 'sample')
    }
  })
})

describe('parseFillReply', () => {
  const ctx = { template: 'character' as const, current: { look: 'Tall.', role: '' } }

  it('keeps values for empty fields and drops filled and unknown fields', () => {
    const r = ok(parseFillReply('{"values":{"role":"Keeper","look":"Short.","nonsense":"x","voice":"Low."}}', ctx))
    expect(r.result).toEqual({ values: { role: 'Keeper', voice: 'Low.' } })
    expect(r.warnings.join(' ')).toContain('Look already has text')
    expect(r.warnings.join(' ')).toContain('nonsense')
  })

  it('also drops a field that has text in `before`', () => {
    const r = ok(parseFillReply('{"values":{"arc":"Leaves."}}', { template: 'character', current: { arc: '' }, before: { arc: 'Stays.' } }))
    expect(r.result).toEqual({ values: {} })
  })

  it('accepts a reply in a json fence and text around the JSON', () => {
    expect(ok(parseFillReply('```json\n{"values":{"role":"Keeper"}}\n```', ctx)).result).toEqual({ values: { role: 'Keeper' } })
    expect(ok(parseFillReply('Here you go: {"values":{"role":"Keeper"}} Done.', ctx)).result).toEqual({ values: { role: 'Keeper' } })
  })

  it('drops empty and non-string values, makes line fields one line and demotes ## lines', () => {
    const r = ok(parseFillReply('{"values":{"role":"Keeper\\nof the rock","personality":"  ","arc":5,"background":"Born here.\\n## Secrets\\nmore"}}', ctx))
    expect(r.result).toEqual({ values: { role: 'Keeper of the rock', background: 'Born here.\n### Secrets\nmore' } })
  })

  it('rejects text that is not JSON and a wrong shape', () => {
    const bad = parseFillReply('Sure! Here are some ideas.', ctx)
    expect(bad).toEqual({ ok: false, error: 'The reply is not valid JSON.', raw: 'Sure! Here are some ideas.' })
    const shape = parseFillReply('{"role":"Keeper"}', ctx)
    expect(shape.ok).toBe(false)
    expect(parseFillReply('{"values":[1]}', ctx).ok).toBe(false)
    expect(parseFillReply('', ctx).ok).toBe(false)
  })

  it('works for interviewFill through parseAssistReply', () => {
    const r = parseAssistReply('interviewFill', '{"values":{"role":"Keeper"}}', ctx)
    expect(r.ok && r.result).toEqual({ values: { role: 'Keeper' } })
  })
})

describe('parseOptionsReply', () => {
  const ctx = { template: 'character' as const, fieldId: 'role' }

  it('takes exactly three distinct non-empty options', () => {
    const r = ok(parseOptionsReply('{"options":["Keeper"," Rival ","Mentor"]}', ctx))
    expect(r.result).toEqual({ options: ['Keeper', 'Rival', 'Mentor'] })
  })

  it('rejects two, four, empty and duplicate options and a wrong shape', () => {
    expect(parseOptionsReply('{"options":["a","b"]}', ctx)).toMatchObject({ ok: false, error: 'The reply has 2 options instead of 3.' })
    expect(parseOptionsReply('{"options":["a","b","c","d"]}', ctx).ok).toBe(false)
    expect(parseOptionsReply('{"options":["a","","c"]}', ctx)).toMatchObject({ ok: false, error: 'An option is empty.' })
    expect(parseOptionsReply('{"options":["a",3,"c"]}', ctx).ok).toBe(false)
    expect(parseOptionsReply('{"options":["Keeper","keeper ","c"]}', ctx)).toMatchObject({ ok: false })
    expect(parseOptionsReply('{"options":"a"}', ctx).ok).toBe(false)
    expect(parseOptionsReply('nope', ctx).ok).toBe(false)
  })

  it('makes options for a line field one line', () => {
    const r = ok(parseOptionsReply('{"options":["a\\nb","c","d"]}', ctx))
    expect(r.result).toEqual({ options: ['a b', 'c', 'd'] })
  })

  it('accepts a fence', () => {
    expect(parseAssistReply('options', '```\n{"options":["a","b","c"]}\n```', ctx).ok).toBe(true)
  })
})

describe('parseInterviewReply', () => {
  it('reads 1 to 5 questions with suggestions', () => {
    const r = ok(parseInterviewReply('{"questions":[{"question":"Who is she?","suggestion":"A keeper."},{"question":"  Why? ","suggestion":""}]}'))
    expect(r.result).toEqual({
      questions: [
        { question: 'Who is she?', suggestion: 'A keeper.' },
        { question: 'Why?', suggestion: '' }
      ]
    })
  })

  it('cuts more than five to five with a warning and tolerates a missing suggestion or a bare string', () => {
    const many = JSON.stringify({ questions: Array.from({ length: 7 }, (_, i) => ({ question: `q${i}` })) })
    const r = ok(parseInterviewReply(many))
    expect((r.result as { questions: unknown[] }).questions).toHaveLength(5)
    expect(r.warnings[0]).toContain('first 5')
    expect(ok(parseInterviewReply('{"questions":["Just a string?"]}')).result).toEqual({ questions: [{ question: 'Just a string?', suggestion: '' }] })
  })

  it('rejects no usable questions and a wrong shape', () => {
    expect(parseInterviewReply('{"questions":[]}')).toMatchObject({ ok: false, error: 'The reply has no questions.' })
    expect(parseInterviewReply('{"questions":[{"question":" "},{"suggestion":"x"}]}').ok).toBe(false)
    expect(parseInterviewReply('{"questions":"x"}').ok).toBe(false)
    expect(parseInterviewReply('[]').ok).toBe(false)
  })
})

describe('parseSuggestReply', () => {
  const taken = takenNames([entry('mara', 'character', '', ['Salt Witch'], 'Mara Venn'), entry('h', 'place', '', [], 'Harbour')])

  it('keeps new names and drops names (and aliases) already in the bible, ignoring case', () => {
    const r = ok(
      parseSuggestReply(
        '{"cards":[{"name":"Joss Hale","line":"A smuggler."},{"name":"mara  venn","line":"dup"},{"name":"SALT WITCH","line":"alias"},{"name":"Pell","line":"A boy."}]}',
        { taken }
      )
    )
    expect(r.result).toEqual({
      cards: [
        { name: 'Joss Hale', line: 'A smuggler.' },
        { name: 'Pell', line: 'A boy.' }
      ]
    })
    expect(r.warnings).toHaveLength(2)
  })

  it('drops duplicates within the reply and cards without a name', () => {
    const r = ok(parseSuggestReply('{"cards":[{"name":"A","line":"1"},{"name":"a","line":"2"},{"name":"","line":"3"},{"line":"4"},"x"]}', {}))
    expect(r.result).toEqual({ cards: [{ name: 'A', line: '1' }] })
  })

  it('cuts to six with a warning', () => {
    const cards = Array.from({ length: 9 }, (_, i) => ({ name: `N${i}`, line: 'x' }))
    const r = ok(parseSuggestReply(JSON.stringify({ cards }), {}))
    expect((r.result as { cards: unknown[] }).cards).toHaveLength(6)
    expect(r.warnings.join(' ')).toContain('first 6')
  })

  it('rejects a reply where nothing is new and a wrong shape', () => {
    expect(parseSuggestReply('{"cards":[{"name":"Harbour","line":"x"}]}', { taken })).toMatchObject({ ok: false, error: 'The reply has no new names.' })
    expect(parseSuggestReply('{"cards":{}}', {}).ok).toBe(false)
    expect(parseSuggestReply('{"names":[]}', {}).ok).toBe(false)
  })

  it('takenNames lists names and aliases', () => {
    expect(taken).toEqual(['Mara Venn', 'Salt Witch', 'Harbour'])
  })
})

describe('parseDescribeStyleReply and parseSampleReply', () => {
  it('keeps only style field ids and does not drop filled ones', () => {
    const r = ok(parseDescribeStyleReply('{"values":{"prose":"Short, plain.","pov":"Close third.","role":"x","avoid":""}}'))
    expect(r.result).toEqual({ values: { prose: 'Short, plain.', pov: 'Close third.' } })
    expect(r.warnings.join(' ')).toContain('role')
    expect(parseAssistReply('describeStyle', '```json\n{"values":{"tone":"Dry."}}\n```', { template: 'style' }).ok).toBe(true)
    expect(parseDescribeStyleReply('{}').ok).toBe(false)
  })

  it('reads a prose sample, removing a fence or quotes around all of it', () => {
    expect(ok(parseSampleReply('  The rain came in sideways.  ')).result).toEqual({ text: 'The rain came in sideways.' })
    expect(ok(parseSampleReply('```\nThe rain.\n```')).result).toEqual({ text: 'The rain.' })
    expect(ok(parseSampleReply('"The rain came."')).result).toEqual({ text: 'The rain came.' })
    expect(ok(parseSampleReply('"Go," she said. "Now."')).result).toEqual({ text: '"Go," she said. "Now."' })
    expect(parseSampleReply('   ')).toMatchObject({ ok: false })
  })
})
