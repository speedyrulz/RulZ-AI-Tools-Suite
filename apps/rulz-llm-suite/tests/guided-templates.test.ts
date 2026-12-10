import { describe, expect, it } from 'vitest'
import {
  bodyToForm,
  cleanValue,
  emptyValues,
  formToBody,
  GUIDED_TEMPLATES,
  joinEnding,
  readFrontMatterKey,
  splitEnding,
  templateOfFileText,
  templateOfKind
} from '@shared/guidedTemplates'
import { GUIDED_TEMPLATE_IDS } from '@shared/guided'

const BODY = [
  'Mara keeps the lighthouse.',
  '',
  '## Role',
  'Keeper',
  '',
  '## Look',
  'Tall, salt-stained coat.',
  '',
  'Grey eyes.',
  '',
  '## Voice',
  '',
  '## Secrets',
  'She knows where the ship went down.',
  '',
  '## Look',
  'A second look section.',
  ''
].join('\n')

function crlf(s: string): string {
  return s.replace(/\n/g, '\r\n')
}

function apply(body: string, before: Record<string, string>, change: Record<string, string>): string {
  const r = formToBody(body, 'character', before, { ...before, ...change })
  if ('refused' in r) throw new Error(r.refused)
  return r.body
}

describe('templates', () => {
  it('has the seven templates, each starting with a visible summary field', () => {
    expect(Object.keys(GUIDED_TEMPLATES).sort()).toEqual([...GUIDED_TEMPLATE_IDS].sort())
    for (const id of GUIDED_TEMPLATE_IDS) {
      const t = GUIDED_TEMPLATES[id]
      expect(t.fields[0].id).toBe('summary')
      expect(t.fields[0].size).toBe('paragraph')
      const ids = t.fields.map((f) => f.id)
      expect(new Set(ids).size).toBe(ids.length)
      const headings = t.fields.slice(1).flatMap((f) => [f.heading, ...f.aliases].map((h) => h.toLowerCase()))
      expect(new Set(headings).size).toBe(headings.length)
    }
  })

  it('lists the fields of section 5', () => {
    const headings = (id: (typeof GUIDED_TEMPLATE_IDS)[number]): string[] =>
      GUIDED_TEMPLATES[id].fields.slice(1).map((f) => f.heading)
    expect(headings('overview')).toEqual(['Premise', 'Genre', 'Audience and content level', 'Tone', 'Themes', 'Ending'])
    expect(headings('style')).toEqual(['Point of view and tense', 'Tone', 'Prose', 'Dialogue', 'Pacing', 'Content level', 'Avoid'])
    expect(headings('character')).toEqual([
      'Role',
      'Look',
      'Personality',
      'Background',
      'Wants and fears',
      'Arc',
      'Relationships',
      'Voice'
    ])
    expect(headings('place')).toEqual(['Type', 'Look and senses', 'Mood', 'History', 'Who is found here', 'Rules of the place'])
    expect(headings('world')).toEqual(['Rules', 'History', 'Notes'])
    expect(headings('group')).toEqual(['Aim', 'Members', 'Enemies', 'Notes'])
    expect(headings('item')).toEqual(['Look', 'Powers', 'Owner', 'History'])
    expect(GUIDED_TEMPLATES.overview.extraFields.map((f) => f.id)).toEqual(['title', 'endingChoice', 'length', 'planning', 'povTense'])
    expect(GUIDED_TEMPLATES.style.extraFields.map((f) => f.id)).toEqual(['povTense'])
    expect(GUIDED_TEMPLATES.overview.kind).toBe('lore')
    expect(GUIDED_TEMPLATES.style.kind).toBeNull()
  })

  it('reads the template key and the kind fallback', () => {
    expect(templateOfFileText('---\nname: A\ntemplate: place\n---\nbody')).toBe('place')
    expect(templateOfFileText('---\nname: A\nTemplate: "world"   # note\n---\nbody')).toBe('world')
    expect(templateOfFileText('---\nname: A\ntemplate: nope\n---\n')).toBeNull()
    expect(templateOfFileText('no front matter\ntemplate: place')).toBeNull()
    expect(readFrontMatterKey('---\r\nname: A\r\nguided_request: r-1\r\n---\r\nx', 'guided_request')).toBe('r-1')
    expect(readFrontMatterKey('---\nname: A\n', 'name')).toBeNull()
    expect(templateOfKind('character')).toBe('character')
    expect(templateOfKind('place')).toBe('place')
    expect(templateOfKind('lore')).toBeNull()
    expect(templateOfKind('other')).toBeNull()
  })

  it('splits and joins the ending choice', () => {
    const v = joinEnding('suggest', 'Open to the AI.')
    expect(splitEnding(v)).toEqual({ choice: 'suggest', text: 'Open to the AI.' })
    expect(splitEnding(joinEnding('later', ''))).toEqual({ choice: 'later', text: '' })
    expect(splitEnding('She leaves.')).toEqual({ choice: null, text: 'She leaves.' })
    expect(joinEnding(null, ' text ')).toBe('text')
  })
})

describe('bodyToForm', () => {
  it('puts the intro into the summary and matches headings ignoring case and using aliases', () => {
    const { values, extra } = bodyToForm('Intro text.\n\n## ROLE\nHero\n\n## appearance\nTall\n\n## Backstory\nOrphan\n', 'character')
    expect(values.summary).toBe('Intro text.')
    expect(values.role).toBe('Hero')
    expect(values.look).toBe('Tall')
    expect(values.background).toBe('Orphan')
    expect(values.voice).toBe('')
    expect(extra).toEqual([])
  })

  it('returns duplicate headings and unknown sections as extra blocks in order', () => {
    const { values, extra } = bodyToForm(BODY, 'character')
    expect(values.look).toBe('Tall, salt-stained coat.\n\nGrey eyes.')
    expect(values.voice).toBe('')
    expect(extra).toEqual([
      { heading: 'Secrets', text: 'She knows where the ship went down.' },
      { heading: 'Look', text: 'A second look section.' }
    ])
  })

  it('handles an empty body and a body without headings', () => {
    expect(bodyToForm('', 'place').values.summary).toBe('')
    const r = bodyToForm('Only free text\nacross lines.\n', 'place')
    expect(r.values.summary).toBe('Only free text\nacross lines.')
    expect(r.extra).toEqual([])
  })

  it('returns LF values for a CRLF body', () => {
    const { values } = bodyToForm(crlf(BODY), 'character')
    expect(values.look).toBe('Tall, salt-stained coat.\n\nGrey eyes.')
    expect(values.summary).toBe('Mara keeps the lighthouse.')
  })

  it('does not treat ### or an indented ## as a heading', () => {
    const { values, extra } = bodyToForm('## Role\nHero\n### Sub\nmore\n  ## not a heading\n', 'character')
    expect(values.role).toBe('Hero\n### Sub\nmore\n  ## not a heading')
    expect(extra).toEqual([])
  })
})

describe('formToBody: round trip and unchanged text', () => {
  const bodies: [string, string][] = [
    ['LF with intro, extras, duplicates and an empty Voice', BODY],
    ['CRLF', crlf(BODY)],
    ['no trailing newline', BODY.trimEnd()],
    ['no intro', '## Role\nKeeper\n\n## Voice\n\n'],
    ['only intro', 'Just words.\n'],
    ['empty', ''],
    ['odd spacing', '\n\n  Intro  \n\n\n##  Role  \n\n\n  Keeper  \n\n\n\n## Look\n\n']
  ]
  for (const [name, body] of bodies) {
    it(`gives a byte-identical body when nothing changed: ${name}`, () => {
      const { values } = bodyToForm(body, 'character')
      const r = formToBody(body, 'character', values, { ...values })
      expect(r).toEqual({ body })
    })
  }

  it('does not rewrite anything when the change is only trailing space or CRLF in the form', () => {
    const { values } = bodyToForm(BODY, 'character')
    const r = formToBody(BODY, 'character', values, { ...values, role: 'Keeper  \n', look: values.look.replace(/\n/g, '\r\n') })
    expect(r).toEqual({ body: BODY })
  })

  it('treats a field missing from values as unchanged', () => {
    const { values } = bodyToForm(BODY, 'character')
    expect(formToBody(BODY, 'character', values, { role: 'Keeper' })).toEqual({ body: BODY })
  })
})

describe('formToBody: changes', () => {
  it('rewrites only the changed field in place and keeps everything else byte for byte', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { role: 'Lighthouse keeper' })
    expect(out).toBe(BODY.replace('## Role\nKeeper\n', '## Role\nLighthouse keeper\n'))
  })

  it('keeps the heading line as written (case, spacing) and the blank lines around the text', () => {
    const body = '##   look  \n\n  indented start\n\n\n## Role\nx\n'
    const { values } = bodyToForm(body, 'character')
    const out = apply(body, values, { look: 'new text' })
    expect(out).toBe('##   look  \n\nnew text\n\n\n## Role\nx\n')
  })

  it('rewrites a multi-line value and keeps the following sections', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { look: 'One.\n\nTwo.\nThree.' })
    expect(out).toBe(BODY.replace('Tall, salt-stained coat.\n\nGrey eyes.\n', 'One.\n\nTwo.\nThree.\n'))
    expect(bodyToForm(out, 'character').values.look).toBe('One.\n\nTwo.\nThree.')
  })

  it('fills an empty section that has no text yet', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { voice: 'Low and slow.' })
    expect(out).toBe(BODY.replace('## Voice\n\n', '## Voice\nLow and slow.\n\n'))
  })

  it('keeps CRLF line endings when changing and adding', () => {
    const body = crlf(BODY)
    const { values } = bodyToForm(body, 'character')
    const out = apply(body, values, { role: 'Boss\nof the rock', arc: 'Learns to leave.' })
    expect(out).not.toMatch(/(?<!\r)\n/)
    expect(out).toContain('## Role\r\nBoss\r\nof the rock\r\n\r\n## Look')
    expect(out).toContain('## Arc\r\nLearns to leave.\r\n')
    expect(out.startsWith('Mara keeps the lighthouse.\r\n\r\n## Role')).toBe(true)
  })

  it('changes the summary in place and keeps the sections', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { summary: 'A new summary.' })
    expect(out).toBe(BODY.replace('Mara keeps the lighthouse.', 'A new summary.'))
  })

  it('adds a summary before the first section when there was none', () => {
    const body = '## Role\nKeeper\n'
    const { values } = bodyToForm(body, 'character')
    expect(apply(body, values, { summary: 'Hello.' })).toBe('Hello.\n\n## Role\nKeeper\n')
    expect(apply('', emptyValues('character'), { summary: 'Hello.' })).toBe('Hello.\n')
  })

  it('removes the summary text when it is emptied', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { summary: '' })
    expect(out.startsWith('## Role\nKeeper')).toBe(true)
    expect(out).toBe(BODY.slice(BODY.indexOf('## Role')))
  })

  it('adds a missing section after the nearest earlier template section, in template order', () => {
    const body = '## Role\nKeeper\n\n## Voice\nQuiet.\n'
    const { values } = bodyToForm(body, 'character')
    const out = apply(body, values, { personality: 'Stubborn.', arc: 'Leaves.' })
    expect(out).toBe('## Role\nKeeper\n\n## Personality\nStubborn.\n\n## Arc\nLeaves.\n\n## Voice\nQuiet.\n')
    expect(bodyToForm(out, 'character').values).toMatchObject({ role: 'Keeper', personality: 'Stubborn.', arc: 'Leaves.', voice: 'Quiet.' })
  })

  it('adds after the last template section when later fields are missing, before extras that follow it', () => {
    const body = 'Intro\n\n## Role\nKeeper\n\n## Secrets\nHidden.\n'
    const { values } = bodyToForm(body, 'character')
    const out = apply(body, values, { voice: 'Quiet.' })
    // No later template section exists, so the new one goes after the Role section (the nearest earlier one).
    expect(out).toBe('Intro\n\n## Role\nKeeper\n\n## Voice\nQuiet.\n\n## Secrets\nHidden.\n')
  })

  it('adds before the nearest later template section when none is earlier', () => {
    const body = 'Intro\n\n## Voice\nQuiet.\n'
    const { values } = bodyToForm(body, 'character')
    expect(apply(body, values, { role: 'Keeper' })).toBe('Intro\n\n## Role\nKeeper\n\n## Voice\nQuiet.\n')
  })

  it('appends to a body with no template sections and separates it from the text before', () => {
    const { values } = bodyToForm('Free text', 'character')
    expect(apply('Free text', values, { role: 'Keeper' })).toBe('Free text\n\n## Role\nKeeper\n')
    expect(apply('Free text\n', values, { role: 'Keeper' })).toBe('Free text\n\n## Role\nKeeper\n')
    expect(apply('Free text\n\n', values, { role: 'Keeper' })).toBe('Free text\n\n## Role\nKeeper\n')
    expect(apply('', emptyValues('character'), { role: 'Keeper', look: 'Tall.' })).toBe('## Role\nKeeper\n\n## Look\nTall.\n')
  })

  it('adds a missing section to the end of a file whose last line has no line break', () => {
    const body = '## Role\nKeeper'
    const { values } = bodyToForm(body, 'character')
    expect(apply(body, values, { look: 'Tall.' })).toBe('## Role\nKeeper\n\n## Look\nTall.\n')
  })

  it('removes a section when its field is emptied and keeps the rest', () => {
    const { values } = bodyToForm(BODY, 'character')
    const out = apply(BODY, values, { role: '' })
    expect(out).toBe(BODY.replace('## Role\nKeeper\n\n', ''))
    // The empty Voice section was already empty: it is not a change, so it stays.
    const out2 = apply(BODY, values, { voice: '', look: '' })
    expect(out2).toContain('## Voice\n\n## Secrets')
    expect(out2).not.toContain('Tall, salt-stained coat.')
    expect(out2).toContain('## Secrets\nShe knows where the ship went down.')
    expect(out2).toContain('A second look section.')
    const filled = '## Role\nKeeper\n\n## Voice\nQuiet.\n\n## Secrets\nHidden.\n'
    const fv = bodyToForm(filled, 'character').values
    expect(apply(filled, fv, { voice: '' })).toBe('## Role\nKeeper\n\n## Secrets\nHidden.\n')
  })

  it('ignores a change to empty for a section that is not there', () => {
    const { values } = bodyToForm(BODY, 'character')
    expect(apply(BODY, { ...values, arc: 'x' }, { arc: '' })).toBe(BODY)
  })

  it('uses the same rules for the other templates (style, place)', () => {
    const style = 'Close third, past.\n'
    const sv = bodyToForm(style, 'style').values
    const out = formToBody(style, 'style', sv, { ...sv, avoid: 'Adverbs.', pov: 'Close third.' })
    expect(out).toEqual({ body: 'Close third, past.\n\n## Point of view and tense\nClose third.\n\n## Avoid\nAdverbs.\n' })
    const pv = emptyValues('place')
    expect(formToBody('', 'place', pv, { ...pv, rules: 'No lies.', type: 'Town' })).toEqual({
      body: '## Type\nTown\n\n## Rules of the place\nNo lies.\n'
    })
  })

  it('refuses a changed value with a line that starts with "## "', () => {
    const { values } = bodyToForm(BODY, 'character')
    const r = formToBody(BODY, 'character', values, { ...values, look: 'Fine.\n## Sneaky\nmore' })
    expect(r).toHaveProperty('refused')
    expect((r as { refused: string }).refused).toContain('Look')
    expect(formToBody(BODY, 'character', values, { ...values, summary: '## Title' })).toHaveProperty('refused')
    expect(formToBody(BODY, 'character', values, { ...values, look: 'a\r\n## x' })).toHaveProperty('refused')
  })

  it('allows ### and ## in the middle of a line', () => {
    const { values } = bodyToForm(BODY, 'character')
    const r = formToBody(BODY, 'character', values, { ...values, look: 'Fine.\n### Sub\nuses ## inside' })
    expect('body' in r).toBe(true)
  })

  it('cleanValue drops outer blank space only', () => {
    expect(cleanValue('\n\n  a\r\nb  \n\n')).toBe('  a\nb')
  })
})
