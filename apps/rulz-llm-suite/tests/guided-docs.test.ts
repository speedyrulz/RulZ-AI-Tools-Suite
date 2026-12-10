import { describe, expect, it } from 'vitest'
import { parseEntry } from '@shared/frontMatter'
import { findEntryByRequest, frontMatterValue, planEntrySave, planStyleSave, withFrontMatterKeys } from '@shared/guidedDocs'
import { bodyToForm, emptyValues } from '@shared/guidedTemplates'

const FILE = [
  '---',
  'name: Mara Venn',
  'kind: character',
  'aliases: [Mara, the Salt Witch]',
  'triggers: [witch]',
  'priority: 70',
  'always: true',
  '# a comment kept as is',
  'mood: "grim"',
  'tags:',
  '  - sea',
  '  - salt',
  '---',
  'Mara keeps the lighthouse.',
  '',
  '## Role',
  'Keeper',
  '',
  '## Secrets',
  'She knows where the ship went down.',
  ''
].join('\n')

function crlf(s: string): string {
  return s.replace(/\n/g, '\r\n')
}

function plan(original: string | null, change: Record<string, string>, name = '', requestId?: string, template: 'character' | 'overview' | 'group' | 'world' = 'character') {
  const before = original === null ? emptyValues(template) : bodyToForm(parseEntry('x', original).body, template).values
  const r = planEntrySave({ originalFileText: original, template, before, values: { ...before, ...change }, name, requestId })
  if ('refused' in r) throw new Error(r.refused)
  return r.text
}

describe('withFrontMatterKeys', () => {
  it('adds a key before the closing line and keeps everything else', () => {
    const out = withFrontMatterKeys(FILE, { template: 'character' })
    expect(out).toBe(FILE.replace('---\nMara keeps', 'template: character\n---\nMara keeps'))
  })

  it('replaces an existing key in place, also a list key with its lines', () => {
    const f = '---\nname: A\ntemplate: place\ntags:\n  - sea\n  - salt\nlast: 1\n---\nbody\n'
    expect(withFrontMatterKeys(f, { template: 'world' })).toBe('---\nname: A\ntemplate: world\ntags:\n  - sea\n  - salt\nlast: 1\n---\nbody\n')
    expect(withFrontMatterKeys(f, { tags: 'x' })).toBe('---\nname: A\ntemplate: place\ntags: x\nlast: 1\n---\nbody\n')
  })

  it('matches keys ignoring case and does not touch a longer key with the same start', () => {
    const f = '---\nTemplate: place\ntemplate_old: x\n---\nb'
    expect(withFrontMatterKeys(f, { template: 'item' })).toBe('---\ntemplate: item\ntemplate_old: x\n---\nb')
  })

  it('keeps CRLF line endings and a BOM', () => {
    const out = withFrontMatterKeys(crlf(FILE), { template: 'character', guided_request: 'r-1' })
    expect(out).toBe(crlf(FILE.replace('---\nMara keeps', 'template: character\nguided_request: r-1\n---\nMara keeps')))
    expect(withFrontMatterKeys('\uFEFF---\nname: A\n---\nx', { template: 'place' }).startsWith('\uFEFF---\nname: A\ntemplate: place\n---')).toBe(true)
  })

  it('quotes values that are not plain', () => {
    const out = withFrontMatterKeys('---\nname: A\n---\nx', { template: 'a: b', guided_request: 'true' })
    expect(out).toBe('---\nname: A\ntemplate: "a: b"\nguided_request: "true"\n---\nx')
  })

  it('puts front matter in front of a file that has none or is not closed', () => {
    expect(withFrontMatterKeys('Just text\n', { template: 'place' })).toBe('---\ntemplate: place\n---\nJust text\n')
    expect(withFrontMatterKeys('---\nname: A\nno close\n', { template: 'place' })).toBe('---\ntemplate: place\n---\n---\nname: A\nno close\n')
    expect(withFrontMatterKeys('', { template: 'place' })).toBe('---\ntemplate: place\n---\n')
  })

  it('reads values back with frontMatterValue', () => {
    const out = withFrontMatterKeys(FILE, { guided_request: 'r-abc' })
    expect(frontMatterValue(out, 'guided_request')).toBe('r-abc')
    expect(frontMatterValue(out, 'mood')).toBe('grim')
    expect(frontMatterValue(out, 'missing')).toBeNull()
  })
})

describe('findEntryByRequest', () => {
  it('finds the entry that carries the request id', () => {
    const files = [
      { id: 'a', text: '---\nname: A\n---\n' },
      { id: 'b', text: '---\nname: B\nguided_request: r-2\n---\n' },
      { id: 'c', text: '---\nname: C\nguided_request: r-3\n---\n' }
    ]
    expect(findEntryByRequest(files, 'r-3')).toBe('c')
    expect(findEntryByRequest(files, 'r-9')).toBeNull()
    expect(findEntryByRequest(files, '')).toBeNull()
  })
})

describe('planEntrySave: existing entries', () => {
  it('keeps unknown front-matter keys, name, aliases and every section outside the changed field', () => {
    const text = plan(FILE, { role: 'Lighthouse keeper' })
    expect(text).toContain('# a comment kept as is')
    expect(text).toContain('mood: "grim"')
    expect(text).toContain('tags:\n  - sea\n  - salt')
    expect(text).toContain('template: character')
    const e = parseEntry('x', text)
    expect(e.name).toBe('Mara Venn')
    expect(e.kind).toBe('character')
    expect(e.aliases).toEqual(['Mara', 'the Salt Witch'])
    expect(e.triggers).toEqual(['witch'])
    expect(e.priority).toBe(70)
    expect(e.always).toBe(true)
    expect(e.body).toBe(parseEntry('x', FILE).body.replace('Keeper', 'Lighthouse keeper'))
    expect(e.problems).toEqual([])
  })

  it('sets the template key once and leaves the kind of an existing entry as the author wrote it', () => {
    const lore = '---\nname: Salt Law\nkind: other\ntemplate: group\n---\n## Aim\nKeep the peace.\n'
    const text = plan(lore, { notes: 'x' }, '', undefined, 'world')
    const e = parseEntry('x', text)
    expect(e.kind).toBe('other')
    expect(text.match(/^template:/gm)).toHaveLength(1)
    expect(text).toContain('template: world')
    expect(text).toContain('## Aim\nKeep the peace.')
  })

  it('a body-only save copies the front matter byte for byte: comments, duplicate keys, hand-set values', () => {
    const odd =
      '---\nname: Mara # her ship name\nkind: character\npriority: 150 # intentional\npriority: 3\nalways: yes\naliases:\n  - M\ntemplate: character\n---\nA ferrywoman.\n\n## Role\nCaptain\n'
    const text = plan(odd, { role: 'Smuggler' })
    expect(text).toBe(odd.replace('Captain', 'Smuggler'))
    // CRLF and a BOM stay too.
    const bom = String.fromCharCode(0xfeff)
    const crlf = bom + odd.replace(/\n/g, '\r\n')
    expect(plan(crlf, { role: 'Smuggler' })).toBe(bom + odd.replace('Captain', 'Smuggler').replace(/\n/g, '\r\n'))
    // A rename changes only the name line; a missing template key is added before the closing ---.
    const renamed = plan(odd.replace('template: character\n', ''), { role: 'Captain' }, 'Mara Venn')
    expect(renamed).toBe('---\nname: "Mara Venn"\nkind: character\npriority: 150 # intentional\npriority: 3\nalways: yes\naliases:\n  - M\ntemplate: character\n---\nA ferrywoman.\n\n## Role\nCaptain\n')
  })

  it('a file without front matter gets one with the template key, its text kept below', () => {
    const text = plan('A ferrywoman.\n\n## Role\nCaptain\n', { role: 'Smuggler' }, 'Mara')
    const e = parseEntry('mara', text)
    expect(e.name).toBe('Mara')
    expect(frontMatterValue(text, 'template')).toBe('character')
    expect(e.problems).toEqual([])
    expect(e.body).toBe('A ferrywoman.\n\n## Role\nSmuggler\n')
  })

  it('renames when a name is given and keeps the file name when it is empty', () => {
    expect(parseEntry('x', plan(FILE, { role: 'r' }, 'Mara V.')).name).toBe('Mara V.')
    expect(parseEntry('x', plan(FILE, { role: 'r' }, '  ')).name).toBe('Mara Venn')
  })

  it('does not add guided_request to an existing entry and keeps one that is there', () => {
    expect(plan(FILE, { role: 'r' }, '', 'r-1')).not.toContain('guided_request')
    const had = FILE.replace('mood: "grim"', 'guided_request: r-old')
    expect(frontMatterValue(plan(had, { role: 'r' }, '', 'r-new'), 'guided_request')).toBe('r-old')
  })

  it('gives the same file back (apart from the template key) when nothing changed', () => {
    const text = plan(FILE, {})
    expect(text).toBe(FILE.replace('---\nMara keeps', 'template: character\n---\nMara keeps'))
  })

  it('keeps CRLF files in CRLF', () => {
    const text = plan(crlf(FILE), { arc: 'Leaves the rock.' })
    expect(text).not.toMatch(/(?<!\r)\n/)
    expect(text).toContain('## Arc\r\nLeaves the rock.\r\n')
    expect(text).toContain('## Secrets\r\nShe knows where the ship went down.\r\n')
  })

  it('handles a file without front matter', () => {
    const text = plan('Just a note.\n\n## Role\nHero\n', { role: 'Villain' }, 'Old note')
    const e = parseEntry('x', text)
    expect(e.name).toBe('Old note')
    expect(e.body).toBe('Just a note.\n\n## Role\nVillain\n')
    expect(text).toContain('template: character')
  })

  it('refuses a nameless file without a name, a multi-line name, a ## line and the style template', () => {
    const nameless = 'Just a note.\n'
    const before = bodyToForm(nameless, 'character').values
    expect(planEntrySave({ originalFileText: nameless, template: 'character', before, values: before, name: '' })).toEqual({
      refused: 'Give it a name first.'
    })
    expect(planEntrySave({ originalFileText: FILE, template: 'character', before, values: before, name: 'a\nb' })).toHaveProperty('refused')
    expect(
      planEntrySave({ originalFileText: FILE, template: 'character', before: {}, values: { look: 'x\n## y' }, name: '' })
    ).toHaveProperty('refused')
    expect(planEntrySave({ originalFileText: FILE, template: 'style', before: {}, values: {}, name: 'x' })).toHaveProperty('refused')
  })
})

describe('planEntrySave: new entries', () => {
  it('writes the whole file with kind, template, guided_request and defaults', () => {
    const text = plan(null, { summary: 'A smuggler.', role: 'Rival' }, 'Joss Hale', 'r-77')
    expect(text).toBe(
      [
        '---',
        'name: Joss Hale',
        'kind: character',
        'aliases: []',
        'triggers: []',
        'priority: 50',
        'always: false',
        'template: character',
        'guided_request: r-77',
        '---',
        'A smuggler.',
        '',
        '## Role',
        'Rival',
        ''
      ].join('\n')
    )
    expect(frontMatterValue(text, 'guided_request')).toBe('r-77')
  })

  it('makes the overview always on with priority 100, kind lore', () => {
    const text = plan(null, { premise: 'A keeper and a storm.' }, 'Story overview', 'r-1', 'overview')
    const e = parseEntry('story-overview', text)
    expect(e.kind).toBe('lore')
    expect(e.priority).toBe(100)
    expect(e.always).toBe(true)
    expect(e.body).toBe('## Premise\nA keeper and a storm.\n')
  })

  it('maps group to kind other and world to kind lore', () => {
    expect(parseEntry('g', plan(null, { aim: 'Peace.' }, 'Wardens', 'r', 'group')).kind).toBe('other')
    expect(parseEntry('w', plan(null, { rules: 'No fire.' }, 'Salt law', 'r', 'world')).kind).toBe('lore')
  })

  it('retried with the same request id gives the same text, found again by findEntryByRequest', () => {
    const a = plan(null, { role: 'Rival' }, 'Joss', 'r-5')
    const b = plan(null, { role: 'Rival' }, 'Joss', 'r-5')
    expect(a).toBe(b)
    expect(findEntryByRequest([{ id: 'joss', text: a }], 'r-5')).toBe('joss')
  })

  it('refuses a new entry without a name', () => {
    const before = emptyValues('character')
    expect(planEntrySave({ originalFileText: null, template: 'character', before, values: { ...before, role: 'x' }, name: ' ' })).toEqual({
      refused: 'Give it a name first.'
    })
  })

  it('quotes a name that needs it', () => {
    const text = plan(null, { role: 'x' }, 'Smith: the Elder', 'r-1')
    expect(parseEntry('x', text).name).toBe('Smith: the Elder')
  })
})

describe('planStyleSave', () => {
  it('rewrites only the changed field of style.md', () => {
    const style = 'Close third, past tense.\n\n## Prose\nPlain.\n\n## Avoid\nAdverbs.\n'
    const before = bodyToForm(style, 'style').values
    expect(planStyleSave(style, before, { ...before, prose: 'Lush.' })).toEqual({
      text: 'Close third, past tense.\n\n## Prose\nLush.\n\n## Avoid\nAdverbs.\n'
    })
  })

  it('creates the file text from nothing and keeps CRLF', () => {
    const before = emptyValues('style')
    expect(planStyleSave('', before, { ...before, dialogue: 'Short lines.' })).toEqual({ text: '## Dialogue\nShort lines.\n' })
    const style = crlf('Intro\n\n## Prose\nPlain.\n')
    const b2 = bodyToForm(style, 'style').values
    expect(planStyleSave(style, b2, { ...b2, pacing: 'Fast.' })).toEqual({ text: crlf('Intro\n\n## Prose\nPlain.\n\n## Pacing\nFast.\n') })
  })

  it('refuses a ## line', () => {
    const before = emptyValues('style')
    expect(planStyleSave('', before, { ...before, prose: 'a\n## b' })).toHaveProperty('refused')
  })
})
