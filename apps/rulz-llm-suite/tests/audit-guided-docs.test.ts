// Audit: saving a story bible entry through its wizard (src/shared/guidedDocs.ts, planEntrySave).
import { describe, expect, it } from 'vitest'
import { parseEntry } from '@shared/frontMatter'
import { planEntrySave } from '@shared/guidedDocs'
import { bodyToForm } from '@shared/guidedTemplates'

const save = (original: string, before: Record<string, string>, change: Record<string, string>, name: string): string => {
  const r = planEntrySave({ originalFileText: original, template: 'character', before, values: { ...before, ...change }, name })
  if ('refused' in r) throw new Error(r.refused)
  return r.text
}

describe('planEntrySave: renaming an existing entry', () => {
  it.each(['007', '1.50', '-0', '00', '12345678901234567890'])('keeps the name %s as typed', (name) => {
    const file = '---\nname: Bond\nkind: character\ntemplate: character\n---\nA spy.\n'
    const before = bodyToForm(parseEntry('bond', file).body, 'character').values
    expect(parseEntry('bond', save(file, before, {}, name)).name).toBe(name)
  })
})

describe('planEntrySave: a field with two sections in the file', () => {
  it('emptying the field and then typing a new text does not overwrite the second section', () => {
    // "Look" and "Appearance" both read as the Look field; the second one is shown as extra text.
    const file = '---\nname: Mara\nkind: character\ntemplate: character\n---\n## Look\nTall.\n\n## Appearance\nA scar over the left eye.\n'
    const before = bodyToForm(parseEntry('mara', file).body, 'character').values
    const field = Object.keys(before).find((k) => before[k] === 'Tall.') as string
    const cleared = save(file, before, { [field]: '' }, 'Mara')
    expect(cleared).toContain('A scar over the left eye.')
    expect(bodyToForm(parseEntry('mara', cleared).body, 'character').values[field]).toBe('')
    // The screen keeps what it saved (Look empty) as its new `before`, and saves again.
    const again = planEntrySave({ originalFileText: cleared, template: 'character', before: { ...before, [field]: '' }, values: { ...before, [field]: 'Short.' }, name: 'Mara' })
    // The new text goes back into its own section; the author's other section is never lost.
    expect('text' in again && parseEntry('mara', again.text).body).toBe('## Look\nShort.\n\n## Appearance\nA scar over the left eye.\n')
  })
})
