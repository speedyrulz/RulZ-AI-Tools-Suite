import { describe, expect, it } from 'vitest'
import { addQuickPrompt, deleteQuickPrompt, editQuickPrompt, MAX_QUICK_PROMPTS, quickPromptLabel, sanitizeQuickPrompts, withQuickPrompt, type QuickPrompt } from '../src/lib/quickPrompts'

const list = (...texts: string[]): QuickPrompt[] => texts.map((text, i) => ({ id: `p${i}`, text }))

describe('quick prompt list', () => {
  it('adds trimmed text at the front', () => {
    const r = addQuickPrompt(list('b'), '  Fix the bug \n', 'new')
    expect(r).toEqual({ ok: true, list: [{ id: 'new', text: 'Fix the bug' }, { id: 'p0', text: 'b' }] })
  })
  it('turns down empty text and duplicates (ignoring case and spacing)', () => {
    expect(addQuickPrompt([], '   ', 'x').ok).toBe(false)
    const r = addQuickPrompt(list('Fix  the bug'), 'fix the BUG', 'x')
    expect(r).toMatchObject({ ok: false, reason: 'You already saved that.' })
  })
  it('caps the list', () => {
    const full = list(...Array.from({ length: MAX_QUICK_PROMPTS }, (_, i) => `prompt ${i}`))
    expect(addQuickPrompt(full, 'one more', 'x')).toMatchObject({ ok: false })
    expect(addQuickPrompt(full.slice(1), 'one more', 'x')).toMatchObject({ ok: true })
  })
  it('edits one prompt, not into empty text or a copy of another', () => {
    const l = list('a', 'b')
    expect(editQuickPrompt(l, 'p0', ' changed ')).toEqual({ ok: true, list: [{ id: 'p0', text: 'changed' }, { id: 'p1', text: 'b' }] })
    expect(editQuickPrompt(l, 'p0', '  ').ok).toBe(false)
    expect(editQuickPrompt(l, 'p0', 'B').ok).toBe(false)
    expect(editQuickPrompt(l, 'p0', 'a').ok).toBe(true) // itself is fine
    expect(editQuickPrompt(l, 'gone', 'x').ok).toBe(false)
  })
  it('deletes one prompt', () => {
    expect(deleteQuickPrompt(list('a', 'b'), 'p0')).toEqual([{ id: 'p1', text: 'b' }])
    expect(deleteQuickPrompt(list('a'), 'nope')).toHaveLength(1)
  })
  it('reads saved data defensively', () => {
    expect(sanitizeQuickPrompts('junk')).toEqual([])
    expect(sanitizeQuickPrompts(null)).toEqual([])
    const raw = [{ id: 'a', text: ' ok ' }, { id: 'b', text: '' }, { id: 'c' }, null, { id: 'a', text: 'same id' }, { id: 'd', text: 'OK' }, 5]
    expect(sanitizeQuickPrompts(raw)).toEqual([{ id: 'a', text: 'ok' }])
    const many = Array.from({ length: 50 }, (_, i) => ({ id: `i${i}`, text: `t${i}` }))
    expect(sanitizeQuickPrompts(many)).toHaveLength(MAX_QUICK_PROMPTS)
  })
})

describe('using a quick prompt', () => {
  it('fills an empty box and adds to a box with text on a new line', () => {
    expect(withQuickPrompt('', 'Write tests')).toBe('Write tests')
    expect(withQuickPrompt('   \n', 'Write tests')).toBe('Write tests')
    expect(withQuickPrompt('Fix the bug', 'Write tests')).toBe('Fix the bug\nWrite tests')
    expect(withQuickPrompt('Fix the bug  \n', 'Write tests')).toBe('Fix the bug\nWrite tests')
  })
  it('labels a chip with the first line, cut short', () => {
    expect(quickPromptLabel('Short')).toBe('Short')
    expect(quickPromptLabel('\n  first line\nsecond')).toBe('first line')
    expect(quickPromptLabel('x'.repeat(40))).toBe(`${'x'.repeat(27)}…`)
  })
})
