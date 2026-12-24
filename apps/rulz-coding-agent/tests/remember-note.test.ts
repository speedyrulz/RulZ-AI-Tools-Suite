import { describe, expect, it } from 'vitest'
import { MAX_INSTRUCTION_CHARS } from '../src/shared/defaults'
import { addToNotes } from '../src/shared/notes'

describe('Remember this', () => {
  it('adds the trimmed text on a new line at the end', () => {
    expect(addToNotes('Use blue.', '  Use big text.\n')).toEqual({ text: 'Use blue.\nUse big text.', already: false })
    expect(addToNotes('', ' Use blue. ')).toEqual({ text: 'Use blue.', already: false })
    expect(addToNotes('A', 'B\r\nC')).toEqual({ text: 'A\nB\nC', already: false })
  })

  it('does not add twice a line, several lines or the whole text', () => {
    for (const text of ['Use blue.', '  Big text. ', 'Use blue.\nBig text.']) {
      expect(addToNotes('Use blue.\nBig text.', text)).toEqual({ text: 'Use blue.\nBig text.', already: true })
    }
  })

  it('adds a part of a line', () => {
    expect(addToNotes('Use blue, not purple.', 'Use blue')).toEqual({ text: 'Use blue, not purple.\nUse blue', already: false })
  })

  it('leaves the notes alone when there is nothing to add', () => {
    expect(addToNotes('A', '  \n ')).toEqual({ text: 'A', already: false })
  })

  it('never cuts, even over the limit', () => {
    const long = 'x'.repeat(MAX_INSTRUCTION_CHARS)
    expect(addToNotes('A', long).text).toBe(`A\n${long}`)
  })
})
