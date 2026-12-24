import { describe, expect, it } from 'vitest'
import { chapterHeading, manuscriptName, manuscriptText, plannedOnly, safeFileName, type ManuscriptChapter } from '../src/lib/manuscript'

// Export or share a manuscript (docs/PLAN-ten-features.md, F2): the text and the file names.

const chapters: ManuscriptChapter[] = [
  { heading: 'Chapter 1: Night', scenes: [{ label: 'a', text: '\nMara **ran**.\r\n' }, { label: 'b', text: 'Then she stopped.' }] },
  { heading: 'Chapter 2', scenes: [{ label: 'c', text: '' }] }
]

describe('manuscript text', () => {
  it('keeps the outline order, with headings and scene breaks as the desktop writes them', () => {
    expect(manuscriptText('Ferry', chapters, 'markdown')).toBe('# Ferry\n\n## Chapter 1: Night\n\nMara **ran**.\n\n* * *\n\nThen she stopped.\n\n## Chapter 2\n')
    expect(manuscriptText('Ferry', chapters, 'text')).toBe('Ferry\n\nChapter 1: Night\n\nMara ran.\n\n* * *\n\nThen she stopped.\n\nChapter 2\n')
  })

  it('numbers headings by place, without doubling a default title', () => {
    expect(chapterHeading(2, 'Night crossing')).toBe('Chapter 2: Night crossing')
    expect(chapterHeading(2, 'Chapter 7')).toBe('Chapter 2')
    expect(chapterHeading(3, '  ')).toBe('Chapter 3')
  })

  it('names the file after the story, and the chapter when only one is exported', () => {
    expect(manuscriptName('Ferry', null, 'markdown')).toBe('Ferry.md')
    expect(manuscriptName('Ferry', 'Chapter 2: Night', 'text')).toBe('Ferry - Chapter 2 Night.txt')
    expect(safeFileName('a/b\\c:*?"<>|\n..')).toBe('a b c')
    expect(safeFileName('...')).toBe('Story')
    expect(safeFileName('x'.repeat(300))).toHaveLength(80)
    // (Never cut through the two halves of one character.)
    expect(safeFileName('x'.repeat(79) + '\u{1F600}')).toBe('x'.repeat(79))
  })

  it('takes a scene as never written only while it is an idea or beats with no words', () => {
    expect(plannedOnly('idea', undefined)).toBe(true)
    expect(plannedOnly('beats', 0)).toBe(true)
    expect(plannedOnly('beats', 12)).toBe(false)
    expect(plannedOnly('draft', 0)).toBe(false)
    expect(plannedOnly('revised', undefined)).toBe(false)
  })
})
