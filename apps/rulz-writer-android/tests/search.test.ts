import { describe, expect, it } from 'vitest'
import { computerText, escapeRegExp, findMatches, planReplace, replaceMatches, snippet, type SearchOptions } from '../src/lib/search'

// The pure part of Search and Replace: the query is literal text, matches come from one regex with the u flag (and i
// when the case does not matter), whole words use Unicode letters, marks, digits and _, and a replacement is spliced
// in by match index, never through String.replace (whose $& and $1 would expand).

const plain: SearchOptions = { matchCase: false, wholeWord: false }
const exact: SearchOptions = { matchCase: true, wholeWord: false }
const word: SearchOptions = { matchCase: false, wholeWord: true }
const slices = (text: string, query: string, opts: SearchOptions): string[] => findMatches(text, query, opts).map((m) => text.slice(m.from, m.to))

describe('findMatches', () => {
  it('finds nothing for an empty query', () => {
    expect(findMatches('anything', '', plain)).toEqual([])
    expect(findMatches('', 'a', plain)).toEqual([])
  })

  it('takes regex characters in the query literally', () => {
    const text = 'Costs $5.00 (approx.) [sic] a+b a*b ^up {x} a|b back\\slash end/start a-b'
    for (const q of ['$5.00', '(approx.)', '[sic]', 'a+b', 'a*b', '^up', '{x}', 'a|b', 'back\\slash', 'end/start', 'a-b', '.']) {
      const found = slices(text, q, exact)
      expect(found.length, q).toBeGreaterThan(0)
      for (const f of found) expect(f).toBe(q)
    }
    expect(slices('aXb', 'a.b', exact)).toEqual([])
    expect(escapeRegExp('a-b')).toBe('a-b')
  })

  it('matches case-insensitively by index, also after characters whose lowercase is longer', () => {
    // 'İ'.toLowerCase() is two code units: lowercasing both strings would shift every index after it.
    const text = 'İstanbul cat, CAT and Cat'
    const ms = findMatches(text, 'cAt', plain)
    expect(ms.map((m) => text.slice(m.from, m.to))).toEqual(['cat', 'CAT', 'Cat'])
    expect(ms[0].from).toBe(9)
    expect(slices('Straße STRASSE', 'straße', plain)).toEqual(['Straße'])
  })

  it('matches the case exactly when asked', () => {
    expect(slices('Cat cat CAT', 'cat', exact)).toEqual(['cat'])
  })

  it('finds whole words with Unicode letters, accents, digits and underscore', () => {
    const text = 'Zoë met zoë, zoëy, _zoë, zoë2 and 2zoë; café and café and cafe.'
    expect(slices(text, 'zoë', word)).toEqual(['Zoë', 'zoë'])
    // A combining accent belongs to the word: "cafe" does not match inside a decomposed "café".
    expect(slices(text, 'cafe', word)).toEqual(['cafe'])
    expect(findMatches(text, 'cafe', word)[0].from).toBe(text.lastIndexOf('cafe'))
    expect(slices('über überall Über', 'über', word)).toEqual(['über', 'Über'])
    expect(slices('a_b a b', 'a', word)).toEqual(['a'])
    expect(slices('x1 x 1x', 'x', word)).toEqual(['x'])
    // Without whole word, parts of words count.
    expect(slices(text, 'zoë', plain).length).toBe(6)
  })

  it('works on CRLF text and keeps the indices of the raw text', () => {
    const text = 'One cat.\r\nTwo cats.\r\n\r\nThree cat'
    const ms = findMatches(text, 'cat', word)
    expect(ms.map((m) => text.slice(m.from, m.to))).toEqual(['cat', 'cat'])
    expect(ms[1].from).toBe(text.lastIndexOf('cat'))
  })

  it('does not overlap matches: left to right, each match starts after the last one', () => {
    expect(findMatches('aaaa', 'aa', exact)).toEqual([
      { from: 0, to: 2 },
      { from: 2, to: 4 }
    ])
    expect(findMatches('aaa', 'aa', exact)).toEqual([{ from: 0, to: 2 }])
    expect(findMatches('abababa', 'aba', exact)).toEqual([
      { from: 0, to: 3 },
      { from: 4, to: 7 }
    ])
  })

  it('keeps surrogate pairs whole', () => {
    const text = 'A 😀 smile 😀.'
    expect(slices(text, '😀', exact)).toEqual(['😀', '😀'])
    expect(slices(text, 'smile', word)).toEqual(['smile'])
  })
})

describe('replaceMatches', () => {
  it('inserts the replacement literally: $& $1 $$ $` stay as typed', () => {
    for (const rep of ['$&', '$1', '$$', '$`', "$'", '$<x>', '\\1']) {
      const text = 'cat and cat'
      expect(replaceMatches(text, findMatches(text, 'cat', plain), rep)).toBe(`${rep} and ${rep}`)
    }
  })

  it('splices by index, with replacements longer, shorter and empty', () => {
    const text = 'a cat, a CAT, a dog'
    const ms = findMatches(text, 'cat', plain)
    expect(replaceMatches(text, ms, 'lioness')).toBe('a lioness, a lioness, a dog')
    expect(replaceMatches(text, ms, '')).toBe('a , a , a dog')
    expect(replaceMatches(text, [], 'x')).toBe(text)
  })

  it('replaces non-overlapping matches only', () => {
    expect(replaceMatches('aaa', findMatches('aaa', 'aa', exact), 'b')).toBe('ba')
  })
})

describe('computerText', () => {
  it('is the text the computer keeps: LF line ends, no lone surrogates', () => {
    expect(computerText('a\r\nb\r\n')).toBe('a\nb\n')
    expect(computerText('a\rb')).toBe('a\rb')
    expect(computerText('x\uD83D y \uDE00 z 😀')).toBe('x� y � z 😀')
  })
})

describe('snippet', () => {
  it('shows the match with some text around it, on one line', () => {
    const text = 'First line.\nThe ferry left at dawn and the gulls followed it out.'
    const at = text.indexOf('dawn')
    const s = snippet(text, at, at + 4, 12)
    expect(s.match).toBe('dawn')
    expect(s.before.endsWith('left at ')).toBe(true)
    expect(s.before.startsWith('…')).toBe(true)
    expect(s.after.startsWith(' and the')).toBe(true)
    expect(s.after.endsWith('…')).toBe(true)
    expect(snippet('one\ntwo', 4, 7, 20)).toEqual({ before: 'one ', match: 'two', after: '' })
  })

  it('never cuts a surrogate pair in half', () => {
    const text = '😀😀😀 cat 😀😀😀'
    const at = text.indexOf('cat')
    for (let r = 0; r < 10; r++) {
      const s = snippet(text, at, at + 3, r)
      expect(`${s.before}${s.after}`).not.toMatch(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/)
    }
  })
})

describe('planReplace', () => {
  it('builds the new text, the count and a before and after snippet per change', () => {
    const p = planReplace('The cat sat. The cat ran.', 'cat', plain, 'dog')
    expect(p.text).toBe('The dog sat. The dog ran.')
    expect(p.count).toBe(2)
    expect(p.changes).toHaveLength(2)
    expect(p.changes.at(1).before.match).toBe('cat')
    expect(p.changes.at(1).after.match).toBe('dog')
    expect(p.changes.at(1).after.before.endsWith('The ')).toBe(true)
  })

  it('gives the same snippets when they are asked for later, with text of another length around them', () => {
    const text = `${'A cat and a Cat, then more words. '.repeat(6)}The end, cat`
    const rep = 'big dog'
    const p = planReplace(text, 'cat', plain, rep, 12)
    let shift = 0
    const wanted = findMatches(text, 'cat', plain).map((m) => {
      const at = m.from + shift
      shift += rep.length - (m.to - m.from)
      return { before: snippet(text, m.from, m.to, 12), after: snippet(p.text, at, at + rep.length, 12) }
    })
    expect(wanted).toHaveLength(13)
    expect(p.changes.first().map((c) => ({ before: c.before, after: c.after }))).toEqual(wanted)
  })

  it('makes no snippet until it is asked for (a plan can hold thousands, and few are shown)', () => {
    const p = planReplace('The cat sat.', 'cat', plain, 'dog')
    expect(Object.keys(p.changes.at(0))).not.toContain('before')
    expect(Object.keys(p.changes.at(0))).not.toContain('after')
  })

  it('makes no change when nothing matches', () => {
    const p = planReplace('Nothing here', 'cat', plain, 'dog')
    expect(p).toMatchObject({ text: 'Nothing here', count: 0 })
    expect(p.changes.first()).toEqual([])
  })

  it('gives the text as the computer will save it (the replacement normalised once)', () => {
    const p = planReplace('one cat', 'cat', plain, 'two\r\nlines $&')
    expect(p.text).toBe('one two\nlines $&')
  })

  it('counts a replacement that equals the match as no change', () => {
    expect(planReplace('cat Cat', 'cat', plain, 'cat')).toMatchObject({ text: 'cat cat', count: 1 })
    expect(planReplace('cat', 'cat', exact, 'cat')).toMatchObject({ text: 'cat', count: 0 })
  })
})
