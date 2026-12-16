import { describe, expect, it } from 'vitest'
import { joinPrompt, lookNameProblem } from '@shared/looks'
import {
  PROMPT_BATCH_MAX,
  combinationCount,
  expandEvery,
  expandOne,
  expandRandom,
  groupCount,
  parsePattern,
  wildcardLinesProblem,
  wildcardNameProblem,
  type WildcardList
} from '@shared/wildcards'

const lists: WildcardList[] = [
  { id: 'a', name: 'hair', lines: ['red hair', 'black hair', 'blonde hair'] },
  { id: 'b', name: 'Light Source', lines: ['sun', 'moon'] }
]
const parse = (t: string) => parsePattern(t, lists)

describe('parsePattern', () => {
  it('reads braces and list names, keeps the text between', () => {
    const p = parse('a {red|blue} car with __hair__ and __light source__')
    expect(groupCount(p)).toBe(3)
    expect(combinationCount(p)).toBe(2 * 3 * 2)
  })
  it('text without a group has no group', () => {
    expect(groupCount(parse('plain __ text _ here'))).toBe(0)
    expect(groupCount(parse('under__score and __ __'))).toBe(0)
  })
  it.each([
    ['{a|b', 'never closed'],
    ['a } b', 'no { before it'],
    ['{a|{b|c}}', 'not allowed'],
    ['{solo}', 'no | in it'],
    ['{a|__hair__}', 'cannot go inside braces'],
    ['__nope__', 'no wildcard list named "nope"']
  ])('refuses %s with a sentence', (text, part) => {
    expect(() => parse(text)).toThrow(part)
  })
  it('the brace errors say how to turn wildcards off', () => {
    expect(() => parse('{oops')).toThrow('turn wildcards off')
  })
  it('refuses an empty list and a list line holding another wildcard', () => {
    expect(() => parsePattern('__e__', [{ id: 'e', name: 'e', lines: ['  ', ''] }])).toThrow('has no lines')
    expect(() => parsePattern('__e__', [{ id: 'e', name: 'e', lines: ['a {b|c}'] }])).toThrow('cannot hold another wildcard')
  })
  it('matches list names ignoring case', () => {
    expect(groupCount(parse('__LIGHT SOURCE__ __Hair__'))).toBe(2)
  })
})

describe('names and lines', () => {
  it('accepts plain names and refuses the rest', () => {
    for (const ok of ['hair', 'Light Source', 'a-b_c', 'x1', 'é']) expect(wildcardNameProblem(ok), ok).toBeNull()
    for (const bad of ['', ' a', 'a ', '_a', 'a_', 'a__b', 'a|b', 'a{b}', 'x'.repeat(41)]) expect(wildcardNameProblem(bad), bad).not.toBeNull()
  })
  it('checks list lines', () => {
    expect(wildcardLinesProblem(['one', '  ', 'two'])).toBeNull()
    expect(wildcardLinesProblem(['', ' '])).toContain('at least one')
    expect(wildcardLinesProblem(['a {b|c}'])).toContain('Line 1')
    expect(wildcardLinesProblem(['ok', 'has __x__'])).toContain('Line 2')
    expect(wildcardLinesProblem(Array(2001).fill('x'))).toContain('2,000')
    expect(wildcardLinesProblem(['x'.repeat(1001)])).toContain('1,000')
  })
  it('checks look names', () => {
    expect(lookNameProblem('  ')).not.toBeNull()
    expect(lookNameProblem('x'.repeat(61))).not.toBeNull()
    expect(lookNameProblem('Soft light')).toBeNull()
  })
})

describe('random picks', () => {
  const p = parse('{a|b|c} __hair__')
  it('the same seed and index give the same text, other indexes differ somewhere', () => {
    const first = expandRandom(p, 7, 12)
    expect(expandRandom(p, 7, 12)).toEqual(first)
    expect(expandOne(p, 7, 5)).toBe(first[5])
    expect(new Set(first).size).toBeGreaterThan(3)
    expect(expandRandom(p, 8, 12)).not.toEqual(first)
  })
  it('gives pinned picks (a change of the generator would change every saved pattern)', () => {
    expect(expandRandom(p, 7, 4)).toEqual(['b blonde hair', 'b black hair', 'c red hair', 'a red hair'])
    expect(expandRandom(p, 2 ** 40 + 5, 3)).toEqual(['a blonde hair', 'b red hair', 'a red hair'])
  })
  it('a longer batch starts with the shorter one', () => {
    expect(expandRandom(p, 9, 20).slice(0, 5)).toEqual(expandRandom(p, 9, 5))
  })
  it('works with seeds above 2^32', () => {
    const big = 2 ** 40 + 12345
    const a = expandRandom(p, big, 10)
    expect(expandRandom(p, big, 10)).toEqual(a)
    expect(expandRandom(p, big + 2 ** 32, 10)).not.toEqual(a)
    expect(expandRandom(p, 2 ** 53 - 1, 3)).toHaveLength(3)
  })
  it('picks every option about equally often', () => {
    const counts = new Map<string, number>()
    const q = parse('{a|b|c|d}')
    for (let i = 0; i < 4000; i++) counts.set(expandOne(q, 123, i), (counts.get(expandOne(q, 123, i)) ?? 0) + 1)
    for (const o of ['a', 'b', 'c', 'd']) expect(counts.get(o)!).toBeGreaterThan(850)
    for (const o of ['a', 'b', 'c', 'd']) expect(counts.get(o)!).toBeLessThan(1150)
  })
  it('a repeated option counts once', () => {
    const q = parse('{a|a|b}')
    const n = Array.from({ length: 2000 }, (_, i) => expandOne(q, 5, i)).filter((x) => x === 'a').length
    expect(n).toBeGreaterThan(850)
    expect(n).toBeLessThan(1150)
  })
})

describe('every combination', () => {
  it('goes in order, the last group changing fastest', () => {
    expect(expandEvery(parse('{a|b} {x|y|z}'))).toEqual(['a x', 'a y', 'a z', 'b x', 'b y', 'b z'])
  })
  it('drops repeated options', () => {
    expect(expandEvery(parse('{a|a|b}'))).toEqual(['a', 'b'])
  })
  it('allows exactly 64 and refuses more, naming the count', () => {
    expect(PROMPT_BATCH_MAX).toBe(64)
    expect(expandEvery(parse('{1|2|3|4} {1|2|3|4} {1|2|3|4}'))).toHaveLength(64)
    expect(() => expandEvery(parse('{1|2|3|4|5} {1|2|3|4} {1|2|3|4}'))).toThrow('80')
  })
  it('a prompt without a group is one picture', () => {
    expect(expandEvery(parse('just text'))).toEqual(['just text'])
  })
  it('counts big products without overflowing', () => {
    const many = Array(40).fill('{a|b|c|d}').join(' ')
    expect(combinationCount(parse(many))).toBeGreaterThan(64)
  })
})

describe('joinPrompt', () => {
  it('returns the prompt byte for byte when there is nothing to add', () => {
    for (const s of ['  {a|b} __x__  ', 'one\r\ntwo\n', '', ' ']) expect(joinPrompt('', s, '')).toBe(s)
    expect(joinPrompt('  ', ' x ', '\n')).toBe(' x ')
  })
  it('joins with a comma, or a space after a mark, or nothing at a line break', () => {
    expect(joinPrompt('soft light', 'a cat', 'photo')).toBe('soft light, a cat, photo')
    expect(joinPrompt('soft light.', 'a cat', '')).toBe('soft light. a cat')
    expect(joinPrompt('', 'a cat', ', sharp')).toBe('a cat, sharp')
    expect(joinPrompt('', 'a cat', 'second line')).toBe('a cat, second line')
    expect(joinPrompt('line one\n', 'a cat', '')).toBe('line one\na cat')
    expect(joinPrompt('', 'a cat', '\nnext line')).toBe('a cat\nnext line')
  })
})
