import { describe, expect, it } from 'vitest'
import type { NovelAction } from '../src/shared/novel'
import type { WritingJob } from '../src/shared/phone'
import { breakChange, choose, partsOf, partWith, regionOf, splitParagraphs, splitRegion, splitSentences, type Parts } from '../src/lib/partial'
import { wordDiff, type DiffPart } from '../src/lib/wordDiff'

// Keeping parts of an AI result: the five rules of docs/PLAN-ten-features.md (F4), with random texts, places and ticks.

/** As the computer has it (applyResult in the desktop's src/shared/novelRun.ts). */
function applyResult(action: NovelAction, text: string, cursor: number, selection: { from: number; to: number } | null, generated: string): string {
  const gen = generated.trim()
  if (action === 'draftScene') return gen
  if ((action === 'rewrite' || action === 'expand' || action === 'condense') && selection) return text.slice(0, selection.from) + gen + text.slice(selection.to)
  const before = text.slice(0, cursor)
  const after = text.slice(cursor)
  const lead = before.length === 0 || before.endsWith('\n\n') ? '' : before.endsWith('\n') ? '\n' : '\n\n'
  const tail = after.length === 0 ? '' : after.startsWith('\n\n') ? '' : after.startsWith('\n') ? '\n' : '\n\n'
  return before + lead + gen + tail + after
}

function random(seed: number) {
  let a = seed
  const next = (): number => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const int = (n: number): number => Math.floor(next() * n)
  return { int, pick: <T>(list: readonly T[]): T => list[int(list.length)], chance: (p: number): boolean => next() < p }
}
type Random = ReturnType<typeof random>

const SENTENCES = [
  'Mara ran.', 'The lamps went out!', 'Who was there?', '“Go. Now. Please,” she said.', '"Stop!" he cried.', 'Mr. Smith met Dr. J. R. Hall at 5 p.m. sharp.',
  'Well... maybe.', 'She waited…', '“Never.”', '你好。', '“他来了。”她说。', '「行こう。」と彼は言った。', 'なぜ？', 'Rain fell 🌧️.', '👩‍👩‍👧 waved.', 'No full stop here', '— Quoi ? — Rien.',
  '« Viens. Vite. » dit-il.', '„Komm. Jetzt.“ Er ging.', '*Really?* Yes.', '***', 'e.g. this one.', 'It cost $3.50.', '"An open quote. And more.'
]
const sentences = (r: Random, max: number, eol: string): string => {
  let out = ''
  const n = 1 + r.int(max)
  for (let i = 0; i < n; i++) out += r.pick(SENTENCES) + (i < n - 1 ? r.pick([' ', ' ', ' ', '  ', eol, eol + eol, eol + eol, eol + '  ' + eol + '   ', '\u3000']) : '')
  return out
}
/** Another version of a passage: sentences changed, left out and added. */
const reworked = (r: Random, text: string): string =>
  splitSentences(text).map((s) => (r.chance(0.3) ? r.pick(SENTENCES) + (/\s+$/.exec(s)?.[0] ?? ' ') : r.chance(0.15) ? '' : r.chance(0.15) ? s + (/\s$/.test(s) ? '' : ' ') + r.pick(SENTENCES) + ' ' : s)).join('')

const ACTIONS: NovelAction[] = ['continue', 'dialogue', 'draftScene', 'rewrite', 'expand', 'condense']
const PASSAGE: NovelAction[] = ['rewrite', 'expand', 'condense']

interface Case {
  original: string
  cursor: number
  selection: { from: number; to: number } | null
  parts: Parts
}
function makeCase(r: Random, action: NovelAction): Case {
  const eol = r.chance(0.25) ? '\r\n' : '\n'
  const blank = r.pick(['', '', '\n', '  \n\n'])
  const original = (action === 'draftScene' && r.chance(0.7)) || r.chance(0.05) ? blank : r.pick(['', '\n', '  ']) + sentences(r, 8, eol) + r.pick(['', '', eol, eol + eol, eol + eol + eol])
  const at = (): number => r.pick([0, original.length, r.int(original.length + 1), r.int(original.length + 1)])
  let selection: Case['selection'] = null
  if (PASSAGE.includes(action)) {
    const [x, y] = [at(), at()].sort((a, b) => a - b)
    selection = x === y ? { from: 0, to: Math.max(1, original.length) } : { from: x, to: y }
  } else if (r.chance(0.2)) selection = { from: 0, to: at() }
  const cursor = at()
  const written = selection && PASSAGE.includes(action) && r.chance(0.85) ? reworked(r, original.slice(selection.from, selection.to)) : sentences(r, 7, eol)
  const generated = r.pick(['', '\n', ' ']) + (written.trim() || 'Something.') + r.pick(['', '\n\n'])
  const sel = selection && { from: Math.min(selection.from, original.length), to: Math.min(selection.to, original.length) }
  const alt = { text: applyResult(action, original, cursor, sel, generated), generated, seed: 1 }
  const request = { folder: 'F', action, sceneId: 's', baseHash: 'h', cursor, selection, note: '' } as WritingJob['request']
  return { original, cursor, selection: sel, parts: partsOf(request, alt, original) }
}
const outcome = (c: Case, ticks: boolean[]) => choose(c.parts, { off: ticks.flatMap((t, i) => (t ? [] : [i])), of: ticks.length })
/** Every choice when there are few parts, else a number of random ones. */
function choices(r: Random, count: number): boolean[][] {
  if (count <= 6) return Array.from({ length: 2 ** count }, (_, n) => Array.from({ length: count }, (_, i) => !!(n & (1 << i))))
  return [Array(count).fill(true), Array(count).fill(false), ...Array.from({ length: 40 }, () => Array.from({ length: count }, () => r.chance(0.5)))]
}
/** Longest run of line ends, white space between them included. */
const breaks = (s: string): number => Math.max(0, ...(s.match(/\s+/g) ?? []).map((w) => (w.match(/\n/g) ?? []).length))
/** Places where a sentence starts right after another, with nothing between. */
const glued = (s: string): string[] => s.match(/[.!?…”"»“*][A-Z][a-z]/g) ?? []

describe.each(ACTIONS)('choosing parts of %s', (action) => {
  it('keeps the rules with random texts, places and ticks', () => {
    let split = 0
    for (let seed = 1; seed <= 1500; seed++) {
      const r = random(seed * 7919 + ACTIONS.indexOf(action))
      const c = makeCase(r, action)
      const { parts, original } = c
      const where = `seed ${seed}`
      expect(parts.region, where).not.toBeNull()
      // Untouched: what Accept gives today.
      expect(choose(parts, undefined).text, where).toBe(parts.alt.text)
      if (action === 'draftScene' && original.trim()) expect(parts.split, where).toBeNull()
      if (!parts.split) continue
      split++
      const region = parts.region!
      const count = parts.split.count
      expect(count, where).toBeGreaterThan(1)
      const most = Math.max(breaks(original), breaks(parts.alt.text))
      const known = new Set([...glued(original), ...glued(parts.alt.text), ...glued(region.gen), ...glued(region.old)])
      for (const ticks of choices(r, count)) {
        const { text, part } = outcome(c, ticks)
        const on = ticks.filter(Boolean).length
        if (on === count) expect(text, where).toBe(parts.alt.text)
        if (on === 0) {
          expect(text, where).toBe(original)
          continue
        }
        if (action !== 'draftScene') {
          const from = c.selection && PASSAGE.includes(action) ? c.selection.from : c.cursor
          const to = c.selection && PASSAGE.includes(action) ? c.selection.to : c.cursor
          expect(text.startsWith(original.slice(0, from)), where).toBe(true)
          expect(text.endsWith(original.slice(to)), where).toBe(true)
        }
        expect(breaks(text), where).toBeLessThanOrEqual(most)
        if (on < count) for (const g of glued(part)) expect(known.has(g), `${where}: ${g}`).toBe(true)
        if (parts.split.kind === 'paragraphs') {
          // Exactly the ticked paragraphs, in order, each apart from the next.
          expect(splitParagraphs(part).map((p) => p.text), where).toEqual(parts.split.paragraphs.filter((_, i) => ticks[i]).map((p) => p.text))
        } else {
          // Exactly the sentences of the ticked and unticked sides, nothing lost and nothing twice.
          const sides = parts.split.stretches.map((s) => (s.part === null || ticks[s.part] ? s.new : s.old)).join('')
          // The white space around the old passage stays, except when everything is taken.
          const [, head, tail] = /^(\s*)[^]*?(\s*)$/.exec(region.old)!
          if (on < count) expect(part, where).toBe(head + sides + tail)
        }
      }
    }
    expect(split).toBeGreaterThan(200)
  })
})

describe('what can’t be split', () => {
  const request = (over: object) => ({ folder: 'F', action: 'continue', sceneId: 's', baseHash: 'h', cursor: 0, selection: null, note: '', ...over }) as WritingJob['request']
  it('is taken as a whole when the text does not add up, or is not known', () => {
    const alt = { text: 'Other.\n\nA.\n\nB.', generated: 'A.\n\nB.', seed: 1 }
    for (const original of ['Scene.', null]) {
      const parts = partsOf(request({ cursor: 6 }), alt, original)
      expect(parts).toMatchObject({ region: null, split: null })
      expect(choose(parts, { off: [0], of: 2, edit: 'x' })).toMatchObject({ text: alt.text, edited: false })
    }
    expect(regionOf(request({ action: 'rewrite' }), alt, 'Scene.')).toBeNull()
  })
  it('a draft over text is one piece, a draft of a blank scene is not', () => {
    const alt = { text: 'A.\n\nB.', generated: 'A.\n\nB.', seed: 1 }
    expect(partsOf(request({ action: 'draftScene' }), alt, 'Old.').split).toBeNull()
    expect(partsOf(request({ action: 'draftScene' }), alt, ' \n').split?.count).toBe(2)
  })
  it('one changed place needs no ticks', () => {
    const original = 'One. Two. Three.'
    const alt = { text: 'One. Zwei. Three.', generated: 'One. Zwei. Three.', seed: 1 }
    expect(partsOf(request({ action: 'rewrite', selection: { from: 0, to: original.length } }), alt, original).split).toBeNull()
  })
  it('ticks counted for another number of parts are not used', () => {
    const alt = { text: 'A.\n\nB.', generated: 'A.\n\nB.', seed: 1 }
    expect(choose(partsOf(request({}), alt, ''), { off: [0], of: 3 }).text).toBe('A.\n\nB.')
  })
})

describe('a choice in plain texts', () => {
  const run = (action: NovelAction, original: string, generated: string, at: { cursor?: number; selection?: { from: number; to: number } }): Case => {
    const cursor = at.cursor ?? 0
    const selection = at.selection ?? null
    const alt = { text: applyResult(action, original, cursor, selection, generated), generated, seed: 1 }
    return { original, cursor, selection, parts: partsOf({ folder: 'F', action, sceneId: 's', baseHash: 'h', cursor, selection, note: '' }, alt, original) }
  }
  it('keeps two of four paragraphs', () => {
    const c = run('continue', 'Before.\nAfter.', 'One.\n\nTwo.\n\nThree.\n\nFour.', { cursor: 7 })
    expect(outcome(c, [true, false, true, false]).text).toBe('Before.\n\nOne.\n\nThree.\n\nAfter.')
  })
  it('keeps the old sentence where a tick is taken away, and drops an addition', () => {
    const original = 'She ran. It rained. He slept. Nobody came.'
    const c = run('expand', original, 'She sprinted. It rained. He slept. The cat did too. Nobody came.', { selection: { from: 0, to: original.length } })
    expect(c.parts.split).toMatchObject({ kind: 'sentences', count: 2 })
    expect(outcome(c, [false, true]).text).toBe('She ran. It rained. He slept. The cat did too. Nobody came.')
    expect(outcome(c, [true, false]).text).toBe('She sprinted. It rained. He slept. Nobody came.')
  })
  it('keeps a removed sentence and the paragraph break after it', () => {
    const original = 'A one. B two.\n\nC three. D four.'
    const c = run('condense', original, 'A one.\n\nC three. D five.', { selection: { from: 0, to: original.length } })
    expect(outcome(c, [false, true]).text).toBe('A one. B two.\n\nC three. D five.')
    expect(outcome(c, [true, false]).text).toBe('A one.\n\nC three. D four.')
  })
  it('keeps the line breaks at the end of the selection unless everything is taken', () => {
    const original = 'One. Two. Three.\n\nNext.'
    const c = run('rewrite', original, 'Eins. Two. Drei.', { selection: { from: 0, to: 18 } })
    expect(outcome(c, [true, false]).text).toBe('Eins. Two. Three.\n\nNext.')
    expect(outcome(c, [false, true]).text).toBe('One. Two. Drei.\n\nNext.')
  })
  it('puts text typed by hand in the same place; a blank one changes nothing', () => {
    const c = run('continue', 'Before. After.', 'One.\n\nTwo.', { cursor: 7 })
    expect(choose(c.parts, { off: [0], of: 2, edit: 'Mine.' })).toMatchObject({ text: 'Before.\n\nMine.\n\n After.', edited: true, ticked: 'Two.' })
    expect(choose(c.parts, { off: [], of: 2, edit: ' \n' })).toMatchObject({ text: 'Before. After.', unchanged: true })
    const r = run('rewrite', 'One. Two.', 'Eins.', { selection: { from: 0, to: 4 } })
    expect(choose(r.parts, { off: [], of: 0, edit: 'Uno.' }).text).toBe('Uno. Two.')
    const d = run('draftScene', 'Old.', 'New.', {})
    expect(choose(d.parts, { off: [], of: 0, edit: 'Mine.' }).text).toBe('Mine.')
  })
  it('a result equal to the scene changes nothing', () => {
    expect(choose(run('rewrite', 'One. Two.', 'One.', { selection: { from: 0, to: 4 } }).parts, undefined).unchanged).toBe(true)
  })
})

describe('sentences', () => {
  it('joined are the text again, whatever it is', () => {
    const chars = [...'aZ .!?…"“”„«»「」。！？\n\r\t\u3000’\'—🌧é1']
    for (let seed = 1; seed <= 3000; seed++) {
      const r = random(seed)
      const text = Array.from({ length: r.int(40) }, () => r.pick(chars)).join('')
      expect(splitSentences(text).join('')).toBe(text)
      expect(splitParagraphs(text).map((p) => p.text + p.gap).join('')).toBe(text)
    }
  })
  it('end where a reader sees the end', () => {
    const split = (s: string): string[] => splitSentences(s).map((x) => x.trim())
    expect(split('He ran. She hid! Why? Because…  So.')).toEqual(['He ran.', 'She hid!', 'Why?', 'Because…', 'So.'])
    expect(split('Mr. Smith saw J. R. Hall. He left, e.g. early.')).toEqual(['Mr. Smith saw J. R. Hall.', 'He left, e.g. early.'])
    expect(split('“Go. Now!” she said. "No." He sat.')).toEqual(['“Go. Now!” she said.', '"No."', 'He sat.'])
    expect(split('Well... maybe. Hm... No.')).toEqual(['Well... maybe.', 'Hm...', 'No.'])
    expect(split('你好。再见！他说：「走吧。快。」然后走了。')).toEqual(['你好。', '再见！', '他说：「走吧。快。」然后走了。'])
    expect(split('One line\nAnother line\n\nA third')).toEqual(['One line', 'Another line', 'A third'])
  })
})

describe('the word diff', () => {
  /** As it was before its comparison was made reusable. */
  function before(a0: string, b0: string): DiffPart[] {
    if (a0 === b0) return a0 ? [{ kind: 'same', text: a0 }] : []
    const a = a0.match(/\s+|[^\s]+/g) ?? []
    const b = b0.match(/\s+|[^\s]+/g) ?? []
    let start = 0
    while (start < a.length && start < b.length && a[start] === b[start]) start++
    let endA = a.length
    let endB = b.length
    while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
      endA--
      endB--
    }
    const x = a.slice(start, endA)
    const y = b.slice(start, endB)
    const parts: DiffPart[] = []
    const push = (kind: DiffPart['kind'], text: string): void => {
      if (!text) return
      const last = parts[parts.length - 1]
      if (last && last.kind === kind) last.text += text
      else parts.push({ kind, text })
    }
    push('same', a.slice(0, start).join(''))
    const len = Array.from({ length: x.length + 1 }, () => new Array<number>(y.length + 1).fill(0))
    for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--) len[i][j] = x[i] === y[j] ? len[i + 1][j + 1] + 1 : Math.max(len[i + 1][j], len[i][j + 1])
    let i = 0
    let j = 0
    while (i < x.length && j < y.length) {
      if (x[i] === y[j]) {
        push('same', x[i])
        i++
        j++
      } else if (len[i + 1][j] >= len[i][j + 1]) push('del', x[i++])
      else push('add', y[j++])
    }
    while (i < x.length) push('del', x[i++])
    while (j < y.length) push('add', y[j++])
    push('same', a.slice(endA).join(''))
    return parts
  }
  it('gives the same as before', () => {
    const words = ['a', 'b', 'c', 'the', ' ', '  ', '\n']
    for (let seed = 1; seed <= 2000; seed++) {
      const r = random(seed)
      const text = (): string => Array.from({ length: r.int(25) }, () => r.pick(words)).join('')
      const [a, b] = [text(), text()]
      expect(wordDiff(a, b)).toEqual(before(a, b))
    }
  })
  it('over the size cap a passage is not split', () => {
    const many = (w: string): string => Array.from({ length: 2100 }, (_, i) => `${w}${i} x.`).join(' ')
    const old = `Start. ${many('A')} End.`
    const gen = `Begin. ${many('B')} End.`
    const region = regionOf({ action: 'rewrite', cursor: 0, selection: { from: 0, to: old.length } }, { text: gen, generated: gen }, old)!
    expect(splitRegion(region)).toBeNull()
    expect(wordDiff(old, gen).map((p) => p.kind)).toContain('del')
  })
  it('partWith without ticks given takes everything', () => {
    const region = regionOf({ action: 'continue', cursor: 0, selection: null }, { text: 'A.\n\nB.', generated: 'A.\n\nB.' }, '')!
    expect(partWith(region, splitRegion(region)!, [])).toBe('A.\n\nB.')
  })
})

describe('single quotation marks', () => {
  it('no sentence ends inside speech, and an apostrophe is no quotation mark', () => {
    expect(splitSentences('‘Stop. Wait. Run.’ He did. She stayed.')).toEqual(['‘Stop. Wait. Run.’ ', 'He did. ', 'She stayed.'])
    expect(splitSentences("'Stop. Don't. Run.' He did. She stayed.")).toEqual(["'Stop. Don't. Run.' ", 'He did. ', 'She stayed.'])
    expect(splitSentences('It’s late. The dogs’ bowl was empty. He’d gone.')).toEqual(['It’s late. ', 'The dogs’ bowl was empty. ', 'He’d gone.'])
  })
  it('a change that only moves a line break says so', () => {
    expect(breakChange('A one.\n\n', 'A one. ')).toBe('No line break after this')
    expect(breakChange('A one. ', 'A two.\n\n')).toBe('Line break after this')
    expect(breakChange('A one. ', 'A two. ')).toBe('')
    expect(breakChange('A one.\n\n', '')).toBe('')
  })
})
