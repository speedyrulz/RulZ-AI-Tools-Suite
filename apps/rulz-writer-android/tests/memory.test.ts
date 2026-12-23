import { describe, expect, it } from 'vitest'
import { memoryDb } from '../src/lib/offlineDb'
import { ownText } from '../src/lib/ownText'
import { LazyList } from '../src/lib/search'
import { emptyHistory, HISTORY_CHARS, HISTORY_MAX, recordStep, recordTyping, redoStep, undoStep, type History } from '../src/lib/undo'
import { wordDiff, type DiffPart } from '../src/lib/wordDiff'

// What the app keeps in memory in a smaller form gives the same results as the plain form it replaced.

/** A repeatable random number below `n`. */
function dice(seed: number): (n: number) => number {
  let s = seed
  return (n) => {
    s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff
    return Math.floor((s / 0x80000000) * n)
  }
}

/** Undo as it was: every step a whole text. */
interface Plain {
  past: string[]
  future: string[]
}
function pushPlain(past: string[], text: string): string[] {
  const next = [...past, text]
  let from = Math.max(0, next.length - HISTORY_MAX)
  let chars = 0
  for (let i = next.length - 1; i >= from; i--) {
    chars += next[i].length
    if (chars > HISTORY_CHARS && i < next.length - 1) from = i + 1
  }
  return from ? next.slice(from) : next
}

describe('undo steps kept as differences', () => {
  it('give exactly the texts whole copies would, whatever the edits', () => {
    // Characters that repeat (so the ends overlap), and halves of pairs, which an edit can part.
    const chars = ['a', 'a', 'b', ' ', '\n', '’', '\ud83d', '\ude00', 'é']
    for (let seed = 1; seed <= 60; seed++) {
      const roll = dice(seed)
      const some = (n: number): string => Array.from({ length: n }, () => chars[roll(chars.length)]).join('')
      let text = some(roll(40))
      let h: History = emptyHistory
      let plain: Plain = { past: [], future: [] }
      for (let i = 0; i < 250; i++) {
        const what = roll(10)
        if (what < 6) {
          const at = roll(text.length + 1)
          const next = what === 0 ? some(roll(30)) : text.slice(0, at) + some(roll(4)) + text.slice(at + roll(5))
          if (next !== text) {
            h = roll(2) ? recordStep(h, text, next) : recordTyping(h, text, next, i * 5000)
            plain = { past: pushPlain(plain.past, text), future: [] }
          }
          text = next
        } else if (what < 8) {
          const r = undoStep(h, text)
          expect(r === null).toBe(plain.past.length === 0)
          if (!r) continue
          expect(r.text).toBe(plain.past.at(-1))
          plain = { past: plain.past.slice(0, -1), future: [...plain.future, text] }
          ;({ history: h, text } = r)
        } else {
          const r = redoStep(h, text)
          expect(r === null).toBe(plain.future.length === 0)
          if (!r) continue
          expect(r.text).toBe(plain.future.at(-1))
          plain = { past: pushPlain(plain.past, text), future: plain.future.slice(0, -1) }
          ;({ history: h, text } = r)
        }
        if (i % 25 === 0) expect({ past: h.past, future: h.future }).toEqual(plain)
      }
      expect({ past: h.past, future: h.future }).toEqual(plain)
    }
  })

  it('keep only what differs', () => {
    const scene = 'She walked to the harbour. '.repeat(500)
    let h: History = emptyHistory
    for (let i = 0; i < 50; i++) h = recordStep(h, `${scene}${'x'.repeat(i)}${scene}`, `${scene}${'x'.repeat(i + 1)}${scene}`)
    expect(h.back.older.reduce((n, o) => n + o.middle.length, 0)).toBeLessThan(100)
    expect(h.past[0]).toBe(scene + scene)
  })
})

/** The word diff as it was: the whole table of lengths. */
function wholeTableDiff(before: string, after: string): DiffPart[] {
  if (before === after) return before ? [{ kind: 'same', text: before }] : []
  const a = before.match(/\s+|[^\s]+/g) ?? []
  const b = after.match(/\s+|[^\s]+/g) ?? []
  let start = 0
  while (start < a.length && start < b.length && a[start] === b[start]) start++
  let endA = a.length
  let endB = b.length
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA--
    endB--
  }
  const midA = a.slice(start, endA)
  const midB = b.slice(start, endB)
  const parts: DiffPart[] = []
  const push = (kind: DiffPart['kind'], text: string): void => {
    if (!text) return
    const last = parts[parts.length - 1]
    if (last && last.kind === kind) last.text += text
    else parts.push({ kind, text })
  }
  push('same', a.slice(0, start).join(''))
  const [n, m] = [midA.length, midB.length]
  const table = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1))
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) table[i][j] = midA[i] === midB[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1])
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (midA[i] === midB[j]) {
      push('same', midA[i])
      i++
      j++
    } else if (table[i + 1][j] >= table[i][j + 1]) push('del', midA[i++])
    else push('add', midB[j++])
  }
  while (i < n) push('del', midA[i++])
  while (j < m) push('add', midB[j++])
  push('same', a.slice(endA).join(''))
  return parts
}

describe('the word diff with one bit a cell', () => {
  it('shows exactly what the whole table showed', () => {
    const words = ['the', 'cat', 'sat', 'on', 'a', 'mat', 'she', 'said']
    for (let seed = 1; seed <= 600; seed++) {
      const roll = dice(seed)
      const some = (n: number): string => Array.from({ length: n }, () => words[roll(2 + (seed % 7))]).join(roll(4) ? ' ' : '\n')
      const [before, after] = [some(roll(40)), some(roll(40))]
      expect(wordDiff(before, after)).toEqual(wholeTableDiff(before, after))
    }
  })
})

describe('the smaller forms', () => {
  it('a piece of its own is the same text', () => {
    for (const s of ['', 'a', ' a ', 'A longer line of the draft.\n', '\ud83d', '’\ude00x'.repeat(9)]) expect(ownText(s)).toBe(s)
  })

  it('a lazy list gives its first items, or all of them', () => {
    const list = new LazyList(3, (i) => i * 10)
    expect(list.first(2)).toEqual([0, 10])
    expect(list.first(9)).toEqual([0, 10, 20])
    expect(list.first()).toEqual([0, 10, 20])
    expect(new LazyList(0, (i) => i).first()).toEqual([])
  })

  it('the copies are made into something one by one, in the order of their keys', async () => {
    const db = memoryDb()
    for (const [k, v] of [['f\nb', 2], ['f\na', 1], ['g\na', 9]] as const) await db.put(k, { v })
    expect(await db.map('f\n', (key, { v }: { v: number }) => `${key}=${v}`)).toEqual(['f\na=1', 'f\nb=2'])
    expect(await db.map('x', (key) => key)).toEqual([])
    await expect(db.map('f\n', () => { throw new Error('damaged') })).rejects.toThrow('damaged')
  })
})
