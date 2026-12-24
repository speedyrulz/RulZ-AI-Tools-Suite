// A small word diff for showing what an alternative changes: text split into words and spaces, matched with a
// longest common subsequence. Big inputs fall back to "everything replaced" so the phone never stalls.

export interface DiffPart {
  kind: 'same' | 'add' | 'del'
  text: string
}

const MAX_CELLS = 4_000_000

function tokens(text: string): string[] {
  return text.match(/\s+|[^\s]+/g) ?? []
}

/** A run of tokens that both lists have, that only the first has, or that only the second has. */
export interface DiffRun<T> {
  kind: DiffPart['kind']
  items: T[]
}

/** Matches two lists by their longest common subsequence. `tooBig`: over the size cap, so the middle is all replaced. */
export function diffTokens<T>(a: readonly T[], b: readonly T[]): { runs: DiffRun<T>[]; tooBig: boolean } {
  // Trim what both ends share first; it is most of a typical edit and keeps the table small.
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
  const runs: DiffRun<T>[] = []
  const pushAll = (kind: DiffPart['kind'], items: readonly T[]): void => {
    if (!items.length) return
    const last = runs[runs.length - 1]
    if (last && last.kind === kind) for (const item of items) last.items.push(item)
    else runs.push({ kind, items: [...items] })
  }
  const push = (kind: DiffPart['kind'], item: T): void => {
    const last = runs[runs.length - 1]
    if (last && last.kind === kind) last.items.push(item)
    else runs.push({ kind, items: [item] })
  }
  const tooBig = (midA.length + 1) * (midB.length + 1) > MAX_CELLS
  pushAll('same', a.slice(0, start))
  if (tooBig) {
    pushAll('del', midA)
    pushAll('add', midB)
  } else {
    const n = midA.length
    const m = midB.length
    // The way back needs one bit of each cell (go down, or right); the lengths themselves only those of the row below. A
    // whole table of lengths takes 32 times as much, 16 MB at the most.
    const down = new Uint8Array((n * m + 7) >> 3)
    let row = new Uint32Array(m + 1)
    let below = new Uint32Array(m + 1)
    for (let i = n - 1; i >= 0; i--) {
      ;[row, below] = [below, row]
      for (let j = m - 1; j >= 0; j--) {
        if (below[j] >= row[j + 1]) down[(i * m + j) >> 3] |= 1 << ((i * m + j) & 7)
        row[j] = midA[i] === midB[j] ? below[j + 1] + 1 : Math.max(below[j], row[j + 1])
      }
    }
    let i = 0
    let j = 0
    while (i < n && j < m) {
      if (midA[i] === midB[j]) {
        push('same', midA[i])
        i++
        j++
      } else if (down[(i * m + j) >> 3] & (1 << ((i * m + j) & 7))) {
        push('del', midA[i++])
      } else {
        push('add', midB[j++])
      }
    }
    pushAll('del', midA.slice(i))
    pushAll('add', midB.slice(j))
  }
  pushAll('same', a.slice(endA))
  return { runs, tooBig }
}

export function wordDiff(before: string, after: string): DiffPart[] {
  if (before === after) return before ? [{ kind: 'same', text: before }] : []
  return diffTokens(tokens(before), tokens(after)).runs.map((r) => ({ kind: r.kind, text: r.items.join('') }))
}

/** True when the diff is only additions (a Continue): then the new text can be shown alone. */
export function onlyAdditions(parts: DiffPart[]): boolean {
  return parts.every((p) => p.kind !== 'del')
}

/**
 * Shortens long unchanged stretches to their ends, so a change in a long scene shows with a little context
 * around it. A cut stretch becomes a 'same' part holding the ends and an ellipsis in the middle.
 */
export function trimContext(parts: DiffPart[], keep = 120): DiffPart[] {
  return parts.map((p, i) => {
    if (p.kind !== 'same' || p.text.length <= keep * 2 + 20) return p
    const first = i === 0
    const last = i === parts.length - 1
    const head = first ? '' : p.text.slice(0, keep).trimEnd()
    const tail = last ? '' : p.text.slice(p.text.length - keep).trimStart()
    return { kind: 'same', text: `${head}${head ? ' ' : ''}…${tail ? ' ' : ''}${tail}` }
  })
}
