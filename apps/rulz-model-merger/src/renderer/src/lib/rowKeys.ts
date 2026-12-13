// Stable React keys for list rows that are plain objects without an id (the recipes keep their saved shape).
// A key belongs to the row object; an edit makes a new object, so keys are carried over by position when a list
// changes without moving rows.

const keys = new WeakMap<object, string>()
let counter = 0

/** The key of a row, made up on first use. */
export function rowKey(row: object): string {
  let k = keys.get(row)
  if (!k) {
    k = `row-${++counter}`
    keys.set(row, k)
  }
  return k
}

/** After `before` became `after`: a row that was edited in place (replaced by a new object at the same position, the old
 *  object gone from the list) keeps its key. Moved, added and removed rows are untouched. */
export function carryRowKeys<T extends object>(before: readonly T[], after: readonly T[]): void {
  if (before.length !== after.length) return
  for (let i = 0; i < after.length; i++) {
    if (after[i] !== before[i] && !after.includes(before[i]) && !keys.has(after[i])) keys.set(after[i], rowKey(before[i]))
  }
}
