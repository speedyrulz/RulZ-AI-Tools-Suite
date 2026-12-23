/**
 * Like Promise.all(items.map(fn)), but at most `limit` calls run at once. The results are in the order of `items`.
 * A call that throws rejects the whole thing, as Promise.all does; the other calls go on by themselves, and the items
 * still waiting are started as they would have been.
 */
export async function mapLimit<T, R>(items: readonly T[], limit: number, fn: (item: T, index: number) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length)
  let next = 0
  const worker = async (): Promise<void> => {
    while (next < items.length) {
      const i = next++
      out[i] = await fn(items[i], i)
    }
  }
  await Promise.all(Array.from({ length: Math.min(Math.max(1, limit), items.length) }, worker))
  return out
}
