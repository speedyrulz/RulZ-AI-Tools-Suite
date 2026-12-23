import { memo, useEffect, useMemo, useState } from 'react'
import { textBlocks } from '../lib/textBlocks'

const Block = memo(function Block({ text }: { text: string }) {
  return <span className="block">{text}</span>
})

/** Preformatted text that grows at the end (command output, thoughts): only its last block is laid out again. */
export const TextBlocks = memo(function TextBlocks({ text }: { text: string }) {
  const blocks = useMemo(() => textBlocks(text), [text])
  return blocks.map((b, i) => <Block key={i} text={b} />)
})

/**
 * How many of `total` pieces of a long list to show: one at first, then one more at a time, so opening it never
 * blocks the page. Starts over when `source` changes.
 */
export function useGrowing(total: number, source: unknown): number {
  const [grown, setGrown] = useState({ source, n: 1 })
  const n = grown.source === source ? grown.n : 1
  useEffect(() => {
    if (n >= total) return
    const timer = setTimeout(() => setGrown({ source, n: n + 1 }), 16)
    return () => clearTimeout(timer)
  }, [n, total, source])
  return Math.min(n, total)
}
