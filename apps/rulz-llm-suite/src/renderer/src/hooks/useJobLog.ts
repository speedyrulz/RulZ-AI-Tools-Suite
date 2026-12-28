import { useCallback, useEffect, useState } from 'react'
import { on } from '../lib/api'
import { appendCapped } from '../lib/auditHelpers'
import { lineBatch } from '../lib/logLines'

const MAX_LINES = 2000

/** The newest output lines of a job in the main process, taken while `listen` is on, and a function that empties the log. */
export function useJobLog(channel: 'quantize:log' | 'adapters:convertLog', listen = true): [lines: string[], clear: () => void] {
  const [lines, setLines] = useState<string[]>([])
  const [batch] = useState(() => lineBatch<string>((add) => setLines((l) => add.reduce((all, line) => appendCapped(all, line, MAX_LINES), l))))
  useEffect(() => {
    if (!listen) return
    const off = on(channel, batch.push)
    return () => {
      off()
      batch.clear()
    }
  }, [channel, listen, batch])
  const clear = useCallback(() => {
    batch.clear()
    setLines([])
  }, [batch])
  return [lines, clear]
}
