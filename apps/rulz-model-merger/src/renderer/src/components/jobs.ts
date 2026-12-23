// Small things the job cards share.
import { useEffect, useState } from 'react'
import { toast } from 'sonner'

/** Current time, ticking every second while `active`. */
export function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [active])
  return now
}

/** Copies text; `done` is the message when it worked. */
export function copyText(text: string, done = 'Copied'): void {
  navigator.clipboard.writeText(text).then(
    () => toast.success(done),
    () => toast.error('Could not copy.')
  )
}
