// A read a page makes once, made again while it fails.
import { ApiError } from './api'
import { backoffMs } from './live'

/**
 * Run `ask` now and, while the component is there and it fails, again after 1, 2, 4 ... 15 seconds: a page opened while the
 * Trainer starts again fills in by itself. A 404 is an answer (the server has no such route), so it is not asked again.
 */
export function askUntilRead<T>(ask: () => Promise<T>, take: (v: T) => void, failed: (e: unknown) => void = () => undefined): () => void {
  let dead = false
  let timer: ReturnType<typeof setTimeout> | null = null
  const go = (attempt: number): void => {
    ask().then(
      (v) => { if (!dead) take(v) },
      (e: unknown) => {
        if (dead) return
        failed(e)
        if (!(e instanceof ApiError && e.status === 404)) timer = setTimeout(() => go(attempt + 1), backoffMs(attempt))
      }
    )
  }
  go(0)
  return () => {
    dead = true
    if (timer != null) clearTimeout(timer)
  }
}
