// Runs the built-in grep in a worker thread, so a regular expression a model wrote that takes forever (such as "(a+)+b" on a
// long line) can only stall its own thread: the app ends the thread when the time is up or the call is stopped.
// Kept free of the worker's own file (the main process passes its path in) so tests can load this file.
import { Worker } from 'node:worker_threads'

export const GREP_HARD_LIMIT_MS = 20_000

export interface GrepRunOptions {
  /** The built worker file (out/main/grepWorker.js). */
  workerPath: string
  /** Wall-clock limit for the whole call (tests lower it). */
  timeoutMs?: number
}

export const GREP_TOO_SLOW = (ms: number): string =>
  `grep was stopped after ${Math.round(ms / 1000)} s; a regular expression may be too slow. Try plain text, or a narrower folder.`

/** One worker thread per call. Resolves with the tool's answer; a timeout, a stop or a crash is an answer too, never a rejection. */
export function runGrepInWorker(args: Record<string, unknown>, signal: AbortSignal | undefined, opts: GrepRunOptions): Promise<{ text: string; isError: boolean }> {
  const timeoutMs = opts.timeoutMs ?? GREP_HARD_LIMIT_MS
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve({ text: 'The tool call was stopped.', isError: true })
    let worker: Worker
    try {
      worker = new Worker(opts.workerPath, { workerData: args, resourceLimits: { maxOldGenerationSizeMb: 1024, maxYoungGenerationSizeMb: 64, stackSizeMb: 4 } })
    } catch (e) {
      return resolve({ text: `grep could not start: ${(e as Error).message}`, isError: true })
    }
    let done = false
    const finish = (r: { text: string; isError: boolean }): void => {
      if (done) return
      done = true
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      void worker.terminate()
      resolve(r)
    }
    const onAbort = (): void => finish({ text: 'The tool call was stopped.', isError: true })
    const timer = setTimeout(() => finish({ text: GREP_TOO_SLOW(timeoutMs), isError: true }), timeoutMs)
    timer.unref()
    signal?.addEventListener('abort', onAbort, { once: true })
    worker.on('message', (m: { text: string; isError: boolean }) => finish(m))
    worker.on('error', (e: Error & { code?: string }) =>
      finish({ text: e.code === 'ERR_WORKER_OUT_OF_MEMORY' ? 'grep needed more memory than a search may use, so it was stopped. Try a narrower folder.' : `grep failed: ${e.message}`, isError: true })
    )
    worker.on('exit', (code) => finish({ text: `grep stopped unexpectedly (code ${code}).`, isError: true }))
  })
}
