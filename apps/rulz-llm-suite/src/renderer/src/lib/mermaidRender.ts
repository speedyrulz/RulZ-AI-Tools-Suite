// The window's side of drawing a Mermaid diagram: one worker, one diagram at a time. Mermaid (5 MB) is only loaded by the worker, for the first one.
import type { DrawnSvg, DrawReply, DrawRequest } from './mermaidDraw'

export const DRAW_LIMIT_MS = 5000
export const IDLE_MS = 60_000
/** The smallest scale a diagram is shown at. Its words are 10 to 14 pixels high, and could not be read in a smaller one. */
export const MIN_SCALE = 0.7

/** The CSS width of a diagram: what fits in the block and in 70% of the window's height, but never too small to read. The block scrolls then. */
export const shownWidth = (width: number, height: number): string => `max(${width * MIN_SCALE}px, min(${width}px, 100%, ${(70 * width) / height}vh))`

let worker: Worker | null = null
let idle: ReturnType<typeof setTimeout> | undefined
let queue: Promise<unknown> = Promise.resolve()

function stop(): void {
  clearTimeout(idle)
  worker?.terminate()
  worker = null
}

function drawNow(request: DrawRequest, signal: AbortSignal): Promise<DrawnSvg> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted()
    clearTimeout(idle)
    const w = (worker ??= new Worker(new URL('./mermaid.worker.ts', import.meta.url), { type: 'module' }))
    const settle = (): void => {
      clearTimeout(limit)
      signal.removeEventListener('abort', onAbort)
      w.onmessage = w.onerror = null
    }
    const fail = (reason: unknown): void => {
      settle()
      stop()
      reject(reason)
    }
    const onAbort = (): void => fail(signal.reason)
    const limit = setTimeout(() => fail(new Error('This diagram took too long to draw.')), DRAW_LIMIT_MS)
    signal.addEventListener('abort', onAbort)
    w.onerror = () => fail(new Error('This diagram could not be drawn.'))
    w.onmessage = ({ data }: MessageEvent<DrawReply>) => {
      settle()
      idle = setTimeout(stop, IDLE_MS)
      if ('error' in data) reject(new Error(data.error))
      else resolve(data)
    }
    w.postMessage(request)
  })
}

/** Draws a diagram after the ones asked for before it. An abort stops it, also while it is being drawn. */
export function drawMermaid(request: DrawRequest, signal: AbortSignal): Promise<DrawnSvg> {
  const drawn = queue.then(() => drawNow(request, signal))
  queue = drawn.catch(() => undefined)
  return drawn
}
