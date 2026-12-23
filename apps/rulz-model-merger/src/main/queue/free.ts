// Memory before a queued job or a Quantize run on this PC: ask the app's OWN ComfyUI server to unload its models, but only
// when it was started by the app, is running, and has nothing queued or running. The "never /free" rules elsewhere are about
// servers of others and about other prompts' work; they stay true because this is the only caller and it checks all of that first.
import type { ServerState } from '@shared/types'

export interface FreeClient {
  queue(): Promise<{ running: string[]; pending: string[] }>
  free(opts: { unloadModels: boolean; freeMemory: boolean }): Promise<void>
}

/** Frees the own server's memory when it is idle. Resolves true when /free was sent. Never throws. */
export async function freeOwnServerIfIdle(own: () => Pick<ServerState, 'status' | 'url'>, client: (url: string) => FreeClient): Promise<boolean> {
  try {
    const st = own()
    if (st.status !== 'running' || !st.url) return false
    const c = client(st.url)
    const q = await c.queue()
    if (q.running.length || q.pending.length) return false
    await c.free({ unloadModels: true, freeMemory: true })
    return true
  } catch {
    // A failed /free is not a failure of the job.
    return false
  }
}
