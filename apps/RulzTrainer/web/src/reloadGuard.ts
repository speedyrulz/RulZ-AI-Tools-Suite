// A 401 or a WebSocket close 4401 means the page's token is unknown (the server restarted): reload to get a new one,
// at most once per 30 s so a broken server does not cause a reload loop.

export const RELOAD_KEY = 'rulz.reloadAt'
export const RELOAD_GAP_MS = 30_000

interface Store { getItem(k: string): string | null; setItem(k: string, v: string): void }

export function reloadOnce(now: number, store: Store | null, reload: () => void): boolean {
  let last = 0
  try {
    last = Number(store?.getItem(RELOAD_KEY) ?? 0) || 0
  } catch {
    return false // cannot read the last reload's time: a reload might be the next of a loop, so do not reload
  }
  if (last && now - last < RELOAD_GAP_MS && now >= last) return false
  try {
    if (!store) return false
    store.setItem(RELOAD_KEY, String(now))
  } catch {
    return false // cannot remember the time, so a reload loop could not be stopped: do not reload
  }
  reload()
  return true
}
