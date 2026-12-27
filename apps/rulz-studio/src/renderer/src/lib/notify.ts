// Errors and short notes go through one handler. App installs the toast version; tests keep the default.
export interface Notifier {
  error(message: string): void
  info(message: string): void
}

let handler: Notifier = {
  error: (message) => console.error(message),
  info: () => undefined
}

export function setNotifier(next: Notifier): void {
  handler = next
}

/** The sentence of an error. Electron wraps a main-process error as "Error invoking remote method '...': Error: <sentence>":
 *  only the sentence is kept. */
export function errorMessage(e: unknown, fallback = 'Something went wrong'): string {
  const raw = e instanceof Error ? e.message : typeof e === 'string' ? e : fallback
  return raw.replace(/^Error invoking remote method '[^']*':\s*(?:Error:\s*)?/, '').trim() || fallback
}

export function notifyError(e: unknown): void {
  handler.error(errorMessage(e))
}

export function notifyInfo(message: string): void {
  handler.info(message)
}

/** Runs an API call; an error becomes a toast and the result is undefined. */
export async function guard<T>(fn: () => Promise<T>): Promise<T | undefined> {
  try {
    return await fn()
  } catch (e) {
    notifyError(e)
    return undefined
  }
}
