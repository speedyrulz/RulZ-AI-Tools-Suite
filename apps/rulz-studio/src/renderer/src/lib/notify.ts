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

export function errorMessage(e: unknown): string {
  if (e instanceof Error) return e.message
  return typeof e === 'string' ? e : 'Something went wrong'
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
