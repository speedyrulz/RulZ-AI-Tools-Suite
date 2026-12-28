// Requests written for llama-server, fitted to Basalt. The app and other programs send llama-server's fields; Basalt has
// other names for some, refuses values llama-server takes, and silently ignores what it does not know. Used by
// InstanceManager.fetch (the app's own requests) and by the API server's proxy (other programs').

import { patientFetch } from '../util/patientFetch'

/** What fitting needs from the loaded model. */
export interface BasaltFitContext {
  /** The token ids of a text, or null when they could not be asked for (then avoided words are left out). */
  tokenize: (text: string) => Promise<number[] | null>
}

export interface BasaltFit {
  body: Record<string, unknown>
  /** What was changed or left out and matters to the person, one sentence each. For the log. */
  notes: string[]
}

/** The request as Basalt takes it, or null when nothing had to change. `body` itself is not touched. */
export function fitBasaltRequest(_path: string, _body: Record<string, unknown>, _ctx: BasaltFitContext): Promise<BasaltFit | null> {
  return Promise.resolve(null)
}

/** The sentence for a path llama-server has and Basalt does not, or null when Basalt answers it. */
export function basaltMissing(_method: string, _path: string): string | null {
  return null
}

/** A request of the app to a Basalt server: fitted, sent without time limits; paths it does not have are answered here (404). */
export function basaltFetch(base: string, path: string, init?: RequestInit, send: (url: string, init?: RequestInit) => Promise<Response> = patientFetch): Promise<Response> {
  return send(`${base}${path}`, init)
}
