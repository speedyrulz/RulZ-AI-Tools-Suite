// What the window and main say to each other about the helper (docs/helper.md).
import type { CommandName } from './commands'

export type HelperServer = 'ollama' | 'lmstudio' | 'llmsuite' | 'openrouter' | 'other'
/** Where a server is: on this PC, in the person's own network, or anywhere else. */
export type HelperPlace = 'pc' | 'network' | 'online'

export interface HelperSetup {
  /** null: not set up. */
  server: HelperServer | null
  /** The address up to and with /v1, without a slash at the end. */
  url: string
  model: string
  /** The model uses the graphics card that renders. */
  sharesCard: boolean
  /** The online server the person agreed to, by its origin. */
  agreed: string | null
}

export type HelperPatch = Partial<Pick<HelperSetup, 'server' | 'url' | 'model' | 'sharesCard'>>

export type HelperEntry =
  | { id: number; kind: 'person' | 'helper'; text: string }
  /** A command, with the app's own sentence about it. */
  | { id: number; kind: 'step'; cmd: CommandName; state: 'running' | 'done' | 'refused' | 'declined'; text: string; /** It is a step of Undo. */ change: boolean }
  /** Something the app says itself, such as a server that does not answer. */
  | { id: number; kind: 'note'; tone: 'info' | 'error'; text: string }

/** A command that waits for a click. */
export interface HelperCard {
  id: number
  cmd: CommandName
  title: string
  /** Lines that say what will happen. */
  lines: string[]
  yes: string
  no: string
}

export interface HelperState {
  setup: HelperSetup
  place: HelperPlace | null
  hasKey: boolean
  /** Models of the server; null: nobody looked yet. */
  models: string[] | null
  looking: boolean
  /** What it is doing now. */
  busy: 'thinking' | 'working' | 'asking' | null
  talk: HelperEntry[]
  card: HelperCard | null
  /** Why nothing can be sent now, in a sentence, or null. fix: what the window offers for it. */
  problem: { text: string; fix: 'setup' | 'agree' | 'key' | null } | null
}

/** Longest message of the person. */
export const HELPER_MOST = 4000
