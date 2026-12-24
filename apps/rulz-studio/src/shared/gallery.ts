// What the window's Gallery asks for on top of types.ts. It stands apart because RulZ Render for Android keeps an exact
// copy of types.ts, and none of this is open to the phone.
import type { LibraryQuery } from './types'

export interface GalleryQuery extends LibraryQuery {
  /** Only the pictures queued together in this batch. */
  batchId?: string
}

/** The copies RulZ Image Tournament was given: <libraryDir>\Tournament. Never cleared by RulZ Render. */
export interface TournamentFolder {
  path: string
  files: number
  bytes: number
}
