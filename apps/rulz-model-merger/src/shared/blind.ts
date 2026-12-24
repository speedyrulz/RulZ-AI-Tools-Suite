// Blind pick: the user votes between two pictures without seeing which settings made them. The votes are kept in
// blind.json next to grid.json; grid.json is never touched by this feature.
import type { GridCellRef } from './grid'

export const BLIND_VERSION = 1

export type BlindResult = 'left' | 'right' | 'tie'

/** One vote: the two cells as they were shown, and which was better. */
export interface BlindVote {
  left: GridCellRef
  right: GridCellRef
  result: BlindResult
}

export interface BlindState {
  /** Done cells whose picture is in the grid's folder. */
  images: GridCellRef[]
  /** The votes that still count (both pictures are the ones that were compared), oldest first. */
  votes: BlindVote[]
  /** Why nothing can be saved (blind.json is from a newer app, or damaged and not movable), or null. */
  problem: string | null
  /** What happened to a damaged blind.json (it was set aside), or null. Voting goes on. */
  notice: string | null
}
