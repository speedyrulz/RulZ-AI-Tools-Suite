// Undo and redo for what can be changed by hand: the boxes, the shots and what TaoMate and Real skin are told.
import type { Project } from '@shared/types'

export type Snapshot = Pick<Project, 'cuts' | 'skipped' | 'boxes' | 'taomate' | 'skin'>

export const snapshotOf = (p: Project): Snapshot => ({ cuts: p.cuts, skipped: p.skipped, boxes: p.boxes, taomate: p.taomate, skin: p.skin })

const LIMIT = 100
/** Changes of one kind that come one after the other within this time are one step, such as typing or moving a slider. */
const TOGETHER = 1000

export class History {
  private past: Snapshot[] = []
  private future: Snapshot[] = []
  private tag: string | null = null
  private at = 0

  /** Keeps what was there before a change. `tag`: names the kind of change; one that starts with "drag" is one step however long
   *  the mouse button is held. */
  push(before: Snapshot, tag: string | null, now: number): void {
    const same = tag !== null && tag === this.tag && (tag.startsWith('drag') || now - this.at < TOGETHER)
    this.tag = tag
    this.at = now
    if (!same) {
      this.past.push(before)
      if (this.past.length > LIMIT) this.past.shift()
    }
    this.future = []
  }

  undo(now: Snapshot): Snapshot | null {
    const back = this.past.pop()
    if (!back) return null
    this.future.push(now)
    this.tag = null
    return back
  }

  redo(now: Snapshot): Snapshot | null {
    const next = this.future.pop()
    if (!next) return null
    this.past.push(now)
    this.tag = null
    return next
  }

  /** Changes every step, for example when the frames of the video got other numbers. */
  map(change: (step: Snapshot) => Snapshot): void {
    this.past = this.past.map(change)
    this.future = this.future.map(change)
  }

  clear(): void {
    this.past = []
    this.future = []
    this.tag = null
  }

  get canUndo(): boolean {
    return this.past.length > 0
  }

  get canRedo(): boolean {
    return this.future.length > 0
  }
}
