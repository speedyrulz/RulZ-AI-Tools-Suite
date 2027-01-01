// Undo and redo for what can be changed by hand: the boxes, the shots and what TaoMate and Real skin are told.
import type { Project } from '@shared/types'

export const CHOICES = ['mode', 'speed', 'size', 'how', 'faithful'] as const
export type Choices = Partial<Pick<Project, (typeof CHOICES)[number]>>

/** choices: what to do, size and so on, only the ones a command from outside changed. By hand they are one click away and no step. */
export type Snapshot = Pick<Project, 'cuts' | 'skipped' | 'boxes' | 'taomate' | 'skin'> & { choices?: Choices }

export const snapshotOf = (p: Project): Snapshot => ({ cuts: p.cuts, skipped: p.skipped, boxes: p.boxes, taomate: p.taomate, skin: p.skin })

/** What these choices are in another project. */
const sameChoices = (keys: Choices, from: Choices): Choices => Object.fromEntries(CHOICES.filter((key) => key in keys).map((key) => [key, from[key]]))

/** The choices of the old project that are others in the new one. */
export function changedChoices(old: Project, next: Project): Choices | null {
  const changed = CHOICES.filter((key) => old[key] !== next[key])
  return changed.length > 0 ? Object.fromEntries(changed.map((key) => [key, old[key]])) : null
}

const LIMIT = 100
/** Changes of one kind that come one after the other within this time are one step, such as typing or moving a slider. */
const TOGETHER = 1000

export class History {
  private past: Snapshot[] = []
  private future: Snapshot[] = []
  private tag: string | null = null
  private at = 0

  /** Keeps what was there before a change. `tag`: names the kind of change; one that starts with "drag" is one step however long
   *  the mouse button is held, and one with "command" however long the face in a new box is followed. */
  push(before: Snapshot, tag: string | null, now: number): void {
    const same = tag !== null && tag === this.tag && (/^(drag|command)/.test(tag) || now - this.at < TOGETHER)
    this.tag = tag
    this.at = now
    if (!same) {
      this.past.push(before)
      if (this.past.length > LIMIT) this.past.shift()
    }
    this.future = []
  }

  /** `choices`: all of the project as it is now. A step takes along those that it changes. */
  undo(now: Snapshot, choices: Choices = {}): Snapshot | null {
    const back = this.past.pop()
    if (!back) return null
    this.future.push(back.choices ? { ...now, choices: sameChoices(back.choices, choices) } : now)
    this.tag = null
    return back
  }

  redo(now: Snapshot, choices: Choices = {}): Snapshot | null {
    const next = this.future.pop()
    if (!next) return null
    this.past.push(next.choices ? { ...now, choices: sameChoices(next.choices, choices) } : now)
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
