// Parts of the page the owner pointed at for the next message, kept per project like the attached files: they stay while
// the owner moves between screens and after a start that failed.
import { create } from 'zustand'
import { toast } from 'sonner'
import type { PointedElement } from '@shared/pointed'
import { errorMessage, invoke } from '../lib/api'

export interface PointedChip {
  key: string
  element: PointedElement
}

interface PointedState {
  byProject: Record<string, PointedChip[]>
  add: (projectPath: string, element: PointedElement) => void
  remove: (projectPath: string, key: string) => void
  /** Drops the chips that were sent or queued; their pictures now belong to the request. */
  clearSent: (projectPath: string, keys: string[]) => void
}

const NONE: PointedChip[] = []
export const pointedOf = (s: PointedState, projectPath: string | undefined): PointedChip[] => (projectPath ? (s.byProject[projectPath] ?? NONE) : NONE)

const place = (e: PointedElement): string => JSON.stringify([e.path, e.selector, e.inside, e.position])

/** The stored picture is of no use without its chip. Whatever stays behind is cleared out when the project opens. */
const dropPicture = (projectPath: string, e: PointedElement): void => {
  if (e.picture) void invoke('pdf:remove', projectPath, e.picture).catch(() => undefined)
}

export const usePointed = create<PointedState>((set, get) => {
  const update = (project: string, fn: (chips: PointedChip[]) => PointedChip[]): void =>
    set((s) => ({ byProject: { ...s.byProject, [project]: fn(s.byProject[project] ?? []) } }))
  return {
    byProject: {},
    add: (project, element) => {
      // The same part again: the newer one, which shows it as it is now.
      const same = (get().byProject[project] ?? []).filter((c) => place(c.element) === place(element))
      update(project, (chips) => [...chips.filter((c) => !same.includes(c)), { key: crypto.randomUUID(), element }])
      for (const c of same) dropPicture(project, c.element)
    },
    remove: (project, key) => {
      const chip = (get().byProject[project] ?? []).find((c) => c.key === key)
      if (!chip) return
      update(project, (chips) => chips.filter((c) => c !== chip))
      dropPicture(project, chip.element)
    },
    clearSent: (project, keys) => update(project, (chips) => chips.filter((c) => !keys.includes(c.key)))
  }
})

// ---- The pictures, read from the main process once each ----

const pictures = new Map<string, Promise<string | null>>()
const MAX_PICTURES = 40

/** The picture of a pointed part as a data URL; null when it is gone. */
export function pointedPicture(projectPath: string, id: string): Promise<string | null> {
  const known = pictures.get(id)
  if (known) return known
  if (pictures.size >= MAX_PICTURES) pictures.delete(pictures.keys().next().value!)
  const read = invoke('run:pointPicture', projectPath, id).catch(() => null)
  pictures.set(id, read)
  return read
}

// ---- "Point" itself ----

interface PointingState {
  /** The project whose preview waits for a click. */
  project: string | null
  /** "Point", or "Cancel" when it is already waiting. */
  toggle: (projectPath: string, limit: number) => Promise<void>
  cancel: () => void
}

/** Tells the message box to take the keyboard. */
export const FOCUS_EVENT = 'rulz:focus-message'

export const usePointing = create<PointingState>((set, get) => {
  /** Counts the starts: an older one that ends late must not end a newer one. */
  let turn = 0
  return {
    project: null,
    toggle: async (project, limit) => {
      if (get().project === project) return get().cancel()
      if ((usePointed.getState().byProject[project]?.length ?? 0) >= limit) {
        toast.error(`At most ${limit} parts of your page can go with one message. Remove one first.`)
        return
      }
      const mine = ++turn
      set({ project })
      try {
        const answer = await invoke('run:point', project)
        if (mine !== turn) return
        if ('element' in answer) {
          usePointed.getState().add(project, answer.element)
          window.dispatchEvent(new Event(FOCUS_EVENT))
        } else if (answer.message) toast(answer.message)
      } catch (e) {
        if (mine === turn) toast.error(errorMessage(e))
      } finally {
        if (mine === turn) set({ project: null })
      }
    },
    cancel: () => {
      const { project } = get()
      if (project) void invoke('run:cancelPoint', project).catch(() => undefined)
    }
  }
})
