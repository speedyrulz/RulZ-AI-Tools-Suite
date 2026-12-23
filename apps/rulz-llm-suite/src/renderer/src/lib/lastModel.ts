// The model the user used last, kept across restarts so the Load a model window can open on it.
export const LAST_MODEL_KEY = 'rulz.llm.lastModel'

/** The saved id; null when nothing is saved or storage is unavailable or holds something else. */
export function loadLastModelId(): string | null {
  try {
    const v = localStorage.getItem(LAST_MODEL_KEY)
    return typeof v === 'string' && v ? v : null
  } catch {
    return null
  }
}

export function saveLastModelId(id: string): void {
  if (!id) return
  try {
    localStorage.setItem(LAST_MODEL_KEY, id)
  } catch {
    // Not kept: fine.
  }
}

/**
 * The model the window opens on: the one asked for, the active one, the last used, the first. Each must be in `visible`
 * (the list as the filters and search leave it); the first visible one is the end of the chain.
 */
export function pickOpeningModel(visible: string[], preselect: string | null, active: string | null, last: string | null): string | null {
  for (const id of [preselect, active, last]) if (id && visible.includes(id)) return id
  return visible[0] ?? null
}
