// The first-run guide: shown once per browser. The classic UI's look chooser keeps its answer in `rulz.theme`, which counts
// as "the look was chosen already" (the guide then skips its look step); the guide's own key says it was seen.
import { useSyncExternalStore } from 'react'
import { THEME_KEY } from './theme'

export const FIRST_RUN_KEY = 'rulz.firstrun'

interface Store {
  getItem(k: string): string | null
  setItem(k: string, v: string): void
}

function safe(store?: Store | null): Store | null {
  try {
    return store ?? (typeof localStorage === 'undefined' ? null : localStorage)
  } catch {
    return null
  }
}

/** True until the guide was finished or skipped in this browser. A browser that keeps nothing shows it every visit. */
export function shouldShowFirstRun(store?: Store | null): boolean {
  try {
    return safe(store)?.getItem(FIRST_RUN_KEY) !== '1'
  } catch {
    return true
  }
}

/** The classic UI's look chooser (or this guide) already stored a look. */
export function lookWasChosen(store?: Store | null): boolean {
  try {
    const v = safe(store)?.getItem(THEME_KEY)
    return v === 'dark' || v === 'light'
  } catch {
    return false
  }
}

export function markFirstRunSeen(store?: Store | null): void {
  try {
    safe(store)?.setItem(FIRST_RUN_KEY, '1')
  } catch {
    /* nothing to keep it in: it shows again next time */
  }
}

export interface Step {
  id: string
  title: string
  text: string
  /** A short list under the text. */
  points?: { name: string; text: string }[]
}

/** The four steps after the look chooser. */
export const STEPS: Step[] = [
  {
    id: 'places',
    title: 'The five places',
    text: 'The places in the left rail (along the bottom on a phone) are where everything lives.',
    points: [
      { name: 'Train', text: 'set up a run and start it' },
      { name: 'Runs', text: 'every run, its pictures, charts, log and files' },
      { name: 'Compare', text: 'put runs and checkpoints side by side' },
      { name: 'Datasets', text: 'your image sets' },
      { name: 'GPUs', text: 'this PC and your vast.ai machines' }
    ]
  },
  {
    id: 'views',
    title: 'Guided or All settings',
    text: 'On Train, Guided asks a few questions and sets the rest for you. All settings shows every setting in sections. Both edit the same draft, so you can switch at any time.'
  },
  {
    id: 'help',
    title: 'Help and search',
    text: 'The (i) button beside a setting explains it. The Help button at the foot of the left rail (the ? at the top on a phone) opens the manual. Press Ctrl+K (or use the search button on a phone) to find a setting, a run, a page or a help topic. Search only takes you there: it never starts or changes anything.'
  },
  {
    id: 'classic',
    title: 'The classic UI',
    text: 'The classic UI is still here. Use the gear menu beside Help and pick Back to the classic UI. Runs, settings and files are the same in both.'
  }
]
export const LOOK_STEP = 'look'

// ---------------------------------------------------------------- open or closed

let open = false
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

export function openFirstRun(): void {
  open = true
  emit()
}
export function closeFirstRun(): void {
  open = false
  emit()
}
export function useFirstRunOpen(): boolean {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    () => open
  )
}
