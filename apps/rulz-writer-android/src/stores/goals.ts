import { create } from 'zustand'
import { wordCount } from '@shared/novelText'
import { addWords, EMPTY_GOALS, sanitizeGoals, setGoal as setGoalData, watchSave, wordsAdded, type GoalData, type SaveWatch, type WatchedBuffer } from '../lib/goals'
import { loadPref, savePref } from '../lib/native'
import { useScene, type EditorStore } from './editor'

// The daily word goal. Words typed in scenes that the computer saved are counted on the phone; nothing is sent
// anywhere. The scene editor is only watched, never changed.

const PREF = 'goals'

interface GoalsState extends GoalData {
  loaded: boolean
  init: () => Promise<void>
  setGoal: (goal: number) => Promise<void>
}

const data = (s: GoalsState): GoalData => ({ goal: s.goal, days: s.days })

/**
 * The stored days were read. While they can't be, nothing is written (that would replace them with today's words only):
 * every save tries to read them again first.
 */
let known = false
/** The goal was chosen before the stored one could be read: the choice stands. */
let chosen = false

/** Reads the stored goal and days, and adds the words counted since the start to them. */
async function read(): Promise<void> {
  let failed = false
  const stored = sanitizeGoals(await loadPref<unknown>(PREF, null, (why) => (failed = why === 'failed'), (value) => ({ value, sound: !!value && typeof value === 'object' && !Array.isArray(value) })), Date.now())
  if (known || failed) return
  known = true
  const s = useGoals.getState()
  const goal = chosen ? s.goal : stored.goal
  const days = { ...stored.days }
  for (const [k, e] of Object.entries(s.days)) days[k] = { words: (days[k]?.words ?? 0) + e.words, goal }
  useGoals.setState({ goal, days })
}

async function save(): Promise<void> {
  if (!known) await read()
  if (known) await savePref(PREF, data(useGoals.getState()))
}

export const useGoals = create<GoalsState>((set, get) => ({
  ...EMPTY_GOALS,
  loaded: false,
  init: async () => {
    if (get().loaded) return
    await read()
    set({ loaded: true })
    watchEditor(useScene)
  },
  setGoal: async (goal) => {
    set(setGoalData(data(get()), goal, Date.now()))
    if (!known) chosen = true
    await save()
  }
}))

/** Counts one answered save of a scene. */
export function countSave(done: SaveWatch, now: number = Date.now()): void {
  if (done.applying) return
  const words = wordsAdded(wordCount(done.before), wordCount(done.text))
  if (words <= 0) return
  const s = useGoals.getState()
  const next = addWords(data(s), words, now)
  if (next === data(s)) return
  useGoals.setState({ days: next.days })
  void save()
}

let unsubscribe: (() => void) | null = null

/** Starts watching a scene editor's saves (once; a second call replaces the first). */
export function watchEditor(store: EditorStore): () => void {
  unsubscribe?.()
  let watch: SaveWatch | null = null
  const view = (b: ReturnType<EditorStore['getState']>['buffer']): WatchedBuffer | null => (b ? { folder: b.folder, path: b.path, savedText: b.savedText, saving: b.saving } : null)
  unsubscribe = store.subscribe((state, prev) => {
    if (state.buffer === prev.buffer && state.applying === prev.applying) return
    const r = watchSave(view(prev.buffer), prev.applying, view(state.buffer), state.applying, watch)
    watch = r.watch
    if (r.done) countSave(r.done)
  })
  return () => {
    unsubscribe?.()
    unsubscribe = null
  }
}
