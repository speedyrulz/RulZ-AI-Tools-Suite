// Recorded RE sessions, including the ones other apps (RulZ Coding Agent and its phone app) ran
// through the API server. Those have no chat here, so the practice counts need this list too.
import { create } from 'zustand'
import { keyOfModel, modelKey, practiceOf, practiceRecords, solvedTasks, taskRecords } from '@shared/practice'
import type { PracticeRecord, PracticeSources, TaskRecord } from '@shared/practice'
import type { ReTraceInfo } from '@shared/types'
import { invoke, on } from '../lib/api'

interface ReTracesState {
  traces: ReTraceInfo[]
  /** Reads the list again. Calls that come together share one read; a call during a read gets one more after it. */
  refresh: () => void
  /** Reads the list and follows changes; safe to call more than once. */
  init: () => void
}

let listening = false
let asked = false
let reading = false

export const useReTraces = create<ReTracesState>((set, get) => ({
  traces: [],
  refresh: () => {
    asked = true
    if (reading) return
    reading = true
    void (async () => {
      while (asked) {
        await Promise.resolve()
        asked = false
        try {
          set({ traces: await invoke('re:traces') })
        } catch {
          // The list stays as it was; the next refresh reads again.
        }
      }
      reading = false
    })()
  },
  init: () => {
    get().refresh()
    if (listening) return
    listening = true
    on('re:changed', () => get().refresh())
  }
}))

// The practice helpers live in src/shared/practice.ts; re-exported for the pages that already use them from here.
export { keyOfModel, modelKey, practiceOf, practiceRecords, solvedTasks, taskRecords }
export type { PracticeRecord, PracticeSources, TaskRecord }
