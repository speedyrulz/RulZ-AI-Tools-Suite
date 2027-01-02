// The running generation of a practice task set, whoever started it (this window or another app over the API). Kept
// outside the page, which is gone while another page is open.
import { create } from 'zustand'
import type { ReGenerateProgress } from '@shared/types'
import { invoke, on } from '../lib/api'
import { once } from '../lib/once'

interface SetGenerationState {
  /** How far it is; null = none is running. */
  progress: ReGenerateProgress | null
  init: () => Promise<void>
}

export const useSetGeneration = create<SetGenerationState>((set) => ({
  progress: null,
  init: once(async () => {
    let told = false
    on('re:generateProgress', (progress) => {
      told = true
      set({ progress })
    })
    const progress = await invoke('re:generateStatus').catch(() => null)
    // An event that came meanwhile is newer than the answer.
    if (!told) set({ progress })
  })
}))
