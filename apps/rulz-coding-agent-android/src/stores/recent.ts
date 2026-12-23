import { create } from 'zustand'
import type { ProjectInfo } from '@shared/types'

/** Each computer's project list as it was last read, so the Projects page has it at once when it opens again. */
export const useRecent = create<{ lists: Record<string, ProjectInfo[]>; setList: (computerId: string, list: ProjectInfo[]) => void }>((set) => ({
  lists: {},
  setList: (computerId, list) => set((s) => ({ lists: { ...s.lists, [computerId]: list } }))
}))
