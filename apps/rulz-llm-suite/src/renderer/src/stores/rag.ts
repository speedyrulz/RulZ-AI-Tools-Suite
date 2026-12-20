// Document folders (0.80.0): the folders main indexes, kept up to date from its events.
import { create } from 'zustand'
import type { RagFolder } from '@shared/rag'
import { invoke, on } from '../lib/api'
import { once } from '../lib/once'

interface RagStore {
  folders: RagFolder[]
  init: () => Promise<void>
}

export const useRag = create<RagStore>((set) => ({
  folders: [],
  init: once(async () => {
    on('rag:changed', (folders) => set({ folders }))
    set({ folders: await invoke('rag:list') })
  })
}))
