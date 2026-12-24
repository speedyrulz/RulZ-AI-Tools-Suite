import { create } from 'zustand'
import { toast } from 'sonner'
import { type ChatSearchHit, type ChatSearchResult, type PlaceRef, samePlace, searchPattern, type SearchPlace, searchPlaces } from '@shared/chatSearch'
import type { ChatMessage } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { saveWaiting, useChat } from './chat'

/** How long typing pauses before the saved chats are searched. */
const SEARCH_DELAY_MS = 250

interface FindState {
  /** What the saved chats were last searched for, and what was found; null = nothing searched. */
  found: { query: string; result: ChatSearchResult } | null
  searching: boolean
  searchError: string | null
  /** The find bar of the open chat. Its words are highlighted while it is open. */
  open: boolean
  query: string
  /** The match the bar is at: a new object per jump, so jumping to the same one again shows it again. */
  active: PlaceRef | null
  /** The jump the message list still has to scroll to. */
  jump: PlaceRef | null

  /** Searches the saved chats after a short pause; '' clears the results. */
  searchChats: (query: string) => void
  /** Opens a search result: its chat, at the message. */
  openHit: (chatId: string, hit: ChatSearchHit, query: string) => Promise<void>
  openBar: () => void
  closeBar: () => void
  setQuery: (query: string) => void
  /** Goes to the next match up (1, older) or down (-1, newer), around the ends. */
  step: (by: 1 | -1) => void
  /** Every jump to a message goes through here: the message gets `active` as its `reveal`, and the list scrolls to `jump`. */
  show: (place: PlaceRef) => void
  /** The list is done with a jump. */
  landed: (jump: PlaceRef) => void
}

let searchSeq = 0
let searchTimer: ReturnType<typeof setTimeout> | undefined

// A message is never changed in place, so what is found in one stays true until it is replaced: a streaming reply only
// has its own text searched again.
const placesOf = new WeakMap<ChatMessage, SearchPlace[]>()
let matched = { query: '', of: new WeakMap<ChatMessage, PlaceRef[]>() }

/** The parts of a chat's messages that contain the words, newest first. */
export function matchingPlaces(messages: ChatMessage[], query: string): PlaceRef[] {
  const pattern = searchPattern(query)
  if (!pattern) return []
  if (matched.query !== query) matched = { query, of: new WeakMap() }
  return messages
    .flatMap((m) => {
      let hits = matched.of.get(m)
      if (!hits) {
        let places = placesOf.get(m)
        if (!places) placesOf.set(m, (places = searchPlaces(m)))
        hits = places.filter((p) => pattern.test(p.text)).map(({ field, block }) => ({ messageId: m.id, field, ...(block === undefined ? {} : { block }) }))
        matched.of.set(m, hits)
      }
      return hits
    })
    .reverse()
}

export const useFind = create<FindState>((set, get) => ({
  found: null,
  searching: false,
  searchError: null,
  open: false,
  query: '',
  active: null,
  jump: null,

  searchChats: (query) => {
    const seq = ++searchSeq
    clearTimeout(searchTimer)
    if (!searchPattern(query)) return set({ found: null, searching: false, searchError: null })
    set({ searching: true })
    searchTimer = setTimeout(async () => {
      try {
        // A chat that could not be saved is searched as it is on disk.
        await saveWaiting()
        if (seq !== searchSeq) return
        const result = await invoke('conversations:search', query)
        if (seq === searchSeq) set({ found: result && { query, result }, searching: false, searchError: null })
      } catch (e) {
        if (seq === searchSeq) set({ found: null, searching: false, searchError: errorMessage(e) })
      }
    }, SEARCH_DELAY_MS)
  },

  openHit: async (chatId, { messageId, field, block }, query) => {
    await useChat.getState().open(chatId)
    const { current, summaries } = useChat.getState()
    if (current?.id !== chatId) {
      // Another chat was opened meanwhile, or the read failed and said so. Only a chat that is gone says nothing.
      if (!summaries.some((s) => s.id === chatId)) toast('This chat is no longer there.')
      return
    }
    if (!current.messages.some((m) => m.id === messageId)) return void toast('This message is no longer in the chat.')
    set({ open: true, query })
    get().show({ messageId, field, ...(block === undefined ? {} : { block }) })
  },

  openBar: () => set({ open: true }),
  closeBar: () => set({ open: false, active: null, jump: null }),
  setQuery: (query) => set({ query, active: null, jump: null }),

  step: (by) => {
    const places = matchingPlaces(useChat.getState().current?.messages ?? [], get().query)
    if (!places.length) return
    const at = places.findIndex((p) => samePlace(p, get().active))
    get().show(places[at < 0 ? (by > 0 ? 0 : places.length - 1) : (at + by + places.length) % places.length])
  },

  show: (place) => {
    const jump = { ...place }
    set({ active: jump, jump })
  },

  landed: (jump) => {
    if (get().jump === jump) set({ jump: null })
  }
}))

// The bar belongs to the chat it was opened in.
useChat.subscribe((s, prev) => {
  if (s.current?.id !== prev.current?.id) useFind.setState({ open: false, query: '', active: null, jump: null })
})
