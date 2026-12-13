import { create } from 'zustand'
import { cardRequest } from '../lib/runs'
import { loadPref, savePref } from '../lib/native'
import { useJobs } from './jobs'

// The character interview: the conversation is kept on the phone (the computer holds only the job that
// answers the last question). A finished interview job is added to its chat as the character's answer and then
// dismissed, so an answer that arrives while the app was closed is still picked up.

export interface Turn {
  role: 'user' | 'assistant'
  text: string
  /** The answer could not be written. */
  failed?: boolean
}

const MAX_TURNS = 60
const PENDING = 'pending'
const omit = <T,>(o: Record<string, T>, key: string): Record<string, T> => {
  const next = { ...o }
  delete next[key]
  return next
}
export const chatKey = (folder: string, characterId: string): string => `${folder}\n${characterId}`

/** How many chats the phone keeps; the ones used longest ago go first. */
export const MAX_CHATS = 50
/**
 * Sets a chat's turns and makes it the most recently used one. Chats are kept in the order they were last
 * used (the object's key order, which JSON keeps when saved), so the oldest beyond MAX_CHATS are dropped,
 * except one that is still waiting for an answer.
 */
export function withChat(chats: Record<string, Turn[]>, key: string, turns: Turn[], waiting: Record<string, string> = {}): Record<string, Turn[]> {
  const next = omit(chats, key)
  next[key] = turns
  return trimChats(next, key, waiting)
}

/** Drops the chats used longest ago beyond MAX_CHATS, never `keep` or one waiting for an answer. */
export function trimChats(chats: Record<string, Turn[]>, keep: string, waiting: Record<string, string> = {}): Record<string, Turn[]> {
  const keys = Object.keys(chats)
  let extra = keys.length - MAX_CHATS
  if (extra <= 0) return chats
  const next = { ...chats }
  for (const k of keys) {
    if (extra <= 0) break
    if (k === keep || waiting[k]) continue
    delete next[k]
    extra--
  }
  return next
}

interface InterviewStore {
  chats: Record<string, Turn[]>
  /** Chat key → id of the job that is writing its next answer. */
  waiting: Record<string, string>
  init: () => Promise<void>
  /** Sends a question. Returns false when the job couldn't start (the input is kept). */
  ask: (folder: string, sceneId: string | null, characterId: string, question: string) => Promise<boolean>
  clear: (folder: string, characterId: string) => void
}

export const useInterview = create<InterviewStore>((set, get) => {
  let write: ReturnType<typeof setTimeout> | null = null
  const persist = (): void => {
    if (write) clearTimeout(write)
    write = setTimeout(() => void savePref('interviews', get().chats), 500)
  }
  const adopted = new Set<string>()

  const adopt = (): void => {
    // A wait whose job is gone (computer restarted, jobs cleared, a listing without it) can't end by itself.
    const jobs = useJobs.getState().jobs
    const stale = Object.entries(get().waiting).filter(([, id]) => id !== PENDING && !jobs[id])
    if (stale.length) set((s) => ({ waiting: Object.fromEntries(Object.entries(s.waiting).filter(([k]) => !stale.some(([sk]) => sk === k))) }))
    for (const job of Object.values(useJobs.getState().jobs)) {
      if (job.request.action !== 'interview' || adopted.has(job.id)) continue
      if (job.status !== 'done' && job.status !== 'error' && job.status !== 'stopped') continue
      adopted.add(job.id)
      const characterId = job.request.interview?.characterId
      if (!characterId) continue
      const key = chatKey(job.folder, characterId)
      const turn: Turn | null =
        job.result?.kind === 'interview'
          ? { role: 'assistant', text: job.result.reply.trim() }
          : job.status === 'error'
            ? { role: 'assistant', text: job.error ?? 'The answer could not be written.', failed: true }
            : null
      set((s) => {
        const waiting = { ...s.waiting }
        if (waiting[key] === job.id) delete waiting[key]
        const turns = s.chats[key] ?? []
        return { waiting, chats: turn ? withChat(s.chats, key, [...turns, turn].slice(-MAX_TURNS), waiting) : s.chats }
      })
      persist()
      void useJobs.getState().dismiss(job.id)
    }
  }

  return {
    chats: {},
    waiting: {},

    init: async () => {
      const saved = await loadPref<Record<string, Turn[]>>('interviews', {})
      // Phones that used an earlier version may hold more chats than are kept now: keep the newest.
      set({ chats: Object.fromEntries(Object.entries(saved).slice(-MAX_CHATS)) })
      useJobs.subscribe(adopt)
    },

    ask: async (folder, sceneId, characterId, question) => {
      const key = chatKey(folder, characterId)
      const before = get().chats[key]
      const turns: Turn[] = [...(before ?? []).filter((t) => !t.failed), { role: 'user', text: question.trim() }]
      // Marked before the request, so a second tap can't start a second job while the first is being sent. The
      // question goes into the chat now too: the job may finish (and be adopted) before run() returns.
      // Not trimmed yet: if the job doesn't start, nothing else may have been dropped for it.
      set((s) => ({ chats: { ...omit(s.chats, key), [key]: turns.slice(-MAX_TURNS) }, waiting: { ...s.waiting, [key]: PENDING } }))
      const job = await useJobs.getState().run(
        cardRequest(folder, 'interview', null, { sceneId, interview: { characterId, turns: turns.map((t) => ({ role: t.role, text: t.text })) } })
      )
      if (!job) {
        set((s) => ({ chats: before ? { ...s.chats, [key]: before } : omit(s.chats, key), waiting: omit(s.waiting, key) }))
        return false
      }
      // A job that was already finished was adopted (its answer is in the chat) while run() was still returning.
      set((s) => {
        const waiting = adopted.has(job.id) ? omit(s.waiting, key) : { ...s.waiting, [key]: job.id }
        return { waiting, chats: s.chats[key] ? trimChats(s.chats, key, waiting) : s.chats }
      })
      persist()
      return true
    },

    clear: (folder, characterId) => {
      const key = chatKey(folder, characterId)
      set((s) => ({ chats: omit(s.chats, key), waiting: omit(s.waiting, key) }))
      persist()
    }
  }
})
