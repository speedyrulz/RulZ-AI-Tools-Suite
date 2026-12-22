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
  /** The job that wrote the answer, so a job the computer lists again after a restart is not added twice. */
  jobId?: string
}

const MAX_TURNS = 60
const PENDING = 'pending'
const omit = <T,>(o: Record<string, T>, key: string): Record<string, T> => {
  const next = { ...o }
  delete next[key]
  return next
}
/**
 * The turns sent along with a new question: only questions directly followed by their answer. An unanswered one (its
 * job failed or was stopped) would put two user turns in a row, which some models' chat templates refuse.
 */
export function historyOf(turns: Turn[]): Turn[] {
  const said = turns.filter((t) => !t.failed)
  return said.filter((t, i) => (t.role === 'user' ? said[i + 1]?.role === 'assistant' : said[i - 1]?.role === 'user'))
}

/**
 * Adds a job's answer to a chat. The question goes in with it when it is not there: the chat was rolled back when the
 * connection was lost, or another phone asked it. `open`: the chat's last question waits for another job, so it stays last.
 */
export function withAnswer(turns: Turn[], question: string | undefined, answer: Turn, open: boolean): Turn[] {
  const end = turns.at(-1)
  const at = question && open && end?.role === 'user' && end.text !== question ? turns.length - 1 : turns.length
  const last = turns.slice(0, at).filter((t) => !t.failed).at(-1)
  const there = !question || (last?.role === 'user' && last.text === question)
  return [...turns.slice(0, at), ...(there ? [] : [{ role: 'user' as const, text: question }]), answer, ...turns.slice(at)]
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
  /** Jobs whose answer is being saved and then dismissed on the computer. */
  const settling = new Set<string>()
  /** Jobs whose conversation was cleared while they ran: their answer is not wanted any more. */
  const unwanted = new Set<string>()
  /** Questions on their way to the computer (no job id yet). */
  const asking = new Set<{ key: string; question: string; cleared: boolean }>()

  /** The computer forgets the answer only once the phone has saved it. When that fails, the next change tries again. */
  const settle = async (id: string): Promise<void> => {
    settling.add(id)
    if (write) clearTimeout(write)
    write = null
    const kept = (await savePref('interviews', get().chats)) !== false
    if (kept) await useJobs.getState().dismiss(id)
    settling.delete(id)
    // A listing may have brought the job back while a dismiss that got lost was still out.
    if (kept) adopt()
  }

  const adopt = (): void => {
    // A wait whose job is gone (computer restarted, jobs cleared, a listing without it) can't end by itself.
    const jobs = useJobs.getState().jobs
    const stale = Object.entries(get().waiting).filter(([, id]) => id !== PENDING && !jobs[id])
    if (stale.length) set((s) => ({ waiting: Object.fromEntries(Object.entries(s.waiting).filter(([k]) => !stale.some(([sk]) => sk === k))) }))
    for (const job of Object.values(useJobs.getState().jobs)) {
      if (job.request.action !== 'interview' || settling.has(job.id)) continue
      if (job.status !== 'done' && job.status !== 'error' && job.status !== 'stopped') continue
      const characterId = job.request.interview?.characterId
      if (!characterId) continue
      const key = chatKey(job.folder, characterId)
      const question = job.request.interview?.turns.filter((t) => t.role === 'user').at(-1)?.text
      // Seen before (its dismiss was lost, or its answer could not be saved): only saved and dismissed again.
      const known = adopted.has(job.id) || !!get().chats[key]?.some((t) => t.jobId === job.id)
      const dropped = unwanted.has(job.id) || [...asking].some((a) => a.cleared && a.key === key && a.question === question)
      adopted.add(job.id)
      const turn: Turn | null =
        known || dropped
          ? null
          : job.result?.kind === 'interview'
            ? { role: 'assistant', text: job.result.reply.trim(), jobId: job.id }
            : job.status === 'error'
              ? { role: 'assistant', text: job.error ?? 'The answer could not be written.', failed: true, jobId: job.id }
              : null
      set((s) => {
        const waiting = { ...s.waiting }
        if (waiting[key] === job.id) delete waiting[key]
        const turns = s.chats[key] ?? []
        return { waiting, chats: turn ? withChat(s.chats, key, withAnswer(turns, question, turn, !!waiting[key]).slice(-MAX_TURNS), waiting) : s.chats }
      })
      void settle(job.id)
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
      const asked: Turn = { role: 'user', text: question.trim() }
      const turns: Turn[] = [...(before ?? []).filter((t) => !t.failed), asked]
      const sent = { key, question: asked.text, cleared: false }
      asking.add(sent)
      // Marked before the request, so a second tap can't start a second job while the first is being sent. The
      // question goes into the chat now too: the job may finish (and be adopted) before run() returns.
      // Not trimmed yet: if the job doesn't start, nothing else may have been dropped for it.
      const shown = turns.slice(-MAX_TURNS)
      set((s) => ({ chats: { ...omit(s.chats, key), [key]: shown }, waiting: { ...s.waiting, [key]: PENDING } }))
      const job = await useJobs.getState().run(
        cardRequest(folder, 'interview', null, { sceneId, interview: { characterId, turns: [...historyOf(before ?? []), asked].map((t) => ({ role: t.role, text: t.text })) } })
      )
      asking.delete(sent)
      // The conversation was cleared meanwhile: it stays as it is now, and the answer is not added to it.
      if (sent.cleared) {
        if (job) unwanted.add(job.id)
        return !!job
      }
      if (!job) {
        // An answer that came in meanwhile is dismissed on the computer already, so it must stay in the chat.
        const now = get().chats[key] ?? []
        const answered = now[now.indexOf(asked) + 1]?.role === 'assistant' && now.includes(asked)
        const back = now === shown ? before : answered ? now : now.filter((t) => t !== asked)
        set((s) => ({ chats: back ? { ...s.chats, [key]: back } : omit(s.chats, key), waiting: omit(s.waiting, key) }))
        // Saving another answer may have saved the question too.
        persist()
        return answered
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
      const waitsFor = get().waiting[key]
      if (waitsFor && waitsFor !== PENDING) unwanted.add(waitsFor)
      for (const a of asking) if (a.key === key) a.cleared = true
      set((s) => ({ chats: omit(s.chats, key), waiting: omit(s.waiting, key) }))
      persist()
    }
  }
})
