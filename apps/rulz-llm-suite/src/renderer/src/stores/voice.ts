// Voice (0.81.0): plays read-aloud audio as main makes it, one part after another, for one message at a time.
import { create } from 'zustand'
import { toast } from 'sonner'
import { errorMessage, invoke, on } from '../lib/api'
import { once } from '../lib/once'

interface VoiceStore {
  /** The message being read (or prepared), or null. */
  speakingId: string | null
  /** Waiting for the first part. */
  preparing: boolean
  init: () => Promise<void>
  speak: (id: string, text: string) => Promise<void>
  stop: () => void
}

let queue: Uint8Array[] = []
let audio: HTMLAudioElement | null = null
let url: string | null = null
let allMade = false
/** Whether this read already told the user that its audio cannot be played: once is enough for all its parts. */
let failed = false
/** Counts reads and stops, so an answer to an earlier read of the same message is told apart from the current one. */
let turn = 0

function playNext(): void {
  if (audio) return
  const next = queue.shift()
  if (!next) {
    if (allMade) useVoice.setState({ speakingId: null, preparing: false })
    return
  }
  if (url) URL.revokeObjectURL(url)
  url = URL.createObjectURL(new Blob([new Uint8Array(next)], { type: 'audio/wav' }))
  const el = new Audio(url)
  audio = el
  useVoice.setState({ preparing: false })
  // Audio that cannot be played fires the error event and rejects play(): the part ends once.
  const done = (): void => {
    if (audio !== el) return
    audio = null
    playNext()
  }
  const fail = (): void => {
    if (audio !== el) return
    if (!failed) toast.error('The audio could not be played.')
    failed = true
    done()
  }
  el.onended = done
  el.onerror = fail
  void el.play().catch(fail)
}

function reset(): void {
  queue = []
  allMade = false
  failed = false
  if (audio) {
    audio.onended = null
    audio.onerror = null
    audio.pause()
    audio = null
  }
}

export const useVoice = create<VoiceStore>((set, get) => ({
  speakingId: null,
  preparing: false,
  init: once(async () => {
    on('voice:audio', (e) => {
      if (e.id !== get().speakingId) return
      queue.push(e.wav)
      if (e.last) allMade = true
      playNext()
    })
  }),
  speak: async (id, text) => {
    void get().init()
    get().stop()
    reset()
    const mine = ++turn
    set({ speakingId: id, preparing: true })
    try {
      const r = await invoke('voice:speak', id, text)
      if (turn !== mine || get().speakingId !== id) return
      if (!r.ok) {
        toast.error(r.error)
        set({ speakingId: null, preparing: false })
        return
      }
      allMade = true
      if (!audio && !queue.length) set({ speakingId: null, preparing: false })
    } catch (e) {
      if (turn === mine && get().speakingId === id) {
        toast.error(errorMessage(e))
        set({ speakingId: null, preparing: false })
      }
    }
  },
  stop: () => {
    if (!get().speakingId) return
    turn++
    reset()
    void invoke('voice:stopSpeaking').catch(() => undefined)
    set({ speakingId: null, preparing: false })
  }
}))
