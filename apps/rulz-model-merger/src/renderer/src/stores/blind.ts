import { create } from 'zustand'
import { toast } from 'sonner'
import type { BlindResult, BlindVote } from '@shared/blind'
import type { GridJob } from '@shared/grid'
import { errText, invoke } from '../lib/api'
import { blindCellId, blindPairs, blindQueue, voteKey, votesFor, type BlindCandidate, type BlindPair, type BlindTurn } from '../lib/blind'
import { RESET_VIEW, type ZoomView } from '../lib/results'

interface BlindStore {
  /** The grid as it was when the dialog was opened; null while it is closed. */
  job: GridJob | null
  /** Fixed while open: starring in the ranking does not change what is compared. */
  candidates: BlindCandidate[]
  images: Set<string>
  pairs: BlindPair[]
  /** The votes on these pairs, oldest first. */
  votes: BlindVote[]
  /** Pairs still to judge; the first one is shown. */
  queue: BlindTurn[]
  /** Key of the turn whose two pictures are on screen: nothing else can be voted on. */
  shown: string | null
  ranking: boolean
  loading: boolean
  problem: string | null
  /** About the votes file (it was damaged and set aside). */
  notice: string | null
  zoom: ZoomView
  /**
   * The grid Results keeps showing since Blind pick was opened on it: a sweep that ends meanwhile must not take its place,
   * which would close the dialog. Not cleared by close: the page would then jump right after the voting.
   */
  pinned: string | null
  pin: (gridId: string | null) => void
  open: (job: GridJob, candidates: BlindCandidate[]) => Promise<void>
  close: () => void
  setShown: (key: string) => void
  setZoom: (zoom: ZoomView) => void
  setRanking: (ranking: boolean) => void
  vote: (result: BlindResult) => void
  skip: () => void
  undo: () => void
  startOver: () => Promise<void>
}

const EMPTY = {
  job: null,
  candidates: [],
  images: new Set<string>(),
  pairs: [],
  votes: [],
  queue: [],
  shown: null,
  ranking: false,
  loading: false,
  problem: null,
  notice: null,
  zoom: RESET_VIEW
}

/** Counts openings, so an answer for a closed or reopened dialog is dropped. */
let opening = 0

export const useBlind = create<BlindStore>((set, get) => ({
  ...EMPTY,
  pinned: null,

  pin: (pinned) => set({ pinned }),

  open: async (job, candidates) => {
    const mine = ++opening
    set({ ...EMPTY, job, candidates, loading: true })
    try {
      const state = await invoke('grid:blind', job.id)
      if (mine !== opening) return
      const images = new Set(state.images.map(blindCellId))
      const pairs = blindPairs(job, candidates, images)
      const votes = votesFor(job, pairs, state.votes)
      set({ images, pairs, votes, queue: blindQueue(job, pairs, votes), problem: state.problem, notice: state.notice, loading: false })
    } catch (e) {
      if (mine === opening) set({ problem: errText(e), loading: false })
    }
  },

  close: () => {
    opening++
    set(EMPTY)
  },

  setShown: (shown) => set({ shown }),
  setZoom: (zoom) => set({ zoom }),
  setRanking: (ranking) => set({ ranking, shown: null }),

  vote: (result) => {
    const { job, queue, votes, shown, ranking, problem } = get()
    const turn = queue[0]
    if (!job || !turn || ranking || problem || shown !== turn.key) return
    const vote: BlindVote = { left: turn.left, right: turn.right, result }
    const mine = opening
    set({ votes: [...votes, vote], queue: queue.slice(1), shown: null, zoom: RESET_VIEW })
    // Sent at once (the main process keeps the order), so closing the app right after does not lose it.
    void invoke('grid:blindVote', job.id, vote).catch((e) => {
      toast.error(errText(e))
      if (mine !== opening) return
      set({ votes: get().votes.filter((v) => v !== vote), queue: [turn, ...get().queue.filter((t) => t.key !== turn.key)], shown: null })
    })
  },

  skip: () => {
    const { queue, ranking } = get()
    if (ranking || queue.length < 2) return
    set({ queue: [...queue.slice(1), queue[0]], shown: null, zoom: RESET_VIEW })
  },

  undo: () => {
    const { job, votes, queue, ranking, problem } = get()
    const vote = votes[votes.length - 1]
    if (!job || !vote || ranking || problem) return
    // Back with the same sides.
    const key = voteKey(job, vote)
    const page = get().pairs.find((p) => p.key === key)?.page ?? 0
    const mine = opening
    set({ votes: votes.slice(0, -1), queue: [{ key, page, left: vote.left, right: vote.right }, ...queue], shown: null, zoom: RESET_VIEW })
    void invoke('grid:blindUndo', job.id, vote.left, vote.right).catch((e) => {
      toast.error(errText(e))
      if (mine !== opening) return
      set({ votes: [...get().votes, vote], queue: get().queue.filter((t) => t.key !== key), shown: null })
    })
  },

  startOver: async () => {
    const { job, pairs } = get()
    if (!job) return
    const mine = opening
    try {
      await invoke('grid:blindClear', job.id)
    } catch (e) {
      toast.error(errText(e))
      return
    }
    if (mine !== opening) return
    set({ votes: [], queue: blindQueue(job, pairs, []), shown: null, ranking: false, zoom: RESET_VIEW })
  }
}))
