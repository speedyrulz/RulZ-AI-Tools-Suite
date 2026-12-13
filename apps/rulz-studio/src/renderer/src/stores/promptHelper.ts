import type { PromptHelperAction } from '@shared/types'
import { create } from 'zustand'
import { api } from '../lib/api'
import { helperErrorText, isCancelled, newRequestId } from '../lib/promptHelper'

export interface HelperVariation {
  text: string
  on: boolean
}

/** Which prompt box a bar serves: the image prompt (Create) or the video prompt (Video). */
export type HelperKind = 'image' | 'video'

export interface HelperUndo {
  before: string
  after: string
}

export interface HelperRun {
  action: PromptHelperAction
  prompt: string
  kind: HelperKind
  style?: string
  /** Only for Variations. */
  count: number
  /** Called with the new text when Expand or Rewrite answered and the prompt had not changed meanwhile. */
  onPrompt: (before: string, after: string) => void
}

type PerKind<T> = Record<HelperKind, T>

interface HelperState {
  /** True while a prompt helper request runs: the prompt boxes are read-only then, so a late answer cannot overwrite
   *  what the user typed. One request runs at a time, for either box. */
  busy: boolean
  /** Which button is running, for which box, and the id of the request: all live here (not in the bar) so a bar that is
   *  mounted again after a page switch still shows Cancel and can cancel. */
  action: PromptHelperAction | null
  owner: HelperKind | null
  requestId: string | null
  /** Per box, so an answer, an error or an Undo of the image prompt never shows on the video page or the other way. */
  error: PerKind<string | null>
  variations: PerKind<HelperVariation[] | null>
  undo: PerKind<HelperUndo | null>
  /** The text in each box (its bar keeps it current), to drop an answer for a prompt that is gone. */
  latestPrompt: PerKind<string>
  setBusy: (busy: boolean) => void
  setError: (kind: HelperKind, error: string | null) => void
  setVariations: (kind: HelperKind, list: HelperVariation[] | null) => void
  setUndo: (kind: HelperKind, undo: HelperUndo | null) => void
  setLatestPrompt: (kind: HelperKind, text: string) => void
  run: (req: HelperRun) => Promise<void>
  cancel: () => void
}

const both = <T>(v: T): PerKind<T> => ({ image: v, video: v })

export const usePromptHelperBusy = create<HelperState>()((set, get) => ({
  busy: false,
  action: null,
  owner: null,
  requestId: null,
  error: both(null),
  variations: both(null),
  undo: both(null),
  latestPrompt: both(''),
  setBusy: (busy) => set({ busy }),
  setError: (kind, error) => set((s) => ({ error: { ...s.error, [kind]: error } })),
  setVariations: (kind, list) => set((s) => ({ variations: { ...s.variations, [kind]: list } })),
  setUndo: (kind, undo) => set((s) => ({ undo: { ...s.undo, [kind]: undo } })),
  setLatestPrompt: (kind, text) => {
    if (get().latestPrompt[kind] !== text) set((s) => ({ latestPrompt: { ...s.latestPrompt, [kind]: text } }))
  },
  run: async (req) => {
    if (get().busy || !req.prompt.trim()) return
    const id = newRequestId()
    const { kind } = req
    // the prompt box is read-only until the answer is in
    set((s) => ({ busy: true, action: req.action, owner: kind, requestId: id, error: { ...s.error, [kind]: null } }))
    try {
      const res = await api().promptHelper.run({
        id,
        action: req.action,
        prompt: req.prompt,
        kind,
        ...(req.style ? { style: req.style } : {}),
        ...(req.action === 'variations' ? { count: req.count } : {})
      })
      if (req.action === 'variations') {
        get().setVariations(kind, res.prompts.map((text) => ({ text, on: true })))
      } else if (res.prompts[0]) {
        // The box is read-only meanwhile, but the prompt can still change from outside (Use these settings): then the
        // answer belongs to a prompt that is gone, and is dropped.
        if (get().latestPrompt[kind] !== req.prompt) get().setError(kind, 'The prompt changed while LLM Suite worked, so its answer was not used.')
        else {
          get().setUndo(kind, { before: req.prompt, after: res.prompts[0] })
          req.onPrompt(req.prompt, res.prompts[0])
        }
      }
    } catch (e) {
      if (!isCancelled(e)) get().setError(kind, helperErrorText(e))
    } finally {
      set({ busy: false, action: null, owner: null, requestId: null })
    }
  },
  cancel: () => {
    const id = get().requestId
    if (id) void api().promptHelper.cancel(id)
  }
}))
