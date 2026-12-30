import { toast } from 'sonner'
import { create } from 'zustand'
import type { GpuChoice, LoraInfo, RecipeCheck, RecipeSummary } from '@shared/types'
import { VIDEO_MAX_SECONDS, VIDEO_MIN_SECONDS, videoFrames } from '@shared/video'
import type { PhoneItem } from '@shared/phone'
import { canGenerate, clampStrength, effectiveGpu, newLoraEntry, randomSeed, toggleTrigger } from '../lib/create'
import { buildVideoRequest, initialVideoForm, restoreVideoForm, videoBlocker, videoFormFromItem, videoModels, type VideoForm } from '../lib/forms'
import { prefStore } from '../lib/native'
import { EXTENDED_CLIP_NOTE, isExtendedClip } from '../lib/gallery'
import { scalePhoto } from '../lib/photo'
import { link } from '../lib/remote'
import { videoSaver } from '../lib/formSavers'
import { loadForm } from '../lib/savedForms'
import { uploadPng } from '../lib/transfer'
import { modeOfTask, recipeForMode, startFrameLimit, videoDefaults, type VideoMode, type VideoSeedMode } from '../lib/video'
import { selectOnlineIds, useCatalog } from './catalog'
import { currentComputer } from './link'

// The Video tab's form: the same as the computer's Video page (one clip per Start, MiniMax H3 video recipes).

interface VideoState {
  ready: boolean
  form: VideoForm | null
  /** A small picture of a start frame taken from the phone's photos (not kept). */
  referencePreview: string | null
  checks: RecipeCheck[] | null
  submitting: boolean
  /** 0..1 while a photo is being sent, else null. */
  uploading: number | null
  note: string | null

  recipe: () => RecipeSummary | undefined
  init: () => Promise<void>
  setMode: (mode: VideoMode) => void
  setPrompt: (text: string) => void
  setSeconds: (s: number) => void
  setSize: (w: number, h: number) => void
  setKnots: (k: string) => void
  setAdapter: (file: string) => void
  setSeedMode: (m: VideoSeedMode) => void
  typeSeed: (n: number) => void
  rollSeed: () => void
  setGpu: (g: GpuChoice) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  /** Takes a Gallery picture as the start frame (inputs.fromItem) and switches to the start-frame mode. */
  useGalleryPicture: (itemId: string) => Promise<boolean>
  /** Scales a photo from the phone, uploads it, and takes it as the start frame. */
  usePhoto: (file: Blob) => Promise<boolean>
  clearReference: () => void
  runCheck: () => Promise<RecipeCheck[] | null>
  blocker: () => string | null
  start: () => Promise<boolean>
  applyItem: (item: PhoneItem) => boolean
  reset: () => void
}

/** The form is saved per computer, a moment after the last change; a forgotten computer's form is never saved again. */
const scheduleSave = (form: VideoForm): void => {
  const id = currentComputer()?.id
  if (id) videoSaver.schedule(id, form)
}
const flushSave = (): void => videoSaver.flush()
/** The last Use these settings: the form it replaced, and the form it put there. */
let replaced: { prev: { form: VideoForm; note: string | null; referencePreview: string | null }; applied: VideoForm } | null = null
let checkTicket = 0
/** What a check is about: the mode (its recipe) and the adapter file. An answer is good while this is unchanged. */
const choiceKey = (f: Pick<VideoForm, 'mode' | 'adapter'>): string => JSON.stringify([f.mode, f.adapter])
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export const useVideo = create<VideoState>()((set, get) => {
  const update = (patch: Partial<VideoForm>): void => {
    const form = get().form
    if (!form) return
    set({ form: { ...form, ...patch } })
    scheduleSave({ ...form, ...patch })
  }

  return {
    ready: false,
    form: null,
    referencePreview: null,
    checks: null,
    submitting: false,
    uploading: null,
    note: null,

    recipe: () => {
      const f = get().form
      return f ? recipeForMode(useCatalog.getState().recipes, f.mode) : undefined
    },

    init: async () => {
      const cat = useCatalog.getState()
      if (!cat.recipes.some((r) => modeOfTask(r.task))) return
      if (!get().form) {
        const computerId = currentComputer()?.id
        const saved = await loadForm(prefStore, 'lastVideo', computerId)
        // Another computer became current while the form was read: it is not this computer's form.
        if (currentComputer()?.id !== computerId) return
        if (!get().form) set({ form: restoreVideoForm(saved, cat.recipes, cat.loras, cat.defaultGpu) })
      }
      set({ ready: true })
      void cat.ensureFolder('loras')
      await get().runCheck()
    },

    setMode: (mode) => {
      const form = get().form
      if (!form || mode === form.mode) return
      const d = videoDefaults(recipeForMode(useCatalog.getState().recipes, mode))
      // The prompt, length, size, LoRAs and seed stay; the knots and adapter follow the recipe's own defaults.
      update({ mode, knots: d.knots, adapter: '' })
      set({ checks: null })
      void get().runCheck()
    },
    setPrompt: (prompt) => update({ prompt }),
    setSeconds: (seconds) => {
      const s = Math.min(VIDEO_MAX_SECONDS, Math.max(VIDEO_MIN_SECONDS, Number.isFinite(seconds) ? seconds : VIDEO_MIN_SECONDS))
      update({ seconds: s, frames: videoFrames(s) })
    },
    setSize: (width, height) => update({ width, height }),
    setKnots: (knots) => update({ knots }),
    setAdapter: (adapter) => {
      update({ adapter })
      set({ checks: null })
      void get().runCheck()
    },
    setSeedMode: (seedMode) => update({ seedMode }),
    typeSeed: (seed) => update({ seed, seedMode: 'fixed' }),
    rollSeed: () => update({ seed: randomSeed() }),
    setGpu: (gpu) => update({ gpu }),

    addLora: (info) => {
      const form = get().form
      if (!form || form.loras.some((l) => l.file === info.file)) return
      update({ loras: [...form.loras, newLoraEntry(info)] })
    },
    removeLora: (file) => {
      const form = get().form
      if (form) update({ loras: form.loras.filter((l) => l.file !== file) })
    },
    setStrength: (file, strength) => {
      const form = get().form
      if (form) update({ loras: form.loras.map((l) => (l.file === file ? { ...l, strength: clampStrength(strength) } : l)) })
    },
    toggleTrigger: (file, word) => {
      const form = get().form
      if (form) update({ loras: form.loras.map((l) => (l.file === file ? toggleTrigger(l, word) : l)) })
    },

    useGalleryPicture: async (itemId) => {
      try {
        const info = await link.invoke('inputs.fromItem', itemId)
        set({ referencePreview: null })
        update({ reference: { ref: info.ref, width: info.width, height: info.height, itemId } })
        get().setMode('reference')
        return true
      } catch (e) {
        toast.error(message(e))
        return false
      }
    },

    usePhoto: async (file) => {
      if (get().uploading !== null) return false
      try {
        set({ uploading: 0 })
        const scaled = await scalePhoto(file, startFrameLimit(recipeForMode(useCatalog.getState().recipes, 'reference')))
        const info = await uploadPng(
          {
            start: (size) => link.invoke('phone.uploadStart', size),
            chunk: (id, offset, data) => link.invoke('phone.uploadChunk', id, offset, data),
            finish: (id) => link.invoke('phone.uploadFinish', id),
            cancel: (id) => link.invoke('phone.uploadCancel', id)
          },
          scaled.png,
          (done, total) => set({ uploading: done / total })
        )
        set({ referencePreview: scaled.preview })
        update({ reference: { ref: info.ref, width: info.width, height: info.height, itemId: null } })
        get().setMode('reference')
        return true
      } catch (e) {
        toast.error(`Couldn't send the photo: ${message(e)}`)
        return false
      } finally {
        set({ uploading: null })
      }
    },

    clearReference: () => {
      set({ referencePreview: null })
      update({ reference: null })
    },

    runCheck: async () => {
      const form = get().form
      const recipe = get().recipe()
      if (!form || !recipe) return null
      const variant = recipe.variants[0]
      const ticket = ++checkTicket
      const key = choiceKey(form)
      let checks: RecipeCheck[]
      try {
        checks = await link.invoke('recipes.check', recipe.id, variant.id, videoModels(recipe, form))
      } catch {
        return null
      }
      // The mode or adapter changed while it ran: the answer is about something else.
      const now = get().form
      if (!now || choiceKey(now) !== key) return null
      if (ticket === checkTicket) set({ checks })
      return checks
    },

    blocker: () => {
      const form = get().form
      return form ? videoBlocker(form, get().recipe()) : 'Loading…'
    },

    start: async () => {
      const s = get()
      if (s.submitting || s.uploading !== null || s.blocker()) return false
      set({ submitting: true })
      try {
        const key = choiceKey(get().form!)
        const result = await get().runCheck()
        // null with a changed choice: the check was about something else. Say so instead of submitting unchecked.
        if (!result && get().form && choiceKey(get().form!) !== key) {
          toast.error('The model choice changed while it was being checked. Press Start again.')
          return false
        }
        const checks = result ?? get().checks
        // The state may have moved while the check ran: read it fresh from here on.
        if (get().blocker()) return false
        const online = selectOnlineIds(useCatalog.getState())
        const form = get().form!
        if (!canGenerate(checks, effectiveGpu(form.gpu, online))) {
          toast.error('No server can run this video right now. See the list under the button.')
          return false
        }
        const recipe = get().recipe()!
        const built = buildVideoRequest(recipe, form, online)
        await link.invoke('queue.submit', built.req)
        update({ lastSeed: built.seed })
        set({ note: null })
        toast.success('Started one clip. Follow it in the Queue.')
        return true
      } catch (e) {
        toast.error(message(e))
        return false
      } finally {
        set({ submitting: false })
      }
    },

    applyItem: (item) => {
      const cat = useCatalog.getState()
      const recipe = cat.recipes.find((r) => r.id === item.settings.recipeId)
      const form = get().form
      if (isExtendedClip(item)) {
        toast.error(EXTENDED_CLIP_NOTE)
        return false
      }
      if (!recipe || !modeOfTask(recipe.task)) {
        toast.error(`The recipe ${item.recipeLabel} can't be used for Video here.`)
        return false
      }
      const r = videoFormFromItem(item, recipe, cat.loras, cat.servers, selectOnlineIds(cat), form ?? initialVideoForm(recipe, cat.defaultGpu))
      // A second use before anything was changed keeps the form from before the first.
      const prev = !form ? null : replaced?.applied === form ? replaced.prev : { form, note: get().note, referencePreview: get().referencePreview }
      replaced = prev && { prev, applied: r.form }
      set({ form: r.form, note: r.note, checks: null, referencePreview: null, ready: true })
      scheduleSave(r.form)
      flushSave()
      void cat.ensureFolder('loras')
      void get().runCheck()
      const computerId = currentComputer()?.id
      if (prev && JSON.stringify(prev.form) !== JSON.stringify(r.form))
        toast('Settings put in Video.', {
          id: 'undo-video',
          duration: 10_000,
          action: {
            label: 'Undo',
            onClick: () => {
              // Another computer's form is on screen by now: leave it.
              // So is a form that was changed since (see below).
              if (currentComputer()?.id !== computerId || get().form !== r.form) return
              replaced = null
              set({ ...prev, checks: null })
              scheduleSave(prev.form)
              flushSave()
              void get().runCheck()
            }
          }
        })
      return true
    },

    reset: () => {
      // What was changed last still goes to the computer it was changed for.
      flushSave()
      checkTicket++
      set({ ready: false, form: null, referencePreview: null, checks: null, submitting: false, uploading: null, note: null })
    }
  }
})

// Undo puts the whole form back, so it is no longer offered once something in the new one was changed.
useVideo.subscribe((s) => {
  if (!replaced || s.form === replaced.applied) return
  replaced = null
  toast.dismiss('undo-video')
})
