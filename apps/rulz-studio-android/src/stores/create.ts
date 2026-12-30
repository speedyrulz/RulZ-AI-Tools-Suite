import { toast } from 'sonner'
import { create } from 'zustand'
import type { GpuChoice, LoraInfo, ParamKey, RecipeCheck, RecipeSummary, SeedMode } from '@shared/types'
import type { PhoneItem } from '@shared/phone'
import {
  canGenerate,
  clampCount,
  clampStrength,
  effectiveGpu,
  newLoraEntry,
  randomSeed,
  toggleTrigger,
  type LoraEntry
} from '../lib/create'
import { buildBatchRequest, createBlocker, createFormFromItem, initialCreateForm, placeRecipe, restoreCreateForm, type CreateForm, type Values } from '../lib/forms'
import { prefStore } from '../lib/native'
import { link } from '../lib/remote'
import { createSaver } from '../lib/formSavers'
import { loadForm } from '../lib/savedForms'
import { selectOnlineIds, useCatalog } from './catalog'
import { currentComputer } from './link'

// The Create tab's form. The phone keeps its own last form (Preferences) and never writes the computer's settings.

interface Snapshot {
  variantId: string
  models: Record<string, string>
  values: Values
}

interface CreateState {
  /** The form is in place (restored or new). */
  ready: boolean
  form: CreateForm | null
  checks: RecipeCheck[] | null
  submitting: boolean
  /** Shown after Use these settings when the card that made the picture is offline. */
  note: string | null
  /** Per recipe, for this session: what was chosen last. */
  memory: Record<string, Snapshot>

  init: () => Promise<void>
  selectRecipe: (id: string) => void
  selectVariant: (id: string) => void
  setModel: (slot: string, file: string) => void
  setValue: (key: ParamKey, value: string | number) => void
  setSize: (width: number, height: number) => void
  /** A typed seed: in Random mode it switches to Fixed (a typed seed would otherwise be ignored). */
  typeSeed: (seed: number) => void
  rollSeed: () => void
  setSeedMode: (mode: SeedMode) => void
  setCount: (n: number) => void
  setGpu: (gpu: GpuChoice) => void
  addLora: (info: LoraInfo) => void
  removeLora: (file: string) => void
  setStrength: (file: string, strength: number) => void
  toggleTrigger: (file: string, word: string) => void
  runCheck: () => Promise<RecipeCheck[] | null>
  start: () => Promise<boolean>
  applyItem: (item: PhoneItem) => boolean
  reset: () => void
}

export function currentRecipe(recipeId: string): RecipeSummary | undefined {
  return useCatalog.getState().recipes.find((r) => r.id === recipeId)
}

/** The form is saved per computer, a moment after the last change; a forgotten computer's form is never saved again. */
const scheduleSave = (form: CreateForm): void => {
  const id = currentComputer()?.id
  if (id) createSaver.schedule(id, form)
}
const flushSave = (): void => createSaver.flush()
/** The last Use these settings: the form it replaced, and the form it put there. */
let replaced: { prev: { form: CreateForm; note: string | null }; applied: CreateForm } | null = null
let checkTimer: ReturnType<typeof setTimeout> | undefined
/** Only the newest check may set `checks`: an older one (another model file) can answer last. */
let checkTicket = 0
/** What a check is about: recipe, variant and model files. A check answer is good while this is unchanged. */
const choiceKey = (f: Pick<CreateForm, 'recipeId' | 'variantId' | 'models'>): string =>
  JSON.stringify([f.recipeId, f.variantId, Object.entries(f.models).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))])
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export const useCreate = create<CreateState>()((set, get) => {
  /** Applies a change to the form, saves it soon, and re-checks the models when asked. */
  const update = (patch: Partial<CreateForm>, opts: { check?: boolean; keepChecks?: boolean } = {}): void => {
    const form = get().form
    if (!form) return
    set({ form: { ...form, ...patch }, ...(opts.check && !opts.keepChecks ? { checks: null } : {}) })
    scheduleSave({ ...form, ...patch })
    if (opts.check) {
      clearTimeout(checkTimer)
      checkTimer = setTimeout(() => void get().runCheck(), 300)
    }
  }

  const loadFolders = (recipe: RecipeSummary): void => {
    for (const slot of recipe.modelSlots) void useCatalog.getState().ensureFolder(slot.folder)
  }

  return {
    ready: false,
    form: null,
    checks: null,
    submitting: false,
    note: null,
    memory: {},

    init: async () => {
      const cat = useCatalog.getState()
      const recipes = cat.recipes.filter((r) => r.task === 'text-to-image')
      if (recipes.length === 0) return
      // Already in place and its recipe is still there: keep what the owner is working on.
      const have = get().form
      if (have && recipes.some((r) => r.id === have.recipeId)) {
        set({ ready: true })
        loadFolders(currentRecipe(have.recipeId)!)
        void get().runCheck()
        return
      }
      const computerId = currentComputer()?.id
      const saved = await loadForm(prefStore, 'lastCreate', computerId)
      // Another computer became current while the form was read: it is not this computer's form.
      if (currentComputer()?.id !== computerId || get().form) return
      const form = restoreCreateForm(saved, cat.recipes, cat.loras, cat.defaultGpu) ?? initialCreateForm(recipes[0], cat.defaultGpu)
      set({ form, ready: true, checks: null })
      loadFolders(currentRecipe(form.recipeId)!)
      void cat.ensureFolder('loras')
      await get().runCheck()
    },

    selectRecipe: (id) => {
      const s = get()
      const form = s.form
      const recipe = currentRecipe(id)
      if (!form || !recipe || id === form.recipeId) return
      const memory = { ...s.memory, [form.recipeId]: { variantId: form.variantId, models: form.models, values: form.values } }
      const saved = memory[id]
      // The prompt stays when switching; everything else comes from the recipe or what was chosen there before.
      const carry: Values = {}
      if (form.values.prompt !== undefined) carry.prompt = form.values.prompt
      if (form.values.negative !== undefined) carry.negative = form.values.negative
      const patch = saved
        ? placeRecipe(recipe, saved.variantId, { models: saved.models, values: { ...saved.values, ...carry } })
        : placeRecipe(recipe, recipe.variants[0].id, { values: carry })
      loadFolders(recipe)
      set({ memory })
      update(patch, { check: true })
    },

    selectVariant: (id) => {
      const form = get().form
      const recipe = form && currentRecipe(form.recipeId)
      if (!form || !recipe || id === form.variantId) return
      const carry: Values = {}
      for (const k of ['prompt', 'negative', 'width', 'height'] as const) if (form.values[k] !== undefined) carry[k] = form.values[k]
      update(placeRecipe(recipe, id, { values: carry }), { check: true })
    },

    setModel: (slot, file) => {
      const form = get().form
      if (form) update({ models: { ...form.models, [slot]: file } }, { check: true })
    },
    setValue: (key, value) => {
      const form = get().form
      if (form) update({ values: { ...form.values, [key]: value } })
    },
    setSize: (width, height) => {
      const form = get().form
      if (form) update({ values: { ...form.values, width, height } })
    },
    typeSeed: (seed) => {
      const form = get().form
      if (!form) return
      update({ seed, ...(form.seedMode === 'random' && seed !== form.seed ? { seedMode: 'fixed' as const } : {}) })
    },
    rollSeed: () => update({ seed: randomSeed() }),
    setSeedMode: (seedMode) => update({ seedMode }),
    setCount: (n) => update({ count: clampCount(n) }),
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
      if (form) update({ loras: form.loras.map((l): LoraEntry => (l.file === file ? { ...l, strength: clampStrength(strength) } : l)) })
    },
    toggleTrigger: (file, word) => {
      const form = get().form
      if (form) update({ loras: form.loras.map((l) => (l.file === file ? toggleTrigger(l, word) : l)) })
    },

    runCheck: async () => {
      const form = get().form
      const recipe = form && currentRecipe(form.recipeId)
      if (!form || !recipe) return null
      const ticket = ++checkTicket
      let checks: RecipeCheck[]
      try {
        checks = await link.invoke('recipes.check', recipe.id, form.variantId, form.models)
      } catch {
        return null
      }
      const now = get().form
      // The choice (recipe, variant or model files) may have changed while the check ran.
      if (!now || choiceKey(now) !== choiceKey(form)) return null
      // A newer check (same choice) may be running: only the newest sets `checks`, this answer is still right.
      if (ticket === checkTicket) set({ checks })
      return checks
    },

    start: async () => {
      const s = get()
      const form = s.form
      const recipe = form && currentRecipe(form.recipeId)
      if (s.submitting || !form || !recipe) return false
      const blocker = createBlocker(form)
      if (blocker) {
        toast.error(blocker)
        return false
      }
      set({ submitting: true })
      try {
        const key = choiceKey(form)
        const result = await get().runCheck()
        const now = get().form
        // null with a changed choice: the check was about something else. Say so instead of doing nothing.
        if (!result && now && choiceKey(now) !== key) {
          toast.error('The model choice changed while it was being checked. Press Start again.')
          return false
        }
        const checks = result ?? get().checks
        const online = selectOnlineIds(useCatalog.getState())
        const fresh = get().form!
        if (!canGenerate(checks, effectiveGpu(fresh.gpu, online))) {
          toast.error('No server can run this model right now. See the list under the button.')
          return false
        }
        const built = buildBatchRequest(recipe, fresh, online)
        const res = await link.invoke('queue.submit', built.req)
        update({ seed: built.nextSeed })
        set({ note: null })
        toast.success(`Started ${res.jobIds.length} ${res.jobIds.length === 1 ? 'picture' : 'pictures'}. Follow them in the Queue.`)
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
      if (!recipe || recipe.task !== 'text-to-image') {
        toast.error(`The recipe ${item.recipeLabel} can't be used for Create here.`)
        return false
      }
      if (!form) return false
      const r = createFormFromItem(item, recipe, cat.loras, cat.servers, selectOnlineIds(cat), form)
      // A second use before anything was changed keeps the form from before the first.
      const prev = replaced?.applied === form ? replaced.prev : { form, note: get().note }
      replaced = { prev, applied: r.form }
      loadFolders(recipe)
      set({ form: r.form, note: r.note, checks: null })
      scheduleSave(r.form)
      flushSave()
      void get().runCheck()
      const computerId = currentComputer()?.id
      if (JSON.stringify(prev.form) !== JSON.stringify(r.form))
        toast('Settings put in Create.', {
          id: 'undo-create',
          duration: 10_000,
          action: {
            label: 'Undo',
            onClick: () => {
              // Another computer's form is on screen by now: leave it.
              // So is a form that was changed since (see below).
              if (currentComputer()?.id !== computerId || get().form !== r.form) return
              replaced = null
              const back = currentRecipe(prev.form.recipeId)
              if (back) loadFolders(back)
              set({ form: prev.form, note: prev.note, checks: null })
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
      clearTimeout(checkTimer)
      checkTicket++
      set({ ready: false, form: null, checks: null, submitting: false, note: null, memory: {} })
    }
  }
})

// Undo puts the whole form back, so it is no longer offered once something in the new one was changed.
useCreate.subscribe((s) => {
  if (!replaced || s.form === replaced.applied) return
  replaced = null
  toast.dismiss('undo-create')
})
