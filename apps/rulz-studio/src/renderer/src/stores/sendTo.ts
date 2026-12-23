// "Send to" in the window (docs/send-to-contract.md in the suite repository): another RulZ app (the Trainer) handed over a LoRA.
// The main process keeps what arrived until this store says it is done. Here the Create page opens, the LoRA is found in
// the server's own list by its exact name and added to the stack of the recipe, and the user is told what happened.
//
// Rules this file keeps:
// - Only the LoRA stack changes: nothing else of the recipe, no duplicates (addLora refuses one). A LoRA that does not fit
//   the recipe's model is still added, with a warning, because the LoRA list lets a user add such a LoRA by hand too.
// - It never starts, queues or checks a render, and never touches a server except to read its LoRA list again.
// - A window that is open on another page is not thrown away: the message says so, and "Open in Create" waits for the user.
// - What could not be added stays in the main process (and here, as a message with Try again) until the user dismisses it.
// - A hand-over the user dismissed while it was being worked on changes nothing afterwards: no add, no message.
// - A message with a button is never dropped to make room: its LoRA would be out of reach until a reload.
import type { LoraInfo } from '@shared/types'
import { findLoraByName, shownName, type SendArrival } from '@shared/sendTo'
import { create } from 'zustand'
import { api } from '../lib/api'
import { familyLabel, loraNote } from '../lib/create'
import { errorMessage } from '../lib/notify'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { currentRecipe, useCreate } from './create'
import { isRentalId } from '../lib/rental'
import { selectOnlineIds, useServers } from './servers'

export interface SendNotice {
  /** The hand-over's id. */
  id: string
  tone: 'ok' | 'warn' | 'info'
  text: string
  hint?: string
  /** The one button: look again, or open Create now (a window was open). */
  action?: 'retry' | 'open'
}

interface SendToState {
  notices: SendNotice[]
  /** The page has booted: only then is anything added (Create's own start would replace the LoRAs). */
  started: boolean
  /** Starts after the stores are loaded, and takes what is waiting. */
  start: () => Promise<void>
  /** Asks the main process what is waiting and deals with what is new. A no-op before start(). */
  pull: () => Promise<void>
  retry: (id: string) => Promise<void>
  openInCreate: (id: string) => Promise<void>
  dismiss: (id: string) => Promise<void>
}

/** True while a dialog is open on the page: the user is in the middle of something. */
let dialogOpen = (): boolean =>
  typeof document !== 'undefined' && document.querySelector('[role="dialog"], [role="alertdialog"]') !== null

/** For tests: the page's own DOM is not there. */
export function setDialogProbe(probe: (() => boolean) | null): void {
  dialogOpen = probe ?? (() => typeof document !== 'undefined' && document.querySelector('[role="dialog"], [role="alertdialog"]') !== null)
}

/**
 * The hand-overs this page session has seen (by id), the ones being worked on, and the ones the user dismissed. An id stays
 * in `known` for the session, also after its message went away or was dismissed: the main process may still hold it for a
 * moment (the "done" call can fail or be late), and the next look at what is pending must not show it a second time.
 */
const known = new Map<string, SendArrival>()
const working = new Set<string>()
const dismissed = new Set<string>()

/** For tests: forget what this module remembers. */
export function resetSendToModule(): void {
  known.clear()
  working.clear()
  dismissed.clear()
}

/** Messages shown at once. Messages with a button are never dropped, so the list can be longer (it scrolls). */
const MAX_NOTICES = 4
/** The server chosen on the page may change while its list is read; after this many changes the user is asked to try again. */
const MAX_SERVER_CHANGES = 3

export const useSendTo = create<SendToState>()((set, get) => {
  const show = (notice: SendNotice): void =>
    set((s) => {
      const list = [...s.notices.filter((n) => n.id !== notice.id), notice]
      // Too many: drop the oldest ones without a button first, never the new one and never one with a button.
      for (let i = 0; list.length > MAX_NOTICES && i < list.length - 1; ) {
        if (list[i].action) i++
        else list.splice(i, 1)
      }
      return { notices: list }
    })
  const finish = async (id: string): Promise<void> => {
    try {
      await api().sendTo.done(id)
    } catch {
      /* the main process forgets it at the next quit */
    }
  }

  /** Opens Create, looks the LoRA up on the server again and adds it. */
  const place = async (a: SendArrival): Promise<void> => {
    const name = a.lora ?? ''
    const shown = shownName(name)
    if (working.has(a.id)) return
    working.add(a.id)
    try {
      useApp.getState().setPage('create')
      // The user may dismiss the hand-over, or choose another server, while the list is read.
      const gone = (): boolean => dismissed.has(a.id)
      let list: LoraInfo[] | null = null
      for (let changes = 0; list === null; ) {
        const online = selectOnlineIds(useServers.getState())
        const chosen = useCreate.getState().gpu
        // a rental has no folder of this PC's servers a LoRA could land in: the own cards are read, as for Both
        const serverId = chosen !== 'both' && !isRentalId(chosen) ? chosen : undefined
        if (online.length === 0 || (serverId && !online.includes(serverId))) {
          show({
            id: a.id,
            tone: 'warn',
            text: online.length === 0 ? `No ComfyUI server is online, so ${shown} was not added.` : `The server chosen on this page is offline, so ${shown} was not added.`,
            hint: 'Start ComfyUI or choose another server, then press Try again. RulZ Render keeps it until then.',
            action: 'retry'
          })
          return
        }
        let read: LoraInfo[] | null = null
        let failure: unknown = null
        try {
          read = await api().sendTo.loras(serverId)
        } catch (e) {
          failure = e
        }
        if (gone()) return
        // The answer (or the failure) is that of the server chosen when the read started: not used when another is chosen now.
        if (useCreate.getState().gpu !== chosen) {
          if (++changes >= MAX_SERVER_CHANGES) {
            show({
              id: a.id,
              tone: 'warn',
              text: `The server chosen on this page kept changing, so ${shown} was not added.`,
              hint: 'Press Try again when the server is chosen.',
              action: 'retry'
            })
            return
          }
          continue
        }
        if (read === null) {
          show({ id: a.id, tone: 'warn', text: `Could not read the LoRAs of the server, so ${shown} was not added: ${errorMessage(failure)}`, action: 'retry' })
          return
        }
        list = read
      }
      const info = findLoraByName(list, name)
      if (!info) {
        show({
          id: a.id,
          tone: 'warn',
          text: `ComfyUI does not list ${shown}.`,
          hint: 'It may be on another server than the one chosen on this page, ComfyUI may be offline, or it may need a restart to see new files. Press Try again after that.',
          action: 'retry'
        })
        return
      }
      // The list has the file now: the page's own list (the Add LoRA panel, the family note) gets it too.
      useCatalog.setState((s) => ({
        loras: s.loras.some((l) => l.file === info.file) ? s.loras.map((l) => (l.file === info.file ? info : l)) : [...s.loras, info]
      }))
      const file = shownName(info.file)
      if (useCreate.getState().loras.some((l) => l.file === info.file)) {
        show({ id: a.id, tone: 'ok', text: `${file} is already in the LoRAs on this page.` })
        await finish(a.id)
        return
      }
      useCreate.getState().addLora(info)
      const recipe = currentRecipe(useCreate.getState().recipeId)
      const note = recipe ? loraNote(info, recipe.family) : null
      if (note?.kind === 'mismatch' && recipe) {
        show({
          id: a.id,
          tone: 'warn',
          text: `Added ${file} to the LoRAs on this page.`,
          hint: `It was trained for ${familyLabel(note.family)}, but the recipe here is ${recipe.label}. Check that it fits, or take it off the list.`
        })
      } else if (note?.kind === 'unknown' && recipe) {
        show({
          id: a.id,
          tone: 'warn',
          text: `Added ${file} to the LoRAs on this page.`,
          hint: `RulZ Render does not know which model it was trained for, so it cannot tell if it fits ${recipe.label}.`
        })
      } else show({ id: a.id, tone: 'ok', text: `Added ${file} to the LoRAs on this page.` })
      await finish(a.id)
    } finally {
      working.delete(a.id)
    }
  }

  const handle = async (a: SendArrival, force: boolean): Promise<void> => {
    if (a.problem || !a.lora) {
      show({ id: a.id, tone: 'warn', text: a.problem ?? `${a.from} sent something that cannot be used.` })
      await finish(a.id)
      return
    }
    if (!force && dialogOpen()) {
      show({
        id: a.id,
        tone: 'info',
        text: `${a.from} sent the LoRA ${shownName(a.lora)}, but a window is open, so it was not added.`,
        hint: 'What is open stays as it is. Press Open in Create when you are ready.',
        action: 'open'
      })
      return
    }
    await place(a)
  }

  return {
    notices: [],
    started: false,
    start: async () => {
      set({ started: true })
      await get().pull()
    },
    pull: async () => {
      if (!get().started) return
      let list: SendArrival[]
      try {
        list = await api().sendTo.pending()
      } catch {
        return
      }
      for (const a of list) {
        if (known.has(a.id)) continue
        known.set(a.id, a)
        await handle(a, false)
      }
    },
    retry: async (id) => {
      const a = known.get(id)
      if (a && !dismissed.has(id)) await place(a)
    },
    openInCreate: async (id) => {
      const a = known.get(id)
      if (a && !dismissed.has(id)) await handle(a, true)
    },
    dismiss: async (id) => {
      dismissed.add(id) // (stays in `known`, so a look at what is still pending does not bring it back)
      set((s) => ({ notices: s.notices.filter((n) => n.id !== id) }))
      await finish(id)
    }
  }
})
