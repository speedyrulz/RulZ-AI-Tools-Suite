import type { RentalState } from '@shared/rental'
import { api } from '../lib/api'
import { useApp } from './app'
import { useClipUpscale } from './clipUpscale'
import { useCatalog } from './catalog'
import { flushPendingSave, useCreate } from './create'
import { useEdit } from './edit'
import { useGallery } from './gallery'
import { useJobs } from './jobs'
import { useLikeness } from './likeness'
import { usePresets } from './presets'
import { useRental } from './rental'
import { reconcileRentalChoices } from './rentalChoice'
import { useSendTo } from './sendTo'
import { useServers } from './servers'
import { useTests } from './tests'
import { initVideo, useVideo } from './video'
import { useWorkflows } from './workflows'

/** Loads everything the pages start from. Create comes last: it reads the settings and the recipes. */
export async function bootStores(): Promise<void> {
  // The rental's state is read with the rest: Create's saved card choice is judged against it.
  await Promise.all([useApp.getState().init(), useServers.getState().load(), useRental.getState().init(), useCatalog.getState().load(), useJobs.getState().load()])
  await useCreate.getState().init()
  initVideo()
  // A saved choice that points at a rental that is gone goes back to the default (nothing was seen, so nothing is said).
  reconcileRentalChoices({ silent: true })
  // After the recipes: a finished test without a grid picture is drawn as soon as its list arrives.
  await Promise.all([useLikeness.getState().load(), useClipUpscale.getState().load(), useTests.getState().load(), usePresets.getState().load()])
}

const RECHECK_MS = 30_000
let lastRecheck = 0

/** Changes when a rental server may have come or gone (the main process lists it while the rental is ready and reachable). */
function rentalServerKey(s: RentalState | null): string {
  const r = s?.rental
  return r && !r.gone ? `${r.label}|${r.phase}|${r.connected}` : ''
}

/** Subscribes to the main process's events once; returns the unsubscribe function. */
export function startEvents(): () => void {
  const on = api().on
  const offs = [
    on.jobs((change) => useJobs.getState().applyChange(change)),
    on.preview((frame) => useJobs.getState().setPreview(frame)),
    on.servers((statuses) => {
      const before = new Set(useServers.getState().statuses.filter((s) => s.online).map((s) => s.id))
      useServers.getState().setStatuses(statuses)
      const after = new Set(statuses.filter((s) => s.online).map((s) => s.id))
      // A server that was not online before: the model lists and LoRAs main answered [] to may be filled now.
      if (statuses.some((s) => s.online && !before.has(s.id))) void useCatalog.getState().reloadForServers()
      // The checks look at the online servers and their model lists: re-run them when that set changed, and every
      // 30 s (main keeps a model list that long), so a model added on a server that stayed online is seen too.
      const changed = after.size !== before.size || [...after].some((id) => !before.has(id))
      if (changed || Date.now() - lastRecheck >= RECHECK_MS) {
        lastRecheck = Date.now()
        useCreate.getState().scheduleCheck()
        useEdit.getState().scheduleCheck()
        void useVideo.getState().runCheck()
      }
    }),
    on.rental((state) => {
      const before = rentalServerKey(useRental.getState().state)
      useRental.getState().apply(state)
      if (rentalServerKey(state) === before) {
        reconcileRentalChoices()
        return
      }
      // A rental server came or went: the list of servers is read again, then the choices that named it are judged and
      // the checks of the pages asked again.
      void useServers
        .getState()
        .load()
        .then(() => {
          reconcileRentalChoices()
          useCreate.getState().scheduleCheck()
          useEdit.getState().scheduleCheck()
          void useVideo.getState().runCheck()
        })
    }),
    // A Windows notification was clicked.
    on.openPage((page) => useApp.getState().setPage(page)),
    on.likeness((records) => useLikeness.getState().setRecords(records)),
    on.clipUpscales((list) => useClipUpscale.getState().setList(list)),
    on.tests((tests) => useTests.getState().setTests(tests)),
    // A LoRA another RulZ app handed over (Send to): taken only after the stores are loaded (see SendTo.start)
    on.sendTo(() => void useSendTo.getState().pull()),
    on.libraryAdded((items) => {
      useCreate.getState().onLibraryAdded(items)
      useGallery.getState().onLibraryAdded(items)
      useWorkflows.getState().onLibraryAdded(items)
    })
  ]
  // A change made in the last 0.8 s is still waiting on its timer when the window closes.
  const hasWindow = typeof window !== 'undefined' && typeof window.addEventListener === 'function'
  if (hasWindow) window.addEventListener('pagehide', flushPendingSave)
  return () => {
    offs.forEach((off) => off())
    if (hasWindow) window.removeEventListener('pagehide', flushPendingSave)
  }
}

/** Opens a picture's detail view in the Gallery. */
export function openPicture(id: string): void {
  useApp.getState().setPage('gallery')
  void useGallery.getState().openDetail(id)
}
