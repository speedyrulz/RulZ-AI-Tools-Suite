import { api } from '../lib/api'
import { useApp } from './app'
import { useCatalog } from './catalog'
import { useCreate } from './create'
import { useGallery } from './gallery'
import { useJobs } from './jobs'
import { useServers } from './servers'
import { useTests } from './tests'
import { initVideo } from './video'

/** Loads everything the pages start from. Create comes last: it reads the settings and the recipes. */
export async function bootStores(): Promise<void> {
  await Promise.all([useApp.getState().init(), useServers.getState().load(), useCatalog.getState().load(), useJobs.getState().load()])
  await useCreate.getState().init()
  initVideo()
  // After the recipes: a finished test without a grid picture is drawn as soon as its list arrives.
  await useTests.getState().load()
}

/** Subscribes to the main process's events once; returns the unsubscribe function. */
export function startEvents(): () => void {
  const on = api().on
  const offs = [
    on.jobs((jobs) => useJobs.getState().setJobs(jobs)),
    on.preview((frame) => useJobs.getState().setPreview(frame)),
    on.servers((statuses) => {
      const before = new Set(useServers.getState().statuses.filter((s) => s.online).map((s) => s.id))
      useServers.getState().setStatuses(statuses)
      // A server that was not online before: the model lists and LoRAs main answered [] to may be filled now.
      if (statuses.some((s) => s.online && !before.has(s.id))) void useCatalog.getState().reloadForServers()
      useCreate.getState().scheduleCheck()
    }),
    on.tests((tests) => useTests.getState().setTests(tests)),
    on.libraryAdded((items) => {
      useCreate.getState().onLibraryAdded(items)
      useGallery.getState().onLibraryAdded(items)
    })
  ]
  return () => offs.forEach((off) => off())
}

/** Opens a picture's detail view in the Gallery. */
export function openPicture(id: string): void {
  useApp.getState().setPage('gallery')
  void useGallery.getState().openDetail(id)
}
