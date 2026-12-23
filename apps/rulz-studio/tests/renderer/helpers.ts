import type { RentalScenario } from '@renderer/dev/fakeRental'
import { createFakeStudio, type FakeStudio } from '@renderer/dev/fakeStudio'
import { setApi } from '@renderer/lib/api'
import { setNotifier } from '@renderer/lib/notify'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { resetCreateModule, useCreate } from '@renderer/stores/create'
import { bootStores } from '@renderer/stores/events'
import { resetGalleryModule, useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { usePresets } from '@renderer/stores/presets'
import { resetRentalModule, useRental } from '@renderer/stores/rental'
import { useServers } from '@renderer/stores/servers'
import { resetTestsModule, useTests } from '@renderer/stores/tests'
import { useVideo } from '@renderer/stores/video'

export interface Harness {
  fake: FakeStudio
  errors: string[]
  infos: string[]
}

/** A fresh fake API and empty stores, loaded the way the app starts. */
export async function boot(opts: { withVideo?: boolean; withExtended?: boolean; rental?: RentalScenario } = {}): Promise<Harness> {
  resetCreateModule()
  resetRentalModule()
  resetGalleryModule()
  resetTestsModule()
  const fake = createFakeStudio(opts)
  setApi(fake)
  const errors: string[] = []
  const infos: string[] = []
  setNotifier({ error: (m) => errors.push(m), info: (m) => infos.push(m) })
  useApp.setState(useApp.getInitialState(), true)
  useServers.setState(useServers.getInitialState(), true)
  useRental.setState(useRental.getInitialState(), true)
  useCatalog.setState(useCatalog.getInitialState(), true)
  useJobs.setState(useJobs.getInitialState(), true)
  useCreate.setState(useCreate.getInitialState(), true)
  useGallery.setState(useGallery.getInitialState(), true)
  useTests.setState(useTests.getInitialState(), true)
  useVideo.setState(useVideo.getInitialState(), true)
  usePresets.setState(usePresets.getInitialState(), true)
  await bootStores()
  // Folder lists load without being awaited by init.
  await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
  return { fake, errors, infos }
}

export function teardown(): void {
  resetCreateModule()
  resetGalleryModule()
  resetTestsModule()
  setApi(null)
}
