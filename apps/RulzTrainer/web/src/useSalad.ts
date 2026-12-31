// What the pages read from /api/v1/salad, kept current while something of it goes on.
import { useEffect, useState } from 'react'
import { SALAD, saladSendActive, type SaladAccount, type SaladMachines, type SaladSends } from './saladModel'
import { useSnapshot } from './store'
import { useRoute, type Route } from './useGpus'

const OFTEN = 3000
const NOW_AND_THEN = 30_000

/** SaladCloud is switched on in this app (nothing of it shows otherwise). */
export const useSaladOn = (): boolean => useSnapshot().state?.salad === true

/** A route that is read every few seconds while `busy` says so about its last answer. */
function useWork<T>(path: string, busy: (d: T) => boolean): Route<T> {
  const [often, setOften] = useState(false)
  const r = useRoute<T>(path, often ? OFTEN : NOW_AND_THEN)
  const now = r.data != null && busy(r.data)
  useEffect(() => setOften(now), [now])
  return r
}

export const useSaladAccount = (): Route<SaladAccount> => useRoute<SaladAccount>(SALAD, NOW_AND_THEN)
export const useSaladSends = (): Route<SaladSends> => useWork<SaladSends>(`${SALAD}/sends`, (d) => d.sends.some(saladSendActive))
export const useSaladMachines = (): Route<SaladMachines> => useWork<SaladMachines>(`${SALAD}/machines`, (d) => d.machines.some((m) => m.open))
