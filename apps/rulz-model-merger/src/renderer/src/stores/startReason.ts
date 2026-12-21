import { useSyncExternalStore } from 'react'
import { useKeys } from './keys'
import { useQuant } from './quant'
import { useMeasure } from './quantMeasure'
import { useVerify } from './quantVerify'
import { vastOffReason } from '../lib/quantVast'

/** Calls `onChange` when any store a start reason reads from changes (the reason itself reads them through getState). */
export function subscribeStartReason(onChange: () => void): () => void {
  const off = [useQuant.subscribe(onChange), useMeasure.subscribe(onChange), useVerify.subscribe(onChange), useKeys.subscribe(onChange)]
  return () => off.forEach((f) => f())
}

/** Why the Measure button is off, worked out again whenever any store it reads changes. */
export function useMeasureStartReason(): string | null {
  // A measurement set to rent a GPU (a request opened again from History) is held: rentals are off on Windows.
  return useSyncExternalStore(subscribeStartReason, () => vastOffReason(useMeasure.getState().form.target) ?? useMeasure.getState().startReason())
}

/** Why the Verify button is off, worked out again whenever any store it reads changes. */
export function useVerifyStartReason(): string | null {
  return useSyncExternalStore(subscribeStartReason, () => useVerify.getState().startReason())
}
