// One-time notes of the Quantize page. A dismissed note is remembered in the window's local storage, like the Sweep page
// remembers its workflow file (lib/grid.ts); a storage that is not available means the note shows again, never an error.

/** Rentals started by earlier versions ran under WSL: this version does not look at them. */
export const EARLIER_RENTALS_NOTE =
  'Rentals started by earlier versions (under WSL) are not checked by this version. Look at your vast.ai console once and destroy any you no longer need.'

export const EARLIER_RENTALS_NOTE_KEY = 'rulz.quantize.earlierRentalsNote'

export function earlierRentalsNoteDismissed(): boolean {
  try {
    return localStorage.getItem(EARLIER_RENTALS_NOTE_KEY) === 'dismissed'
  } catch {
    return false
  }
}

export function dismissEarlierRentalsNote(): void {
  try {
    localStorage.setItem(EARLIER_RENTALS_NOTE_KEY, 'dismissed')
  } catch {
    /* storage may be unavailable */
  }
}
