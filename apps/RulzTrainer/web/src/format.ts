// Number and time text, matching the classic run strip.

/** Python's round(): halves go to the even number, so 0.5 -> 0 and 1.5 -> 2 (the classic eta_text uses it). */
export function pyRound(x: number): number {
  const f = Math.floor(x)
  const d = x - f
  if (d < 0.5) return f
  if (d > 0.5) return f + 1
  return f % 2 === 0 ? f : f + 1
}

/** "3 h 05 min", "42 min", "under a minute"; "" when the time left is unknown (the classic shows a dash). */
export function etaText(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return ''
  const minutes = pyRound(seconds / 60)
  if (minutes < 1) return 'under a minute'
  if (minutes < 60) return `${minutes} min`
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')} min`
}

const GROUPED = new Intl.NumberFormat('en-US')

/** 1200 -> "1,200" */
export function groupInt(n: number): string {
  return GROUPED.format(Math.round(n))
}

/** 412.3 -> "412 GB" */
export function gbText(gb: number): string {
  return `${groupInt(gb)} GB`
}

/** 12.34 -> "$12.34 · 40 h" (hours left rounded to a whole hour, dropped when unknown) */
export function creditText(dollars: number, hoursLeft: number | null): string {
  const money = `$${dollars.toFixed(2)}`
  return hoursLeft == null ? money : `${money} · ${Math.round(hoursLeft)} h`
}
