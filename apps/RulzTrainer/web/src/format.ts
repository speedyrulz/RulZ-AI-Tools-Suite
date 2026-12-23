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

/** The classic's `f"{lr:.2e}"`: 1e-4 -> "1.00e-04". "-" when there is no number. */
export function sciText(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '-'
  if (v === 0) return '0.00e+00'
  const [m, e] = v.toExponential(2).split('e')
  const sign = e.startsWith('-') ? '-' : '+'
  return `${m}e${sign}${e.replace(/^[+-]/, '').padStart(2, '0')}`
}

/** sciText with one digit after the point: "2.3e-04". */
export function sciShort(v: number): string {
  const [m, e] = v.toExponential(1).split('e')
  return `${m}e${e.startsWith('-') ? '-' : '+'}${e.replace(/^[+-]/, '').padStart(2, '0')}`
}

/** One decimal, "n/a" when there is no number (the classic's likeness text, without a percent sign unless asked). */
export function oneDecimal(v: number | null | undefined, suffix = ''): string {
  return v == null || !Number.isFinite(v) ? 'n/a' : `${v.toFixed(1)}${suffix}`
}

/** 4 decimals for loss; "-" when unknown. */
export function fourDecimals(v: number | null | undefined): string {
  return v == null || !Number.isFinite(v) ? '-' : v.toFixed(4)
}

/** "21 min", "2 h 05 min", "40 s": a span of seconds as the classic's `duration_text`. */
export function durationText(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return ''
  const s = Math.round(seconds)
  if (s < 60) return `${s} s`
  return etaText(s) || '1 min'
}

const WHEN = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })

/** Epoch seconds -> "Dec 8, 09:12"; "" when unknown. */
export function whenText(epoch: number | null | undefined): string {
  if (epoch == null || !Number.isFinite(epoch) || epoch <= 0) return ''
  return WHEN.format(new Date(epoch * 1000))
}

/**
 * A share (0 to 1) as a whole-number percent that says 100 only when the whole is reached: step 399 of 400 is 99%,
 * not 100% (rounding said the run was done while it still trained).
 */
export function wholePercent(frac: number): number {
  if (!(frac > 0)) return 0
  return frac >= 1 ? 100 : Math.min(99, Math.round(frac * 100))
}

/** A whole-number percent of step over total, or null. */
export function percentOf(step: number | null | undefined, total: number | null | undefined): number | null {
  if (step == null || total == null || !(total > 0)) return null
  return wholePercent(step / total)
}
