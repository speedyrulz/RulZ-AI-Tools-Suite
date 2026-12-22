// The small drawings of the drawn controls of Train > All settings: a curve per learning-rate schedule and the warm-up
// ramp. Presentational: they say nothing a screen reader needs (aria-hidden), and take their colour from the text
// colour of what holds them (CSS: tokens only), so a chosen curve is drawn in the chosen colour.
import type { ReactNode } from 'react'

const svg = (w: number, h: number, body: ReactNode, cls: string) => (
  <svg className={cls} viewBox={`0 0 ${w} ${h}`} width={w} height={h} fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden focusable="false">{body}</svg>
)

/** The learning-rate schedules the page can draw: the option's value -> its short name and its curve (64 x 32). */
export const SCHEDULE_ART: Record<string, { name: string; d: string }> = {
  constant: { name: 'Constant', d: 'M4 8H60' },
  cosine: { name: 'Cosine', d: 'M4 6C26 6 38 26 60 26' },
  linear: { name: 'Linear', d: 'M4 6L60 26' },
  rex: { name: 'Rex', d: 'M4 6C36 7 52 12 60 26' },
  cosine_restarts: { name: 'Restarts', d: 'M4 6C12 6 16 26 22 26V6C30 6 34 26 40 26V6C48 6 52 26 60 26' }
}

/** Every choice has a curve: only then are the choices drawn (a schedule the page does not know keeps the plain list). */
export function canDrawSchedule(values: unknown[]): boolean {
  return values.length > 0 && values.every((v) => typeof v === 'string' && v in SCHEDULE_ART)
}

export function ScheduleArt({ value }: { value: string }) {
  const a = SCHEDULE_ART[value]
  return a ? svg(64, 32, <path d={a.d} />, 'tf-curve') : null
}

/** How far along the run the warm-up ends, for the ramp: 0 to 1, or null when it cannot be said (no steps, no warm-up). */
export function rampShare(warmup: unknown, steps: unknown): number | null {
  if (typeof warmup !== 'number' || typeof steps !== 'number' || !(steps > 0) || !(warmup > 0)) return null
  return Math.min(1, warmup / steps)
}

/** The rate climbing from near nothing to its full value, then holding: the knee moves with the share (kept readable). */
export function RampArt({ share }: { share: number | null }) {
  const knee = 8 + Math.round(Math.max(0.12, Math.min(0.75, share ?? 0.25)) * 64)
  return svg(88, 40, <><path className="tf-ramp__base" d="M4 34H84" strokeWidth="1.5" /><path d={`M4 32L${knee} 8H84`} /></>, 'tf-ramp')
}
