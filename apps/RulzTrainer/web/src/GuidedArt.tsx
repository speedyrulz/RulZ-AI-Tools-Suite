// The pictures of the Guided view (board B1 of docs/new-ui-overhaul-plan.md): what each goal trains, what the likeness
// covers, and a small drawing for the most common recommendations. Presentational only: every colour is a token of the
// design guide (the section tints, the chart colours, the page's own text colours), so both themes follow.
import type { ReactNode } from 'react'

const WHITE = 'var(--accent-fg)'

function PhotoCard({ x, y, rot, fill, opacity = 1, children }: { x: number; y: number; rot: number; fill: string; opacity?: number; children: ReactNode }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${rot})`}>
      <rect x={-27} y={-36} width={54} height={72} rx={7} fill={fill} fillOpacity={opacity} />
      {children}
    </g>
  )
}

const Person = ({ o }: { o: number }) => (
  <>
    <circle cx={0} cy={-10} r={10} fill={WHITE} fillOpacity={o} />
    <path d="M-19 36c0-15 8-23 19-23s19 8 19 23z" fill={WHITE} fillOpacity={o} />
  </>
)

/** The picture on a goal's tile: three photos of one person, three subjects in one style, one object. Null for a goal the app does not know. */
export function GoalArt({ goal }: { goal: string }): ReactNode {
  let label: string
  let body: ReactNode
  if (goal === 'character') {
    label = 'Three photos of the same person'
    body = (
      <>
        <PhotoCard x={76} y={64} rot={-10} fill="var(--chart-1)" opacity={0.45}><Person o={0.3} /></PhotoCard>
        <PhotoCard x={164} y={64} rot={10} fill="var(--chart-1)" opacity={0.45}><Person o={0.3} /></PhotoCard>
        <PhotoCard x={120} y={58} rot={0} fill="var(--chart-1)"><Person o={0.88} /></PhotoCard>
      </>
    )
  } else if (goal === 'style') {
    label = 'Three different subjects in one style'
    body = (
      <>
        <PhotoCard x={76} y={64} rot={-10} fill="var(--chart-4)" opacity={0.45}><circle cx={0} cy={2} r={15} fill={WHITE} fillOpacity={0.7} /></PhotoCard>
        <PhotoCard x={164} y={64} rot={10} fill="var(--chart-4)" opacity={0.45}><path d="M-17 20 0-14l17 34z" fill={WHITE} fillOpacity={0.7} /></PhotoCard>
        <PhotoCard x={120} y={58} rot={0} fill="var(--chart-4)"><rect x={-15} y={-12} width={30} height={30} rx={4} fill={WHITE} fillOpacity={0.9} /></PhotoCard>
      </>
    )
  } else if (goal === 'object') {
    label = 'One object'
    body = (
      <>
        <ellipse cx={120} cy={98} rx={62} ry={10} fill="var(--chart-3)" fillOpacity={0.25} />
        <path d="M120 22 156 40v38l-36 18-36-18V40z" fill="var(--chart-3)" />
        <path d="M120 58 156 40v38l-36 18z" fill="var(--shadow)" fillOpacity={0.3} />
        <path d="M120 58 84 40v38l36 18z" fill={WHITE} fillOpacity={0.18} />
      </>
    )
  } else return null
  return <svg className="ga" viewBox="0 0 240 120" role="img" aria-label={label}>{body}</svg>
}

/** Which of the goals has a picture (a tile without one keeps its icon). */
export const hasGoalArt = (goal: string): boolean => goal === 'character' || goal === 'style' || goal === 'object'

type Share = 'on' | 'half' | 'off'
const FOCUS: Record<string, [Share, Share]> = {
  face_only: ['on', 'off'],
  face_focus: ['on', 'half'],
  face_body: ['on', 'on'],
  body_focus: ['half', 'on'],
  body_only: ['off', 'on']
}

export const hasFocusArt = (focus: string): boolean => focus in FOCUS

/** A head and shoulders: the part the likeness covers is filled, the part it covers less is grey, the part it leaves out is an outline. */
export function FocusArt({ focus }: { focus: string }): ReactNode {
  const parts = FOCUS[focus]
  if (!parts) return null
  const paint = (s: Share) => (s === 'on'
    ? { fill: 'var(--accent)', stroke: 'var(--accent)' }
    : s === 'half' ? { fill: 'var(--faint)', stroke: 'var(--faint)' } : { fill: 'none', stroke: 'var(--faint)' })
  return (
    <svg className="fa" viewBox="0 0 48 60" aria-hidden="true">
      <circle cx={24} cy={13} r={9} strokeWidth={2} {...paint(parts[0])} />
      <path d="M7 57v-7c0-10 7-17 17-17s17 7 17 17v7z" strokeWidth={2} {...paint(parts[1])} />
    </svg>
  )
}

const n = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x))

/** Two bars, now and recommended, their heights in the ratio of the two numbers (never under a fifth of the taller). */
function Bars({ now, then, colour }: { now: number; then: number; colour: string }) {
  const top = Math.max(now, then, 1e-12)
  const h = (x: number) => clamp((x / top) * 44, 9, 44)
  return (
    <>
      <rect x={4} y={48 - h(now)} width={26} height={h(now)} rx={5} fill={colour} fillOpacity={0.4} />
      <path d="M40 30h14m-5-5 5 5-5 5" fill="none" stroke="var(--muted)" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
      <rect x={64} y={48 - h(then)} width={26} height={h(then)} rx={5} fill={colour} />
    </>
  )
}

/** The keys with a drawing: the six most common recommendations (open question 3 of the overhaul plan). */
export const OFFER_ART = ['resolutions', 'crop_augment', 'lora_rank', 'steps', 'learning_rate', 'batch_size'] as const

/**
 * The drawing on a recommendation's card, or null for a setting that has none (its card shows the two values as chips).
 * `now` and `value` are the draft's value and the recommended one, as the server gives them.
 */
export function OfferArt({ k, now, value }: { k: string; now: unknown; value: unknown }): ReactNode {
  let body: ReactNode = null
  let width = 94
  if (k === 'resolutions' && Array.isArray(value) && value.length > 0) {
    // one square per picture size, growing; four at most
    const sizes = [20, 30, 40, 46].slice(0, Math.min(value.length, 4))
    let x = 4
    body = sizes.map((s, i) => {
      const at = x
      x += s + 8
      return <rect key={i} x={at} y={48 - s} width={s} height={s} rx={5} fill="var(--chart-1)" fillOpacity={0.55 + 0.45 * ((i + 1) / sizes.length)} />
    })
    width = x
  } else if (k === 'crop_augment') {
    body = (
      <>
        <rect x={4} y={2} width={36} height={46} rx={5} fill="var(--chart-1)" fillOpacity={0.45} />
        <circle cx={22} cy={18} r={7} fill={WHITE} fillOpacity={0.5} />
        <path d="M8 48c0-11 6-17 14-17s14 6 14 17z" fill={WHITE} fillOpacity={0.5} />
        <rect x={50} y={12} width={36} height={36} rx={5} fill="var(--chart-1)" />
        <circle cx={68} cy={29} r={11} fill={WHITE} fillOpacity={0.85} />
        <rect x={50} y={12} width={36} height={36} rx={5} fill="none" stroke="var(--ok)" strokeWidth={2} />
      </>
    )
  } else if ((k === 'lora_rank' || k === 'steps') && n(now) != null && n(value) != null) {
    body = <Bars now={n(now)!} then={n(value)!} colour={k === 'lora_rank' ? 'var(--chart-4)' : 'var(--chart-2)'} />
  } else if (k === 'batch_size' && n(value) != null) {
    const c = clamp(Math.round(n(value)!), 1, 6)
    body = Array.from({ length: c }, (_, i) => <rect key={i} x={4 + i * 15} y={10 + i * 3} width={26} height={34 - i * 3} rx={5} fill="var(--chart-2)" fillOpacity={0.45 + 0.55 * ((i + 1) / c)} />)
  } else if (k === 'learning_rate' && n(value) != null && n(value)! > 0) {
    // a dial from 1e-6 (left) to 1e-2 (right), by the power of ten: the faint needle is the value now, the bright one the recommended
    const angle = (x: number) => -80 + clamp((Math.log10(x) + 6) / 4, 0, 1) * 160
    const needle = (x: number, colour: string, o: number) => <path d="M47 46V16" stroke={colour} strokeOpacity={o} strokeWidth={3} strokeLinecap="round" transform={`rotate(${angle(x)} 47 46)`} />
    body = (
      <>
        <path d="M9 46a38 38 0 0 1 76 0" fill="none" stroke="var(--track)" strokeWidth={7} strokeLinecap="round" />
        {n(now) != null && n(now)! > 0 && needle(n(now)!, 'var(--muted)', 0.7)}
        {needle(n(value)!, 'var(--chart-2)', 1)}
        <circle cx={47} cy={46} r={4} fill="var(--text)" />
      </>
    )
  }
  if (!body) return null
  return <svg className="oa" viewBox={`0 0 ${width} 52`} aria-hidden="true">{body}</svg>
}
