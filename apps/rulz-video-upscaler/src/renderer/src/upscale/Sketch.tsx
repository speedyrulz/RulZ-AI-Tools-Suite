// The drawing on the empty page: the same view in coarse blocks and drawn clean, with the line of the comparison between them.
const W = 320
const H = 180
const CELL = 10

/** What is at a point of the view: the moon, the near hill, the far hill or the sky. */
function at(x: number, y: number): string {
  if (Math.hypot(x - 160, y - 68) < 46) return 'moon'
  if (y > 180 - Math.max(0, 92 - Math.abs(x - 270) * 0.62)) return 'near'
  if (y > 180 - Math.max(0, 70 - Math.abs(x - 92) * 0.45)) return 'far'
  return 'sky'
}

const blocks = Array.from({ length: (W / 2 / CELL) * (H / CELL) }, (_v, i) => {
  const x = (i % (W / 2 / CELL)) * CELL
  const y = Math.floor(i / (W / 2 / CELL)) * CELL
  return { x, y, what: at(x + CELL / 2, y + CELL / 2) }
})

export function Sketch(): React.JSX.Element {
  return (
    <svg className="vu-sketch" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid slice" aria-hidden>
      <rect className="vu-sketch__sky" width={W} height={H} />
      <circle className="vu-sketch__moon" cx={160} cy={68} r={46} />
      <polygon className="vu-sketch__far" points="0,151 92,110 248,180 0,180" />
      <polygon className="vu-sketch__near" points="122,180 270,88 320,119 320,180" />
      {blocks.map((b) => <rect key={`${b.x}-${b.y}`} className={`vu-sketch__${b.what}`} x={b.x} y={b.y} width={CELL + 0.4} height={CELL + 0.4} />)}
      <line className="vu-sketch__line" x1={W / 2} y1={0} x2={W / 2} y2={H} />
    </svg>
  )
}
