// StepPath (the set-up screen: one node per step with what it is set to) and RunPath (the same while the steps run: each
// node done, now, or waiting, with a green line behind the done ones). Ported from RulZ AI Trainer's GuidedPath.tsx.
import type { CSSProperties, ReactNode } from 'react'
import { TintTile, type Tint } from './parts'

export interface PathNode {
  id: string
  /** "1 Collect" */
  name: string
  /** What it is set to, or how far it is. */
  value: string
  icon: ReactNode
  tint: Tint
  state?: 'done' | 'now' | 'wait' | 'warn'
  /** The step is the one in view or at work. */
  current?: boolean
  onClick?: () => void
}

export function StepPath({ nodes, label, run }: { nodes: PathNode[]; label: string; run?: boolean }): React.JSX.Element {
  const n = nodes.length
  const done = nodes.filter((x) => x.state === 'done').length
  const style = { '--n': n, ...(run ? { '--done': n > 1 ? Math.min(1, done / (n - 1)) : 0 } : {}) } as CSSProperties
  return (
    <nav className={`rz-path${run ? ' rz-path--run' : ''}`} aria-label={label} style={style}>
      <ol className="rz-path__list">
        {run && <li className="rz-path__line" aria-hidden />}
        {nodes.map((x) => (
          <li key={x.id}>
            <button type="button" className="rz-path__btn" aria-current={x.current ? 'step' : undefined} onClick={x.onClick} disabled={!x.onClick}>
              <span className={`rz-tint rz-tint--round rz-tint--${x.tint} rz-path__node${x.state === 'done' ? ' rz-path__node--done' : x.state === 'wait' ? ' rz-path__node--wait' : ''}`}>
                {x.icon}
                {x.state === 'warn' && <span className="rz-path__flag" aria-hidden>!</span>}
              </span>
              <span className="rz-path__name">{x.name}</span>
              <span className={x.state === 'warn' ? 'rz-path__val--warn' : undefined}>{x.state === 'warn' && <span className="fl-sr">Needs attention: </span>}{x.value}</span>
            </button>
          </li>
        ))}
      </ol>
    </nav>
  )
}

export { TintTile }
