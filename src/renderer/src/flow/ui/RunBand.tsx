// The band at the top of a run: the ring and what it is doing on the left, its key numbers on the right.
import type { ReactNode } from 'react'
import { Ring } from './parts'

export function RunBand({ ring, heading, text, children }: {
  ring: { bar: number | 'busy'; kind: 'running' | 'finished' | 'failed' | 'neutral'; label: string } | null
  heading: string
  text: string
  children: ReactNode
}): React.JSX.Element {
  return (
    <div className="fl-band">
      {ring && <Ring bar={ring.bar} kind={ring.kind} label={ring.label} size="lg" />}
      <div className="fl-band__t">
        <h2>{heading}</h2>
        <p>{text}</p>
      </div>
      {children}
    </div>
  )
}
