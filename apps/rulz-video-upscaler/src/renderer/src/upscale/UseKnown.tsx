// A remembered person or thing for the box or for TaoMate. Nothing is shown while there is none.
import { useId, useState } from 'react'
import type { Known } from '@shared/types'
import { labelOf } from '../lib/known'

/** `known`: all of them, which the numbers of equal names go by. `fits`: which can be used here. */
export function UseKnown(props: { label: string; button: string; known: Known[]; fits(entry: Known): boolean; onUse(entry: Known): void }): React.JSX.Element | null {
  const { label, button, known, fits, onUse } = props
  const [id, setId] = useState('')
  const field = useId()
  const usable = known.filter(fits)
  const chosen = usable.find((k) => k.id === id) ?? usable[0]
  if (!chosen) return null
  const group = (kind: Known['kind'], title: string): React.JSX.Element | null => {
    const some = usable.filter((k) => k.kind === kind)
    return some.length > 0 ? <optgroup label={title}>{some.map((k) => <option key={k.id} value={k.id}>{labelOf(known, k)}</option>)}</optgroup> : null
  }
  return (
    <div className="vu-field">
      <label className="vu-field__label" htmlFor={field}>{label}</label>
      <div className="vu-copy">
        <select id={field} className="rz-select" value={chosen.id} onChange={(e) => setId(e.target.value)}>
          {group('person', 'People')}
          {group('thing', 'Things')}
        </select>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={() => onUse(chosen)}>{button}</button>
      </div>
    </div>
  )
}
