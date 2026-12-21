// The little icon of a badge.
import type { ReactNode } from 'react'
import * as I from './ui/icons'
import type { Badge } from './model'

export function badgeIcon(icon: Badge['icon']): ReactNode {
  const props = { className: 'rz-icon rz-icon-sm', 'aria-hidden': true } as const
  switch (icon) {
    case 'check': return <I.Check {...props} />
    case 'clock': return <I.Clock {...props} />
    case 'warn': return <I.Warn {...props} />
    case 'stop': return <I.Stop {...props} />
    default: return null
  }
}
