// The step icons: one for each kind of step, drawn as the drawings have them.
import * as I from './ui/icons'
import type { IconKey } from './model'

export function stepIcon(key: IconKey): React.JSX.Element {
  const props = { className: 'rz-icon', 'aria-hidden': true } as const
  switch (key) {
    case 'globe': return <I.Globe {...props} />
    case 'eye': return <I.Eye {...props} />
    case 'wand': return <I.WandSparkles {...props} />
    case 'captions': return <I.Captions {...props} />
    case 'shield': return <I.ShieldCheck {...props} />
    case 'dumbbell': return <I.Dumbbell {...props} />
    case 'flask': return <I.FlaskConical {...props} />
    default: return <I.Flag {...props} />
  }
}
