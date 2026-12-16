import { AlertTriangle, CheckCircle2, Circle, Loader2 } from 'lucide-react'
import type { Tone } from '../../lib/rental'
import { Badge } from '../ui'

/** A state is always an icon and a word, never a colour alone. */
export function ToneBadge({ tone, label, busy }: { tone: Tone; label: string; busy?: boolean }) {
  const Icon = busy ? Loader2 : tone === 'ok' ? CheckCircle2 : tone === 'idle' ? Circle : AlertTriangle
  return (
    <Badge tone={tone === 'idle' ? 'neutral' : tone}>
      <Icon size={12} className={busy ? 'animate-spin' : undefined} aria-hidden />
      {label}
    </Badge>
  )
}
