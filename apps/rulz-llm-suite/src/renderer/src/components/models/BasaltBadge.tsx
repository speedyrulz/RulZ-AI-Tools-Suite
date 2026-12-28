import { Hexagon } from 'lucide-react'
import { Badge, Tooltip } from '../ui'

/** A model that runs on Basalt instead of llama.cpp. `compact`: an icon only, for the top bar's small chips. */
export function BasaltBadge({ compact }: { compact?: boolean }) {
  const text = 'Runs on Basalt instead of llama.cpp'
  if (compact) {
    return (
      <Tooltip content={text}>
        <span className="shrink-0 text-muted" role="img" aria-label={text}>
          <Hexagon size={12} />
        </span>
      </Tooltip>
    )
  }
  return (
    <Tooltip content={text}>
      <span className="shrink-0">
        <Badge>Basalt</Badge>
      </span>
    </Tooltip>
  )
}
