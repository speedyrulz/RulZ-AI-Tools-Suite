import { Gavel, User } from 'lucide-react'
import { cn } from '../../lib/format'

/** Switches a scoreboard between your votes and the judge model's verdicts. */
export function ScoreSource({ by, onChange }: { by: 'you' | 'judge'; onChange: (by: 'you' | 'judge') => void }) {
  const item = (value: 'you' | 'judge', label: string, icon: React.ReactNode) => (
    <button
      role="radio"
      aria-checked={by === value}
      onClick={() => onChange(value)}
      className={cn('flex items-center gap-1 rounded-md px-2 py-1 text-xs', by === value ? 'bg-hover text-text' : 'text-muted hover:text-text')}
    >
      {icon}
      {label}
    </button>
  )
  return (
    <div role="radiogroup" aria-label="Ratings from" className="inline-flex gap-0.5 rounded-lg border border-border p-0.5">
      {item('you', 'Your votes', <User size={12} />)}
      {item('judge', "Judge's verdicts", <Gavel size={12} />)}
    </div>
  )
}
