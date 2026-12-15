import { Laptop } from 'lucide-react'
import { cn } from '../lib/format'
import { NEEDS_COMPUTER, needsPanelLine, type NeedsFeature } from '../lib/waiting'

/**
 * A calm panel for what only the computer can do (the AI, the whole project): shown instead of a tab, a sheet or a list
 * while the open project comes from the phone's copy. Not an error: there is nothing to fix on the phone.
 */
export function NeedsComputer({ feature, className }: { feature: NeedsFeature; className?: string }) {
  return (
    <div role="status" className={cn('flex h-full flex-col items-center justify-center gap-2 px-8 py-10 text-center', className)}>
      <Laptop size={28} className="text-faint" aria-hidden />
      <h2 className="font-[family-name:var(--font-display)] text-[16px] font-semibold">{NEEDS_COMPUTER}</h2>
      <p className="max-w-xs text-[14px] text-muted">{needsPanelLine(feature)}</p>
    </div>
  )
}

/** One line under a disabled control that says why it is off. */
export function WhyOff({ children, className }: { children: string; className?: string }) {
  return <p className={cn('text-[12.5px] text-muted', className)}>{children}</p>
}
