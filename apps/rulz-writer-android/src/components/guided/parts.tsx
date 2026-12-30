import { ArrowLeft, Check } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../lib/format'
import { nameControls } from '../ui'

// Small pieces the Guided tab's screens share (the same look as the S1 checklist and wizard screens).

export function Header({ title, onBack, children }: { title: string; onBack: () => void; children?: ReactNode }) {
  return (
    <div className="flex h-12 shrink-0 items-center gap-1 border-b border-border px-1.5">
      <button className="inline-flex size-11 items-center justify-center rounded-full text-muted active:bg-hover" aria-label="Back" onClick={onBack}>
        <ArrowLeft size={20} />
      </button>
      <div className="min-w-0 flex-1 truncate font-[family-name:var(--font-display)] text-[16px] font-semibold">{title}</div>
      {children}
    </div>
  )
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-lg px-4 py-6 text-[14px] text-muted">{children}</div>
    </div>
  )
}

/** Tick-able chips: who is present in a scene. */
export function PresentChips({ people, present, onToggle }: { people: { id: string; name: string }[]; present: readonly string[]; onToggle: (id: string) => void }) {
  if (people.length === 0) return null
  return (
    <div className="flex flex-wrap gap-1.5">
      {people.map((p) => {
        const on = present.includes(p.id)
        return (
          <button
            key={p.id}
            type="button"
            aria-pressed={on}
            className={cn('inline-flex h-9 items-center gap-1 rounded-full border px-3 text-[13px]', on ? 'border-accent/70 bg-accent-soft text-text' : 'border-border text-muted active:bg-hover')}
            onClick={() => onToggle(p.id)}
          >
            {on && <Check size={13} />} {p.name}
          </button>
        )
      })}
    </div>
  )
}

export function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  const named = nameControls(label, children)
  return (
    <div className="space-y-1.5" role={named.group ? 'group' : undefined} aria-label={named.group}>
      <div>
        <div className="text-[15px] font-medium">{label}</div>
        {hint && <div className="text-[12px] text-faint">{hint}</div>}
      </div>
      {named.children}
    </div>
  )
}
