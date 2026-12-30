import * as DialogPrimitive from '@radix-ui/react-dialog'
import * as SwitchPrimitive from '@radix-ui/react-switch'
import { ArrowLeft, X } from 'lucide-react'
import { Children, cloneElement, forwardRef, isValidElement, useEffect, useRef, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes, type TextareaHTMLAttributes } from 'react'
import { cn } from '../lib/format'
import { ReadingBar } from './ReadAloud'
import { useUi } from '../stores/ui'

// The computer app's controls, sized for fingers: taller buttons and fields, dialogs as sheets from the bottom.

type Variant = 'primary' | 'secondary' | 'ghost' | 'outline' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg active:bg-accent-hover font-medium shadow-[0_6px_20px_-8px_rgb(237_0_13/0.8)] disabled:shadow-none',
  secondary: 'bg-panel-2 text-text border border-border active:bg-hover active:border-border-strong',
  outline: 'border border-accent/70 text-link active:bg-accent-soft active:border-accent',
  ghost: 'active:bg-hover text-muted',
  danger: 'bg-danger-bg text-danger-text border border-danger-border active:bg-danger-hover'
}

export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg' }>(
  function Button({ variant = 'secondary', size = 'md', className, ...props }, ref) {
    return (
      <button
        ref={ref}
        className={cn(
          'inline-flex items-center justify-center gap-1.5 rounded-lg transition-colors select-none whitespace-nowrap disabled:pointer-events-none disabled:opacity-45',
          size === 'sm' ? 'h-9 px-3 text-[13px]' : size === 'lg' ? 'h-12 px-5 text-[15px]' : 'h-11 px-4 text-sm',
          VARIANTS[variant],
          className
        )}
        {...props}
      />
    )
  }
)

export const IconButton = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { label: string; active?: boolean }>(
  function IconButton({ label, active, className, children, ...props }, ref) {
    return (
      <button
        ref={ref}
        aria-label={label}
        title={label}
        className={cn(
          'inline-flex size-11 shrink-0 items-center justify-center rounded-full text-muted transition-colors active:bg-hover disabled:pointer-events-none disabled:opacity-40',
          active && 'bg-hover text-text',
          className
        )}
        {...props}
      >
        {children}
      </button>
    )
  }
)

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input({ className, ...props }, ref) {
  return (
    <input
      ref={ref}
      className={cn(
        'h-11 w-full rounded-lg border border-border bg-panel px-3 text-[15px] placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none',
        className
      )}
      {...props}
    />
  )
})

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(function Textarea({ className, ...props }, ref) {
  return (
    <textarea
      ref={ref}
      className={cn(
        'w-full resize-none rounded-lg border border-border bg-panel-2 px-3 py-2.5 text-[15px] leading-relaxed placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none',
        className
      )}
      {...props}
    />
  )
})

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select className={cn('h-11 w-full rounded-lg border border-border bg-panel-2 px-2.5 text-[15px] focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none', className)} {...props}>
      {children}
    </select>
  )
}

export function Switch({
  checked,
  onCheckedChange,
  disabled,
  id,
  label
}: {
  checked: boolean
  onCheckedChange: (v: boolean) => void
  disabled?: boolean
  id?: string
  label?: string
}) {
  return (
    <SwitchPrimitive.Root
      id={id}
      aria-label={label}
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      className="relative h-7 w-12 shrink-0 rounded-full bg-border-strong transition-colors data-[state=checked]:bg-accent disabled:opacity-40"
    >
      <SwitchPrimitive.Thumb className="block size-6 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[22px]" />
    </SwitchPrimitive.Root>
  )
}

/** Whether a Sheet is shown: under the quick note layer only one already on screen stays (see Sheet). */
export function sheetShown(s: { open: boolean; captureOpen: boolean; inCapture: boolean; onScreen: boolean }): boolean {
  return s.inCapture || !s.captureOpen ? s.open : s.open && s.onScreen
}

/** For each open sheet: what opened it, so a sheet opened from inside it can fall back to that. */
const openersOf = new WeakMap<Element, HTMLElement[]>()

function openersFrom(el: Element | null | undefined): HTMLElement[] {
  if (!el || el === document.body) return []
  const host = el.closest('[role=dialog]')
  return [el as HTMLElement, ...((host && openersOf.get(host)) || [])]
}

/**
 * Where focus goes when a sheet closes: what opened it, or (when that is gone or off) what opened the sheet it was in.
 * Null when there is no such thing, or when another sheet has the focus by now.
 */
export function focusAfterClose(openers: HTMLElement[], active: Element | null): HTMLElement | null {
  const to = openers.find((e) => e.isConnected && !(e as HTMLButtonElement).disabled)
  if (!to) return null
  const other = active?.closest('[role=dialog]')
  return other && other !== to.closest('[role=dialog]') ? null : to
}

/**
 * A sheet that slides up from the bottom of the screen (the phone's version of the computer's dialogs).
 *
 * While the quick note layer is open, a sheet of the page underneath that opens (or would show) renders closed until
 * the layer closes: it would be the newest modal layer, taking the pointer and focus, but painted under the quick note
 * layer, which would stop responding. Its open state stays with its owner, and onOpenChange is not called for it, so
 * it shows when the layer closes. A sheet already on screen when the layer opened stays as it is, under the layer (the
 * layer is the newest one there), so nothing inside it is reset. Sheets that are part of the layer pass `inCapture`.
 */
export function Sheet({
  open,
  onOpenChange,
  title,
  description,
  children,
  footer,
  full,
  dismissable = true,
  inCapture = false,
  fallbackFocus
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: ReactNode
  description?: ReactNode
  children?: ReactNode
  footer?: ReactNode
  /** Takes the whole screen (diffs, long lists). */
  full?: boolean
  /** False keeps it open when tapping outside (questions that need an answer). */
  dismissable?: boolean
  /** Part of the quick note layer: shown while that layer is open. */
  inCapture?: boolean
  /** Takes the focus when what opened the sheet cannot (it was switched off or removed by the sheet). */
  fallbackFocus?: () => HTMLElement | null | undefined
}) {
  const captureOpen = useUi((s) => s.captureOpen)
  /** Whether the sheet was on screen at the last commit. */
  const onScreen = useRef(false)
  // Under the quick note layer, only a sheet that is already on screen stays; one that would appear waits.
  const shown = sheetShown({ open, captureOpen, inCapture, onScreen: onScreen.current })
  // Read while drawing: by the time an effect runs, the focus is inside the sheet already.
  const openers = useRef<HTMLElement[]>([])
  if (shown && !onScreen.current && typeof document !== 'undefined') openers.current = openersFrom(document.activeElement)
  useEffect(() => {
    onScreen.current = shown
  })
  return (
    <DialogPrimitive.Root open={shown} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]" />
        <DialogPrimitive.Content
          ref={(el: HTMLDivElement | null) => {
            if (el) openersOf.set(el, openers.current)
          }}
          // There is no button the sheet belongs to (it is opened by state), so the focus is put back by hand.
          onCloseAutoFocus={(e) => {
            e.preventDefault()
            ;(focusAfterClose(openers.current, document.activeElement) ?? fallbackFocus?.())?.focus()
          }}
          {...(description ? {} : { 'aria-describedby': undefined })}
          className={cn(
            'sheet pb-safe fixed inset-x-0 bottom-0 z-50 flex flex-col border-t border-border bg-panel shadow-[0_30px_80px_-20px_var(--shadow)] focus:outline-none',
            full ? 'pt-safe top-0' : 'max-h-[90dvh] rounded-t-2xl'
          )}
          onPointerDownOutside={dismissable ? undefined : (e) => e.preventDefault()}
          onInteractOutside={dismissable ? undefined : (e) => e.preventDefault()}
        >
          {!full && <div className="mx-auto mt-2 h-1 w-10 shrink-0 rounded-full bg-track" />}
          <div className="flex items-start gap-2 px-4 pt-2 pb-3">
            {full && dismissable && (
              <DialogPrimitive.Close className="-ml-2 inline-flex size-11 shrink-0 items-center justify-center rounded-full text-muted active:bg-hover" aria-label="Back">
                <ArrowLeft size={20} />
              </DialogPrimitive.Close>
            )}
            <div className={cn('min-w-0 flex-1', full && dismissable && 'pt-2.5')}>
              <DialogPrimitive.Title className="font-[family-name:var(--font-display)] text-[17px] font-semibold break-words">{title}</DialogPrimitive.Title>
              {description ? <DialogPrimitive.Description className="mt-0.5 text-[13px] text-muted">{description}</DialogPrimitive.Description> : null}
            </div>
            {!full && dismissable && (
              <DialogPrimitive.Close className="-mr-2 inline-flex size-11 shrink-0 items-center justify-center rounded-full text-muted active:bg-hover" aria-label="Close">
                <X size={18} />
              </DialogPrimitive.Close>
            )}
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">{children}</div>
          {footer && <div className="flex flex-wrap justify-end gap-2 border-t border-border px-4 py-3">{footer}</div>}
          {/* A sheet covers the page's bar: the voice never runs without a Stop button in reach. */}
          {!inCapture && <ReadingBar />}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

export function Badge({ children, tone = 'neutral', className }: { children: ReactNode; tone?: 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'; className?: string }) {
  const tones = {
    neutral: 'bg-subtle text-muted border-subtle-border',
    accent: 'bg-accent-soft text-accent-text border-accent/40',
    warn: 'bg-warn/10 text-warn-text border-warn/25',
    danger: 'bg-danger/10 text-danger-text border-danger/30',
    ok: 'bg-ok/10 text-ok-text border-ok/25'
  }
  return (
    <span className={cn('inline-flex h-6 items-center gap-1 rounded-full border px-2.5 text-[11.5px] font-medium whitespace-nowrap', tones[tone], className)}>{children}</span>
  )
}

/**
 * A label above a control is drawn as plain text, so its words are passed on for a screen reader: to the box or list
 * under it, or (`group`) to the set of buttons there. A wrapping <label> would not do: a tap on it presses the first
 * button inside.
 */
export function nameControls(label: ReactNode, children: ReactNode): { children: ReactNode; group: string | undefined } {
  if (typeof label !== 'string') return { children, group: undefined }
  let own = false
  const named = Children.map(children, (child) => {
    if (!isValidElement<Record<string, unknown>>(child)) return child
    // A child with a name or a role of its own needs no group around it.
    if (child.props.role || child.props.label) own = true
    if (child.type !== Input && child.type !== Textarea && child.type !== Select) return child
    own = true
    return child.props['aria-label'] || child.props['aria-labelledby'] ? child : cloneElement(child, { 'aria-label': label })
  })
  return { children: named, group: own ? undefined : label }
}

export function Field({ label, hint, children, inline }: { label: ReactNode; hint?: ReactNode; children: ReactNode; inline?: boolean }) {
  if (inline) {
    return (
      <div className="flex items-center justify-between gap-3 py-1">
        <div className="min-w-0">
          <div className="text-[15px]">{label}</div>
          {hint && <div className="text-[12px] text-faint">{hint}</div>}
        </div>
        <div className="shrink-0">{children}</div>
      </div>
    )
  }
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

/** The bar at the top of each page, under the phone's status bar. */
export function TopBar({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <header className={cn('pt-safe px-safe shrink-0 border-b border-border bg-panel', className)}>
      <div className="flex h-14 items-center gap-1 px-1.5">{children}</div>
    </header>
  )
}

export function Spinner({ className }: { className?: string }) {
  return <span className={cn('inline-block size-4 animate-spin rounded-full border-2 border-current border-t-transparent', className)} />
}
