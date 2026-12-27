import * as DialogPrimitive from '@radix-ui/react-dialog'
import * as SwitchPrimitive from '@radix-ui/react-switch'
import * as TooltipPrimitive from '@radix-ui/react-tooltip'
import { AlertTriangle, CheckCircle2, Circle, Loader2, X } from 'lucide-react'
import {
  forwardRef,
  useEffect,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type KeyboardEvent,
  type MutableRefObject,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes
} from 'react'
import { cn } from '../lib/format'
import { radioTarget, tabbableRadio } from '../lib/radio'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary:
    'bg-accent text-accent-fg hover:bg-accent-hover font-medium shadow-[0_6px_20px_-8px_rgba(237,0,13,0.8)] disabled:shadow-none',
  secondary: 'bg-panel-2 text-text border border-border hover:bg-hover hover:border-border-strong',
  ghost: 'hover:bg-hover text-muted hover:text-text',
  danger: 'bg-danger-bg text-danger-text border border-danger-border hover:bg-danger-hover'
}

export const Button = forwardRef<
  HTMLButtonElement,
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg' }
>(function Button({ variant = 'secondary', size = 'md', className, type = 'button', ...props }, ref) {
  return (
    <button
      ref={ref}
      type={type}
      className={cn(
        'inline-flex items-center justify-center font-medium whitespace-nowrap transition-colors select-none disabled:cursor-not-allowed disabled:opacity-45',
        size === 'sm'
          ? 'h-8 gap-1.5 rounded-md px-3 text-[13px]'
          : size === 'lg'
            ? 'h-11 gap-2 rounded-lg px-6 text-[15px] font-semibold'
            : 'h-9 gap-2 rounded-lg px-4 text-[13px]',
        VARIANTS[variant],
        className
      )}
      {...props}
    />
  )
})

export const IconButton = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { label: string }>(
  function IconButton({ label, className, children, type = 'button', ...props }, ref) {
    return (
      <Tooltip content={label}>
        <button
          ref={ref}
          type={type}
          aria-label={label}
          className={cn(
            'inline-flex size-9 items-center justify-center rounded-lg text-muted transition-colors hover:bg-hover hover:text-text disabled:cursor-not-allowed disabled:opacity-45',
            className
          )}
          {...props}
        >
          {children}
        </button>
      </Tooltip>
    )
  }
)

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input(
  { className, ...props },
  ref
) {
  return (
    <input
      ref={ref}
      className={cn(
        'h-9 w-full rounded-lg border border-border bg-panel px-3 text-[13px] placeholder:text-faint focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      {...props}
    />
  )
})

/** Text field that saves after the user stops typing (default 400 ms) and on blur or unmount. */
export function DebouncedInput({
  value,
  onCommit,
  onDraft,
  flushRef,
  delay = 400,
  mono,
  ...props
}: Omit<InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange'> & {
  value: string
  onCommit: (v: string) => void | Promise<void>
  /** Called with the live text on every keystroke and when an outside value is adopted. */
  onDraft?: (v: string) => void
  /** Filled with a function that saves any pending text now and resolves when the save is done. */
  flushRef?: MutableRefObject<(() => Promise<void>) | null>
  delay?: number
  mono?: boolean
}) {
  const [draft, setDraft] = useState(value)
  const dirty = useRef(false)
  const timer = useRef<number | undefined>(undefined)
  const inflight = useRef<Promise<void>>(Promise.resolve())
  const latest = useRef({ draft, onCommit, onDraft })
  latest.current = { draft, onCommit, onDraft }

  // Adopt outside changes while the user is not typing.
  useEffect(() => {
    if (!dirty.current) {
      setDraft(value)
      latest.current.onDraft?.(value)
    }
  }, [value])

  const flush = (): void => {
    window.clearTimeout(timer.current)
    if (!dirty.current) return
    dirty.current = false
    inflight.current = Promise.resolve(latest.current.onCommit(latest.current.draft)).catch(() => undefined)
  }
  useEffect(() => {
    if (flushRef) {
      flushRef.current = async () => {
        flush()
        await inflight.current
      }
    }
    return () => {
      if (flushRef) flushRef.current = null
      flush()
    }
  }, [])

  return (
    <Input
      {...props}
      className={cn(mono && 'font-mono text-xs', props.className)}
      value={draft}
      onChange={(e) => {
        const next = e.target.value
        latest.current.draft = next
        setDraft(next)
        latest.current.onDraft?.(next)
        dirty.current = true
        window.clearTimeout(timer.current)
        timer.current = window.setTimeout(flush, delay)
      }}
      onBlur={flush}
    />
  )
}

/** Number field: typing is a draft, applied (clamped) on blur or Enter. */
export function NumberInput({
  value,
  onCommit,
  min,
  max,
  step,
  disabled,
  className,
  ariaLabel
}: {
  value: number
  onCommit: (v: number) => void
  min: number
  max: number
  step?: number
  disabled?: boolean
  className?: string
  ariaLabel?: string
}) {
  const [draft, setDraft] = useState<string | null>(null)
  // Read by the unmount cleanup, which only sees the first render's values.
  const latest = useRef({ draft, value, onCommit, min, max })
  latest.current = { draft, value, onCommit, min, max }
  const commit = (): void => {
    const { draft: d, value: v, onCommit: apply, min: lo, max: hi } = latest.current
    if (d === null) return
    latest.current.draft = null
    setDraft(null)
    const n = Number(d)
    if (d.trim() === '' || !Number.isFinite(n)) return
    const next = Math.min(hi, Math.max(lo, n))
    if (next !== v) apply(next)
  }
  useEffect(() => commit, [])
  return (
    <Input
      type="number"
      aria-label={ariaLabel}
      className={cn('tabular-nums', className)}
      value={draft ?? value}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit()
      }}
    />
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
      className="relative h-5 w-9 shrink-0 rounded-full bg-border-strong transition-colors data-[state=checked]:bg-accent disabled:cursor-not-allowed disabled:opacity-45"
    >
      <SwitchPrimitive.Thumb className="block size-4 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[18px]" />
    </SwitchPrimitive.Root>
  )
}

export function Checkbox({
  checked,
  onChange,
  children,
  disabled
}: {
  checked: boolean
  onChange: (v: boolean) => void
  children: ReactNode
  disabled?: boolean
}) {
  return (
    <label className={cn('flex items-center gap-2 text-[13px] select-none', disabled ? 'cursor-not-allowed opacity-60' : 'cursor-pointer')}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        className="size-[18px] shrink-0 rounded-[4px] accent-accent"
      />
      {children}
    </label>
  )
}

/** Arrow, Home and End keys of a radio group: moves to the radio the key points at, picks it and focuses it. Put it on the
 *  element with role="radiogroup"; the radios inside carry role="radio" and tabIndex 0 on the checked one only. */
export function radioGroupKeys(e: KeyboardEvent<HTMLElement>, pick: (index: number) => void): void {
  const items = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('[role="radio"]'))
  const at = items.findIndex((el) => el === e.target || el.contains(e.target as Node))
  if (at < 0) return
  const to = radioTarget(e.key, at, items.length)
  if (to === null) return
  e.preventDefault()
  pick(to)
  items[to].focus()
}

/** The tabIndex of radio `index`: only the checked radio (the first one when none is checked) is reached with Tab. */
export function radioTabIndex(checked: readonly boolean[], index: number): 0 | -1 {
  return tabbableRadio(checked) === index ? 0 : -1
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
  stack = false,
  upDownOnly = false
}: {
  value: T
  options: { value: T; label: string; icon?: ReactNode }[]
  onChange: (v: T) => void
  label: string
  /** One below the other, for choices too long for a row. */
  stack?: boolean
  /** Left and Right are left alone, for a place where they mean something else. */
  upDownOnly?: boolean
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn('gap-1 rounded-lg border border-border bg-panel p-1', stack ? 'flex flex-col' : 'inline-flex')}
      onKeyDown={(e) => {
        if (upDownOnly && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) return
        radioGroupKeys(e, (i) => onChange(options[i].value))
      }}
    >
      {options.map((o, i) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          tabIndex={radioTabIndex(
            options.map((x) => x.value === value),
            i
          )}
          onClick={() => onChange(o.value)}
          className={cn(
            'inline-flex h-8 items-center gap-1.5 rounded-md px-4 text-[13px] font-medium transition-colors',
            value === o.value ? 'bg-panel-2 text-text shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'text-muted hover:text-text'
          )}
        >
          {o.icon}
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Tooltip({ content, children, side = 'top' }: { content: ReactNode; children: ReactNode; side?: 'top' | 'right' | 'bottom' | 'left' }) {
  return (
    <TooltipPrimitive.Root delayDuration={350}>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          sideOffset={6}
          className="z-50 max-w-xs rounded-lg border border-border bg-panel px-2 py-1 text-xs text-text shadow-lg"
        >
          {content}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  )
}

export const TooltipProvider = TooltipPrimitive.Provider

/** What had the focus when the newest dialog opened, then the same for the dialog that one was opened from. */
let openerTrail: HTMLElement[] = []

/** The onCloseAutoFocus of a dialog: the focus goes back to what opened it. Radix does this only for its own Trigger, which
 *  no dialog here has. */
export function useReturnFocus(open: boolean): (e: Event) => void {
  const wasOpen = useRef(false)
  const openers = useRef<HTMLElement[]>([])
  // Read while rendering: a field with autoFocus in the dialog has the focus before any effect runs.
  if (open && !wasOpen.current && typeof document !== 'undefined') {
    const from = document.activeElement as HTMLElement | null
    // `from` can be off or gone by then: next is the dialog it is in, and if that closed too, what opened that one.
    const inside = from?.closest<HTMLElement>('[role="dialog"]')
    openerTrail = from ? [from, ...(inside ? [inside, ...openerTrail.filter((el) => el.isConnected)] : [])] : []
    openers.current = openerTrail
  }
  wasOpen.current = open
  return (e) => {
    e.preventDefault()
    // Something else has the focus already, such as a dialog that opened as this one closed.
    if (document.activeElement && document.activeElement !== document.body) return
    openers.current.find((el) => el.isConnected && !el.matches(':disabled') && !el.closest('[aria-hidden="true"]'))?.focus({ preventScroll: true })
  }
}

export function Dialog({
  open,
  onOpenChange,
  title,
  children,
  footer,
  size = 'md',
  returnFocus = true
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: ReactNode
  children?: ReactNode
  footer?: ReactNode
  size?: 'md' | 'xl'
  /** False for a window that decides itself where the focus goes when it closes. */
  returnFocus?: boolean
}) {
  const giveBack = useReturnFocus(open)
  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]" />
        <DialogPrimitive.Content
          onCloseAutoFocus={returnFocus ? giveBack : undefined}
          // A click on a Send to message (a LoRA arrived while this window is open) must not close this window
          onInteractOutside={(e) => {
            const target = e.target
            if (target instanceof Element && target.closest('[data-send-notice]')) e.preventDefault()
          }}
          // the title names the dialog; a second, hidden description that repeats it would be read out twice
          aria-describedby={undefined}
          className={cn(
            'fixed top-1/2 left-1/2 z-50 flex max-h-[92vh] -translate-x-1/2 -translate-y-1/2 flex-col rounded-xl border border-border bg-panel shadow-[0_30px_80px_-20px_var(--shadow)] focus:outline-none',
            size === 'xl' ? 'w-[min(1180px,calc(100vw-32px))]' : 'w-[min(520px,calc(100vw-32px))]'
          )}
        >
          <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-4">
            <DialogPrimitive.Title className="font-[family-name:var(--font-display)] text-lg font-semibold">{title}</DialogPrimitive.Title>
            <DialogPrimitive.Close className="rounded-md p-1 text-muted hover:bg-hover hover:text-text" aria-label="Close">
              <X size={16} />
            </DialogPrimitive.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
          {footer && <div className="flex justify-end gap-2 border-t border-border px-5 py-3">{footer}</div>}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

export function Badge({
  children,
  tone = 'neutral',
  className
}: {
  children: ReactNode
  tone?: 'neutral' | 'accent' | 'warn' | 'danger' | 'ok'
  className?: string
}) {
  const tones = {
    neutral: 'bg-subtle text-muted border-subtle-border',
    accent: 'bg-accent-soft text-accent-text border-accent/40',
    warn: 'bg-warn/10 text-warn-text border-warn/25',
    danger: 'bg-danger-bg text-danger-text border-danger-border',
    ok: 'bg-ok/10 text-ok border-ok/25'
  }
  return (
    <span className={cn('inline-flex h-6 items-center gap-1 rounded-full border px-2.5 text-[11.5px] font-medium whitespace-nowrap', tones[tone], className)}>
      {children}
    </span>
  )
}

export type StatusTone = 'ok' | 'warn' | 'danger' | 'idle'

/** A status always shows a word and an icon. */
export function StatusChip({ tone, label, busy }: { tone: StatusTone; label: string; busy?: boolean }) {
  const color = tone === 'ok' ? 'text-ok' : tone === 'warn' ? 'text-warn-text' : tone === 'danger' ? 'text-danger-text' : 'text-muted'
  const Icon = busy ? Loader2 : tone === 'ok' ? CheckCircle2 : tone === 'idle' ? Circle : AlertTriangle
  return (
    <span className={cn('inline-flex items-center gap-1.5 text-[13px] font-medium', color)}>
      <Icon size={14} className={cn(busy && 'animate-spin')} />
      {label}
    </span>
  )
}

export function Card({ title, description, actions, children, className }: { title?: ReactNode; description?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn('rounded-xl border border-border bg-panel p-5', className)}>
      {(title || actions) && (
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            {title && <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{title}</h2>}
            {description && <p className="mt-0.5 text-[13px] text-muted">{description}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

export function Field({ label, hint, children }: { label: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <div className="text-[13px] font-medium">{label}</div>
      {children}
      {hint && <div className="text-xs text-faint">{hint}</div>}
    </div>
  )
}

export function PageTitle({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-6">
      <h1 className="font-[family-name:var(--font-display)] text-[28px] leading-tight font-bold tracking-tight">{title}</h1>
      {children && <p className="mt-1 text-sm text-muted">{children}</p>}
    </header>
  )
}

export function Textarea({ className, ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={cn(
        'w-full resize-y rounded-lg border border-border bg-panel px-3 py-2 text-[13px] leading-5 placeholder:text-faint focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      {...props}
    />
  )
}

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        'h-9 w-full rounded-lg border border-border bg-panel px-3 text-[13px] hover:border-border-strong focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-45',
        className
      )}
      {...props}
    >
      {children}
    </select>
  )
}

export function ProgressBar({ value, className }: { value: number; className?: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100)
  return (
    <div
      role="progressbar"
      aria-valuenow={pct}
      aria-valuemin={0}
      aria-valuemax={100}
      className={cn('h-1.5 w-full overflow-hidden rounded-full bg-track', className)}
    >
      <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
    </div>
  )
}

/** A chip that is on or off (size presets, trigger words). */
export function Chip({
  active,
  onClick,
  children,
  title,
  disabled
}: {
  active?: boolean
  onClick?: () => void
  children: ReactNode
  title?: string
  disabled?: boolean
}) {
  return (
    <button
      type="button"
      title={title}
      disabled={disabled}
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        'inline-flex h-7 items-center gap-1 rounded-full border px-3 text-[12px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-45',
        active
          ? 'border-accent/40 bg-accent-soft text-accent-text'
          : 'border-border bg-panel-2 text-muted hover:border-border-strong hover:bg-hover hover:text-text'
      )}
    >
      {children}
    </button>
  )
}

export function Spinner({ size = 16 }: { size?: number }) {
  return <Loader2 size={size} className="animate-spin" />
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  children,
  confirmLabel,
  cancelLabel = 'Cancel',
  onConfirm,
  danger
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  children: ReactNode
  confirmLabel: string
  cancelLabel?: string
  onConfirm: () => void | Promise<void>
  danger?: boolean
}) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>{cancelLabel}</Button>
          <Button
            variant={danger ? 'danger' : 'secondary'}
            onClick={() => {
              onOpenChange(false)
              void onConfirm()
            }}
          >
            {confirmLabel}
          </Button>
        </>
      }
    >
      <div className="text-[13px] text-body">{children}</div>
    </Dialog>
  )
}

export function EmptyState({ icon, title, children }: { icon: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed border-border px-6 py-10 text-center">
      <div className="text-faint">{icon}</div>
      <div className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{title}</div>
      {children && <div className="max-w-sm text-[13px] text-muted">{children}</div>}
    </div>
  )
}
