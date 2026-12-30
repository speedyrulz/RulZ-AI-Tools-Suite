import * as DialogPrimitive from '@radix-ui/react-dialog'
import * as Menu from '@radix-ui/react-dropdown-menu'
import * as SwitchPrimitive from '@radix-ui/react-switch'
import * as TooltipPrimitive from '@radix-ui/react-tooltip'
import { X } from 'lucide-react'
import { forwardRef, useEffect, useRef, useState, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes, type TextareaHTMLAttributes } from 'react'
import { cn } from '../lib/format'
import { FOCUS_EVENT } from '../stores/pointed'

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg hover:bg-accent-hover font-medium shadow-[0_6px_20px_-8px_rgb(237_0_13/0.8)] disabled:shadow-none',
  secondary: 'bg-panel-2 text-text border border-border hover:bg-hover hover:border-border-strong',
  ghost: 'hover:bg-hover text-muted hover:text-text',
  danger: 'bg-danger-bg text-danger-text border border-danger-border hover:bg-danger-hover'
}

export const Button = forwardRef<
  HTMLButtonElement,
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg' }
>(function Button({ variant = 'secondary', size = 'md', className, ...props }, ref) {
  return (
    <button
      ref={ref}
      className={cn(
        'inline-flex items-center justify-center font-medium transition-colors disabled:pointer-events-none disabled:opacity-45 select-none whitespace-nowrap',
        size === 'sm' ? 'h-8 px-3 text-[13px] gap-1.5 rounded-md' : size === 'lg' ? 'h-11 px-6 text-[15px] gap-2 rounded-lg font-semibold' : 'h-9 px-4 text-sm gap-2 rounded-lg',
        VARIANTS[variant],
        className
      )}
      {...props}
    />
  )
})

export const IconButton = forwardRef<
  HTMLButtonElement,
  ButtonHTMLAttributes<HTMLButtonElement> & { label: string }
>(function IconButton({ label, className, children, ...props }, ref) {
  return (
    <Tooltip content={label}>
      <button
        ref={ref}
        aria-label={label}
        className={cn(
          'inline-flex size-9 items-center justify-center rounded-lg text-muted transition-colors hover:bg-hover hover:text-text disabled:pointer-events-none disabled:opacity-40',
          className
        )}
        {...props}
      >
        {children}
      </button>
    </Tooltip>
  )
})

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(function Input(
  { className, ...props },
  ref
) {
  return (
    <input
      ref={ref}
      className={cn(
        'h-8.5 w-full rounded-lg border border-border bg-panel px-2.5 text-[13px] placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:ring-inset focus:outline-none',
        className
      )}
      {...props}
    />
  )
})

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function Textarea({ className, ...props }, ref) {
    return (
      <textarea
        ref={ref}
        className={cn(
          'w-full resize-y rounded-lg border border-border bg-panel px-2.5 py-2 text-[13px] leading-relaxed placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:ring-inset focus:outline-none',
          className
        )}
        {...props}
      />
    )
  }
)

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        'h-8.5 w-full rounded-lg border border-border bg-panel px-2 text-[13px] focus:border-accent focus:ring-1 focus:ring-accent focus:ring-inset focus:outline-none',
        className
      )}
      {...props}
    >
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
      className="relative h-5 w-9 shrink-0 rounded-full bg-border-strong transition-colors data-[state=checked]:bg-accent disabled:opacity-40"
    >
      <SwitchPrimitive.Thumb className="block size-4 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[18px]" />
    </SwitchPrimitive.Root>
  )
}

export function Tooltip({ content, children, side = 'top' }: { content: ReactNode; children: ReactNode; side?: 'top' | 'right' | 'bottom' | 'left' }) {
  return (
    <TooltipPrimitive.Root delayDuration={350}>
      {/* Not when a closed dialog gives the focus back after a click: only the keyboard asks for the tooltip that way. */}
      <TooltipPrimitive.Trigger asChild onFocus={(e) => !e.target.matches(':focus-visible') && e.preventDefault()}>
        {children}
      </TooltipPrimitive.Trigger>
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

export function Dialog({
  open,
  onOpenChange,
  title,
  description,
  children,
  className,
  footer,
  keepOnFocusOutside,
  stacked
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: ReactNode
  description?: ReactNode
  children?: ReactNode
  className?: string
  footer?: ReactNode
  /** Don't close when something else on the page takes focus (e.g. a field that autofocuses after startup). */
  keepOnFocusOutside?: boolean
  /** A question over another dialog: its shade covers that dialog too. */
  stacked?: boolean
}) {
  // What had the focus before it opened. Read here: a field in the dialog may take the focus before any effect runs.
  const opener = useRef<Element | null>(null)
  const wasOpen = useRef(false)
  if (open !== wasOpen.current) {
    wasOpen.current = open
    if (open) opener.current = document.activeElement
  }
  /** Radix only gives the focus back to a trigger of its own, which these dialogs don't have. */
  const giveFocusBack = (e: Event): void => {
    e.preventDefault()
    const free = (): boolean => !document.activeElement || document.activeElement === document.body
    if (free() && opener.current?.isConnected) (opener.current as HTMLElement).focus()
    // The opener is gone (a menu item) or can't be pressed now.
    if (free()) window.dispatchEvent(new Event(FOCUS_EVENT))
  }
  const change = (o: boolean): void => {
    // Some boxes save when they lose focus. Esc removes the box while it still has focus, and React sends no onBlur
    // for that, so take the focus away first: Esc then saves like the X and a click outside do.
    const el = document.activeElement
    if (!o && (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)) el.blur()
    onOpenChange(o)
  }
  return (
    <DialogPrimitive.Root open={open} onOpenChange={change}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className={cn('fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]', stacked && 'z-50')} />
        <DialogPrimitive.Content
          className={cn(
            'fixed top-1/2 left-1/2 z-50 flex max-h-[88vh] w-[min(560px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col rounded-xl border border-border bg-panel shadow-[0_30px_80px_-20px_var(--shadow)] focus:outline-none',
            className
          )}
          onCloseAutoFocus={giveFocusBack}
          onFocusOutside={keepOnFocusOutside ? (e) => e.preventDefault() : undefined}
        >
          <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-3.5">
            <div>
              <DialogPrimitive.Title className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{title}</DialogPrimitive.Title>
              {description ? (
                <DialogPrimitive.Description className="mt-0.5 text-xs text-muted">{description}</DialogPrimitive.Description>
              ) : (
                <DialogPrimitive.Description className="sr-only">{typeof title === 'string' ? title : 'Dialog'}</DialogPrimitive.Description>
              )}
            </div>
            <DialogPrimitive.Close className="rounded-md p-1 text-muted hover:bg-hover hover:text-text" aria-label="Close">
              <X size={16} />
            </DialogPrimitive.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
          {footer && <div className="flex justify-end gap-2 border-t border-border px-5 py-3">{footer}</div>}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

export interface MenuItem {
  label: string
  icon?: ReactNode
  onSelect: () => void
  disabled?: boolean
}

export function DropdownMenu({ trigger, items, align = 'end' }: { trigger: ReactNode; items: (MenuItem | 'sep')[]; align?: 'start' | 'end' }) {
  return (
    <Menu.Root>
      <Menu.Trigger asChild>{trigger}</Menu.Trigger>
      <Menu.Portal>
        <Menu.Content
          align={align}
          sideOffset={4}
          className="z-50 max-h-[70vh] min-w-44 overflow-y-auto rounded-lg border border-border bg-panel-2 p-1 shadow-[0_16px_40px_-10px_var(--shadow)]"
        >
          {items.map((item, i) =>
            item === 'sep' ? (
              <Menu.Separator key={i} className="my-1 h-px bg-border" />
            ) : (
              <Menu.Item
                key={i}
                disabled={item.disabled}
                onSelect={item.onSelect}
                className="flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 text-[13px] outline-none data-[disabled]:opacity-40 data-[highlighted]:bg-hover"
              >
                {item.icon}
                {item.label}
              </Menu.Item>
            )
          )}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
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
    <span className={cn('inline-flex h-6 items-center gap-1 rounded-full border px-2.5 text-[11.5px] font-medium whitespace-nowrap', tones[tone], className)}>
      {children}
    </span>
  )
}

export function ProgressBar({ value, className }: { value: number; className?: string }) {
  return (
    <div className={cn('h-1 overflow-hidden rounded-full bg-track', className)}>
      <div className="h-full rounded-full bg-accent transition-[width] duration-200" style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }} />
    </div>
  )
}

export function Field({ label, hint, children, inline }: { label: ReactNode; hint?: ReactNode; children: ReactNode; inline?: boolean }) {
  if (inline) {
    return (
      <div className="flex items-center justify-between gap-3 py-1">
        <div className="min-w-0">
          <div className="text-[13px]">{label}</div>
          {hint && <div className="text-[11px] text-faint">{hint}</div>}
        </div>
        <div className="shrink-0">{children}</div>
      </div>
    )
  }
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px]">{label}</span>
        {hint && <span className="text-[11px] text-faint">{hint}</span>}
      </div>
      {children}
    </div>
  )
}

/**
 * A text box that saves when it loses focus, and only what was typed since the last save. A value changed elsewhere
 * (on the phone) shows in the box unless the owner is typing in it.
 */
export function SavedText({
  saved,
  onSave,
  children
}: {
  saved: string
  /** Resolves to false when it could not be saved: the text then counts as typed still. */
  onSave: (text: string) => Promise<boolean>
  children: (box: { value: string; onChange: (e: { target: { value: string } }) => void; onBlur: () => void }) => ReactNode
}) {
  const [text, setText] = useState(saved)
  const typed = useRef(false)
  useEffect(() => {
    if (!typed.current) setText(saved)
  }, [saved])
  return children({
    value: text,
    onChange: (e) => {
      typed.current = true
      setText(e.target.value)
    },
    onBlur: () => {
      if (!typed.current) return
      typed.current = false
      if (text.trim() === saved) return
      void onSave(text.trim()).then((ok) => {
        if (!ok) typed.current = true
      })
    }
  })
}

/** Number input that allows an empty value (mapped to null). */
export function NumberInput({
  value,
  onChange,
  placeholder,
  min,
  max,
  step,
  className,
  label
}: {
  value: number | null
  onChange: (v: number | null) => void
  placeholder?: string
  min?: number
  max?: number
  step?: number
  className?: string
  label?: string
}) {
  // The text being typed. null means "show the value prop". While typing, onChange is called only for numbers
  // inside [min, max]; the rest is committed on blur or Enter (empty = null, out of range = clamped, junk = reverted).
  const [draft, setDraft] = useState<string | null>(null)
  const draftRef = useRef(draft)
  draftRef.current = draft
  // While the box has focus, a value coming back from an earlier keystroke's save (1 while 15 is typed) must not
  // replace the text being typed; blur or Enter commits the draft.
  const focusedRef = useRef(false)
  useEffect(() => {
    const d = draftRef.current
    if (d === null || focusedRef.current) return
    const same = d.trim() === '' ? value === null : Number(d) === value
    if (!same) setDraft(null)
  }, [value])
  const inRange = (n: number) => (min === undefined || n >= min) && (max === undefined || n <= max)
  const commit = (el: HTMLInputElement) => {
    const text = draftRef.current
    setDraft(null)
    if (text === null || el.validity.badInput) return
    if (text.trim() === '') {
      if (value !== null) onChange(null)
      return
    }
    const n = Number(text)
    if (!Number.isFinite(n)) return
    const clamped = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n))
    if (clamped !== value) onChange(clamped)
  }
  return (
    <Input
      type="number"
      aria-label={label}
      className={cn('h-7.5 w-24 text-right tabular-nums', className)}
      value={draft ?? value ?? ''}
      placeholder={placeholder}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        const raw = e.target.value
        setDraft(raw)
        if (raw === '') return
        const n = Number(raw)
        if (Number.isFinite(n) && inRange(n)) onChange(n)
      }}
      onFocus={() => {
        focusedRef.current = true
      }}
      onBlur={(e) => {
        focusedRef.current = false
        commit(e.currentTarget)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit(e.currentTarget)
      }}
    />
  )
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-border bg-panel-2 px-1.5 py-px font-mono text-[11px] text-muted">{children}</kbd>
}
