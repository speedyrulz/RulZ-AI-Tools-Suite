import * as DialogPrimitive from '@radix-ui/react-dialog'
import * as Menu from '@radix-ui/react-dropdown-menu'
import * as SliderPrimitive from '@radix-ui/react-slider'
import * as SwitchPrimitive from '@radix-ui/react-switch'
import * as TooltipPrimitive from '@radix-ui/react-tooltip'
import { X } from 'lucide-react'
import { createContext, forwardRef, useContext, useEffect, useId, useRef, useState, type ButtonHTMLAttributes, type KeyboardEvent, type InputHTMLAttributes, type ReactNode, type RefObject, type SelectHTMLAttributes, type TextareaHTMLAttributes } from 'react'
import { cn } from '../lib/format'
import { clampTo } from '../lib/auditHelpers'
import { parseNumberDraft } from '../lib/input'

/**
 * The label and hint of the Field a control sits in, so the control is named by the label it shows (screen readers,
 * and a click on the label text no longer does nothing for assistive tech). A control with its own aria-label keeps it.
 */
const FieldContext = createContext<{ labelId: string; hintId?: string } | null>(null)

function useFieldAria(props: { 'aria-label'?: string; 'aria-labelledby'?: string; 'aria-describedby'?: string }): {
  'aria-labelledby'?: string
  'aria-describedby'?: string
} {
  const field = useContext(FieldContext)
  if (!field) return {}
  return {
    'aria-labelledby': props['aria-label'] || props['aria-labelledby'] ? props['aria-labelledby'] : field.labelId,
    'aria-describedby': props['aria-describedby'] ?? field.hintId
  }
}

type Variant = 'primary' | 'secondary' | 'ghost' | 'outline' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-accent text-accent-fg hover:bg-accent-fill-hover font-medium shadow-[0_6px_20px_-8px_rgb(237_0_13/0.8)] disabled:shadow-none',
  secondary: 'bg-panel-2 text-text border border-border hover:bg-hover hover:border-border-strong',
  outline: 'border border-accent/70 text-link hover:bg-accent-soft hover:border-accent',
  ghost: 'hover:bg-hover text-muted hover:text-text',
  danger: 'bg-danger-bg text-danger-text border border-danger-border hover:bg-danger-hover'
}

export const Button = forwardRef<
  HTMLButtonElement,
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: 'sm' | 'md' | 'lg' }
>(function Button({ variant = 'secondary', size = 'md', className, ...props }, ref) {
  const button = (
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
  // A disabled button gets no pointer events, so its title (often the reason it is disabled) would never show:
  // the wrapper carries it instead.
  if (props.disabled && props.title) {
    return (
      <span className="inline-flex" title={props.title}>
        {button}
      </span>
    )
  }
  return button
})

export const IconButton = forwardRef<
  HTMLButtonElement,
  ButtonHTMLAttributes<HTMLButtonElement> & { label: string; active?: boolean; /** Has no effect: both sizes look the same. */ size?: 'sm' | 'md' }
>(function IconButton({ label, active, size: _size, className, children, ...props }, ref) {
  return (
    <Tooltip content={label}>
      <button
        ref={ref}
        aria-label={label}
        className={cn(
          'inline-flex items-center justify-center rounded-lg text-muted transition-colors hover:bg-hover hover:text-text disabled:pointer-events-none disabled:opacity-40',
          'size-9',
          active && 'bg-hover text-text',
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
  const aria = useFieldAria(props)
  return (
    <input
      ref={ref}
      {...aria}
      className={cn(
        'h-8.5 w-full rounded-lg border border-border bg-panel px-2.5 text-[13px] placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none disabled:pointer-events-none disabled:opacity-45',
        className
      )}
      {...props}
    />
  )
})

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function Textarea({ className, ...props }, ref) {
    const aria = useFieldAria(props)
    return (
      <textarea
        ref={ref}
        {...aria}
        className={cn(
          'w-full resize-y rounded-lg border border-border bg-panel px-2.5 py-2 text-[13px] leading-relaxed placeholder:text-faint focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none',
          className
        )}
        {...props}
      />
    )
  }
)

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  const aria = useFieldAria(props)
  return (
    <select
      {...aria}
      className={cn(
        'h-8.5 w-full rounded-lg border border-border bg-panel px-2 text-[13px] focus:border-accent focus:ring-1 focus:ring-accent focus:outline-none',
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
  'aria-label': ariaLabel
}: {
  checked: boolean
  onCheckedChange: (v: boolean) => void
  disabled?: boolean
  id?: string
  'aria-label'?: string
}) {
  const aria = useFieldAria({ 'aria-label': ariaLabel })
  return (
    <SwitchPrimitive.Root
      id={id}
      aria-label={ariaLabel}
      {...aria}
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      className="relative h-5 w-9 shrink-0 rounded-full bg-border-strong transition-colors data-[state=checked]:bg-accent disabled:opacity-40"
    >
      <SwitchPrimitive.Thumb className="block size-4 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[18px]" />
    </SwitchPrimitive.Root>
  )
}

export function Slider({
  value,
  min,
  max,
  step = 1,
  onChange,
  disabled,
  'aria-label': ariaLabel
}: {
  value: number
  min: number
  max: number
  step?: number
  onChange: (v: number) => void
  disabled?: boolean
  'aria-label'?: string
}) {
  const aria = useFieldAria({ 'aria-label': ariaLabel })
  return (
    <SliderPrimitive.Root
      className="relative flex h-5 w-full touch-none items-center select-none data-[disabled]:opacity-40"
      value={[value]}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onValueChange={(v) => onChange(v[0])}
    >
      <SliderPrimitive.Track className="relative h-1 grow rounded-full bg-track">
        <SliderPrimitive.Range className="absolute h-full rounded-full bg-accent" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb aria-label={ariaLabel} {...aria} className="block size-3.5 rounded-full border-2 border-accent bg-panel shadow" />
    </SliderPrimitive.Root>
  )
}

export function Tooltip({ content, children, side = 'top' }: { content: ReactNode; children: ReactNode; side?: 'top' | 'right' | 'bottom' | 'left' }) {
  return (
    <TooltipPrimitive.Root delayDuration={350}>
      {/* Not for a focus that shows no ring, such as the one a dialog gives back after a mouse click. */}
      <TooltipPrimitive.Trigger asChild onFocus={(e) => !e.currentTarget.matches(':focus-visible') && e.preventDefault()}>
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

/**
 * For a Radix dialog that has no trigger: give what this returns to its content's onCloseAutoFocus, and the focus goes back
 * to what had it before the dialog opened. Whatever took the focus meanwhile keeps it.
 */
export function useFocusReturn(open: boolean): (e: Event) => void {
  // What had the focus before the dialog. Read while drawing: a field with autoFocus takes it before any effect runs.
  const opener = useRef<Element | null>(null)
  const wasOpen = useRef(false)
  if (open !== wasOpen.current) {
    wasOpen.current = open
    if (open && typeof document !== 'undefined') opener.current = document.activeElement
  }
  return (e) => {
    // Radix gives the focus back only to a trigger.
    e.preventDefault()
    const el = opener.current
    if (el?.isConnected && (!document.activeElement || document.activeElement === document.body)) (el as HTMLElement).focus({ preventScroll: true })
  }
}

/** When something that was open closes and the focus went with it, gives the focus to what `target` returns. */
export function useFocusAfter(open: boolean, target: () => HTMLElement | null | undefined): void {
  const was = useRef(open)
  useEffect(() => {
    const closed = was.current && !open
    was.current = open
    if (closed && (!document.activeElement || document.activeElement === document.body)) target()?.focus({ preventScroll: true })
  }, [open])
}

export function Dialog({
  open,
  onOpenChange,
  title,
  description,
  children,
  className,
  footer,
  keepOnFocusOutside,
  focusSelf,
  initialFocus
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
  /**
   * Start with the focus on the dialog and not on a button. For one that opens by itself: a key meant for the page must not
   * answer it. Give the question itself: when the next one takes its place, the focus leaves the button that answered the last.
   */
  focusSelf?: object
  /** What has the focus at the start. autoFocus is not enough in a dialog over a dialog: the one below takes the focus back. */
  initialFocus?: RefObject<HTMLElement | null>
}) {
  const content = useRef<HTMLDivElement>(null)
  const returnFocus = useFocusReturn(open)
  useEffect(() => {
    if (open && focusSelf) content.current?.focus()
  }, [focusSelf])
  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        {/* A click beside the dialog leaves the focus in the field it was in, for when the dialog asks first. */}
        <DialogPrimitive.Overlay className="fixed inset-0 z-40 bg-scrim backdrop-blur-[2px]" onMouseDown={(e) => e.preventDefault()} />
        <DialogPrimitive.Content
          ref={content}
          className={cn(
            'fixed top-1/2 left-1/2 z-50 flex max-h-[88vh] w-[min(560px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col rounded-xl border border-border bg-panel shadow-[0_30px_80px_-20px_var(--shadow)] focus:outline-none',
            className
          )}
          aria-describedby={undefined}
          onOpenAutoFocus={
            focusSelf || initialFocus
              ? (e) => {
                  e.preventDefault()
                  ;(initialFocus?.current ?? (e.currentTarget as HTMLElement)).focus()
                }
              : undefined
          }
          onCloseAutoFocus={returnFocus}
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
  danger?: boolean
  disabled?: boolean
  /**
   * For an item that opens a field, a view or a dialog: it runs once the menu has closed and the focus is back on the menu's
   * button. What it opens can then take the focus, and a dialog returns it to that button when it closes.
   */
  takesFocus?: boolean
}

export function DropdownMenu({ trigger, items, align = 'end' }: { trigger: ReactNode; items: (MenuItem | 'sep')[]; align?: 'start' | 'end' }) {
  /** The chosen item that takes the focus, until the menu has closed. */
  const chosen = useRef<(() => void) | null>(null)
  const button = useRef<HTMLButtonElement>(null)
  return (
    <Menu.Root>
      <Menu.Trigger asChild ref={button}>
        {trigger}
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content
          align={align}
          sideOffset={4}
          onCloseAutoFocus={(e) => {
            const run = chosen.current
            if (!run) return
            chosen.current = null
            e.preventDefault()
            button.current?.focus({ preventScroll: true })
            run()
          }}
          className="z-50 min-w-44 rounded-lg border border-border bg-panel-2 p-1 shadow-[0_16px_40px_-10px_var(--shadow)]"
        >
          {items.map((item, i) =>
            item === 'sep' ? (
              <Menu.Separator key={i} className="my-1 h-px bg-border" />
            ) : (
              <Menu.Item
                key={i}
                disabled={item.disabled}
                onSelect={item.takesFocus ? () => void (chosen.current = item.onSelect) : item.onSelect}
                className={cn(
                  'flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 text-[13px] outline-none data-[disabled]:opacity-40 data-[highlighted]:bg-hover',
                  item.danger && 'text-danger-text'
                )}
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
    danger: 'bg-danger-bg text-danger-text border-danger-border',
    ok: 'bg-ok/10 text-ok-text border-ok/25 [&>svg]:text-ok'
  }
  return (
    <span className={cn('inline-flex h-6 items-center gap-1 rounded-full border px-2.5 text-[11.5px] font-medium whitespace-nowrap', tones[tone], className)}>
      {children}
    </span>
  )
}

export function ProgressBar({ value, className, tone = 'accent' }: { value: number; className?: string; tone?: 'accent' | 'warn' | 'danger' }) {
  return (
    <div className={cn('h-1 overflow-hidden rounded-full bg-track', className)}>
      <div className={cn('h-full rounded-full transition-[width] duration-200', tone === 'danger' ? 'bg-danger' : tone === 'warn' ? 'bg-warn' : 'bg-accent')} style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }} />
    </div>
  )
}

export function Field({ label, hint, children, inline }: { label: ReactNode; hint?: ReactNode; children: ReactNode; inline?: boolean }) {
  const id = useId()
  const ctx = { labelId: `${id}-label`, hintId: hint ? `${id}-hint` : undefined }
  if (inline) {
    return (
      <FieldContext.Provider value={ctx}>
        <div className="flex items-center justify-between gap-3 py-1">
          <div className="min-w-0">
            <div id={ctx.labelId} className="text-[13px]">
              {label}
            </div>
            {hint && (
              <div id={ctx.hintId} className="text-[11px] text-faint">
                {hint}
              </div>
            )}
          </div>
          <div className="shrink-0">{children}</div>
        </div>
      </FieldContext.Provider>
    )
  }
  return (
    <FieldContext.Provider value={ctx}>
      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <span id={ctx.labelId} className="text-[13px]">
            {label}
          </span>
          {hint && (
            <span id={ctx.hintId} className="text-[11px] text-faint">
              {hint}
            </span>
          )}
        </div>
        {children}
      </div>
    </FieldContext.Provider>
  )
}

/**
 * Arrow keys for a row of tabs or radio buttons (WAI-ARIA): Left/Up and Right/Down move to the previous or next one,
 * Home and End to the first or last, and the one reached is chosen and focused. Use as the group's onKeyDown.
 */
export function rovingKeys<T>(e: KeyboardEvent<HTMLElement>, values: readonly T[], current: T, choose: (v: T) => void): void {
  const i = values.indexOf(current)
  const last = values.length - 1
  const next =
    e.key === 'ArrowRight' || e.key === 'ArrowDown'
      ? i >= last ? 0 : i + 1
      : e.key === 'ArrowLeft' || e.key === 'ArrowUp'
        ? i <= 0 ? last : i - 1
        : e.key === 'Home'
          ? 0
          : e.key === 'End'
            ? last
            : -1
  if (next < 0 || !values.length) return
  e.preventDefault()
  choose(values[next])
  // The chosen button is focused once it has re-rendered as the selected one.
  const group = e.currentTarget
  requestAnimationFrame(() => (group.querySelector('[aria-selected="true"], [aria-checked="true"]') as HTMLElement | null)?.focus())
}

/**
 * Number input that allows an empty value (mapped to null). Typing is kept as a draft and applied on
 * blur or Enter, so a caller that clamps (say, to at least 512) doesn't rewrite the first digit.
 */
export function NumberInput({
  value,
  onChange,
  placeholder,
  min,
  max,
  step,
  className,
  disabled,
  'aria-label': ariaLabel
}: {
  'aria-label'?: string
  value: number | null
  onChange: (v: number | null) => void
  placeholder?: string
  min?: number
  max?: number
  step?: number
  className?: string
  disabled?: boolean
}) {
  // null while not editing: the field then shows `value`, so outside changes (sliders, presets) show at once.
  const [draft, setDraft] = useState<string | null>(null)
  // Read by the unmount cleanup, which only sees the first render's values.
  const latest = useRef({ draft, value, onChange, min, max })
  latest.current = { draft, value, onChange, min, max }
  const commit = (): void => {
    const { draft: d, value: v, onChange: apply, min: lo, max: hi } = latest.current
    if (d === null) return
    latest.current.draft = null
    setDraft(null)
    const parsed = parseNumberDraft(d, v)
    // min and max are only hints to the browser: a typed value outside them is pulled back in.
    const next = typeof parsed === 'number' ? clampTo(parsed, lo, hi) : parsed
    if (next !== undefined && next !== v) apply(next)
  }
  // Switching page (Ctrl+1…6) removes the field without a blur; keep what was typed.
  useEffect(() => () => commit(), [])
  return (
    <Input
      type="number"
      className={cn('h-7.5 w-24 text-right tabular-nums', className)}
      value={draft ?? value ?? ''}
      placeholder={placeholder}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      aria-label={ariaLabel}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit()
      }}
    />
  )
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-border bg-panel-2 px-1.5 py-px font-mono text-[11px] text-muted">{children}</kbd>
}
