import { useEffect, useId, useMemo, useState } from 'react'
import { CHOICE_SHOWN_MAX, filterChoices } from '../../lib/workflows'
import { cn } from '../../lib/format'
import { Input } from '../ui'

/**
 * A box that searches a long list (the 4,000 files of an input folder): type to narrow it, arrows and Enter to pick.
 * At most CHOICE_SHOWN_MAX matches are drawn, so a huge list stays fast.
 */
export function Combo({
  label,
  value,
  options,
  onChange,
  disabled
}: {
  label: string
  value: string | number
  options: (string | number)[]
  onChange: (value: string | number) => void
  disabled?: boolean
}) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')
  const [active, setActive] = useState(0)
  const listId = useId()
  const { shown, total } = useMemo(() => filterChoices(options, text), [options, text])
  const optionId = (i: number): string => `${listId}-${i}`

  // The arrow keys can move past the visible part of the list.
  useEffect(() => {
    if (open) document.getElementById(optionId(active))?.scrollIntoView({ block: 'nearest' })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, open])

  const choose = (o: string | number): void => {
    onChange(o)
    setOpen(false)
    setText('')
  }

  return (
    <div className="relative">
      <Input
        role="combobox"
        aria-label={label}
        aria-expanded={open}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={open && shown[active] !== undefined ? optionId(active) : undefined}
        autoComplete="off"
        spellCheck={false}
        disabled={disabled}
        value={open ? text : String(value)}
        placeholder={open ? String(value) : undefined}
        onFocus={() => {
          setOpen(true)
          setText('')
          setActive(0)
        }}
        onBlur={() => setOpen(false)}
        onChange={(e) => {
          setText(e.target.value)
          setActive(0)
          setOpen(true)
        }}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') {
            e.preventDefault()
            setOpen(true)
            setActive((a) => Math.min(shown.length - 1, a + 1))
          } else if (e.key === 'ArrowUp') {
            e.preventDefault()
            setActive((a) => Math.max(0, a - 1))
          } else if (e.key === 'Enter' && open && shown[active] !== undefined) {
            e.preventDefault()
            choose(shown[active])
          } else if (e.key === 'Escape' && open) {
            // Escape only closes the list, not a dialog around it
            e.stopPropagation()
            setOpen(false)
          }
        }}
      />
      {open && (
        <ul
          id={listId}
          role="listbox"
          aria-label={`${label}: matches`}
          className="absolute z-30 mt-1 max-h-64 w-full overflow-y-auto rounded-lg border border-border bg-panel py-1 shadow-lg"
        >
          {shown.map((o, i) => (
            <li
              key={String(o)}
              id={optionId(i)}
              role="option"
              aria-selected={String(o) === String(value)}
              // mouse down, not click: the box would lose focus and close the list before the click
              onMouseDown={(e) => {
                e.preventDefault()
                choose(o)
              }}
              onMouseEnter={() => setActive(i)}
              className={cn(
                'cursor-pointer px-3 py-1.5 text-[13px] break-all',
                i === active ? 'bg-hover text-text' : 'text-body',
                String(o) === String(value) && 'font-medium text-accent-text'
              )}
            >
              {String(o)}
            </li>
          ))}
          {total === 0 && <li className="px-3 py-1.5 text-xs text-faint">Nothing matches. Clear the text to see the list.</li>}
          {total > CHOICE_SHOWN_MAX && (
            <li className="px-3 py-1.5 text-xs text-faint">
              {total - shown.length} more {total - shown.length === 1 ? 'match' : 'matches'}. Keep typing to narrow the list.
            </li>
          )}
        </ul>
      )}
    </div>
  )
}
