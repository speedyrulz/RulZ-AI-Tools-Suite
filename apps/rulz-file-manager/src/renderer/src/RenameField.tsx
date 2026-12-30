// The name field that replaces a name in the list. Enter saves, Escape cancels, leaving saves; the store sees to it that
// a save never runs twice.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Entry } from '@shared/types'
import type { RenameState } from './store'
import { splitName } from './format'

export function RenameField(props: {
  entry: Entry
  state: RenameState
  showExtensions: boolean
  onSave(name: string): void
  onCancel(): void
}): React.JSX.Element {
  const { entry, state } = props
  const parts = splitName(entry.name, entry.isFolder)
  // With extensions hidden the field holds the name only; the extension is put back when it is saved.
  const initial = props.showExtensions ? entry.name : parts.base
  const [value, setValue] = useState(initial)
  const ref = useRef<HTMLInputElement>(null)
  const message = useRef<HTMLSpanElement>(null)

  // in the last column of the icons the message would run out of the list: it moves left by as much
  useLayoutEffect(() => {
    const el = message.current
    const list = el?.closest('.fm-scroll')
    if (!el || !list) return
    el.style.left = '0px'
    const box = el.getBoundingClientRect()
    const scale = box.width / (el.offsetWidth || box.width) // the page size zooms the screen's pixels
    const over = box.right - (list.getBoundingClientRect().left + list.clientWidth * scale)
    if (over > 0) el.style.left = `${-Math.ceil(over / scale)}px`
  })

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.focus()
    el.setSelectionRange(0, props.showExtensions ? parts.base.length : initial.length)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // After a failed save or a "keep editing", the field takes the focus back and keeps what was typed.
  useEffect(() => {
    if (state.nonce > 1) ref.current?.focus()
  }, [state.nonce])

  const save = (): void => props.onSave(props.showExtensions ? value : value + parts.ext)

  return (
    <span className="fm-rename">
      <input
        ref={ref}
        className="rz-input fm-rename__input"
        value={value}
        spellCheck={false}
        autoComplete="off"
        aria-label={`New name for ${entry.name}`}
        aria-invalid={state.error ? true : undefined}
        aria-describedby={state.error ? 'fm-rename-error' : undefined}
        onChange={(e) => setValue(e.target.value)}
        onMouseDown={(e) => e.stopPropagation()}
        onDoubleClick={(e) => e.stopPropagation()}
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            save()
          } else if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            props.onCancel()
          }
        }}
        onBlur={save}
      />
      {state.error && <span ref={message} id="fm-rename-error" role="alert" className="fm-rename__error">{state.error}</span>}
    </span>
  )
}
