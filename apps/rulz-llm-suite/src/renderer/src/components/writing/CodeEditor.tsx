import { useEffect, useRef, useState } from 'react'
import { createEditor, type EditorHandle, type FindingSpec, type PendingView } from '../../lib/novelEditor'
import { registerEditor } from '../../stores/novel'
import { MicButton } from '../voice/MicButton'
import { cn } from '../../lib/format'

/** True while the app is in its dark theme (the root element carries the `dark` class). */
export function useIsDark(): boolean {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    const obs = new MutationObserver(() => setDark(document.documentElement.classList.contains('dark')))
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => obs.disconnect()
  }, [])
  return dark
}

export interface PendingProps extends PendingView {
  /** Changes with the pending change and the alternative shown; a new key restarts the view. */
  key: string
}

/**
 * CodeMirror host. The editor owns its document while the user types and reports edits through
 * `onChange`; `text` only matters when it differs from what the editor last reported (a reload, a
 * restore, an accepted change). `path` identifies the file: a new path starts a new editor.
 */
export function CodeEditor({
  path,
  text,
  readOnly,
  prose,
  placeholder,
  register,
  cursorAtEnd,
  pending,
  findings,
  onChange,
  onSelection,
  dictation,
  className
}: {
  path: string
  text: string
  readOnly: boolean
  prose: boolean
  placeholder?: string
  /** Make the editor reachable by actions (selection and pending changes). */
  register?: boolean
  cursorAtEnd?: boolean
  pending?: PendingProps | null
  /** Check findings to underline (keep the array stable between renders). */
  findings?: FindingSpec[]
  onChange: (text: string) => void
  onSelection?: (sel: { from: number; to: number }) => void
  /** Show a dictation button that types at the cursor (0.81.0). */
  dictation?: boolean
  className?: string
}) {
  const host = useRef<HTMLDivElement>(null)
  const handle = useRef<EditorHandle | null>(null)
  const dark = useIsDark()
  const latest = useRef({ text, onChange, onSelection, readOnly, dark })
  latest.current = { text, onChange, onSelection, readOnly, dark }
  const showing = useRef<string | null>(null)

  useEffect(() => {
    const h = createEditor(host.current!, {
      doc: latest.current.text,
      dark: latest.current.dark,
      readOnly: latest.current.readOnly,
      prose,
      placeholder,
      onChange: (t) => latest.current.onChange(t),
      onSelection: (s) => latest.current.onSelection?.({ from: s.from, to: s.to })
    })
    handle.current = h
    showing.current = null
    if (cursorAtEnd) h.view.dispatch({ selection: { anchor: h.view.state.doc.length } })
    if (register) registerEditor(path, h)
    return () => {
      if (register) registerEditor(path, null)
      h.destroy()
      handle.current = null
    }
    // A new path is a new document.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path])

  // A pending change is shown (or ended) before the text is compared, so an accepted change doesn't flash.
  const pendingKey = pending?.key ?? null
  useEffect(() => {
    const h = handle.current
    if (!h) return
    if (pending && showing.current !== pending.key) {
      showing.current = pending.key
      h.showPending(pending)
    } else if (!pending && showing.current) {
      showing.current = null
      h.clearPending(latest.current.text)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingKey, path])

  useEffect(() => {
    const h = handle.current
    if (!h || showing.current) return
    if (text !== h.lastText && (h.view.state.doc.length !== text.length || h.view.state.doc.toString() !== text)) h.setText(text)
  }, [text, path])

  useEffect(() => {
    handle.current?.setFindings(findings ?? [])
    // A new array is a new set of findings; a new path is a new editor.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [findings, path])

  useEffect(() => {
    handle.current?.setReadOnly(readOnly)
  }, [readOnly, path])

  useEffect(() => {
    handle.current?.setDark(dark)
  }, [dark, path])

  const insertWords = (words: string): void => {
    const view = handle.current?.view
    if (!view || readOnly) return
    const { from, to } = view.state.selection.main
    const before = view.state.doc.sliceString(Math.max(0, from - 1), from)
    const insert = (before && !/\s/.test(before) ? ' ' : '') + words
    view.dispatch({ changes: { from, to, insert }, selection: { anchor: from + insert.length } })
    view.focus()
  }
  if (!dictation) return <div ref={host} className={className ?? 'h-full min-h-0'} />
  return (
    <div className={cn('relative', className ?? 'h-full min-h-0')}>
      <div ref={host} className="h-full min-h-0" />
      {!readOnly && (
        <div className="absolute right-3 bottom-3 rounded-lg bg-panel/90 shadow-sm">
          <MicButton hotkey onText={insertWords} />
        </div>
      )}
    </div>
  )
}
