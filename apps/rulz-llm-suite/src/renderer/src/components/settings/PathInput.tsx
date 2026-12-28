import { useEffect, useState } from 'react'
import { Input } from '../ui'

/**
 * Text input that saves on blur/Enter instead of on every keystroke. When `onCommit` returns false, the text was refused
 * and the field shows the saved one again.
 */
export function PathInput({ value, placeholder, onCommit }: { value: string; placeholder?: string; onCommit: (v: string) => unknown }) {
  const [draft, setDraft] = useState(value)
  useEffect(() => {
    setDraft(value)
  }, [value])
  return (
    <Input
      className="font-mono text-xs"
      value={draft}
      placeholder={placeholder}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => draft !== value && onCommit(draft.trim()) === false && setDraft(value)}
      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
    />
  )
}
