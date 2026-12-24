import { AppWindow, LoaderCircle } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { PreviewNews } from '@shared/preview'
import { errorMessage, invoke, on } from '../../lib/api'

/** An SVG drawing, whatever the block is called. */
const SVG_START = /^\s*(?:<\?xml\b[^>]*>\s*)?<svg[\s/>]/i

/** Blocks that open in a window of their own: pages, and drawings, which are never drawn inside the app's page. */
export function canPreview(lang: string | undefined, code: string): boolean {
  if (/^(?:html?|svg)$/i.test(lang ?? '')) return true
  return (!lang || /^xml$/i.test(lang)) && SVG_START.test(code)
}

const ENDED: Partial<Record<PreviewNews, string>> = {
  hung: 'The preview was closed because its page stopped responding.',
  memory: 'The preview was closed because its page used too much memory.',
  crashed: 'The preview stopped unexpectedly.',
  left: 'The preview was closed because its page went to another address as soon as it opened.'
}

interface PreviewState {
  /** The code it is about: a changed block starts afresh. */
  code: string
  opening?: boolean
  error?: string
  /** The page wanted files from the internet. */
  offline?: boolean
}

export function usePreview(code: string): Omit<PreviewState, 'code'> & { open: () => void } {
  const [state, setState] = useState<PreviewState>({ code })
  const unhear = useRef<() => void>(undefined)
  useEffect(() => () => unhear.current?.(), [])

  const open = (): void => {
    const id = crypto.randomUUID()
    unhear.current?.()
    unhear.current = on('preview:news', (e) => {
      if (e.id !== id) return
      setState((s) => ({ ...s, ...(e.news === 'blocked' ? { offline: true } : { error: ENDED[e.news] }) }))
    })
    setState({ code, opening: true })
    invoke('preview:open', id, code).then(
      (r) => setState((s) => ({ ...s, opening: false, ...(r.ok ? {} : { error: r.error }) })),
      (e) => setState((s) => ({ ...s, opening: false, error: errorMessage(e) }))
    )
  }
  return { ...(state.code === code ? state : {}), open }
}

export function PreviewButton({ className, opening, onClick }: { className: string; opening?: boolean; onClick: () => void }) {
  return (
    // Not `disabled`, which would take the keyboard focus away.
    <button className={className} aria-disabled={opening} onClick={opening ? undefined : onClick}>
      {opening ? <LoaderCircle size={12} className="animate-spin" /> : <AppWindow size={12} />}
      {opening ? 'Opening…' : 'Open preview'}
    </button>
  )
}
