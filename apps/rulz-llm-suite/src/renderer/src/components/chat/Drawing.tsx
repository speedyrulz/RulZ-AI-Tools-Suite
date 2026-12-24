import { useEffect, useState } from 'react'
import { useIsDark } from '../../hooks/useIsDark'
import { errorMessage } from '../../lib/api'
import type { DrawnSvg } from '../../lib/mermaidDraw'
import { drawMermaid, shownWidth } from '../../lib/mermaidRender'

/** The languages of code blocks that can be drawn. */
export const canDraw = (lang: string | undefined): boolean => /^(?:mermaid|mmd)$/i.test(lang ?? '')

/**
 * A Mermaid diagram as an image, which runs no scripts and loads nothing. Shows nothing until it is drawn. `onShown` and
 * `onFail` are called after each drawing: it is drawn again when the theme changes.
 */
export function Drawing({ code, onShown, onFail }: { code: string; onShown: () => void; onFail: (error: string) => void }) {
  const dark = useIsDark()
  const [image, setImage] = useState<(DrawnSvg & { url: string }) | null>(null)

  useEffect(() => {
    const abort = new AbortController()
    const background = getComputedStyle(document.documentElement).getPropertyValue('--code-bg').trim()
    drawMermaid({ code, dark, background }, abort.signal).then(
      (drawn) => {
        if (abort.signal.aborted) return
        setImage({ ...drawn, url: URL.createObjectURL(new Blob([drawn.svg], { type: 'image/svg+xml' })) })
        onShown()
      },
      (e) => {
        if (!abort.signal.aborted) onFail(errorMessage(e))
      }
    )
    return () => abort.abort()
    // Not again for new callbacks.
  }, [code, dark])

  useEffect(() => (image ? () => URL.revokeObjectURL(image.url) : undefined), [image])

  if (!image) return null
  return (
    // As high as an image that fits, with its padding: only a bigger one scrolls.
    <div className="max-h-[calc(70vh+1.5rem)] overflow-auto p-3">
      <img
        src={image.url}
        width={image.width}
        height={image.height}
        alt={`Mermaid diagram${image.kind && ` (${image.kind})`}. The Code button shows it as text.`}
        className="mx-auto h-auto"
        // Not as the other images in a message, which are inline and at most as wide as it.
        style={{ width: shownWidth(image.width, image.height), maxWidth: 'none', display: 'block' }}
        onError={() => onFail('This diagram could not be shown.')}
      />
    </div>
  )
}
