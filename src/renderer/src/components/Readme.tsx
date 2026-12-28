import { Github, Loader2 } from 'lucide-react'
import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { toJsxRuntime } from 'hast-util-to-jsx-runtime'
import type { Root } from 'hast'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { resolveReadmeUrl } from '@shared/readme'
import type { ReadmeDoc } from '@shared/types'
import { invoke } from '../lib/api'
import { openLink } from '../stores/apps'
import { layOutInParts, scrollToId } from '../lib/readmeLayout'
import { readmeTree } from '../lib/readmeTrees'

/** A section heading of the README, for the page's "On this page" list. */
export interface ReadmeHeading {
  id: string
  text: string
}

/**
 * Memoized: parsing a long README is slow, and the app page re-renders with every install progress update.
 * `onHeadings` gets the README's sections (its h2 headings) once it is on screen; pass a stable function.
 */
export const Readme = memo(function Readme({
  appId,
  onHeadings
}: {
  appId: string
  onHeadings?: (headings: ReadmeHeading[]) => void
}) {
  // The document and its parsed tree arrive together; the parse runs in a worker so the window keeps moving.
  const [loaded, setLoaded] = useState<{ doc: ReadmeDoc; tree: Root } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const root = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let alive = true
    setLoaded(null)
    setError(null)
    invoke('apps:readme', appId)
      .then((d) => readmeTree(appId, d).then((tree) => ({ doc: d, tree })))
      .then(
        (l) => alive && setLoaded(l),
        (e: Error) => alive && setError(e.message)
      )
    return () => {
      alive = false
    }
  }, [appId])

  const doc = loaded?.doc ?? null
  const content = useMemo(() => {
    if (!loaded) return null
    const onLink = (href: string | undefined): void => {
      if (!href) return
      if (href.startsWith('#')) {
        scrollToId(root.current, decodeURIComponent(href.slice(1)))
        return
      }
      const url = /^https?:\/\//i.test(href) ? href : loaded.doc.linkBase ? resolveReadmeUrl(href, loaded.doc.linkBase) : null
      if (url && /^https?:\/\//i.test(url)) openLink(url)
    }
    return toJsxRuntime(loaded.tree, {
      Fragment,
      jsx,
      jsxs,
      ignoreInvalidStyle: true,
      passKeys: true,
      passNode: true,
      components: {
        a: ({ href, children }) => (
          <a
            href={href}
            onClick={(e) => {
              e.preventDefault()
              onLink(href)
            }}
          >
            {children}
          </a>
        ),
        img: ({ src, alt, width, height }) => (
          <img src={typeof src === 'string' ? src : undefined} alt={alt ?? ''} width={width} height={height} loading="lazy" />
        )
      }
    })
  }, [loaded])

  useLayoutEffect(() => {
    const md = root.current?.querySelector<HTMLElement>('.md')
    return md ? layOutInParts(md) : undefined
  }, [doc])

  // After the README is in the page: the ids are the ones rehypeReadme gave the headings.
  useEffect(() => {
    if (!onHeadings || !doc) return
    const found = [...(root.current?.querySelectorAll('.md h2[id]') ?? [])]
    onHeadings(found.map((h) => ({ id: h.id, text: h.textContent?.trim() ?? '' })).filter((h) => h.id && h.text))
  }, [doc, onHeadings])

  if (error) return <p className="text-sm text-danger">Couldn't load the README: {error}</p>
  if (!doc)
    return (
      <div className="flex items-center gap-2 py-10 text-sm text-faint">
        <Loader2 className="size-4 animate-spin" /> Loading README…
      </div>
    )

  return (
    <div ref={root}>
      <div className="md">{content}</div>
      {doc.source === 'github' && (
        <p className="mt-8 flex items-center gap-1.5 border-t border-border pt-3 text-xs text-faint">
          <Github className="size-3.5" /> README from GitHub
        </p>
      )}
    </div>
  )
})
