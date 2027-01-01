import { Github, Loader2 } from 'lucide-react'
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentProps, type ReactNode } from 'react'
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
  // `whole` is false while only the beginning of a long README is there.
  const [loaded, setLoaded] = useState<{ doc: ReadmeDoc; tree: Root; whole: boolean } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const root = useRef<HTMLDivElement>(null)
  /** A section that is not there yet: its link was clicked while only the beginning of a long README was. */
  const wanted = useRef<string | null>(null)
  const goTo = useCallback((id: string): void => {
    wanted.current = scrollToId(root.current, id) ? null : id
  }, [])

  useEffect(() => {
    let alive = true
    wanted.current = null
    setLoaded(null)
    setError(null)
    invoke('apps:readme', appId)
      .then((d) => readmeTree(appId, d, (tree) => alive && setLoaded({ doc: d, tree, whole: false })).then((tree) => ({ doc: d, tree, whole: true })))
      .then(
        (l) => alive && setLoaded(l),
        (e: Error) => alive && setError(e.message)
      )
    return () => {
      alive = false
    }
  }, [appId])

  const doc = loaded?.doc ?? null
  const whole = !!loaded?.whole
  // Made once for a document: new ones would put every link and picture in the page anew when the rest of a README arrives.
  const components = useMemo(() => {
    const onLink = (href: string | undefined): void => {
      if (!href) return
      if (href.startsWith('#')) {
        const id = href.slice(1)
        try {
          goTo(decodeURIComponent(id))
        } catch {
          // (a stray % in the link: taken as it stands)
          goTo(id)
        }
        return
      }
      const url = /^https?:\/\//i.test(href) ? href : doc?.linkBase ? resolveReadmeUrl(href, doc.linkBase) : null
      if (url && /^https?:\/\//i.test(url)) openLink(url)
    }
    return {
      a: ({ href, children }: { href?: string; children?: ReactNode }) => (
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
      img: ({ src, alt, width, height }: ComponentProps<'img'>) => (
        <img src={typeof src === 'string' ? src : undefined} alt={alt ?? ''} width={width} height={height} loading="lazy" />
      )
    }
  }, [doc, goTo])
  const content = useMemo(
    () =>
      loaded &&
      toJsxRuntime(loaded.tree, {
        Fragment,
        jsx,
        jsxs,
        ignoreInvalidStyle: true,
        passKeys: true,
        passNode: true,
        components
      }),
    [loaded, components]
  )

  // Again when the rest of a long README arrives: what was laid out before stays so.
  useLayoutEffect(() => {
    const md = root.current?.querySelector<HTMLElement>('.md')
    return md ? layOutInParts(md) : undefined
  }, [loaded])

  // After the README is in the page: the ids are the ones rehypeReadme gave the headings.
  useEffect(() => {
    if (!onHeadings || !whole) return
    const found = [...(root.current?.querySelectorAll('.md h2[id]') ?? [])]
    onHeadings(found.map((h) => ({ id: h.id, text: h.textContent?.trim() ?? '' })).filter((h) => h.id && h.text))
  }, [doc, whole, onHeadings])

  useEffect(() => {
    if (whole && wanted.current !== null) goTo(wanted.current)
  }, [whole, goTo])

  if (error) return <p className="text-sm text-danger">Couldn't load the README: {error}</p>
  const loading = (
    <div className="flex items-center gap-2 py-10 text-sm text-faint">
      <Loader2 className="size-4 animate-spin" /> Loading README…
    </div>
  )
  if (!doc) return loading

  return (
    <div ref={root}>
      <div className="md">{content}</div>
      {!whole && loading}
      {whole && doc.source === 'github' && (
        <p className="mt-8 flex items-center gap-1.5 border-t border-border pt-3 text-xs text-faint">
          <Github className="size-3.5" /> README from GitHub
        </p>
      )}
    </div>
  )
})
