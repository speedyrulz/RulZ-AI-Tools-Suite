// The picture in a grid's tile. The server makes a small copy of a run's and a test's pictures for this (?w=640,
// docs/new-ui-contract.md "Runs and their files"). A tile shows that copy, and the file itself once the tile is drawn
// larger than the copy on this screen. The viewer and the downloads always take the file itself.
import { useLayoutEffect, useRef, useState } from 'react'
import { RemoteImg } from './RemoteFile'
import { isFleetFileUrl } from './remoteModel'

/** The copy's long side in px (rulztrainer/app/api.py GRID_SIZES). */
export const TILE_PX = 640
/** How much larger than the copy a tile may be drawn: up to a quarter more is hard to see. */
export const TILE_SLACK = 1.25

const HAS_COPY = /^\/api\/v1\/(runs\/[^/]+\/files|tests\/[^/]+\/[^/]+\/img)\//

/** The address of a picture's small copy; the same address for a picture that has none (one kept with its record is small already, one of a run on an instance comes through the relay as it is). */
export function tileUrl(url: string): string {
  return HAS_COPY.test(url) && !isFleetFileUrl(url) ? `${url}?w=${TILE_PX}` : url
}

/** Is a tile of this size (CSS px) too large for the copy on a screen with this many device pixels per CSS px? */
export function needsWhole(width: number, height: number, ratio: number): boolean {
  return Math.max(width, height) * ratio > TILE_PX * TILE_SLACK
}

// one observer for every tile on the page (a test's grid can have 2,000)
const looks = new WeakMap<Element, () => void>()
let sizes: ResizeObserver | null = null

function onResize(el: Element, look: () => void): (() => void) | undefined {
  if (typeof ResizeObserver === 'undefined') return undefined
  sizes ??= new ResizeObserver((entries) => entries.forEach((e) => looks.get(e.target)?.()))
  looks.set(el, look)
  sizes.observe(el)
  return () => {
    looks.delete(el)
    sizes?.unobserve(el)
  }
}

export function TileImg({ url, alt = '' }: { url: string; alt?: string }) {
  const img = useRef<HTMLImageElement>(null)
  const small = tileUrl(url)
  const [whole, setWhole] = useState(false) // stays on when the tile gets smaller again: the file is here by then
  const watch = small !== url && !whole
  useLayoutEffect(() => {
    const el = img.current
    if (!el || !watch) return
    const look = () => {
      if (needsWhole(el.clientWidth, el.clientHeight, window.devicePixelRatio || 1)) setWhole(true)
    }
    look() // before the first paint, so a large tile does not ask for the copy first
    return onResize(el, look)
  }, [watch])
  return <img ref={img} loading="lazy" src={whole ? url : small} alt={alt} />
}

/** A run's picture in a grid: a file of a run on an instance is waited for, any other is drawn from its small copy. */
export function RunTile({ url }: { url: string }) {
  return isFleetFileUrl(url) ? <RemoteImg url={url} /> : <TileImg url={url} />
}
