// Highlights the words of a search in the open chat with the browser's highlight API: ranges are registered and styled in
// styles.css (::highlight), and the elements, which are React's, stay as they are. What shows searched text is marked with
// data-find (the field) inside a data-mid (the message); a tool call or an attachment also has a data-block (its id).
import { type PlaceRef, searchPattern, spansIn } from '@shared/chatSearch'

const ALL = 'chat-find'
const ACTIVE = 'chat-find-active'
/** A pause between two updates while the page changes (a streaming reply, older messages being added). */
const UPDATE_MS = 200
/** Most highlighted matches in one block. */
const MAX_PER_BLOCK = 2000
/** Text of these never runs on into the next one. */
const BLOCKS = 'p, li, pre, td, th, h1, h2, h3, h4, h5, h6, blockquote, div, dt, dd'
/** A button's label and an error or note about a code block are not the message's text; the MathML of a formula is a hidden second copy. */
export const SKIPPED = 'button, [role="alert"], [role="note"], .katex-mathml'

/** The matches in one marked element. Static ranges: live ones would each be updated with every change of the page. */
function rangesIn(root: Element, pattern: RegExp): StaticRange[] {
  const out: StaticRange[] = []
  let nodes: Text[] = []
  let block: Element | null = null
  const flush = (): void => {
    if (!nodes.length) return
    for (const [a, start, b, end] of spansIn(nodes.map((n) => n.data), pattern)) {
      if (out.length >= MAX_PER_BLOCK) break
      out.push(new StaticRange({ startContainer: nodes[a], startOffset: start, endContainer: nodes[b], endOffset: end }))
    }
    nodes = []
  }
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, (n) =>
    n instanceof Element ? (n.matches(SKIPPED) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_SKIP) : NodeFilter.FILTER_ACCEPT
  )
  while (out.length < MAX_PER_BLOCK && walker.nextNode()) {
    const text = walker.currentNode as Text
    const own = text.parentElement!.closest(BLOCKS)
    if (own !== block) flush()
    block = own
    nodes.push(text)
  }
  flush()
  return out
}

const messageEl = (scroller: Element, place: PlaceRef): Element | null => scroller.querySelector(`[data-mid="${CSS.escape(place.messageId)}"]`)

/** The elements on the page that show a place. */
function rootsOf(scroller: Element, place: PlaceRef | null): Element[] {
  if (!place) return []
  const block = place.block === undefined ? '' : `[data-block="${CSS.escape(place.block)}"] `
  return [...(messageEl(scroller, place)?.querySelectorAll(`${block}[data-find="${place.field}"]`) ?? [])]
}

/** Keeps the highlights of the open chat up to date until dispose(). */
export class FindHighlighter {
  private readonly all = new Highlight()
  private readonly active = new Highlight()
  private readonly ranges = new Map<Element, StaticRange[]>()
  /** Marked elements in or near sight. Only these are highlighted: the browser goes through every range at each change of the page. */
  private readonly near = new Set<Element>()
  private readonly dirty = new Set<Element>()
  private readonly changes: MutationObserver
  private readonly sight: IntersectionObserver
  private timer: ReturnType<typeof setTimeout> | undefined
  private pattern: RegExp | null = null
  private place: PlaceRef | null = null

  constructor(private readonly scroller: Element) {
    CSS.highlights.set(ALL, this.all)
    CSS.highlights.set(ACTIVE, this.active)
    this.sight = new IntersectionObserver((entries) => this.moved(entries), { root: scroller, rootMargin: '100% 0px' })
    this.changes = new MutationObserver((records) => this.changed(records))
    this.changes.observe(scroller, { childList: true, characterData: true, subtree: true })
    this.watch(scroller)
  }

  setQuery(query: string): void {
    this.pattern = searchPattern(query, true)
    for (const root of this.near) this.dirty.add(root)
    this.update()
  }

  setActive(place: PlaceRef | null): void {
    for (const p of [this.place, place]) for (const root of rootsOf(this.scroller, p)) this.dirty.add(root)
    this.place = place
    this.update()
  }

  dispose(): void {
    this.changes.disconnect()
    this.sight.disconnect()
    clearTimeout(this.timer)
    // In development React starts a second one before this one ends.
    if (CSS.highlights.get(ALL) === this.all) CSS.highlights.delete(ALL)
    if (CSS.highlights.get(ACTIVE) === this.active) CSS.highlights.delete(ACTIVE)
  }

  /** Watches when the marked elements in `el` come into sight. */
  private watch(el: Element): void {
    if (el.matches('[data-find]')) this.sight.observe(el)
    for (const root of el.querySelectorAll('[data-find]')) this.sight.observe(root)
  }

  private moved(entries: IntersectionObserverEntry[]): void {
    for (const { target, isIntersecting } of entries) {
      if (isIntersecting === this.near.has(target)) continue
      if (isIntersecting) this.near.add(target)
      else this.near.delete(target)
      this.dirty.add(target)
      if (!target.isConnected) this.sight.unobserve(target)
    }
    if (this.dirty.size) this.update()
  }

  /** Only the elements that changed are searched again, after a pause. */
  private changed(records: MutationRecord[]): void {
    for (const { target, addedNodes } of records) {
      const root = (target instanceof Element ? target : target.parentElement)?.closest('[data-find]')
      if (!root) for (const n of addedNodes) if (n instanceof Element) this.watch(n)
      if (root && this.near.has(root)) this.dirty.add(root)
    }
    if (this.dirty.size) this.timer ??= setTimeout(() => this.update(), UPDATE_MS)
  }

  private update(): void {
    clearTimeout(this.timer)
    this.timer = undefined
    const active = new Set(rootsOf(this.scroller, this.place))
    for (const root of this.dirty) {
      for (const r of this.ranges.get(root) ?? []) {
        this.all.delete(r)
        this.active.delete(r)
      }
      const found = this.pattern && this.near.has(root) ? rangesIn(root, this.pattern) : []
      if (found.length) this.ranges.set(root, found)
      else this.ranges.delete(root)
      for (const r of found) (active.has(root) ? this.active : this.all).add(r)
    }
    this.dirty.clear()
  }
}

/** Room kept above a match, so the find bar does not cover it. */
const BAR_PX = 64
/** Added above the first message while the bar is open; the list has some space there itself. */
const BAR_ROOM_PX = 40

/** Makes room for the find bar above the first message, where nothing can be scrolled down. What is on screen stays in place. Returns what undoes it. */
export function makeBarRoom(scroller: HTMLElement): () => void {
  const set = (padding: string, by: number): void => {
    // Read first: less room can already move the end of the chat.
    const top = scroller.scrollTop
    scroller.style.paddingTop = padding
    scroller.scrollTop = top + by
  }
  set(`${BAR_ROOM_PX}px`, BAR_ROOM_PX)
  return () => set('', -BAR_ROOM_PX)
}

/** Scrolls `el` so that `r` is in its middle. Not scrollIntoView, which also moves what is around the chat. */
function centre(el: Element, r: DOMRect): void {
  const box = el.getBoundingClientRect()
  el.scrollTop += (r.top + r.bottom) / 2 - (box.top + box.bottom) / 2
}

/** Scrolls the first match of a place into view, also inside a block that scrolls by itself. False when there is none on the page (yet). */
function showMatch(scroller: Element, place: PlaceRef, pattern: RegExp): boolean {
  for (const root of rootsOf(scroller, place)) {
    const found = rangesIn(root, pattern)[0]
    if (!found) continue
    const range = document.createRange()
    range.setStart(found.startContainer, found.startOffset)
    range.setEnd(found.endContainer, found.endOffset)
    for (let el = range.startContainer.parentElement; el; el = el.parentElement) {
      const { overflowX, overflowY } = getComputedStyle(el)
      const r = range.getBoundingClientRect()
      const box = el.getBoundingClientRect()
      const top = box.top + (el === scroller ? BAR_PX : 0)
      if (/auto|scroll/.test(overflowY) && (r.top < top || r.bottom > box.bottom)) centre(el, r)
      if (/auto|scroll/.test(overflowX) && (r.left < box.left || r.right > box.right)) el.scrollLeft += (r.left + r.right) / 2 - (box.left + box.right) / 2
      if (el === scroller) break
    }
    return true
  }
  return false
}

/** Frames a folded block gets to open before only its message is shown. */
const OPEN_FRAMES = 10

/**
 * Scrolls to a place of a message that is on the page, from the next frame on: opening a chat scrolls to its end first.
 * `scrolled` runs after each scroll, `done` once. Returns what cancels it.
 */
export function scrollToPlace(scroller: Element, place: PlaceRef, query: string, scrolled: () => void, done: () => void): () => void {
  const pattern = searchPattern(query, true)
  let frames = 0
  let next = requestAnimationFrame(function frame() {
    const shown = !!pattern && showMatch(scroller, place, pattern)
    // Not every match has text on the page: an attachment's content, or Markdown that is drawn differently than written.
    const message = shown || frames ? null : messageEl(scroller, place)
    if (message) centre(scroller, message.getBoundingClientRect())
    scrolled()
    if (shown || ++frames >= OPEN_FRAMES) done()
    else next = requestAnimationFrame(frame)
  })
  return () => cancelAnimationFrame(next)
}
