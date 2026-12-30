// The README of a big app has over a thousand blocks, and laying them all out at once holds the window up. So only the
// ones in view are laid out with the page (`.md-parts` in styles.css), and the rest a few at a time while the window has
// nothing else to do. Until that is over the others have a guessed height; from then on nothing is guessed any more.

const IN_PARTS = 'md-parts'
/** How many blocks are laid out at once: about the work of one frame. */
const PART = 50

/** For a README (`.md`) that was just put into the page and not drawn yet. Returns what stops it. */
export function layOutInParts(md: HTMLElement): () => void {
  const blocks = [...md.children] as HTMLElement[]
  let done = 0
  const next = (): void => {
    // (a jump to a heading had all of it laid out meanwhile)
    if (!md.classList.contains(IN_PARTS)) return
    for (const block of blocks.slice(done, done + PART)) block.style.contentVisibility = 'visible'
    done += PART
    if (done < blocks.length) idle = requestIdleCallback(next)
    else md.classList.remove(IN_PARTS)
  }
  md.classList.add(IN_PARTS)
  let idle = requestIdleCallback(next)
  return () => cancelIdleCallback(idle)
}

/** Slides there, or jumps when Windows' "Animation effects" switch is off. */
export const scrollBehavior = (): ScrollBehavior => (globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth')

/** Scrolls to the heading (or anything else) with this id in the README inside `box`. False when it is not there. */
export function scrollToId(box: HTMLElement | null, id: string): boolean {
  const target = box?.querySelector(`.md [id="${CSS.escape(id)}"]`)
  if (!target) return false
  // (with guessed heights on the way it would end beside the target)
  target.closest('.md')?.classList.remove(IN_PARTS)
  target.scrollIntoView({ behavior: scrollBehavior(), block: 'start' })
  return true
}
