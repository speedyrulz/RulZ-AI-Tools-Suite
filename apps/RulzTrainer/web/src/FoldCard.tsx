// A run page card that can be folded away: the chevron beside its title hides everything under the head. Which cards
// are folded is kept per browser (`rulz.folded`) by the card's kind, not by the run: fold "Loss" once and it is folded
// on every run's Charts, until it is opened again.
import { useId, useSyncExternalStore, type ReactNode } from 'react'
import * as I from './icons'

export const FOLD_KEY = 'rulz.folded'

interface Store { getItem(k: string): string | null; setItem(k: string, v: string): void }
const storage = (): Store | null => (typeof localStorage === 'undefined' ? null : localStorage)

/** The folded cards' ids from the stored text (anything else reads as none). */
export function parseFolded(raw: string | null | undefined): string[] {
  if (!raw) return []
  try {
    const v: unknown = JSON.parse(raw)
    return Array.isArray(v) ? [...new Set(v.filter((x): x is string => typeof x === 'string' && x.length > 0 && x.length <= 120))].slice(0, 400) : []
  } catch {
    return []
  }
}

let folded: Set<string> | null = null
const listeners = new Set<() => void>()

function current(): Set<string> {
  if (folded) return folded
  let raw: string | null = null
  try {
    raw = storage()?.getItem(FOLD_KEY) ?? null
  } catch {
    /* blocked storage: nothing is folded */
  }
  folded = new Set(parseFolded(raw))
  return folded
}

export function isFolded(id: string): boolean {
  return current().has(id)
}

export function setFolded(id: string, on: boolean): void {
  const next = new Set(current())
  if (on) next.add(id)
  else next.delete(id)
  folded = next
  try {
    storage()?.setItem(FOLD_KEY, JSON.stringify([...next]))
  } catch {
    /* blocked storage: the fold still holds for this page */
  }
  for (const l of listeners) l()
}

/** For the tests: read the stored list again. */
export function forgetFolds(): void {
  folded = null
  for (const l of listeners) l()
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => { listeners.delete(l) }
}

/** [the card is open, fold or open it]. */
export function useFold(id: string): [boolean, (open: boolean) => void] {
  const closed = useSyncExternalStore(subscribe, () => isFolded(id), () => false)
  return [!closed, (open: boolean) => setFolded(id, !open)]
}

/** Lower-case words joined by dashes: a card's title as a part of its fold id. */
export function foldSlug(title: string): string {
  return title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'card'
}

export function FoldCard(props: {
  /** The fold's id: the page and the card's kind ("charts:loss"), the same on every run. */
  fold: string
  title: string
  /** The card's accessible name when it is not the title. */
  label?: string
  className?: string
  as?: 'section' | 'aside'
  id?: string
  /** What follows the title in the head (a note, buttons); hidden while the card is folded. */
  head?: ReactNode
  children?: ReactNode
}) {
  const [open, setOpen] = useFold(props.fold)
  const body = useId()
  const Tag = props.as ?? 'section'
  return (
    <Tag className={`rp-card${props.className ? ` ${props.className}` : ''}`} aria-label={props.label ?? props.title} id={props.id} data-folded={open ? undefined : ''}>
      <div className="rp-card__h">
        <button type="button" className="rz-iconbtn rz-iconbtn--sm rp-fold" aria-expanded={open} aria-controls={open ? body : undefined}
          aria-label={`${open ? 'Fold' : 'Show'} ${props.title}`} title={open ? 'Fold this card away' : 'Show this card'} onClick={() => setOpen(!open)}>
          {open ? <I.ChevronDown className="rz-icon" aria-hidden /> : <I.ChevronRight className="rz-icon" aria-hidden />}
        </button>
        <h2>{props.title}</h2>
        {open && props.head}
      </div>
      {open && <div className="rp-fold__body" id={body}>{props.children}</div>}
    </Tag>
  )
}
