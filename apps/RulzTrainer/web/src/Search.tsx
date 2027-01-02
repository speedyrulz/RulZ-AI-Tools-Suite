// The Ctrl+K search: one list in four groups (Settings, Runs, Places and pages, Help topics). Arrow keys, Enter and Escape;
// the mouse too. A full-screen sheet on a phone, with a search button in the top bar. It only navigates (searchModel).
import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import * as I from './icons'
import { getJson } from './api'
import { navigate } from './nav'
import { runHref } from './route'
import { fetchIndex, openSetting, openTopic, type IndexTopic } from './helpStore'
import { draftStore } from './trainData'
import { useJump, useTrainData } from './helpData'
import { buildEntries, search, type SearchAction, type SearchEntry } from './searchModel'
import { useModal } from './ui'
import type { RunsList, RunRow } from './runTypes'

// ---------------------------------------------------------------- open or closed

let isOpen = false
let searchOpener: HTMLElement | null = null
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())
export const openSearch = (): void => {
  if (!isOpen) {
    const a = typeof document === 'undefined' ? null : document.activeElement
    searchOpener = a && a !== document.body ? (a as HTMLElement) : null
  }
  // text typed into a Train box is sent before the focus leaves it
  void draftStore.flush()
  isOpen = true
  emit()
}
export const closeSearch = (): void => { isOpen = false; emit() }
export function useSearchOpen(): boolean {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    () => isOpen
  )
}

/** Ctrl+K (or Cmd+K) opens the search from anywhere. */
export function useSearchKey(): void {
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') {
        // another dialog is open: leave the key to it
        if (document.querySelector('[aria-modal="true"]')) return
        e.preventDefault()
        openSearch()
      }
    }
    document.addEventListener('keydown', on)
    return () => document.removeEventListener('keydown', on)
  }, [])
}

/** The rail's search box: a field that opens the search (desktop), and a button for a phone's top bar. */
export function SearchLauncher() {
  return (
    <>
      <div className="rz-search">
        <I.Search className="rz-icon" aria-hidden />
        <input
          readOnly
          value=""
          placeholder="Search"
          aria-label="Search (Ctrl+K)"
          aria-haspopup="dialog"
          onClick={openSearch}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              openSearch()
            }
          }}
        />
        <span className="rz-kbd" aria-hidden>Ctrl K</span>
      </div>
    </>
  )
}

/** The phone's search button (the box is hidden there). */
export function SearchPhoneButton() {
  return (
    <button type="button" className="rz-iconbtn rz-phone-only" aria-label="Search" title="Search" aria-haspopup="dialog" onClick={openSearch}>
      <I.Search className="rz-icon" aria-hidden />
    </button>
  )
}

// ---------------------------------------------------------------- the data

interface Loaded {
  runs: RunRow[]
  topics: IndexTopic[]
  /** The lists that could not be read: a search that finds nothing says so. */
  failed: string[]
}

function useSources(): Loaded {
  const [d, setD] = useState<Loaded>({ runs: [], topics: [], failed: [] })
  const fail = (what: string) => setD((o) => ({ ...o, failed: [...o.failed, what] }))
  useEffect(() => {
    let dead = false
    getJson<RunsList>('/api/v1/runs').then(
      (r) => { if (!dead) setD((o) => ({ ...o, runs: r.runs ?? [] })) },
      () => { if (!dead) fail('the runs') }
    )
    fetchIndex().then(
      (t) => { if (!dead) setD((o) => ({ ...o, topics: t })) },
      () => { if (!dead) fail('the help topics') }
    )
    return () => { dead = true }
  }, [])
  return d
}

// ---------------------------------------------------------------- the palette

function Palette() {
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const uid = useId()
  const [q, setQ] = useState('')
  const [at, setAt] = useState(0)
  const data = useTrainData()
  const { go } = useJump(data)
  const src = useSources()
  const entries = useMemo(
    () => buildEntries({ schema: data.schema, layout: data.layout, draft: data.draft, runs: src.runs, topics: src.topics }),
    [data.schema, data.layout, data.draft, src.runs, src.topics]
  )
  const groups = useMemo(() => search(entries, q), [entries, q])
  const flat = useMemo(() => groups.flatMap((g) => g.entries), [groups])
  const failed = src.failed.length && !data.schema ? ['the settings', ...src.failed] : src.failed
  useModal(box, closeSearch)
  useEffect(() => setAt(0), [q])
  useEffect(() => {
    list.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.scrollIntoView?.({ block: 'nearest' })
  }, [at, flat])

  // Search opened from nowhere gives the focus back to nothing: the keyboard then goes on from the page it led to, unless
  // the page has put the focus somewhere itself (a setting it jumped to)
  const keepPlace = () => {
    window.setTimeout(() => {
      if (!document.activeElement || document.activeElement === document.body) document.getElementById('rz-main')?.focus({ preventScroll: true })
    }, 0)
  }
  const run = (a: SearchAction) => {
    closeSearch()
    switch (a.kind) {
      case 'nav':
        navigate(a.href)
        keepPlace()
        return
      case 'run':
        navigate(runHref(a.id))
        return
      case 'topic':
        openTopic(a.id, searchOpener)
        return
      case 'classic':
        location.assign('/classic')
        return
      case 'setting':
        // a setting with no control here (or no Train data) opens its text
        void go(a.key).then((ok) => { if (ok) keepPlace(); else openSetting(a.key, searchOpener) })
    }
  }
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      if (flat.length) setAt((at + 1) % flat.length)
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      if (flat.length) setAt((at - 1 + flat.length) % flat.length)
    } else if (e.key === 'Enter') {
      e.preventDefault()
      const hit = flat[at]
      if (hit) run(hit.action)
    }
  }
  const active = flat[at]
  const optId = (e: SearchEntry) => `${uid}-${e.id}`
  return (
    <div className="rz-overlay sr-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) closeSearch() }}>
      <div className="rz-dialog sr" role="dialog" aria-modal="true" aria-label="Search" ref={box}>
        <div className="sr__bar">
          <I.Search className="rz-icon" aria-hidden />
          <input
            ref={input}
            className="sr__input"
            data-autofocus
            role="combobox"
            aria-expanded={flat.length > 0}
            aria-controls={`${uid}-list`}
            aria-activedescendant={active ? optId(active) : undefined}
            aria-label="Search settings, runs, pages and help"
            placeholder="Search settings, runs, pages and help"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={onKey}
            spellCheck={false}
            autoComplete="off"
          />
          <button type="button" className="rz-iconbtn" aria-label="Close search" title="Close search" onClick={closeSearch}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="sr__list" id={`${uid}-list`} role="listbox" aria-label="Results" ref={list} hidden={flat.length === 0}>
          {groups.map((g) => (
            <div key={g.group} role="group" aria-label={g.group} className="sr__group">
              <div className="sr__gh" aria-hidden>{g.group}</div>
              {g.entries.map((e) => {
                const selected = e === active
                return (
                  <div
                    key={e.id}
                    id={optId(e)}
                    role="option"
                    aria-selected={selected}
                    className={`sr__opt${selected ? ' sr__opt--on' : ''}`}
                    onMouseMove={() => { const i = flat.indexOf(e); if (i !== at) setAt(i) }}
                    onClick={() => run(e.action)}
                  >
                    <span className="sr__t">{e.title}</span>
                    {e.sub && <span className="sr__s">{e.sub}</span>}
                    {e.note && <span className="sr__n"><I.Info className="rz-icon" aria-hidden />{e.note}</span>}
                  </div>
                )
              })}
            </div>
          ))}
        </div>
        {flat.length === 0 && <p className="sr__none" role="status">{!q.trim() ? 'Type to search.' : failed.length ? `Nothing found, but ${failed.join(', ').replace(/, ([^,]*)$/, ' and $1')} could not be read. Close the search and open it again to try once more.` : 'Nothing matches that.'}</p>}
        <p className="sr__foot rz-faint">Search only takes you there: it never starts or changes anything.</p>
      </div>
    </div>
  )
}

export function SearchPalette() {
  return useSearchOpen() ? <Palette /> : null
}
