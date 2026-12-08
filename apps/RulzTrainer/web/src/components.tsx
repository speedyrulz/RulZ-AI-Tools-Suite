import { KeyboardEvent as ReactKeyboardEvent, MouseEvent, ReactNode, RefObject, useEffect, useRef, useState } from 'react'
import { PLACES, Place, placeHref } from './router'
import { navigate } from './nav'
import { ChipModel, PillModel, chipLabel, pillLabel } from './pill'
import * as I from './icons'

export const PLACE_ICON: Record<Place, typeof I.Dumbbell> = {
  train: I.Dumbbell, runs: I.ListChecks, compare: I.GitCompare, datasets: I.Database, gpus: I.Cpu
}

/** An in-app link: a real <a>, with History API navigation on a plain click. */
export function AppLink(props: { href: string; className?: string; current?: boolean; title?: string; label?: string; children: ReactNode }) {
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    navigate(props.href)
  }
  return (
    <a href={props.href} className={props.className} title={props.title} aria-label={props.label} aria-current={props.current ? 'page' : undefined} onClick={onClick}>
      {props.children}
    </a>
  )
}

export function Brand({ theme }: { theme: 'light' | 'dark' }) {
  return (
    <AppLink href={placeHref('train')} className="rz-brand">
      <img src={theme === 'light' ? '/app/mark-light.png' : '/app/mark.png'} alt="" />
      <span className="brand-label rz-brand__label">AI TRAINER</span>
      <span className="rz-sr">RulZ AI Trainer, home</span>
    </AppLink>
  )
}

export function Tabs({ place }: { place: Place | null }) {
  return (
    <nav className="rz-tabs" aria-label="Places">
      {PLACES.map((p) => {
        const Icon = PLACE_ICON[p.id]
        return (
          <AppLink key={p.id} href={placeHref(p.id)} className="rz-tab" current={p.id === place} title={p.label}>
            <Icon className="rz-icon" aria-hidden />
            <span className="rz-tab__label">{p.label}</span>
          </AppLink>
        )
      })}
    </nav>
  )
}

export function BottomBar({ place }: { place: Place | null }) {
  return (
    <nav className="rz-bottom" aria-label="Places">
      {PLACES.map((p) => {
        const Icon = PLACE_ICON[p.id]
        return (
          <AppLink key={p.id} href={placeHref(p.id)} current={p.id === place}>
            <Icon className="rz-icon rz-icon-lg" aria-hidden />
            <span>{p.label}</span>
          </AppLink>
        )
      })}
    </nav>
  )
}

export function Pill({ m, stale, loading }: { m: PillModel; stale: boolean; loading: boolean }) {
  const idle = m.dot === 'neutral' && !m.stepText && m.bar == null
  const cls = ['rz-pill', stale || loading ? 'rz-pill--stale' : '', idle ? 'rz-pill--idle' : '', !m.stepText ? 'rz-pill--nostep' : ''].filter(Boolean).join(' ')
  const showBadge = m.stateLabel !== 'Running' && m.stateLabel !== 'Idle'
  const label = loading ? 'Connecting' : m.name
  return (
    <AppLink href={placeHref('runs')} className={cls} title={stale ? `Reconnecting\n${m.tooltip}` : m.tooltip} label={pillLabel(m, stale, loading)}>
      <span className={`rz-dot rz-pill__dot rz-pill__dot--${m.dot}${m.dot === 'running' && !stale ? ' rz-dot--pulse' : ''}`} aria-hidden />
      <span className="rz-pill__name">{label}</span>
      {showBadge && !loading && <span className={`rz-badge rz-pill__state rz-pill__state--${m.dot}`}>{m.stateLabel}</span>}
      {m.stepText && <span className="rz-pill__step rz-tnum">{m.stepText}</span>}
      {m.bar != null && (
        <span
          className="rz-progress rz-pill__bar"
          role="progressbar"
          aria-label={m.setup ? 'Setup progress' : 'Progress'}
          aria-valuenow={typeof m.bar === 'number' ? Math.round(m.bar * 100) : undefined}
        >
          {m.bar === 'busy' ? (
            <span className="rz-progress__fill rz-progress__fill--busy" />
          ) : (
            <span className="rz-progress__fill" style={{ width: `${Math.round(m.bar * 100)}%` }} />
          )}
        </span>
      )}
      {m.etaText && <span className="rz-pill__eta rz-tnum">{m.etaText}</span>}
      {stale && !loading && <span className="rz-pill__reconnect">reconnecting</span>}
      {m.queuedText && <span className="rz-badge rz-pill__q">{m.queuedText}</span>}
    </AppLink>
  )
}

export function MachineChip({ c, rows, stale }: { c: ChipModel; rows: string; stale: boolean }) {
  return (
    <span
      className={`rz-chip rz-gpuchip rz-gpuchip--${c.level}${stale ? ' rz-gpuchip--stale' : ''}`}
      title={rows || 'Free disk space'}
      role="status"
      aria-label={chipLabel(c, stale)}
    >
      {c.cloud && <I.Cloud className="rz-icon" aria-hidden />}
      <span className="rz-gpuchip__text">
        {c.cloud && <span className="rz-faint rz-gpuchip__prefix">vast.ai · </span>}
        <b>{c.text.replace(' free', '')}</b>
        <span className="rz-gpuchip__free"> free</span>
      </span>
      {c.credit && <span className="rz-gpuchip__credit rz-faint">{c.credit}</span>}
    </span>
  )
}

export function SearchBox() {
  const ref = useRef<HTMLInputElement>(null)
  const [q, setQ] = useState('')
  const [focused, setFocused] = useState(false)
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        const el = ref.current
        if (!el || el.getClientRects().length === 0) return // hidden (phone): leave the key alone
        e.preventDefault()
        el.focus()
        el.select()
      }
    }
    document.addEventListener('keydown', on)
    return () => document.removeEventListener('keydown', on)
  }, [])
  return (
    <div className="rz-search">
      <I.Search className="rz-icon" aria-hidden />
      <input
        ref={ref}
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault()
            setQ('')
            ref.current?.blur()
          }
        }}
        placeholder="Search"
        aria-label="Search (Ctrl+K)"
        spellCheck={false}
        autoComplete="off"
      />
      <span className="rz-kbd" aria-hidden>Ctrl K</span>
      {focused && q.trim() !== '' && (
        <div className="rz-searchnote" role="status">Search comes in a later release</div>
      )}
    </div>
  )
}

export function SettingsMenu() {
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const btn = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    menu.current?.querySelector<HTMLElement>('[role="menuitem"]')?.focus()
    const out = (e: Event) => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', out)
    return () => document.removeEventListener('mousedown', out)
  }, [open])
  const onKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!open) return
    if (e.key === 'Escape') {
      e.preventDefault()
      e.stopPropagation()
      setOpen(false)
      btn.current?.focus()
      return
    }
    const items = Array.from(menu.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [])
    if (!items.length) return
    const i = items.indexOf(document.activeElement as HTMLElement)
    let next = -1
    if (e.key === 'ArrowDown') next = (i + 1) % items.length
    else if (e.key === 'ArrowUp') next = (i - 1 + items.length) % items.length
    else if (e.key === 'Home') next = 0
    else if (e.key === 'End') next = items.length - 1
    if (next >= 0) {
      e.preventDefault()
      items[next].focus()
    }
  }
  return (
    <div
      className="rz-menuwrap"
      ref={root}
      onKeyDown={onKeyDown}
      onBlur={(e) => {
        // focus left the gear and the menu: close
        if (open && !(e.relatedTarget instanceof Node && root.current?.contains(e.relatedTarget))) setOpen(false)
      }}
    >
      <button ref={btn} className="rz-iconbtn" aria-label="Settings" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        <I.Settings className="rz-icon" aria-hidden />
      </button>
      {open && (
        <div className="rz-menu rz-popmenu" role="menu" aria-label="Settings" ref={menu}>
          <a className="rz-menu__item" role="menuitem" href="/app/settings" tabIndex={-1} onClick={(e) => {
            if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
            e.preventDefault()
            setOpen(false)
            navigate('/app/settings')
          }}>
            <I.Settings className="rz-icon" aria-hidden />
            <span>Settings</span>
          </a>
          <a className="rz-menu__item" role="menuitem" href="/" tabIndex={-1}>
            <I.ExternalLink className="rz-icon" aria-hidden />
            <span>Back to the classic UI</span>
          </a>
        </div>
      )}
    </div>
  )
}

export function HelpPanel({ onClose, returnFocus }: { onClose: () => void; returnFocus: RefObject<HTMLElement | null> }) {
  const close = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    close.current?.focus()
    const target = returnFocus.current
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented) onClose()
    }
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('keydown', esc)
      target?.focus()
    }
  }, [onClose, returnFocus])
  return (
    <aside className="rz-panel" aria-label="Help">
      <div className="rz-panel__head">
        <h2 className="rz-panel__title">Help</h2>
        <button ref={close} className="rz-iconbtn" aria-label="Close help" onClick={onClose}>
          <I.X className="rz-icon" aria-hidden />
        </button>
      </div>
      <div className="rz-panel__body">
        <p>Help comes in a later release. Until then the classic UI has the setting hints and the wiki.</p>
        <p><a className="rz-link" href="/">Back to the classic UI</a></p>
      </div>
    </aside>
  )
}
