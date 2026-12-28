import { KeyboardEvent as ReactKeyboardEvent, MouseEvent, ReactNode, useEffect, useRef, useState } from 'react'
import { PLACES, Place, placeHref, tabHref } from './router'
import { navigate } from './nav'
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
      <span className="brand-label rz-brand__label" aria-hidden>AI TRAINER</span>
      <span className="rz-sr">RulZ AI Trainer, home</span>
    </AppLink>
  )
}

/** The five places. `queued` ("2 queued", from the pill's model) is the badge on Runs. */
export function Tabs({ place, queued }: { place: Place | null; queued?: string }) {
  const [count, ...rest] = (queued ?? '').split(' ')
  return (
    <nav className="rz-tabs" aria-label="Places">
      {PLACES.map((p) => {
        const Icon = PLACE_ICON[p.id]
        return (
          <AppLink key={p.id} href={tabHref(p.id, p.id === place)} className="rz-tab" current={p.id === place} title={p.label}>
            <Icon className="rz-icon" aria-hidden />
            <span className="rz-tab__label">{p.label}</span>
            {p.id === 'runs' && queued && (
              <span className="rz-badge rz-tab__q rz-tnum">
                {count}
                <span className="rz-tab__qword"> {rest.join(' ')}</span>
              </span>
            )}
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
          <AppLink key={p.id} href={tabHref(p.id, p.id === place)} current={p.id === place}>
            <Icon className="rz-icon rz-icon-lg" aria-hidden />
            <span>{p.label}</span>
          </AppLink>
        )
      })}
    </nav>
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
      <button ref={btn} className="rz-iconbtn" aria-label="Settings" title="Settings" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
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
          <a className="rz-menu__item" role="menuitem" href="/classic" tabIndex={-1}>
            <I.ExternalLink className="rz-icon" aria-hidden />
            <span>Open the classic UI</span>
          </a>
        </div>
      )}
    </div>
  )
}
