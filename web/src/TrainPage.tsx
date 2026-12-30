// /app/train: the page's title with the Guided / All settings switch, then one of two views beside the "Your run"
// ticket. Guided is one scrolling page: the path of its steps across the top, the step cards under it, the ticket
// staying in view on the right. All settings is the strip of the eight sections across the page, then the open
// section (its sub-groups as tabs, the open group's settings as tiles) with the ticket on the right. Where the page is
// too narrow for the ticket, and on a phone, the ticket is a bar above the bottom that opens as a sheet. The open
// section and groups are in the address.
import { useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import { useMedia, PHONE_QUERY } from './useMedia'
import type { DraftSnap } from './draftStore'
import { useConflicts, useDraft, useEstimates, useSchema, useSummary, useTrainOptions, type SummaryState } from './trainData'
import { RunAsCard } from './TrainRunAs'
import { Ctx, type TrainCtx } from './trainCtx'
import { CardBody } from './TrainBlocks'
import { gate, PhoneSummary, SummaryPanel, useActions } from './TrainSummary'
import { NoteBar } from './TrainConfigMenu'
import { GuidedView } from './GuidedView'
import { GuidedPath, goToStep, type StartState } from './GuidedPath'
import { SECTION_LOOK } from './trainParts'
import { shownIssues } from './blockers'
import { performJump } from './settingJump'
import { openSearch } from './Search'
import { scaleOf } from './zoom'
import { effectiveView, hasGuide, readView, writeView, type TrainView } from './guideModel'
import {
  changedKeys, groupSummary, groupYoursCount, holdText, parseTrainRoute, sectionCounts, shownItems, trainHref,
  type Group, type SectionModel
} from './trainModel'

const NAV_EVENT = 'rulz:navigate'
/** Below this the ticket is the bar and sheet: any window that has the narrow rail (styles.css), so the ticket only ever
 *  stands beside a page of 984 px or more. train.css has the same width. */
const COMPACT_QUERY = '(max-width: 1239.98px)'

/** The address with its query: the open cards live in it (nav.ts's usePath sees the path only). */
function useLocation(): { path: string; search: string } {
  const [loc, setLoc] = useState(() => ({ path: location.pathname, search: location.search }))
  useEffect(() => {
    const on = () => setLoc((o) => (o.path === location.pathname && o.search === location.search ? o : { path: location.pathname, search: location.search }))
    window.addEventListener('popstate', on)
    window.addEventListener(NAV_EVENT, on)
    return () => {
      window.removeEventListener('popstate', on)
      window.removeEventListener(NAV_EVENT, on)
    }
  }, [])
  return loc
}

/** A card opened or closed: the address changes without a new history entry. */
export function replaceAddress(href: string): void {
  if (location.pathname + location.search !== href) history.replaceState(null, '', href)
  window.dispatchEvent(new Event(NAV_EVENT))
}

/** A change of section is a history entry, so Back returns to the section before. */
export function pickSection(id: SectionModel['id'] | null): void {
  navigate(trainHref(id))
}

/**
 * What a screen reader hears, from one polite live region: "Saving", then "Saved" or "Not saved: why"; and "Ready" or
 * "N issues" when the summary's issue count changes.
 */
function useAnnounce(snap: DraftSnap, sum: SummaryState): string {
  const [say, setSay] = useState('')
  const wasBusy = useRef(false)
  // (counted as the ticket lists them: the wordings of one cause are one issue)
  const issues = sum.summary && !sum.wait ? shownIssues(sum.summary.issues).length : null
  const lastIssues = useRef<number | null>(null)
  useEffect(() => {
    if (snap.busy) {
      wasBusy.current = true
      setSay('Saving')
      return
    }
    if (!wasBusy.current) return
    wasBusy.current = false
    const bad = Object.values(snap.marks).flat().find((m) => m.kind === 'failed')
    setSay(bad ? bad.text : 'Saved')
  }, [snap.busy, snap.marks])
  useEffect(() => {
    if (issues == null) return
    if (lastIssues.current != null && lastIssues.current !== issues) setSay(issues === 0 ? 'Ready' : `${issues} ${issues === 1 ? 'issue' : 'issues'}`)
    lastIssues.current = issues
  }, [issues])
  return say
}

/** The view whose button was just pressed. Each view draws the switch in a place of its own, so the pressed button is gone
 *  with the old view: the new switch then takes the focus on its twin. */
let pressedView: TrainView | null = null

/** Guided or All settings: one draft, two ways to edit it. The choice is the browser's (`rulz.train.view`). */
function ViewSwitch({ view, onPick }: { view: TrainView; onPick: (v: TrainView) => void }) {
  const opts: { id: TrainView; label: string; Icon: typeof I.Sparkles }[] = [
    { id: 'guided', label: 'Guided', Icon: I.Sparkles },
    { id: 'all', label: 'All settings', Icon: I.SlidersHorizontal }
  ]
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (pressedView !== view) return
    pressedView = null
    if (!document.activeElement || document.activeElement === document.body) box.current?.querySelector<HTMLElement>(`[data-view="${view}"]`)?.focus({ preventScroll: true })
  }, [view])
  return (
    <div className="tp-view" ref={box}>
      <div className="gv-seg" role="group" aria-label="View">
        {opts.map(({ id, label, Icon }) => (
          <button key={id} type="button" className="gv-seg__b" aria-pressed={view === id} data-view={id} onClick={() => { pressedView = id === view ? null : id; onPick(id) }}>
            <Icon className="rz-icon" aria-hidden />{label}
          </button>
        ))}
      </div>
    </div>
  )
}

/** How many settings of a section the draft shows now. */
function shownCount(section: SectionModel, ctx: Pick<TrainCtx, 'draft' | 'layout'>): number {
  return section.groups.reduce((n, g) => n + shownItems(g, ctx.draft, ctx.layout).length, 0)
}

/**
 * The sections as a strip of tiles across the page (a list on a phone): the section's icon in its tint, its name, how
 * many settings it shows, and its marks ("2 yours", issues). Links, so the address holds the open section. A low
 * window shows the short name instead (the one the Guided path uses); CSS shows one of the two, never both.
 */
function Strip({ sections, current, counts, sizes, onPick }: { sections: SectionModel[]; current: string | null; counts: Record<string, { changed: number; issues: number }>; sizes: Record<string, number>; onPick: (id: SectionModel['id']) => void }) {
  return (
    <nav className="tp-outline" aria-label="Sections">
      {sections.map((s) => {
        const c = counts[s.id]
        const look = SECTION_LOOK[s.id]
        const Icon = I[look.icon] as typeof I.Layers
        const n = sizes[s.id] ?? 0
        return (
          <a key={s.id} href={trainHref(s.id)} data-id={s.id} className="tp-sec" aria-current={s.id === current ? 'true' : undefined} onClick={(e) => { if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return; e.preventDefault(); onPick(s.id) }}>
            <span className={`rz-tint rz-tint--${look.tint} tp-sec__i`}><Icon className="rz-icon" aria-hidden /></span>
            <span className="tp-sec__t">{s.name}</span>
            <span className="tp-sec__short">{look.short}</span>
            <span className="tp-sec__c">{n} {n === 1 ? 'setting' : 'settings'}</span>
            {(c?.issues || c?.changed) ? (
              <span className="tp-sec__marks">
                {c?.issues ? <span className="tp-mark tp-mark--warn"><I.Warn className="rz-icon" aria-hidden />{c.issues}<span className="rz-sr"> {c.issues === 1 ? 'issue' : 'issues'}</span></span> : null}
                {c?.changed ? <span className="tp-mark tp-mark--changed">{c.changed} yours</span> : null}
              </span>
            ) : null}
            <I.ChevronRight className="rz-icon tp-sec__go" aria-hidden />
          </a>
        )
      })}
    </nav>
  )
}

const panelId = (gid: string): string => `tc-${gid}`

/**
 * A sub-group's tab: a button that shows or folds the group's panel under the row (`aria-expanded`; not a tablist,
 * because several panels can be open at once: "Open all", and a jump to a setting adds its group).
 */
function Tab({ group, open, onToggle, ctx }: { group: Group; open: boolean; onToggle: () => void; ctx: TrainCtx }) {
  const items = shownItems(group, ctx.draft, ctx.layout)
  if (!items.length) return null
  const yours = groupYoursCount(group, ctx.changed)
  // a setting of this group holds text that was never sent: its tab says so, open or closed
  const fix = group.items.some((it) => it.controls.some((k) => k in ctx.unsent))
  return (
    <button type="button" className="tc__btn" data-group={group.id} aria-expanded={open} aria-controls={open ? panelId(group.id) : undefined} title={open ? undefined : groupSummary(group, ctx.draft, ctx.layout, ctx.schema) || undefined} onClick={onToggle}>
      <span className="tc__t">{group.name}</span>
      <span className="tc__n">{items.length}<span className="rz-sr"> {items.length === 1 ? 'setting' : 'settings'}</span></span>
      {yours > 0 && <span className="tc__yours">{yours} yours</span>}
      {fix && <span className="tp-mark tp-mark--warn tc__fix"><I.Warn className="rz-icon" aria-hidden />Needs fixing</span>}
    </button>
  )
}

/** The open group's settings. `titled`: more than one panel is open (or the section has no tabs), so each says its name. */
function Panel({ group, titled, ctx }: { group: Group; titled: boolean; ctx: TrainCtx }) {
  const items = shownItems(group, ctx.draft, ctx.layout)
  if (!items.length) return null
  return (
    <section className="tc" data-open="true" id={panelId(group.id)} aria-label={group.name}>
      {titled && <h3 className="tc__h">{group.name}</h3>}
      <div className="tc__body">
        <CardBody group={group} items={items} />
      </div>
    </section>
  )
}

export function TrainPage() {
  const snap = useDraft()
  const { layout, schema, error: schemaError } = useSchema()
  const options = useTrainOptions()
  const sum = useSummary(snap.draft, snap.busy)
  const estimates = useEstimates(snap.draft)
  const conflicts = useConflicts(snap.draft, sum)
  const actions = useActions(snap.draft?.rev)
  const phone = useMedia(PHONE_QUERY)
  const compact = useMedia(COMPACT_QUERY)
  const loc = useLocation()
  const [sheet, setSheet] = useState(false)
  const [chosen, setChosen] = useState<TrainView | null>(() => readView())
  const cols = useRef<HTMLDivElement>(null)
  const main = useRef<HTMLDivElement>(null)
  const title = useRef<HTMLHeadingElement>(null)
  const route = parseTrainRoute(loc.path, loc.search)
  const sectionId = route.section ?? (phone ? null : 'goal')
  const say = useAnnounce(snap, sum)

  // an opened section starts at the top: on a phone the columns' box scrolls, else the middle column. Not when a jump has
  // just landed on a setting of the section (it is already scrolled to and focused; this effect runs after that). On a
  // phone the page's head is inside that box, above the section: the section itself goes to the top, not the head
  useEffect(() => {
    const found = document.querySelector<HTMLElement>('.tf--found')
    const c = cols.current
    if (found) found.scrollIntoView?.({ block: 'center' })
    else if (phone && sectionId && c && main.current) {
      const down = (main.current.getBoundingClientRect().top - c.getBoundingClientRect().top) / scaleOf(c) + c.scrollTop
      c.scrollTo?.(0, Math.max(0, Math.round(down)))
    } else (phone ? c : main.current)?.scrollTo?.(0, 0)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sectionId])
  // a phone: an opened section moves the focus to its title, going back to that section's row in the list
  const before = useRef<{ section: string | null; phone: boolean } | null>(null)
  useEffect(() => {
    const b = before.current
    before.current = { section: sectionId, phone }
    if (!b || !phone || !b.phone || b.section === sectionId) return
    if (document.querySelector('.tf--found')) return // a jump put the focus on a setting of this section: it stays there
    if (sectionId) title.current?.focus()
    else if (b.section) document.querySelector<HTMLElement>(`.tp-sec[data-id="${b.section}"]`)?.focus()
  }, [sectionId, phone])
  useEffect(() => {
    if (!compact) setSheet(false)
  }, [compact])

  const draft = snap.draft
  const changed = useMemo(() => changedKeys(sum.summary?.changes), [sum.summary])
  const counts = useMemo(() => {
    const skipped = Object.entries(snap.marks).filter(([, m]) => m.some((x) => x.kind === 'skipped')).map(([k]) => k)
    return sectionCounts(draft, sum.summary?.changes, layout, [...skipped, ...Object.keys(snap.unsent)])
  }, [draft, sum.summary, layout, snap.marks, snap.unsent])
  const ctx: TrainCtx | null = useMemo(
    () => (draft && layout ? { schema, layout, draft, shown: snap.shown, marks: snap.marks, options, changed, unsent: snap.unsent, epochs: snap.epochs, resetting: snap.resetting, estimates, conflicts, counts } : null),
    [draft, layout, schema, snap.shown, snap.marks, options, changed, snap.unsent, snap.epochs, snap.resetting, estimates, conflicts, counts]
  )
  // The ticket stays in view beside the Guided page and never reaches under the window's foot: CSS reads the height of
  // the page's box (--tp-h) and how far under its top the two columns start now (--tp-off: the head and the path, until
  // they scroll away), so Start is on screen however high the window is and wherever the page is scrolled.
  const ready = !!ctx
  const viewNow = draft ? effectiveView(chosen, hasGuide(draft, schema), !!draft.guide?.set_up) : null
  useEffect(() => {
    const el = cols.current
    if (!el) return
    const set = () => {
      const two = el.querySelector('.tp-two')
      el.style.setProperty('--tp-h', `${el.clientHeight}px`)
      // (the rectangles are in screen pixels, the style in the page's own: they differ under a page size, zoom.ts)
      el.style.setProperty('--tp-off', `${two ? Math.max(0, Math.round((two.getBoundingClientRect().top - el.getBoundingClientRect().top) / scaleOf(el))) : 0}px`)
    }
    let frame = 0
    const later = () => {
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; set() })
    }
    set()
    el.addEventListener('scroll', later, { passive: true })
    const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(later) : null
    ro?.observe(el)
    if (el.firstElementChild) ro?.observe(el.firstElementChild)
    return () => {
      if (frame) cancelAnimationFrame(frame)
      el.removeEventListener('scroll', later)
      ro?.disconnect()
    }
  }, [ready, viewNow])

  if (!ctx || !draft || !layout) {
    const failed = snap.unavailable || snap.error || schemaError
    return (
      <div className="rz-page">
        <h1 className="rz-h1"><I.Pc className="rz-icon rz-icon-lg" aria-hidden />Train</h1>
        {snap.unavailable ? (
          <p className="rz-lede">This server cannot keep the settings of this page. Use the classic UI to set up a run.</p>
        ) : failed ? (
          <p className="rz-lede" role="alert">The settings could not be read: {snap.error ?? schemaError}</p>
        ) : (
          <p className="rz-lede">Loading the settings.</p>
        )}
        <p><a className="rz-btn rz-btn--secondary" href="/classic">Open the classic UI</a></p>
      </div>
    )
  }

  const guideOn = hasGuide(draft, schema)
  const view = effectiveView(chosen, guideOn, !!draft.guide?.set_up)
  const pickView = (v: TrainView) => {
    setChosen(v)
    writeView(v)
  }
  const section = layout.sections.find((s) => s.id === sectionId) ?? null
  const groupIds = section ? section.groups.filter((g) => shownItems(g, draft, layout).length > 0).map((g) => g.id) : []
  const openIds = route.open ?? groupIds.slice(0, 1)
  // a tab shows its group alone (one at a time, unless "Open all" or a jump opened more); the open one folds
  const toggle = (gid: string) => {
    const next = openIds.includes(gid) ? openIds.filter((x) => x !== gid) : [gid]
    replaceAddress(trainHref(sectionId, next))
  }
  const sizes = Object.fromEntries(layout.sections.map((x) => [x.id, shownCount(x, { draft, layout })]))
  const allOpen = groupIds.length > 0 && groupIds.every((g) => openIds.includes(g))
  const pick = (id: SectionModel['id']) => pickSection(id)
  const guided = view === 'guided' && !!schema?.guide
  // a row of the ticket goes to its part: the step's card in Guided, the section in All settings (and for a part Guided has no step for)
  // (`key`: a setting to show there. Guided draws only a part's first settings: one its card does not hold opens in All settings.)
  const onPart = (id: SectionModel['id'], key?: string) => {
    const card = guided ? document.querySelector(`.gv-card[data-step="${id}"]`) : null
    const drawn = !key || (card != null && Array.from(card.querySelectorAll('.tf[data-key]')).some((e) => e.getAttribute('data-key') === key))
    if (card && drawn) return goToStep(id)
    if (key) {
      // All settings for now, at the setting; the remembered view is not changed (Guided opens again next time)
      setChosen('all')
      return void performJump(layout, schema, draft, key, { keepView: true })
    }
    if (view !== 'all') pickView('all')
    pickSection(id)
  }
  const hold = holdText(snap.unsent)
  const g = gate(sum.summary, sum.unsupported, draft.issues, hold ?? sum.wait ?? null)
  const start: StartState = g.startCan ? 'ready' : !hold && !sum.unsupported && (!sum.summary || sum.wait != null) ? 'checking' : 'blocked'
  // the path's Start flag: to the Start button (the ticket itself while Start is off; the sheet where the ticket is a bar)
  const onStart = () => {
    if (compact) return setSheet(true)
    const btn = document.querySelector<HTMLButtonElement>('.tp-sum .sp-start')
    ;(btn && !btn.disabled ? btn : document.querySelector<HTMLElement>('.tp-sum'))?.focus()
  }
  const head = (
    <header className="tp-head">
      <div className="tp-head__t">
        <h1 className="tp-h1">Train a LoRA</h1>
        <p className="tp-head__sub">{guided
          ? 'Answer a few questions and the app picks good values. Everything stays yours to change.'
          : 'Every setting, by section. A value you set is never changed unless you ask.'}</p>
      </div>
      {!guided && (
        <button type="button" className="tp-find" aria-haspopup="dialog" onClick={openSearch}>
          <I.Search className="rz-icon" aria-hidden />
          <span className="tp-find__t">Find a setting<span className="tp-find__eg">, for example learning rate</span></span>
          <span className="rz-kbd" aria-hidden>Ctrl K</span>
        </button>
      )}
      {guideOn && <ViewSwitch view={view} onPick={pickView} />}
    </header>
  )
  const ticket = !compact && (
    <aside className="tp-sum" aria-label="Summary" tabIndex={-1}>
      <h2 className="tp-sum__h">Your run</h2>
      <SummaryPanel st={sum} a={actions} onPart={onPart} />
    </aside>
  )

  const look = section ? SECTION_LOOK[section.id] : null
  const SecIcon = look ? (I[look.icon] as typeof I.Layers) : null
  const shownOpen = section ? section.groups.filter((g) => openIds.includes(g.id) && groupIds.includes(g.id)) : []
  const mainView = (
    <div className="tp-main" ref={main}>
      <div className="tp-main__in">
        {phone && (
          <button type="button" className="rz-btn rz-btn--ghost tp-back" onClick={() => pickSection(null)}>
            <I.ChevronLeft className="rz-icon" aria-hidden />All sections
          </button>
        )}
        {section && look && SecIcon ? (
          <>
            <div className="tp-main__head">
              <span className={`rz-tint rz-tint--${look.tint} tp-title__i`}><SecIcon className="rz-icon" aria-hidden /></span>
              <div className="tp-title__box">
                <h2 className="tp-title" ref={title} tabIndex={-1}>{section.name}</h2>
                <p className="tp-title__sub">{look.about}</p>
              </div>
              {groupIds.length > 1 && (
                <button type="button" className="rz-btn rz-btn--secondary tp-openall" onClick={() => replaceAddress(trainHref(sectionId, allOpen ? [] : groupIds))}>
                  {allOpen ? 'Close all' : 'Open all'}
                </button>
              )}
            </div>
            {groupIds.length === 0 && <p className="rz-muted">Nothing to set here for the model you picked.</p>}
            {groupIds.length > 1 && (
              <div className="tc-tabs" role="group" aria-label={`Groups in ${section.name}`}>
                {section.groups.map((g) => <Tab key={g.id} group={g} open={openIds.includes(g.id)} onToggle={() => toggle(g.id)} ctx={ctx} />)}
              </div>
            )}
            <div className="tc-list">
              {(groupIds.length > 1 ? shownOpen : section.groups).map((g) => <Panel key={g.id} group={g} titled={groupIds.length === 1 || shownOpen.length > 1} ctx={ctx} />)}
              {groupIds.length > 1 && shownOpen.length === 0 && <p className="rz-muted tc-none">Pick a group above to see its settings.</p>}
              {section.id === 'experiment' && <RunAsCard />}
            </div>
          </>
        ) : (
          <p className="rz-muted">Pick a section.</p>
        )}
      </div>
    </div>
  )

  return (
    <Ctx.Provider value={ctx}>
      <div className={`tp${phone ? ' tp--phone' : ''}`} data-busy={snap.busy || undefined}>
        <div className="rz-sr tp-live" role="status" aria-live="polite" aria-atomic="true">{say}</div>
        <NoteBar />
        {/* a phone scrolls the title, the switch and the search away with the settings (they took a third of its screen) */}
        {!guided && !phone && head}
        <div className={`tp-cols${view === 'guided' ? ' tp-cols--guided' : ' tp-cols--all'}`} ref={cols}>
          {guided ? (
            <div className="tp-page">
              {head}
              <GuidedPath cat={schema.guide!} scroller={cols} start={start} onStart={onStart} />
              <div className="tp-two">
                <div className="tp-main" ref={main}>
                  <div className="tp-main__in">
                    <GuidedView cat={schema.guide!} remember={() => pickView('guided')} />
                  </div>
                </div>
                {ticket}
              </div>
            </div>
          ) : (
            <>
              {phone && head}
              {view === 'all' && (!phone || !sectionId) && <Strip sections={layout.sections} current={sectionId} counts={counts} sizes={sizes} onPick={pick} />}
              {view === 'all' && (!phone || sectionId) && mainView}
              {ticket}
            </>
          )}
        </div>
        {compact && <PhoneSummary st={sum} a={actions} open={sheet} onOpen={() => setSheet(true)} onClose={() => setSheet(false)} onPart={onPart} />}
      </div>
    </Ctx.Provider>
  )
}
