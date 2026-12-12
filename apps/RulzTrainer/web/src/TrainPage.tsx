// /app/train: the outline of the eight sections on the left, the open section in the middle (its sub-groups as
// cards), the summary on the right. On a phone: the sections as a list, one section per screen, the summary as a bar
// above the bottom bar that opens as a sheet. The open section and cards are in the address.
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import { useMedia, PHONE_QUERY } from './useMedia'
import type { DraftSnap } from './draftStore'
import { useDraft, useEstimates, useSchema, useSummary, useTrainOptions, type SummaryState } from './trainData'
import { RunAsCard } from './TrainRunAs'
import { Ctx, type TrainCtx } from './trainCtx'
import { ItemView } from './TrainControls'
import { PhoneSummary, SummaryPanel, useActions } from './TrainSummary'
import { NoteBar } from './TrainConfigMenu'
import { GuidedView } from './GuidedView'
import { HelpersAfter } from './TrainHelpers'
import { effectiveView, hasGuide, readView, writeView, type TrainView } from './guideModel'
import {
  changedKeys, groupSummary, groupYoursCount, parseTrainRoute, sectionCounts, shownItems, trainHref,
  type Group, type SectionModel
} from './trainModel'

const NAV_EVENT = 'rulz:navigate'
/** Below this the summary is the bar and sheet (the settings column keeps at least 420 px beside the outline). */
const COMPACT_QUERY = '(max-width: 999.98px)'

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
  const issues = sum.summary && !sum.wait ? sum.summary.issues.length : null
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

/** Guided or All settings: one draft, two ways to edit it. The choice is the browser's (`rulz.train.view`). */
function ViewSwitch({ view, onPick }: { view: TrainView; onPick: (v: TrainView) => void }) {
  const opts: { id: TrainView; label: string; Icon: typeof I.Sparkles }[] = [
    { id: 'guided', label: 'Guided', Icon: I.Sparkles },
    { id: 'all', label: 'All settings', Icon: I.SlidersHorizontal }
  ]
  return (
    <div className="tp-view">
      <div className="gv-seg" role="group" aria-label="View">
        {opts.map(({ id, label, Icon }) => (
          <button key={id} type="button" className="gv-seg__b" aria-pressed={view === id} data-view={id} onClick={() => onPick(id)}>
            <Icon className="rz-icon" aria-hidden />{label}
          </button>
        ))}
      </div>
    </div>
  )
}

function Outline({ sections, current, counts, onPick }: { sections: SectionModel[]; current: string | null; counts: Record<string, { changed: number; issues: number }>; onPick: (id: SectionModel['id']) => void }) {
  return (
    <nav className="tp-outline" aria-label="Sections">
      <h2 className="tp-outline__h">Settings</h2>
      {sections.map((s) => {
        const c = counts[s.id]
        return (
          <a key={s.id} href={trainHref(s.id)} data-id={s.id} className="tp-sec" aria-current={s.id === current ? 'true' : undefined} onClick={(e) => { if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return; e.preventDefault(); onPick(s.id) }}>
            <span className="tp-sec__n">{s.order}</span>
            <span className="tp-sec__t">{s.name}</span>
            {c?.issues ? <span className="tp-mark tp-mark--warn"><I.Warn className="rz-icon" aria-hidden />{c.issues}<span className="rz-sr"> {c.issues === 1 ? 'issue' : 'issues'}</span></span> : null}
            {!c?.issues && c?.changed ? <span className="tp-mark tp-mark--changed">{c.changed}<span className="rz-sr"> changed by you</span></span> : null}
            <I.ChevronRight className="rz-icon tp-sec__go" aria-hidden />
          </a>
        )
      })}
    </nav>
  )
}

function Card({ group, open, onToggle, ctx }: { group: Group; open: boolean; onToggle: () => void; ctx: TrainCtx }) {
  const items = shownItems(group, ctx.draft, ctx.layout)
  if (!items.length) return null
  const shownIds = items.map((it) => it.id)
  const yours = groupYoursCount(group, ctx.changed)
  const sum = open ? '' : groupSummary(group, ctx.draft, ctx.layout, ctx.schema)
  // a setting of this card holds text that was never sent: the head says so, open or closed
  const fix = group.items.some((it) => it.controls.some((k) => k in ctx.unsent))
  return (
    <section className="tc" data-open={open}>
      <h3 className="tc__h">
        <button type="button" className="tc__btn" aria-expanded={open} onClick={onToggle}>
          <I.ChevronRight className="rz-icon tc__chev" aria-hidden />
          <span className="tc__t">{group.name}</span>
          {yours > 0 && <span className="rz-badge rz-badge--sm rz-badge--accent tc__yours">{yours} yours</span>}
          {fix && <span className="tp-mark tp-mark--warn tc__fix"><I.Warn className="rz-icon" aria-hidden />Needs fixing</span>}
          <span className="tc__s">{sum}</span>
          <span className="tc__n">{items.length}</span>
        </button>
      </h3>
      {open && (
        <div className="tc__body">
          <div className="tf-grid">
            {items.map((it) => (
              <Fragment key={it.id}>
                <ItemView item={it} />
                <HelpersAfter itemId={it.id} shown={shownIds} />
              </Fragment>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

export function TrainPage() {
  const snap = useDraft()
  const { layout, schema, error: schemaError } = useSchema()
  const options = useTrainOptions()
  const sum = useSummary(snap.draft, snap.busy)
  const estimates = useEstimates(snap.draft)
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

  // an opened section starts at the top: on a phone the columns' box scrolls, else the middle column
  useEffect(() => {
    ;(phone ? cols.current : main.current)?.scrollTo?.(0, 0)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sectionId])
  // a phone: an opened section moves the focus to its title, going back to that section's row in the list
  const before = useRef<{ section: string | null; phone: boolean } | null>(null)
  useEffect(() => {
    const b = before.current
    before.current = { section: sectionId, phone }
    if (!b || !phone || !b.phone || b.section === sectionId) return
    if (sectionId) title.current?.focus()
    else if (b.section) document.querySelector<HTMLElement>(`.tp-sec[data-id="${b.section}"]`)?.focus()
  }, [sectionId, phone])
  useEffect(() => {
    if (!compact) setSheet(false)
  }, [compact])

  const draft = snap.draft
  const changed = useMemo(() => changedKeys(sum.summary?.changes), [sum.summary])
  const ctx: TrainCtx | null = useMemo(
    () => (draft && layout ? { schema, layout, draft, shown: snap.shown, marks: snap.marks, options, changed, unsent: snap.unsent, epochs: snap.epochs, resetting: snap.resetting, estimates } : null),
    [draft, layout, schema, snap.shown, snap.marks, options, changed, snap.unsent, snap.epochs, snap.resetting, estimates]
  )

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
        <p><a className="rz-btn rz-btn--secondary" href="/">Back to the classic UI</a></p>
      </div>
    )
  }

  const guideOn = hasGuide(draft, schema)
  const view = effectiveView(chosen, guideOn, !!draft.guide?.set_up)
  const pickView = (v: TrainView) => {
    setChosen(v)
    writeView(v)
  }
  const skipped = Object.entries(snap.marks).filter(([, m]) => m.some((x) => x.kind === 'skipped')).map(([k]) => k)
  const counts = sectionCounts(draft, sum.summary?.changes, layout, [...skipped, ...Object.keys(snap.unsent)])
  const section = layout.sections.find((s) => s.id === sectionId) ?? null
  const groupIds = section ? section.groups.filter((g) => shownItems(g, draft, layout).length > 0).map((g) => g.id) : []
  const openIds = route.open ?? groupIds.slice(0, 1)
  const toggle = (gid: string) => {
    const next = openIds.includes(gid) ? openIds.filter((x) => x !== gid) : [...openIds, gid]
    replaceAddress(trainHref(sectionId, next))
  }
  const allOpen = groupIds.length > 0 && groupIds.every((g) => openIds.includes(g))
  const pick = (id: SectionModel['id']) => pickSection(id)

  const mainView = (
    <div className="tp-main" ref={main}>
      <div className="tp-main__in">
        {phone && (
          <button type="button" className="rz-btn rz-btn--ghost tp-back" onClick={() => pickSection(null)}>
            <I.ChevronLeft className="rz-icon" aria-hidden />All sections
          </button>
        )}
        {section ? (
          <>
            <div className="tp-main__head">
              <h2 className="tp-title" ref={title} tabIndex={-1}><span className="tp-title__n">{section.order}</span>{section.name}</h2>
              {groupIds.length > 1 && (
                <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => replaceAddress(trainHref(sectionId, allOpen ? [] : groupIds))}>
                  {allOpen ? 'Close all' : 'Open all'}
                </button>
              )}
            </div>
            {groupIds.length === 0 && <p className="rz-muted">Nothing to set here for the model you picked.</p>}
            <div className="tc-list">
              {section.groups.map((g) => <Card key={g.id} group={g} open={openIds.includes(g.id)} onToggle={() => toggle(g.id)} ctx={ctx} />)}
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
        <h1 className="rz-sr">Train</h1>
        <div className="rz-sr tp-live" role="status" aria-live="polite" aria-atomic="true">{say}</div>
        <NoteBar />
        {guideOn && <ViewSwitch view={view} onPick={pickView} />}
        <div className={`tp-cols${view === 'guided' ? ' tp-cols--guided' : ''}`} ref={cols}>
          {view === 'all' && (!phone || !sectionId) && <Outline sections={layout.sections} current={sectionId} counts={counts} onPick={pick} />}
          {view === 'all' && (!phone || sectionId) && mainView}
          {view === 'guided' && schema?.guide && (
            <div className="tp-main" ref={main}>
              <div className="tp-main__in">
                <GuidedView cat={schema.guide} onAll={() => pickView('all')} remember={() => pickView('guided')} />
              </div>
            </div>
          )}
          {!compact && (
            <aside className="tp-sum" aria-label="Summary">
              <h2 className="rz-sr">Summary</h2>
              <SummaryPanel st={sum} a={actions} />
            </aside>
          )}
        </div>
        {compact && <PhoneSummary st={sum} a={actions} open={sheet} onOpen={() => setSheet(true)} onClose={() => setSheet(false)} />}
      </div>
    </Ctx.Provider>
  )
}
