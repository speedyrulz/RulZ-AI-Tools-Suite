// /app/train: the outline of the eight sections on the left, the open section in the middle (its sub-groups as
// cards), the summary on the right. On a phone: the sections as a list, one section per screen, the summary as a bar
// above the bottom bar that opens as a sheet. The open section and cards are in the address.
import { useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import { useMedia, PHONE_QUERY } from './useMedia'
import { useDraft, useSchema, useSummary, useTrainOptions } from './trainData'
import { Ctx, type TrainCtx } from './trainCtx'
import { ItemView } from './TrainControls'
import { PhoneSummary, SummaryPanel, useActions } from './TrainSummary'
import {
  changedKeys, groupSummary, groupYoursCount, parseTrainRoute, sectionCounts, shownItems, trainHref,
  type Group, type SectionModel
} from './trainModel'

const NAV_EVENT = 'rulz:navigate'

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

function Outline({ sections, current, counts, onPick }: { sections: SectionModel[]; current: string | null; counts: Record<string, { changed: number; issues: number }>; onPick: (id: SectionModel['id']) => void }) {
  return (
    <nav className="tp-outline" aria-label="Sections">
      <h2 className="tp-outline__h">Settings</h2>
      {sections.map((s) => {
        const c = counts[s.id]
        return (
          <a key={s.id} href={trainHref(s.id)} className="tp-sec" aria-current={s.id === current ? 'true' : undefined} onClick={(e) => { if (e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey) { e.preventDefault(); onPick(s.id) } }}>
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
  const yours = groupYoursCount(group, ctx.changed)
  const sum = open ? '' : groupSummary(group, ctx.draft, ctx.layout, ctx.schema)
  return (
    <section className="tc" data-open={open}>
      <h3 className="tc__h">
        <button type="button" className="tc__btn" aria-expanded={open} onClick={onToggle}>
          <I.ChevronRight className="rz-icon tc__chev" aria-hidden />
          <span className="tc__t">{group.name}</span>
          {yours > 0 && <span className="rz-badge rz-badge--sm rz-badge--accent tc__yours">{yours} yours</span>}
          <span className="tc__s">{sum}</span>
          <span className="tc__n">{items.length}</span>
        </button>
      </h3>
      {open && (
        <div className="tc__body">
          <div className="tf-grid">{items.map((it) => <ItemView key={it.id} item={it} />)}</div>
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
  const actions = useActions()
  const phone = useMedia(PHONE_QUERY)
  const loc = useLocation()
  const [sheet, setSheet] = useState(false)
  const main = useRef<HTMLDivElement>(null)
  const route = parseTrainRoute(loc.path, loc.search)
  const sectionId = route.section ?? (phone ? null : 'goal')

  useEffect(() => {
    main.current?.scrollTo?.(0, 0)
  }, [sectionId])
  useEffect(() => {
    if (!phone) setSheet(false)
  }, [phone])

  const draft = snap.draft
  const changed = useMemo(() => changedKeys(sum.summary?.changes), [sum.summary])
  const ctx: TrainCtx | null = useMemo(
    () => (draft && layout ? { schema, layout, draft, shown: snap.shown, marks: snap.marks, options, changed } : null),
    [draft, layout, schema, snap.shown, snap.marks, options, changed]
  )

  if (!ctx || !draft || !layout) {
    const failed = snap.unavailable || snap.error || schemaError
    return (
      <div className="rz-page">
        <h1 className="rz-h1"><I.Pc className="rz-icon rz-icon-lg" aria-hidden />Train</h1>
        {snap.unavailable ? (
          <p className="rz-lede">This server has no settings draft. Use the classic page to set up a run.</p>
        ) : failed ? (
          <p className="rz-lede" role="alert">The settings could not be read: {snap.error ?? schemaError}</p>
        ) : (
          <p className="rz-lede">Loading the settings.</p>
        )}
        <p><a className="rz-btn rz-btn--secondary" href="/">Back to the classic UI</a></p>
      </div>
    )
  }

  const skipped = Object.entries(snap.marks).filter(([, m]) => m.some((x) => x.kind === 'skipped')).map(([k]) => k)
  const counts = sectionCounts(draft, sum.summary?.changes, layout, skipped)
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
              <h2 className="tp-title"><span className="tp-title__n">{section.order}</span>{section.name}</h2>
              {groupIds.length > 1 && (
                <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => replaceAddress(trainHref(sectionId, allOpen ? [] : groupIds))}>
                  {allOpen ? 'Close all' : 'Open all'}
                </button>
              )}
            </div>
            {groupIds.length === 0 && <p className="rz-muted">Nothing to set here for the model you picked.</p>}
            <div className="tc-list">
              {section.groups.map((g) => <Card key={g.id} group={g} open={openIds.includes(g.id)} onToggle={() => toggle(g.id)} ctx={ctx} />)}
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
        <div className="tp-cols">
          {(!phone || !sectionId) && <Outline sections={layout.sections} current={sectionId} counts={counts} onPick={pick} />}
          {(!phone || sectionId) && mainView}
          {!phone && <aside className="tp-sum" aria-label="Summary"><SummaryPanel st={sum} a={actions} /></aside>}
        </div>
        {phone && <PhoneSummary st={sum} a={actions} open={sheet} onOpen={() => setSheet(true)} onClose={() => setSheet(false)} />}
      </div>
    </Ctx.Provider>
  )
}
