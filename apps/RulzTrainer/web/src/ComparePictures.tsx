// The picture grid of Compare: one column per run, one row per probe, every cell at the slider's step (or the latest
// picture before it, said so). Whole pictures on --media-bg; a click opens the viewer. On a phone two runs show at a time.
import { useMemo, useState } from 'react'
import * as I from './icons'
import { cellAt, DASH_SVG, pictureKey, pictureRows, promptNote, scoreLine, slotLook, StepRun } from './compareModel'
import { groupInt } from './format'
import type { Pictures, StatusAnswer } from './runTypes'
import { TileImg } from './TileImg'
import { Viewer, ViewerItem } from './Viewer'

export interface PicRun {
  id: string
  name: string
  slot: number
  answer: StatusAnswer | null
  pictures: Pictures | null
  steps: StepRun
  loaded: boolean
  /** The server's words when a route refused this run (409 `race_config`). */
  refused?: string | null
}

export function PictureGrid({ runs, step, phone, onPick }: { runs: PicRun[]; step: number; phone: boolean; onPick: (id: string) => void }) {
  const [start, setStart] = useState(0)
  const [openKey, setOpenKey] = useState<string | null>(null)
  const rows = useMemo(() => pictureRows(runs.map((r) => r.pictures)), [runs])
  const first = Math.max(0, Math.min(start, Math.max(0, runs.length - 2)))
  const shown = phone ? runs.slice(first, first + 2) : runs
  const cols = shown.length

  const cells = useMemo(() => rows.map((row) => runs.map((r) => cellAt(r.pictures, row, step))), [rows, runs, step])
  const viewer = useMemo(() => {
    const items: ViewerItem[] = []
    const keys: string[] = []
    const keyAt = new Map<string, string>()
    rows.forEach((row, ri) => runs.forEach((r, ci) => {
      const c = cells[ri][ci]
      if (!c.image) return
      // a stable key (run, probe row, step the picture was made at), so a refresh that rebuilds the list keeps the open one
      const key = pictureKey(r.id, row.key, c.shown)
      keyAt.set(`${ri}:${ci}`, key)
      keys.push(key)
      items.push({ url: c.image.url, media: c.image.media, caption: `${r.name}, ${row.label}, step ${groupInt(c.shown ?? 0)}`, score: scoreLine(c.image) || undefined })
    }))
    return { items, keys, keyAt }
  }, [rows, runs, cells])
  const openAt = openKey == null ? -1 : viewer.keys.indexOf(openKey)

  if (!runs.length) return null
  return (
    <section className="rp-card cp-pics" aria-label="Pictures at the step">
      <div className="rp-card__h">
        <h2>Pictures at step {groupInt(step)}</h2>
        {phone && runs.length > 2 && (
          <div className="cp-phonenav">
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Show the previous run" title="Show the previous run" disabled={first <= 0} onClick={() => setStart(first - 1)}><I.ChevronLeft className="rz-icon" aria-hidden /></button>
            <span className="rz-faint rp-small">{first + 1}-{first + cols} of {runs.length}</span>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Show the next run" title="Show the next run" disabled={first + 2 >= runs.length} onClick={() => setStart(first + 1)}><I.ChevronRight className="rz-icon" aria-hidden /></button>
          </div>
        )}
      </div>
      <div className="cp-scroll" onTouchStart={phone ? (e) => { (e.currentTarget as HTMLElement).dataset.x = String(e.touches[0].clientX) } : undefined}
        onTouchEnd={phone ? (e) => {
          const x0 = Number((e.currentTarget as HTMLElement).dataset.x ?? NaN)
          const dx = e.changedTouches[0].clientX - x0
          if (Number.isFinite(dx) && Math.abs(dx) > 60) setStart(first + (dx < 0 ? 1 : -1))
        } : undefined}>
        <div className="cp-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(${phone ? 0 : 200}px, 1fr))` }}>
          {shown.map((r) => {
            const look = slotLook(r.slot)
            const gone = !r.answer?.files
            return (
              <div key={r.id} className="cp-head">
                <div className="cp-head__name"><svg className="cp-line" width="28" height="8" aria-hidden><line x1="0" y1="4" x2="28" y2="4" stroke={look.token} strokeWidth="2" strokeDasharray={DASH_SVG[look.index]} /></svg><b title={r.name}>{r.name}</b></div>
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={gone && r.loaded} title={gone && r.loaded ? 'Files were removed' : `Pick a saved file of ${r.name}`} aria-label={`Pick this file: ${r.name}`} onClick={() => onPick(r.id)}>
                  <I.Download className="rz-icon" aria-hidden />Pick this file
                </button>
                {gone && r.loaded && <small className="rz-faint">Files were removed</small>}
                {r.refused && <small className="rz-faint" data-refused>{r.refused}</small>}
              </div>
            )
          })}
          {rows.length === 0 && <p className="cp-empty" style={{ gridColumn: '1 / -1' }}>{runs.every((r) => r.loaded) ? 'No probe pictures yet.' : 'Loading the pictures.'}</p>}
          {rows.map((row, ri) => {
            const note = promptNote(row, runs.map((r) => ({ name: r.name, answer: r.answer, pictures: r.pictures })))
            return (
              <div key={row.key} className="cp-rowwrap" style={{ gridColumn: '1 / -1' }}>
                <div className="cp-rowlabel">
                  <b>{row.label}</b>
                  {note.differs && (
                    <span className="cp-prompts" title={note.prompts.map(([n, t]) => `${n}: ${t}`).join('\n')}>
                      <I.Warn className="rz-icon" aria-hidden />The runs used different probe prompts
                    </span>
                  )}
                </div>
                <div className="cp-cells" style={{ gridTemplateColumns: `repeat(${cols}, minmax(${phone ? 0 : 200}px, 1fr))` }}>
                  {shown.map((r) => {
                    const ci = runs.indexOf(r)
                    const c = cells[ri][ci]
                    const at = viewer.keyAt.get(`${ri}:${ci}`)
                    return (
                      <div key={r.id} className="cp-cell" data-state={c.state}>
                        {c.image && at != null ? (
                          <button type="button" className="cp-img" aria-label={`Open ${r.name}, ${row.label}, step ${groupInt(c.shown ?? 0)}`} onClick={() => setOpenKey(at)}>
                            {c.image.media === 'video' || c.image.media === 'clip'
                              ? <TileImg url={c.image.poster ?? ''} />
                              : <TileImg url={c.image.url} alt={`${r.name}, ${row.label}`} />}
                          </button>
                        ) : <div className="cp-none">{r.refused || c.note}</div>}
                        <div className="cp-cap rz-tnum">
                          {c.image ? <>{c.state === 'from' && <span className="cp-from">{c.note}</span>}<span>{scoreLine(c.image)}</span></> : null}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            )
          })}
        </div>
      </div>
      {openAt >= 0 && <Viewer items={viewer.items} index={openAt} onIndex={(i) => setOpenKey(viewer.keys[i] ?? null)} onClose={() => setOpenKey(null)} />}
    </section>
  )
}
