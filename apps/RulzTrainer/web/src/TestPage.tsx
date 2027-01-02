// The results of a Test LoRAs test, on the Compare page at /app/compare/test/<where>/<id> (phase 4, release 4c): the
// state and progress (with Stop), the grid of pictures (prompt x seed rows, contestant x strength columns), the scores
// table, the exports, Blind compare of two columns, and Pick this file on a column. docs/new-ui-contract.md.
import { CSSProperties, useMemo, useState } from 'react'
import { ApiError, sendJson } from './api'
import { useKept } from './kept'
import { BlindView, Started, useCancelledStart } from './BlindCompare'
import { YourVotes } from './YourVotes'
import { parseRuns } from './compareModel'
import * as I from './icons'
import { AppLink } from './components'
import { useSearch } from './nav'
import { Swatch } from './TestLoras'
import { StateBadge, TestPick } from './TestParts'
import {
  ADVICE_NOTE, COMPANION_NOTE, ColRef, companionLine, EXPORTS, GridColumn, LOOSE_NO_PICK, SOUP_NO_PICK, TestView, assignSlots, bestLine, blindDefaults, blindPath, blindProblem, cellMarks,
  cellScores, colKey, colLabel, colName, columnMark, columnMarks, contactText, framingText, gaveUpText, gridPages, headerNotes, isBase, isSuggested,
  orderColumns, pickBlocked, pickNote, progressPct, rowTitle, scoreText, shortPrompt, strengthText, suggestionLines, testPath, whenText, whereLabel,
  winnerLine
} from './testsModel'
import { useTestView } from './useTests'
import { Dialog, ScrollBox } from './ui'
import { TileImg } from './TileImg'
import { toast } from './toast'
import { Viewer, ViewerItem } from './Viewer'
import { slotLook } from './compareModel'

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** A test address that is no test (a malformed place or id): said so, with the way back, rather than showing Compare. */
export function NoSuchTest() {
  return (
    <div className="cp tr">
      <div className="rn-bar cp-bar">
        <AppLink href="/app/compare" className="rz-btn rz-btn--ghost rz-btn--sm" label="Back to Compare"><I.ArrowLeft className="rz-icon" aria-hidden />Compare</AppLink>
        <h1 className="rn-h1">Test not found</h1>
      </div>
      <div className="cp-body">
        <div className="rp-empty rp-empty--page" role="alert">
          <I.Error className="rz-icon" aria-hidden />
          <span>No such test: this address is not a test of this PC or of an instance.</span>
        </div>
      </div>
    </div>
  )
}

function StopDialog({ where, id, onClose, onStopped }: { where: string; id: string; onClose: () => void; onStopped: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const go = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ stopping: boolean; message: string }>('POST', testPath(where, id, '/stop'), { confirm: true })
      toast(r.message, 'info')
      onStopped()
    } catch (e) {
      setError(msg(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Stop the test" desc="The picture in hand finishes, then what is rendered is scored. You can still read the results after."
      onClose={() => { if (!busy) onClose() }}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={onClose}>Keep going</button>
        <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => { void go() }}>Stop the test</button>
      </>}>
      {error && <p className="cp-err" role="alert">{error}</p>}
    </Dialog>
  )
}

function BlindColumns({ where, id, columns, extra, onClose, onStart }: { where: string; id: string; columns: GridColumn[]; extra: boolean; onClose: () => void; onStart: (a: Started) => void }) {
  const first = blindDefaults(columns)
  const [x, setX] = useState<ColRef | null>(first ? first[0] : null)
  const [y, setY] = useState<ColRef | null>(first ? first[1] : null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const problem = blindProblem(x, y, columns)
  const side = (tag: 'X' | 'Y', v: ColRef | null, set: (c: ColRef) => void) => (
    <label className="bc-field">
      <span>{tag}</span>
      <select className="rz-select" aria-label={`Column for ${tag}`} value={v ? colKey(v) : ''} onChange={(e) => {
        const c = columns.find((k) => colKey(k) === e.target.value)
        if (c) set({ contestant: c.contestant, strength: c.strength })
      }}>
        {columns.map((c) => <option key={colKey(c)} value={colKey(c)}>{colLabel(c, extra)}</option>)}
      </select>
    </label>
  )
  const cancelled = useCancelledStart()
  const go = async () => {
    if (!x || !y || problem || busy) return
    setBusy(true)
    setError(null)
    try {
      const a = await sendJson<Started>('POST', blindPath(where, id), { x, y })
      if (!cancelled(`/api/v1/compare/blind/${encodeURIComponent(a.session)}`)) onStart(a)
    } catch (e) {
      setError(msg(e))
      setBusy(false)
    }
  }
  return (
    <Dialog title="Blind compare" desc="Choose two columns of this test. You see their pictures of the same prompt and seed marked X and Y, with the names hidden; the sides are shuffled for every pair."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={!!problem || busy} onClick={() => { void go() }}>Start</button>
      </>}>
      <div className="bc-chooser">
        {side('X', x, setX)}
        {side('Y', y, setY)}
        {problem && <p className="bc-note" role="note">{problem}</p>}
        {error && <p className="cp-err" role="alert">{error}</p>}
      </div>
    </Dialog>
  )
}

function Exports({ where, id, view }: { where: string; id: string; view: TestView }) {
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pages, setPages] = useState<number | null>(view.exports.grid.length > 1 ? view.exports.grid.length : null)
  const [open, setOpen] = useState<string[] | null>(null)
  const [at, setAt] = useState(0)
  const ready = view.results != null

  const make = async (kind: 'grid' | 'scores' | 'report', file: string) => {
    setBusy(kind)
    setError(null)
    try {
      const r = await fetch(testPath(where, id, `/file/${kind}`), { cache: 'no-store' })
      if (!r.ok) {
        let m = `The server answered ${r.status}`
        try { m = ((await r.json()) as { message?: string }).message ?? m } catch { /* keep the status text */ }
        throw new Error(m)
      }
      if (kind === 'grid') {
        const n = Math.max(1, Number(r.headers.get('X-Pages') ?? '1') || 1)
        void r.body?.cancel()
        setPages(n)
        setAt(0)
        setOpen(gridPages(where, id, n))
        return
      }
      const url = URL.createObjectURL(await r.blob())
      const a = document.createElement('a')
      a.href = url
      a.download = file
      document.body.appendChild(a)
      a.click()
      a.remove()
      setTimeout(() => URL.revokeObjectURL(url), 10000)
    } catch (e) {
      setError(msg(e))
    } finally {
      setBusy(null)
    }
  }

  const items: ViewerItem[] = (open ?? []).map((url, i, all) => ({ url, caption: all.length > 1 ? `Grid, page ${i + 1} of ${all.length}` : 'Grid' }))
  return (
    <div className="tr-exports">
      <span className="rz-faint rp-small">Export</span>
      {EXPORTS.map((x) => (
        <button key={x.kind} type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!ready || busy != null} title={ready ? undefined : 'Available once the test has results'} onClick={() => { void make(x.kind, x.file) }}>
          {x.kind === 'grid' ? <I.Image className="rz-icon" aria-hidden /> : x.kind === 'scores' ? <I.FileSpreadsheet className="rz-icon" aria-hidden /> : <I.FileText className="rz-icon" aria-hidden />}
          {busy === x.kind ? 'Making it' : x.label}{x.kind === 'grid' && pages && pages > 1 ? ` (${pages} pages)` : ''}
        </button>
      ))}
      {error && <span className="cp-err" role="alert">{error}</span>}
      {open && <Viewer items={items} index={at} onIndex={setAt} onClose={() => setOpen(null)} />}
    </div>
  )
}

export function TestPage({ where, id }: { where: string; id: string }) {
  const search = useSearch()
  const entries = useMemo(() => parseRuns(search).entries, [search])
  const t = useTestView(where, id)
  const v = t.view
  const [stop, setStop] = useState(false)
  const [blind, setBlind] = useState<'choose' | Started | null>(null)
  const [votesOpen, setVotesOpen] = useKept('compare:votes-open', true)
  const [votesVersion, setVotesVersion] = useState(0)
  const [pick, setPick] = useState<{ cid: string; label: string; slot: number; strength: number; note: string } | null>(null)
  const [openAt, setOpenAt] = useState<string | null>(null)

  // "Also load" files: on in every column, strength 0 included. Before there are results (running, failed, lost) the spec names them
  const extra = !!(v?.results ? v.results.companions : v?.spec.companions)?.length
  const slots = useMemo(() => (v ? assignSlots(v.spec.contestants, entries) : {}), [v, entries])
  // the one list of columns (grouped by contestant, then strength) that the headers, the cells, the viewer and the scores all draw from; a cell is read at the column's own index
  const ordered = useMemo(() => (v ? orderColumns(v.grid.columns, slots) : []), [v, slots])
  const columns = useMemo(() => ordered.map((o) => o.col), [ordered])
  const contestantOf = useMemo(() => new Map((v?.spec.contestants ?? []).map((c) => [c.id, c])), [v])
  // the line about the instance shows while this PC still follows the test (not for one that ended and was copied here)
  const contactLine = v && t.polling ? contactText(v) : null

  const viewer = useMemo(() => {
    const items: ViewerItem[] = []
    const keys: string[] = []
    if (!v) return { items, keys }
    v.grid.rows.forEach((row, ri) => ordered.forEach((o) => {
      const c = row.cells[o.index]
      if (!c) return
      keys.push(`${ri}:${o.index}`)
      items.push({ url: c.img, caption: `${colLabel(o.col, extra)}, ${rowTitle(row)}`, score: cellScores(c) || undefined })
    }))
    return { items, keys }
  }, [v, ordered, extra])
  const openIndex = openAt == null ? -1 : viewer.keys.indexOf(openAt)

  // why it failed or was refused: in the error look, not as one of the notes
  const whyEnded = v?.state === 'failed' ? v.error : v?.state === 'refused' ? v.reason || v.error : null

  const back = `/app/compare${search}`
  const measured = !!v?.results?.measures // false for a test of an older Trainer: none of the measures is shown

  return (
    <div className="cp tr">
      <div className="rn-bar cp-bar">
        <div className="rp-titlebox">
          <AppLink href={back} className="rz-iconbtn rp-back" label="Back to Compare" title="Back to Compare"><I.ArrowLeft className="rz-icon" aria-hidden /></AppLink>
          <h1 className="tr-title">{v?.name ?? 'LoRA test'}</h1>
        </div>
        {v && <StateBadge state={v.state} text={v.state_text} />}
        <span className="rz-faint rp-small">{whereLabel(where)}{v?.created ? ` · ${whenText(v.created)}` : ''}</span>
        <span className="grow" />
        {v?.active && v.can_stop && (
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => setStop(true)}><I.Stop className="rz-icon" aria-hidden />Stop</button>
        )}
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!v?.results || columns.length < 2} title={v?.results ? (columns.length < 2 ? 'A test needs two columns to compare' : "Vote on two columns' pictures with the names hidden") : 'Available once the test has results'} onClick={() => setBlind('choose')}>
          <I.EyeOff className="rz-icon" aria-hidden />Blind compare
        </button>
      </div>

      <div className="cp-body">
        {!t.loaded && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Reading the test.</p>}
        {t.loaded && !v && (
          <div className="rp-empty rp-empty--page" role="alert">
            <I.Error className="rz-icon" aria-hidden />
            <span>{t.notFound ? 'No such test (it may have been deleted).' : `The test could not be read: ${t.error}`}</span>
            {!t.notFound && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={t.reload}>Try again</button>}
          </div>
        )}

        {v && (
          <>
            {(v.active || contactLine || v.state === 'queued') && (
              <section className="rp-card tr-progress" aria-label="Progress">
                {v.active && (
                  <>
                    <div className="tr-progress__row">
                      <b className="rz-tnum">{v.done} of {v.total} pictures</b>
                      <span className="rz-faint rz-tnum">{progressPct(v)}%{v.eta_text ? ` · ${v.eta_text}` : ''}</span>
                      {v.current && <span className="rz-faint rp-small tr-current">{v.current}</span>}
                    </div>
                    <div className="rz-progress" role="progressbar" aria-label="Test progress" aria-valuenow={progressPct(v)} aria-valuemin={0} aria-valuemax={100}>
                      <div className="rz-progress__fill" style={{ width: `${progressPct(v)}%` }} />
                    </div>
                  </>
                )}
                {contactLine && <p className="tr-contact" role="status">{contactLine}</p>}
              </section>
            )}
            {t.gone && <p className="cp-banner tr-note" role="alert">This test is gone: the Trainer no longer has it. What is shown is the last answer.</p>}
            {t.refreshError && !t.gone && <p className="cp-banner tr-note" role="status">{t.refreshError} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={t.reload}>Read again</button></p>}
            {t.gaveUp && <p className="cp-banner tr-note" role="status">{gaveUpText(v)} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={t.reload}>Read again</button></p>}
            {headerNotes(v).map((n) => n === whyEnded
              ? <p key={n} className="gp-err tr-note" role="alert"><I.Error className="rz-icon" aria-hidden /><span>{n}</span></p>
              : <p key={n} className="cp-banner tr-note" role="note">{n}</p>)}

            {v.results && (
              <section className="rp-card tr-summary" aria-label="Result">
                {winnerLine(v.results) && <p className="tr-winner">{winnerLine(v.results)}</p>}
                {v.results.complete === false && <p className="cp-hint">This test was stopped early. The grid shows the pictures that were rendered.</p>}
                {v.results.scale_note && <p className={v.results.scale === 'references' ? 'tr-warn' : 'cp-hint'} role="note">{v.results.scale_note}</p>}
                {bestLine(v.results, v.spec.contestants) && <p className="cp-hint">{bestLine(v.results, v.spec.contestants)}</p>}
                {suggestionLines(v.results).map((line, i) => <p key={line} className={i === 0 ? 'tr-suggest' : 'cp-hint'}>{line}</p>)}
                {v.results.suggested && <p className="cp-hint">{ADVICE_NOTE}</p>}
                {!!v.results.companions?.length && (
                  <>
                    <h2 className="tl-h">Also loaded</h2>
                    {v.results.companions.map((c, i) => (
                      <div key={`${c.name}${i}`}>
                        <p className="cp-hint">{companionLine(c)}</p>
                        {c.warning && <p className="tr-warn"><I.Warn className="rz-icon" aria-hidden />Warning: {c.warning}</p>}
                      </div>
                    ))}
                    <p className="cp-hint">{COMPANION_NOTE}</p>
                  </>
                )}
              </section>
            )}

            {!v.results && extra && (
              <section className="rp-card tr-summary" aria-label="Also load">
                <h2 className="tl-h">Also load</h2>
                {v.spec.companions?.map((c, i) => <p key={`${c.name}${i}`} className="cp-hint">{c.name} at strength {c.strength.toFixed(2)}</p>)}
                <p className="cp-hint">{COMPANION_NOTE}</p>
              </section>
            )}

            <section className="rp-card tr-gridcard" aria-label="Pictures">
              <div className="rp-card__h">
                <h2>Pictures</h2>
                <span className="rz-faint rp-small">{v.spec.pictures} in the test{v.results ? '' : ' (scores come when it is done)'}</span>
                <span className="grow" />
                <Exports key={`${v.id}:${v.results ? 1 : 0}`} where={where} id={id} view={v} />
              </div>
              {columns.length === 0 && <p className="cp-empty">{v.active ? 'No picture yet.' : 'This test has no pictures.'}</p>}
              {columns.length > 0 && (
                <div className="tr-scroll">
                  <div className="tr-grid" style={{ '--tr-cols': columns.length } as CSSProperties}>
                    <div className="tr-corner tr-corner--head">Prompt, seed</div>
                    {ordered.map((o) => {
                      const c = o.col
                      const look = slotLook(o.slot)
                      const mark = columnMark(c)
                      const from = contestantOf.get(c.contestant)
                      const blocked = pickBlocked({ kind: c.kind, run_id: from?.run_id, source: from?.source })
                      return (
                        <div key={`h${o.index}`} className="tr-head" data-first={o.first || undefined} style={{ borderTopColor: look.token }}>
                          <div className="tr-head__name">
                            {!isBase(c.strength) && <Swatch slot={o.slot} />}
                            <b title={colName(c, extra)}>{colName(c, extra)}</b>
                          </div>
                          <div className="tr-head__meta rz-tnum">
                            <span>Strength {strengthText(c.strength)}</span>
                            {c.kind === 'soup' && <span className="rz-badge rz-badge--sm">soup</span>}
                            {mark && <span className={`rz-badge rz-badge--sm ${mark === 'Winner' ? 'rz-badge--ok' : 'rz-badge--accent'}`}>{mark === 'Winner' ? <I.Trophy className="rz-icon" aria-hidden /> : null}{mark}</span>}
                            {isSuggested(v.results, c) && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Info className="rz-icon" aria-hidden />Suggested</span>}
                            {c.framing && c.framing.counted > 0 && <span>Framing {framingText(c.framing)}</span>}
                            {columnMarks(c).map((m) => <span key={m} className="rz-badge rz-badge--sm rz-badge--warn"><I.Warn className="rz-icon" aria-hidden />{m}</span>)}
                          </div>
                          {isBase(c.strength) ? <small className="rz-faint">{extra ? 'The base model with the Also load files: nothing to pick' : 'The base model alone: nothing to pick'}</small> : (
                            <>
                              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!!blocked} title={blocked ?? `Pick the file ${c.label} used, at strength ${strengthText(c.strength)}`} aria-label={`Pick this file: ${c.label} at ${strengthText(c.strength)}`}
                                onClick={() => setPick({ cid: c.contestant, label: c.label, slot: o.slot, strength: c.strength, note: pickNote(c) })}>
                                <I.Download className="rz-icon" aria-hidden />Pick this file
                              </button>
                              {blocked && <small className="rz-faint">{blocked === SOUP_NO_PICK ? 'A soup is not saved as a file' : blocked === LOOSE_NO_PICK ? 'Not from a run' : blocked}</small>}
                            </>
                          )}
                        </div>
                      )
                    })}
                    {v.grid.rows.map((row, ri) => (
                      <div key={`r${ri}`} className="tr-row">
                        <div className="tr-label">
                          <b>{rowTitle(row)}</b>
                          <span className="rz-faint rp-small" title={row.prompt}>{shortPrompt(row.prompt)}</span>
                        </div>
                        {ordered.map((o) => {
                          const c = o.col
                          const cell = row.cells[o.index] ?? null
                          return (
                            <div key={o.index} className="cp-cell tr-cell" data-state={cell ? 'at' : 'none'}>
                              {cell ? (
                                <button type="button" className="cp-img" aria-label={`Open ${colLabel(c, extra)}, ${rowTitle(row)}`} onClick={() => setOpenAt(`${ri}:${o.index}`)}>
                                  <TileImg url={cell.img} alt={`${colLabel(c, extra)}, ${rowTitle(row)}`} />
                                </button>
                              ) : <div className="cp-none">{v.active ? 'Not made yet' : 'No picture'}</div>}
                              <div className="cp-cap rz-tnum">
                                {cell && cell.combined != null ? <span>combined {scoreText(cell.combined)}</span> : null}
                                {cellMarks(cell, c).map((m) => <span key={m} className="tr-mark"><I.Warn className="rz-icon" aria-hidden />{m}</span>)}
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {v.results && <p className="cp-hint tr-hint">Scores are on the test's own scale (see the note above). Click a picture to zoom.</p>}
            </section>

            {v.results && columns.length > 0 && (
              <section className="rp-card tr-scores" aria-label="Scores">
                <div className="rp-card__h"><h2>Scores</h2></div>
                <ScrollBox className="cv-tablewrap" label="Scores, table">
                  <table className="cv-table cp-vtable" aria-label="Scores per LoRA and strength">
                    <thead><tr><th className="cv-left">LoRA</th><th>Strength</th><th>Face</th><th>Body</th><th>Gold</th><th>Combined</th><th>n</th>{measured && <><th>Framing kept</th><th>Clarity</th><th>Closest photo</th></>}<th className="cv-left"><span className="rz-sr">Result</span></th></tr></thead>
                    <tbody>
                      {ordered.map((o) => {
                        const c = o.col
                        const mark = columnMark(c)
                        return (
                          <tr key={o.index} data-winner={c.winner || undefined} data-best={c.best || undefined}>
                            <th className="cv-left" scope="row">{!isBase(c.strength) && <Swatch slot={o.slot} />}<span className="cp-vname">{colName(c, extra)}{c.kind === 'soup' && !isBase(c.strength) ? ' (soup)' : ''}</span></th>
                            <td className="rz-tnum">{strengthText(c.strength)}</td>
                            <td className="rz-tnum">{scoreText(c.face)}</td>
                            <td className="rz-tnum">{scoreText(c.body)}</td>
                            <td className="rz-tnum">{scoreText(c.gold)}</td>
                            <td className="rz-tnum"><b>{scoreText(c.combined)}</b></td>
                            <td className="rz-tnum">{c.n}</td>
                            {measured && (
                              <>
                                <td className="rz-tnum">{framingText(c.framing)}</td>
                                <td className="rz-tnum">{scoreText(c.clarity)}</td>
                                <td className="rz-tnum">{c.copy == null ? '-' : c.copy.toFixed(2)}</td>
                              </>
                            )}
                            <td className="cv-left">
                              {mark && <span className={`rz-badge rz-badge--sm ${mark === 'Winner' ? 'rz-badge--ok' : 'rz-badge--accent'}`}>{mark}</span>}
                              {isSuggested(v.results, c) && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Info className="rz-icon" aria-hidden />Suggested</span>}
                              {columnMarks(c).map((m) => <span key={m} className="rz-badge rz-badge--sm rz-badge--warn"><I.Warn className="rz-icon" aria-hidden />{m}</span>)}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </ScrollBox>
                <p className="cp-hint tr-hint">Face, body, gold and combined are the scorers' averages over the pictures of the column (n pictures).{v.results.render ? ` Rendered at ${v.results.render.width ?? '?'}x${v.results.render.height ?? '?'}, ${v.results.render.steps ?? '?'} steps.` : ''}</p>
              </section>
            )}
          </>
        )}

        <YourVotes runs={[]} version={votesVersion} onChanged={() => setVotesVersion((n) => n + 1)} open={votesOpen} onOpen={setVotesOpen} />
      </div>

      {stop && <StopDialog where={where} id={id} onClose={() => setStop(false)} onStopped={() => { setStop(false); t.reload() }} />}
      {blind === 'choose' && v && <BlindColumns where={where} id={id} columns={columns} extra={extra} onClose={() => setBlind(null)} onStart={(a) => setBlind(a)} />}
      {blind && blind !== 'choose' && (
        <BlindView key={blind.session} start={blind}
          onClose={() => { setBlind(null); setVotesVersion((n) => n + 1) }}
          onAgain={() => { setBlind('choose'); setVotesVersion((n) => n + 1) }}
          onShowVotes={() => {
            setBlind(null); setVotesOpen(true); setVotesVersion((n) => n + 1)
            window.setTimeout(() => document.getElementById('cp-votes')?.scrollIntoView({ block: 'start' }), 50)
          }} />
      )}
      {pick && <TestPick where={where} id={id} cid={pick.cid} label={pick.label} slot={pick.slot} strength={pick.strength} note={pick.note} onClose={() => setPick(null)} />}
      {openIndex >= 0 && <Viewer items={viewer.items} index={openIndex} onIndex={(i) => setOpenAt(viewer.keys[i] ?? null)} onClose={() => setOpenAt(null)} />}
    </div>
  )
}
