// Your votes on the Compare page (phase 4, release 4b): the classic "Your votes" panel for the compared runs, under the
// pictures (collapsible), with how often each automatic score agreed with you and Forget all votes.
import { useCallback, useEffect, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { agreementRows, forgetText, rowRunId, VotesAnswer } from './blindModel'
import { DASH_SVG, slotLook } from './compareModel'
import * as I from './icons'
import { Dialog, ScrollBox } from './ui'

export interface VoteRun {
  id: string
  slot: number
  recordId?: string | null
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** The votes of these runs (all of them with none), read again when `version` changes. */
export function useVotes(ids: string[], version: number, enabled: boolean): { data: VotesAnswer | null; error: string | null; reload: () => void } {
  // the state is filed under the ids it was asked for: another comparison's answer or error is never shown for this one
  const [st, setSt] = useState<{ key: string | null; data: VotesAnswer | null; error: string | null }>({ key: null, data: null, error: null })
  const [again, setAgain] = useState(0)
  const key = ids.join(',')
  useEffect(() => {
    if (!enabled) return
    let dead = false
    getJson<VotesAnswer>(`/api/v1/compare/votes?runs=${ids.map(encodeURIComponent).join(',')}`)
      .then((d) => { if (!dead) setSt({ key, data: d, error: null }) })
      .catch((e: unknown) => { if (!dead) setSt((o) => ({ key, data: o.key === key ? o.data : null, error: msg(e) })) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, version, again, enabled])
  const mine = st.key === key
  return { data: mine ? st.data : null, error: mine ? st.error : null, reload: useCallback(() => setAgain((n) => n + 1), []) }
}

function RunSwatch({ slot }: { slot: number }) {
  const look = slotLook(slot)
  return (
    <svg className="cp-line" width="28" height="8" aria-hidden>
      <line x1="0" y1="4" x2="28" y2="4" stroke={look.token} strokeWidth="2" strokeDasharray={DASH_SVG[look.index]} />
    </svg>
  )
}

export function YourVotes({ runs, version, onChanged, open, onOpen }: { runs: VoteRun[]; version: number; onChanged: () => void; open: boolean; onOpen: (v: boolean) => void }) {
  const ids = runs.map((r) => r.id)
  const votes = useVotes(ids, version, open)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const a = votes.data
  const agree = agreementRows(a)

  const forget = async () => {
    setBusy(true)
    setProblem(null)
    try {
      const r = await sendJson<{ forgotten: number; kept: string | null }>('POST', '/api/v1/compare/votes/clear', { confirm: true })
      setNotice(`Forgot ${r.forgotten} vote${r.forgotten === 1 ? '' : 's'}.${r.kept ? ` The votes file could not be read; it was kept as ${r.kept}.` : ''}`)
      setConfirm(false)
      votes.reload()
      onChanged()
    } catch (e) {
      setProblem(msg(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="rp-card cp-votes" id="cp-votes" aria-label="Your votes">
      <div className="rp-card__h">
        <h2>Your votes</h2>
        <span className="rz-faint rp-small">What you chose in Blind compare, and how often the automatic scores agreed with you</span>
        <span className="grow" />
        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-expanded={open} aria-controls="cp-votes-body" aria-label={open ? 'Hide Your votes' : 'Show Your votes'} title={open ? 'Hide' : 'Show'} onClick={() => onOpen(!open)}>
          {open ? <I.ChevronUp className="rz-icon" aria-hidden /> : <I.ChevronDown className="rz-icon" aria-hidden />}
        </button>
      </div>
      {open && (
        <div id="cp-votes-body" className="cp-votes__body">
          {votes.error && !a && <p className="cp-err" role="alert">Your votes could not be read: {votes.error}</p>}
          {a?.unreadable && <p className="cp-err" role="alert"><I.Error className="rz-icon" aria-hidden /> {a.unreadable.message}</p>}
          {a && !a.unreadable && a.kept_aside && <p className="bc-note" role="status">Your votes file could not be read earlier; it was kept as {a.kept_aside} and a new one started.</p>}
          {a && !a.unreadable && (
            <>
              <p className="cp-hint cp-votes__note">
                {a.counted ? `${a.counted} blind vote${a.counted === 1 ? '' : 's'} counted.` : 'No blind votes yet.'}{' '}
                {a.all ? 'Showing all your votes.' : 'Showing the votes that involve the compared runs.'}
                {a.unblind ? ` ${a.unblind} vote${a.unblind === 1 ? '' : 's'} with the names shown ${a.unblind === 1 ? 'is' : 'are'} not counted.` : ''}
                {a.total === 0 ? ' Press Blind compare above to start.' : ''}
              </p>
              {a.rows.length > 0 && (
                <ScrollBox className="cv-tablewrap" label="Votes, table">
                  <table className="cv-table cp-vtable" aria-label="Votes per run and step">
                    <thead><tr><th className="cv-left">Compared</th><th>Wins</th><th>Losses</th><th>Ties</th><th>Both bad</th><th>Win share</th></tr></thead>
                    <tbody>
                      {a.rows.map((r) => {
                        const pageId = rowRunId(r, runs)
                        const slot = runs.find((x) => x.id === pageId)?.slot
                        return (
                          <tr key={r.key}>
                            <th className="cv-left" scope="row">{slot != null && <RunSwatch slot={slot} />}<span className="cp-vname">{r.item}</span></th>
                            <td className="rz-tnum">{r.wins}</td><td className="rz-tnum">{r.losses}</td><td className="rz-tnum">{r.ties}</td><td className="rz-tnum">{r.bad}</td><td className="rz-tnum">{r.share_text}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </ScrollBox>
              )}
              {a.combined_sentence && <p className="cp-vsentence">{a.combined_sentence}</p>}
              {!a.combined_sentence && agree.length === 0 && a.total > 0 && <p className="cp-hint">Once you have voted, this says how often each automatic score picked the same winner as you.</p>}
              {agree.length > 0 && (
                <ScrollBox className="cv-tablewrap" label="Agreement, table">
                  <table className="cv-table cp-vtable" aria-label="How often each automatic score agreed with you">
                    <thead><tr><th className="cv-left">Automatic score</th><th>Votes compared</th><th>Agreed with you</th><th>Share</th></tr></thead>
                    <tbody>
                      {agree.map((r) => (
                        <tr key={r.scorer}><th className="cv-left" scope="row">{r.scorer}</th><td className="rz-tnum">{r.n}</td><td className="rz-tnum">{r.agree}</td><td className="rz-tnum">{r.share}</td></tr>
                      ))}
                    </tbody>
                  </table>
                </ScrollBox>
              )}
              <p className="cp-hint">Only blind votes count, and only your latest vote on each comparison. A tie counts for both sides, and Both bad counts as a loss for both.</p>
            </>
          )}
          {notice && <p className="bc-note" role="status">{notice}</p>}
          <div className="cp-votes__foot">
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!a || a.total === 0 || !!a.unreadable} onClick={() => { setProblem(null); setConfirm(true) }}>
              <I.Trash className="rz-icon" aria-hidden />Forget all votes
            </button>
          </div>
        </div>
      )}
      {confirm && a && (
        <Dialog title="Forget all votes" desc={forgetText(a.total)} onClose={() => { if (!busy) setConfirm(false) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => setConfirm(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => { void forget() }}>Forget all votes</button>
          </>}>
          {problem && <p className="cp-err" role="alert">{problem}</p>}
        </Dialog>
      )}
    </section>
  )
}
