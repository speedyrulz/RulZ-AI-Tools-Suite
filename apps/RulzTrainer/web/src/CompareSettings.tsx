// "Settings that differ" on the Compare page (phase 4, release 4d, slice 1): one table, a row per setting that differs
// between the compared runs, a column per run in its colour. On a phone it scrolls sideways and the setting names stay.
import { useState } from 'react'
import * as I from './icons'
import { SettingsAnswer, differingRows, hiddenNote, settingsSummary, settingsUrl } from './extrasModel'
import { useJson } from './useExtras'
import { Swatch, PanelRun } from './TestLoras'
import { ScrollBox } from './ui'

export function SettingsSection({ runs }: { runs: PanelRun[] }) {
  const [open, setOpen] = useState(true)
  const ids = runs.map((r) => r.id)
  const enough = runs.length >= 2
  const got = useJson<SettingsAnswer>(open && enough ? settingsUrl(ids) : null)
  const a = got.data
  const byId = new Map(runs.map((r) => [r.id, r]))
  return (
    <section className="rp-card ex-sec" aria-label="Settings that differ">
      <div className="rp-card__h">
        <h2>Settings that differ</h2>
        <span className="grow" />
        <button type="button" className="rz-chip" aria-pressed={open} aria-expanded={open} onClick={() => setOpen(!open)}>{open ? 'Hide' : 'Show'}</button>
      </div>
      {open && !enough && <p className="cp-hint">Compare two or more runs to see which settings differ.</p>}
      {open && enough && got.loading && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Reading the settings.</p>}
      {open && enough && got.error && (
        <p className="cp-err" role="alert">
          {got.status === 409 ? got.error : `The settings could not be read: ${got.error}`}{' '}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={got.reload}>Try again</button>
        </p>
      )}
      {open && a && (
        <>
          <p className="cp-hint" role="status">{settingsSummary(a)}</p>
          {a.unavailable.length > 0 && (
            <ul className="cp-misses">{a.unavailable.map((u) => <li key={u.id}>{u.label}: {u.reason}</li>)}</ul>
          )}
          <ScrollBox className="ex-scroll" label="Settings that differ, table">
            <table className="cv-table ex-table ex-settings" aria-label="Settings that differ between the runs">
              <thead>
                <tr>
                  <th className="cv-left ex-sticky" scope="col">Setting</th>
                  {a.runs.map((r) => {
                    const page = byId.get(r.id)
                    return (
                      <th key={r.id} scope="col" className="ex-runhead">
                        <span className="ex-runname">{page ? <Swatch slot={page.slot} /> : null}<span title={r.label}>{page?.name ?? r.label}</span></span>
                        {r.partial && <small className="rz-faint" title="Some settings were not recorded for this run, so they are left out for every run.">partial</small>}
                      </th>
                    )
                  })}
                </tr>
              </thead>
              <tbody>
                {a.rows.filter((r) => r.head).map((r) => (
                  <tr key={r.setting} className="ex-headrow">
                    <th className="cv-left ex-sticky" scope="row">Job name</th>
                    {r.values.map((v, i) => <td key={i}>{v}</td>)}
                  </tr>
                ))}
                {differingRows(a).map((r) => (
                  <tr key={r.setting}>
                    <th className="cv-left ex-sticky" scope="row">
                      <span>{r.setting}</span>
                      {hiddenNote(r) && <small className="ex-hidden">{hiddenNote(r)}</small>}
                    </th>
                    {r.values.map((v, i) => <td key={i} className="rz-tnum">{v}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollBox>
        </>
      )}
    </section>
  )
}
