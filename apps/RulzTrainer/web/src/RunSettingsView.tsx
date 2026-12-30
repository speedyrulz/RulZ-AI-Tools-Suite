import { useEffect, useMemo, useState } from 'react'
import * as I from './icons'
import { useKept } from './kept'
import { getJson } from './api'
import { CheckBox } from './ui'
import { useRunRoute } from './useRuns'
import type { ConfigAnswer } from './runTypes'
import { FoldCard, foldSlug } from './FoldCard'

interface SchemaSetting {
  key: string
  label: string
  section: string
  section_order: number
  order: number
  default?: unknown
}

interface Schema {
  settings: SchemaSetting[]
}

let schemaCache: Promise<Schema> | null = null

function loadSchema(): Promise<Schema> {
  schemaCache ??= getJson<Schema>('/api/v1/schema').catch((e: unknown) => {
    schemaCache = null
    throw e
  })
  return schemaCache
}

export function valueText(v: unknown): string {
  if (v == null) return 'none'
  if (typeof v === 'boolean') return v ? 'on' : 'off'
  if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString('en-US') : String(Number(v.toPrecision(6)))
  if (typeof v === 'string') return v === '' ? '(empty)' : v
  if (Array.isArray(v) && v.every((x) => x === null || typeof x !== 'object')) return v.length ? v.map(valueText).join(', ') : '(empty)'
  return JSON.stringify(v)
}

export interface SettingRow {
  key: string
  label: string
  section: string
  value: string
  def: string
  changed: boolean
}

/** The Train page's layout group "Summary panel" (job name, output folder) is called this in a run's settings. */
export function runSectionTitle(section: string): string {
  return section === 'Summary panel' ? 'Job and output folder' : section
}

/** The run's settings as rows: the labels and order from the schema, the ones that differ from the defaults marked. */
export function settingRows(cfg: ConfigAnswer, schema: Schema | null): SettingRow[] {
  const bySchema = new Map((schema?.settings ?? []).map((s) => [s.key, s]))
  const changed = new Set(cfg.changed)
  const rows = Object.keys(cfg.config).map((key, i) => {
    const s = bySchema.get(key)
    return {
      row: {
        key, label: s?.label || key, section: runSectionTitle(s?.section ?? 'Other'), value: valueText(cfg.config[key]), def: s ? valueText(s.default) : '', changed: changed.has(key)
      },
      order: [s?.section_order ?? 99, s?.order ?? 1000 + i]
    }
  })
  rows.sort((a, b) => a.order[0] - b.order[0] || a.order[1] - b.order[1])
  return rows.map((r) => r.row)
}

export function RunSettingsView({ id, state }: { id: string; state: string }) {
  const cfg = useRunRoute<ConfigAnswer>(id, '/config', true, false)
  const [schema, setSchema] = useState<Schema | null>(null)
  const [schemaDone, setSchemaDone] = useState(false)
  const [all, setAll] = useKept(`run:${id}:settings:all`, false)
  useEffect(() => {
    let dead = false
    loadSchema().then((s) => { if (!dead) { setSchema(s); setSchemaDone(true) } }, () => { if (!dead) setSchemaDone(true) })
    return () => { dead = true }
  }, [])
  const rows = useMemo(() => (cfg.data ? settingRows(cfg.data, schema) : []), [cfg.data, schema])
  if (!cfg.loaded || (!schemaDone && cfg.data)) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>Loading the settings.</span></div>
  if (cfg.error && !cfg.data) return <div className="rp-empty rp-empty--page"><I.Error className="rz-icon" aria-hidden /><span>The settings could not be read: {cfg.error}</span></div>
  if (!cfg.data || !rows.length) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>{state === 'queued' ? 'This waiting run has no saved settings yet.' : 'This run kept no settings.'}</span></div>
  const shown = all ? rows : rows.filter((r) => r.changed)
  const sections = [...new Set(shown.map((r) => r.section))]
  return (
    <div className="rs">
      <div className="rs-bar">
        <span className="rz-muted rp-small">{all ? `All ${rows.length} settings` : `${shown.length} of ${rows.length} settings differ from the defaults`}</span>
        <span className="grow" />
        <label className="rz-check"><CheckBox checked={all} onChange={() => setAll(!all)} label="Show all settings" /><span className="rz-check__label">Show all settings</span></label>
      </div>
      {cfg.data.missing.length > 0 && <p className="cv-hint"><I.Info className="rz-icon" aria-hidden /> The record did not keep {cfg.data.missing.length} {cfg.data.missing.length === 1 ? 'setting' : 'settings'}; they are not listed.</p>}
      {!shown.length && <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>Every setting of this run is the default.</span></div>}
      {sections.map((sec) => (
        <FoldCard key={sec} fold={`settings:${foldSlug(sec)}`} title={sec} className="cv-sec">
          <dl className="rs-list">
            {shown.filter((r) => r.section === sec).map((r) => (
              <div key={r.key} className={`rs-row${r.changed ? ' rs-row--changed' : ''}`}>
                <dt title={r.key}>{r.label}</dt>
                <dd className="rz-tnum">{r.value}{r.changed && r.def ? <span className="rz-faint"> (default: {r.def === '(empty)' ? 'empty' : r.def})</span> : null}</dd>
              </div>
            ))}
          </dl>
        </FoldCard>
      ))}
    </div>
  )
}
