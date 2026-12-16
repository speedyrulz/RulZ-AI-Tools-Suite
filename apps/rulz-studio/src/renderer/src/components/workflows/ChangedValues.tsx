import type { LibraryItem } from '@shared/types'
import { useEffect, useState } from 'react'
import { splitFile } from '../../lib/format'
import { changedRows } from '../../lib/workflows'
import { snapshotForm } from '../../stores/workflows'

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[120px_1fr] gap-3 py-1.5 text-[13px]">
      <dt className="text-faint">{label}</dt>
      <dd className="min-w-0 break-words text-body">{children}</dd>
    </div>
  )
}

/**
 * The settings of a picture a workflow made: the workflow's name, the files it used, and (when the form can be read
 * from the saved snapshot) the values that differ from the workflow, under their field names. Without the form, only
 * the facts the picture itself holds.
 */
export function WorkflowSettingsRows({ item }: { item: LibraryItem }) {
  const saved = item.settings.workflow
  const [rows, setRows] = useState<{ label: string; value: string }[] | null>(null)
  useEffect(() => {
    setRows(null)
    if (!saved) return
    let live = true
    void snapshotForm(saved.snapshot).then((r) => {
      if (live) setRows(r ? changedRows(saved, r.form, r.layout) : [])
    })
    return () => {
      live = false
    }
  }, [item.id, saved?.snapshot])
  if (!saved) return null
  // Model files are listed by name only: the keys of the copies in a workflow picture are not for people.
  const models = Object.values(item.settings.models)
  return (
    <>
      {models.length > 0 && (
        <Row label="Models">
          <ul className="space-y-0.5">
            {models.map((file) => (
              <li key={file} title={file}>
                {splitFile(file).name}
              </li>
            ))}
          </ul>
        </Row>
      )}
      {item.settings.loras.length > 0 && (
        <Row label="LoRAs">
          <ul className="space-y-1">
            {item.settings.loras.map((l) => (
              <li key={l.file}>
                {splitFile(l.file).name} <span className="text-faint tabular-nums">at {l.strength}</span>
              </li>
            ))}
          </ul>
        </Row>
      )}
      {rows?.map((r) => (
        <Row key={r.label + r.value} label={r.label}>
          {r.value}
        </Row>
      ))}
    </>
  )
}
