import { useEffect, useMemo, useState } from 'react'
import { versionLabel } from '../../lib/guidedScene'
import { trimContext, wordDiff } from '../../lib/wordDiff'
import { useGuidedScene } from '../../stores/guidedScene'
import { Badge, Button, Sheet } from '../ui'
import { Line, useScene } from './SceneSheet'

/** Every version of the scene: what it came from, words, time; Show makes one the active version; Compare shows a word diff against the active one. */
export function VersionsSheet() {
  const open = useGuidedScene((s) => s.versionsOpen)
  const setOpen = useGuidedScene((s) => s.setVersionsOpen)
  const view = useGuidedScene((s) => s.view)
  const texts = useGuidedScene((s) => s.texts)
  const loadText = useGuidedScene((s) => s.loadText)
  const selectVersion = useGuidedScene((s) => s.selectVersion)
  const busy = useGuidedScene((s) => s.busy)
  const [compare, setCompare] = useState<string | null>(null)
  const ix = view?.index ?? null
  const active = ix?.activeVersion ?? null
  const scene = useScene()
  const canSelect = scene?.can('selectVersion') ?? false
  useEffect(() => {
    if (!open) setCompare(null)
  }, [open])
  useEffect(() => {
    if (!compare) return
    void loadText(compare)
    if (active) void loadText(active)
  }, [compare, active, loadText])
  const a = compare ? texts[compare] : undefined
  const b = active ? texts[active] : undefined
  const parts = useMemo(() => (a !== undefined && b !== undefined ? trimContext(wordDiff(a, b)) : null), [a, b])
  const versions = ix ? [...ix.versions].reverse() : []

  return (
    <Sheet open={open && ix !== null} onOpenChange={setOpen} full title={compare ? 'Compare' : 'Versions'} description={compare ? 'The version you picked, and what the shown version changes.' : undefined}>
      <div className="mx-auto max-w-lg space-y-3 px-4 pb-6">
        {compare ? (
          <>
            <Button size="sm" variant="ghost" onClick={() => setCompare(null)}>
              Back to the versions
            </Button>
            {parts === null ? (
              <Line>Loading…</Line>
            ) : (
              <p className="rounded-2xl border border-border bg-panel p-3 text-[14.5px] leading-relaxed whitespace-pre-wrap">
                {parts.map((p, i) =>
                  p.kind === 'same' ? (
                    <span key={i}>{p.text}</span>
                  ) : p.kind === 'add' ? (
                    <ins key={i} className="rounded bg-ok/15 text-ok no-underline">
                      {p.text}
                    </ins>
                  ) : (
                    <del key={i} className="rounded bg-danger/10 text-danger">
                      {p.text}
                    </del>
                  )
                )}
              </p>
            )}
            <Line tone="faint">Red text is only in the version you picked; green text is only in the version being shown.</Line>
          </>
        ) : (
          versions.map((v) => {
            const damaged = view?.damagedParts.includes(v.id) ?? false
            const plan = v.planId ? ix?.plans.find((p) => p.id === v.planId) : undefined
            return (
              <section key={v.id} className="space-y-2 rounded-2xl border border-border bg-panel-2 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="min-w-0 flex-1 text-[14.5px] font-medium">{versionLabel(v)}</p>
                  {v.id === active && <Badge tone="accent">Shown</Badge>}
                </div>
                <p className="text-[12.5px] text-faint">
                  {[new Date(v.at).toLocaleString(), `${v.words.toLocaleString('en-US')} words`, v.modelId, plan ? `from the plan of ${new Date(plan.at).toLocaleString()}` : null].filter(Boolean).join(' · ')}
                </p>
                {damaged ? (
                  <Line tone="warn">This version could not be read.</Line>
                ) : (
                  <div className="flex gap-2">
                    {canSelect && (
                      <Button size="sm" disabled={busy || v.id === active} onClick={() => void selectVersion(v.id).then((ok) => ok && setOpen(false))}>
                        Use this version
                      </Button>
                    )}
                    <Button size="sm" variant="ghost" disabled={v.id === active || !active} onClick={() => setCompare(v.id)}>
                      Compare
                    </Button>
                  </div>
                )}
              </section>
            )
          })
        )}
        {!compare && versions.length === 0 && <Line>No versions yet.</Line>}
      </div>
    </Sheet>
  )
}
