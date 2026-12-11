import { useEffect, useMemo, useState } from 'react'
import { versionDetails, versionReadable, versionTitle, wordDiff } from '../../../lib/guidedSceneView'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Badge, Button } from '../../ui'
import { Section } from './SceneParts'

function CompareView({ otherId, activeId }: { otherId: string; activeId: string }) {
  const [texts, setTexts] = useState<{ a: string; b: string } | null | undefined>(undefined)
  useEffect(() => {
    let live = true
    setTexts(undefined)
    const s = useGuidedScene.getState()
    void Promise.all([s.versionText(otherId), s.versionText(activeId)]).then(([a, b]) => live && setTexts(a !== null && b !== null ? { a, b } : null))
    return () => {
      live = false
    }
  }, [otherId, activeId])
  const runs = useMemo(() => (texts ? wordDiff(texts.a, texts.b) : []), [texts])
  if (texts === undefined) return <p className="text-[13px] text-muted">Reading both versions.</p>
  if (texts === null) return <p className="text-[13px] text-danger-text">One of the versions could not be read.</p>
  return (
    <p className="max-h-72 overflow-auto rounded-lg border border-border p-3 text-[13px] break-words whitespace-pre-wrap">
      {runs.map((r, i) =>
        r.kind === 'same' ? (
          <span key={i}>{r.text}</span>
        ) : r.kind === 'del' ? (
          <del key={i} className="bg-danger-bg text-danger-text">
            {r.text}
          </del>
        ) : (
          <ins key={i} className="bg-ok/15 no-underline">
            {r.text}
          </ins>
        )
      )}
    </p>
  )
}

/** Every version, newest first: the active one, its details, Use this version and Compare with the one in use. */
export function VersionsPanel() {
  const view = useGuidedScene((s) => s.view)
  const calling = useGuidedScene((s) => s.calling)
  const can = useSceneCan()
  const [comparing, setComparing] = useState<string | null>(null)
  const ix = view?.index
  if (!view || !ix || ix.versions.length < 2) return null
  const off = calling > 0
  const store = useGuidedScene.getState()
  const versions = [...ix.versions].reverse()
  return (
    <Section title="Versions" hint="Each draft, edit and accepted change is kept. Use this version makes it the one you review.">
      <ul className="space-y-2">
        {versions.map((v) => {
          const active = v.id === ix.activeVersion
          const readable = versionReadable(view, v.id)
          return (
            <li key={v.id} className="space-y-1.5 rounded-lg border border-border p-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[13px] font-medium">{versionTitle(v)}</span>
                {active && <Badge tone="accent">In use</Badge>}
                {ix.approved?.versionId === v.id && <Badge tone="ok">Approved</Badge>}
                {!readable && <Badge tone="danger">Damaged</Badge>}
                <span className="flex-1" />
                {!active && (
                  <>
                    <Button size="sm" variant="ghost" disabled={!readable || !ix.activeVersion} onClick={() => setComparing(comparing === v.id ? null : v.id)}>
                      {comparing === v.id ? 'Hide compare' : 'Compare'}
                    </Button>
                    {can.selectVersion && (
                      <Button size="sm" disabled={off || !readable} onClick={() => void store.selectVersion(v.id)}>
                        Use this version
                      </Button>
                    )}
                  </>
                )}
              </div>
              <p className="text-xs text-faint">{versionDetails(v, ix.plans).join(' · ')}</p>
              {comparing === v.id && ix.activeVersion && <CompareView otherId={v.id} activeId={ix.activeVersion} />}
            </li>
          )
        })}
      </ul>
    </Section>
  )
}
