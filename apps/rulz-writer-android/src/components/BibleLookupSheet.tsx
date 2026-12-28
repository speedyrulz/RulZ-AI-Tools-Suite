import { ChevronDown, ChevronRight } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { findScene } from '@shared/novelOutline'
import { factsFor, groupMatches, matchScene, withUnsentEntries, type LookupRow } from '../lib/bibleLookup'
import { entryPath, scenePath } from '../lib/outlineOps'
import { factLine } from '../lib/stateOps'
import { unsentDraft } from '../stores/draftSync'
import { useDrafts, useScene } from '../stores/editor'
import { useProject } from '../stores/project'
import { Badge, Input, Sheet } from './ui'

/** The story bible for the scene being written, over the text. Read-only. */
export function BibleLookupSheet({ open, onOpenChange, sceneId }: { open: boolean; onOpenChange: (open: boolean) => void; sceneId: string }) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Story bible">
      <Lookup sceneId={sceneId} />
    </Sheet>
  )
}

interface Unsent {
  /** False: the drafts could not be read. */
  readable: boolean
  /** Unsent file text of entries, by id. */
  entries: Record<string, string>
  /** Entries with other unsent text that is not used (see the Projects page). */
  leftOut: Set<string>
  /** Unsent text of the scene, for when it is not open. */
  scene: string | null
}

/** Only mounted while the sheet is shown, so nothing is matched or read before that. */
function Lookup({ sceneId }: { sceneId: string }) {
  const state = useProject((s) => s.state)
  const buffer = useScene((s) => s.buffer)
  const version = useDrafts((s) => s.version)
  const [unsent, setUnsent] = useState<Unsent | null>(null)
  const [filter, setFilter] = useState('')
  const [openId, setOpenId] = useState<string | null>(null)
  const scene = state ? findScene(state.outline, sceneId)?.scene : undefined
  const path = scene ? scenePath(scene) : ''
  const open = !!buffer && buffer.folder === state?.folder && buffer.path === path

  useEffect(() => {
    if (!state) return
    let shown = true
    const { folder, bible } = state
    const projectId = state.project?.id
    void Promise.all([unsentDraft(folder, path, projectId), ...bible.map((e) => unsentDraft(folder, entryPath(e.id), projectId))]).then(([own, ...found]) => {
      if (!shown) return
      const entries: Record<string, string> = {}
      const leftOut = new Set<string>()
      found.forEach((f, i) => {
        if (f.draft) entries[bible[i].id] = f.draft.text
        if (f.leftOut) leftOut.add(bible[i].id)
      })
      setUnsent({ readable: own.readable, entries, leftOut, scene: own.draft?.text ?? null })
    })
    return () => {
      shown = false
    }
  }, [state, path, version])

  const text = open ? buffer.text : (unsent?.scene ?? null)
  const merged = useMemo(() => withUnsentEntries(state?.bible ?? [], unsent?.entries ?? {}), [state, unsent])
  // (Not before the unsent text is known: nothing is shown until then, and all of it would be matched again.)
  const matches = useMemo(() => (scene && unsent ? matchScene(merged.entries, scene, text ?? '') : null), [merged, scene, text, unsent])
  const found = useMemo(() => (matches ? groupMatches(merged.entries, matches, filter) : null), [merged, matches, filter])
  if (!state || !scene || !found || !unsent) return null

  const problem = state.state.problem
  const known = { ...state, bible: merged.entries }
  const groups: [string, LookupRow[]][] = [
    ['In this scene', found.scene],
    ['Kept', found.kept],
    ['Always', found.always],
    ['Not in this scene', found.other]
  ]
  const nothing = groups.every(([, rows]) => rows.length === 0)

  return (
    <div className="space-y-4 px-4 pb-4">
      <p className="truncate text-[13px] text-muted">{scene.title}</p>
      <Input type="search" aria-label="Find in the story bible" placeholder="Find by name" value={filter} onChange={(e) => setFilter(e.target.value)} />
      {!unsent.readable && <p className="text-[13px] text-warn">The unsent text kept on this phone could not be read, so changes you made here may be missing.</p>}
      {text === null && <p className="text-[13px] text-warn">The scene’s text isn’t open, so only its plan is looked at.</p>}
      {problem && <p className="text-[13px] text-warn">The tracked state can’t be read, so no facts are shown: {problem}</p>}
      {nothing && (
        <p className="py-6 text-center text-[14px] text-faint">
          {state.bible.length === 0 ? 'The story bible is empty.' : filter.trim() ? 'No entry has that name.' : 'Nothing from the story bible is in this scene yet.'}
        </p>
      )}
      {groups.map(([title, rows]) =>
        rows.length === 0 ? null : (
          <section key={title} className="rounded-2xl border border-border bg-panel p-1.5">
            <h2 className="px-3 pt-2 pb-1 text-[13px] font-medium tracking-wide text-faint uppercase">{title}</h2>
            {rows.map(({ entry, why }) => {
              const shown = openId === entry.id
              const facts = shown && !problem ? factsFor(known, sceneId, entry.id) : []
              return (
                <div key={entry.id}>
                  <button className="flex w-full items-center gap-2 rounded-xl px-3 py-2.5 text-left active:bg-hover" aria-expanded={shown} onClick={() => setOpenId(shown ? null : entry.id)}>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[15px] font-medium">{entry.name}</span>
                      {why && why !== title && <span className="block truncate text-[12.5px] text-faint">{why}</span>}
                    </span>
                    {merged.unsent.has(entry.id) && <Badge tone="warn">Not on your computer yet</Badge>}
                    {shown ? <ChevronDown size={18} className="shrink-0 text-muted" aria-hidden /> : <ChevronRight size={18} className="shrink-0 text-muted" aria-hidden />}
                  </button>
                  {shown && (
                    <div className="space-y-3 px-3 pb-3">
                      <p className="text-[14px] leading-relaxed break-words whitespace-pre-wrap text-body">{entry.body.trim() || 'This entry has no text.'}</p>
                      {facts.length > 0 && (
                        <ul className="space-y-1 text-[13.5px] text-muted">
                          {facts.map((f) => (
                            <li key={f.id}>{factLine(f, merged.entries)}</li>
                          ))}
                        </ul>
                      )}
                      {unsent.leftOut.has(entry.id) && <p className="text-[12.5px] text-faint">Other unsent text of this entry is listed on the Projects page.</p>}
                    </div>
                  )}
                </div>
              )
            })}
          </section>
        )
      )}
    </div>
  )
}
