import { ArrowDown, ArrowUp, LoaderCircle, UserPlus, X } from 'lucide-react'
import { storySize } from '@shared/guidedPlan'
import type { GuidedScenesProposal } from '@shared/guided'
import type { NovelChapter } from '@shared/novel'
import { formatNumber } from '../../../lib/format'
import { missingNames, scenesCardNotes } from '../../../lib/guidedPlanView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useNovel } from '../../../stores/novel'
import { Button, Field, IconButton, Input, Select, Textarea } from '../../ui'
import { timeLabel } from '../common'
import { CardNotes } from './ChaptersProposal'

/**
 * A scene list a planning job made for one chapter: every scene editable (title, beats, point of view, who is present),
 * with Move and Remove, and Accept, Reject and Try again. Edits stay on this screen until Accept; plan.json keeps the list as
 * the model wrote it.
 */
export function ScenesProposal({ proposal, chapter, chapterNo }: { proposal: GuidedScenesProposal; chapter: NovelChapter; chapterNo: number }) {
  const e = useGuidedPlan((s) => s.edits[proposal.id])
  const applying = useGuidedPlan((s) => !!s.applying[proposal.id])
  const note = useGuidedPlan((s) => s.notes[proposal.id])
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const damaged = useGuided((s) => !!s.planDamaged)
  const setup = useGuided((s) => s.story?.setup)
  const bible = useNovel((s) => s.state?.bible)
  const store = useGuidedPlan.getState()
  const items = e && e.kind === 'scenes' ? e.items : proposal.scenes
  const characters = (bible ?? []).filter((x) => x.kind === 'character').sort((a, b) => a.name.localeCompare(b.name))
  const known = new Set((bible ?? []).map((x) => x.id))
  const target = setup ? storySize(setup).wordsPerScene : null
  const off = applying || damaged
  const notes = scenesCardNotes(proposal, chapter)
  return (
    <section className="space-y-3 rounded-xl border border-dashed border-border-strong bg-panel p-4" aria-label={`Planned scenes for chapter ${chapterNo}`}>
      <div className="space-y-0.5">
        <h3 className="text-[13px] font-semibold">
          Planned scenes for chapter {chapterNo}: {chapter.title}
        </h3>
        <p className="text-xs text-faint">Made {timeLabel(proposal.at)}. Nothing is in your story until you press Accept.</p>
        {proposal.note && <p className="text-xs text-faint">Your note: {proposal.note}</p>}
        {notes.map((n, i) => (
          <p key={i} className="text-xs text-warn-text">
            {n}
            {proposal.staleBasis && n === proposal.staleBasis && (
              <>
                {' '}
                <button type="button" className="text-link hover:underline" disabled={off || busy} onClick={() => void store.tryAgain(proposal)}>
                  Plan again
                </button>
              </>
            )}
          </p>
        ))}
      </div>
      {items.length === 0 && <p className="text-[13px] text-muted">Every scene was removed. Reject the list, or press Try again.</p>}
      <ol className="space-y-2">
        {items.map((s, i) => {
          const names = missingNames(s)
          return (
            <li key={s.key} className="space-y-2 rounded-lg border border-border bg-panel-2 p-3">
              <div className="flex items-center gap-1">
                <span className="shrink-0 text-xs text-faint tabular-nums">{i + 1}.</span>
                <Input aria-label={`Title of planned scene ${i + 1}`} value={s.title} disabled={off} onChange={(ev) => store.editScene(proposal, s.key, { title: ev.target.value })} />
                <IconButton size="sm" label="Move up" disabled={off || i === 0} onClick={() => store.moveCard(proposal, i, -1)}>
                  <ArrowUp size={14} />
                </IconButton>
                <IconButton size="sm" label="Move down" disabled={off || i === items.length - 1} onClick={() => store.moveCard(proposal, i, 1)}>
                  <ArrowDown size={14} />
                </IconButton>
                <IconButton size="sm" label="Remove" disabled={off} onClick={() => store.removeCard(proposal, i)}>
                  <X size={14} />
                </IconButton>
              </div>
              <Field label="Beats">
                <Textarea aria-label={`Beats of planned scene ${i + 1}`} rows={3} value={s.beats} disabled={off} onChange={(ev) => store.editScene(proposal, s.key, { beats: ev.target.value })} />
              </Field>
              <div className="grid grid-cols-2 gap-3">
                <Field label="Point of view">
                  <Select aria-label={`Point of view of planned scene ${i + 1}`} value={s.pov ?? ''} disabled={off} onChange={(ev) => store.setPov(proposal, s.key, ev.target.value || null)}>
                    <option value="">No one in particular</option>
                    {s.pov && !known.has(s.pov) && <option value={s.pov}>{s.pov} (no such entry)</option>}
                    {characters.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Target length">
                  <p className="pt-1.5 text-[13px] text-body">{target ? `About ${formatNumber(target)} words` : 'From the story size'}</p>
                </Field>
              </div>
              {characters.length > 0 && (
                <Field label="Present">
                  <div className="flex flex-wrap gap-x-4 gap-y-1">
                    {characters.map((c) => (
                      <label key={c.id} className="flex items-center gap-2 text-[13px]">
                        <input type="checkbox" disabled={off} checked={s.present.includes(c.id)} onChange={() => store.togglePresent(proposal, s.key, c.id)} />
                        {c.name}
                      </label>
                    ))}
                  </div>
                </Field>
              )}
              {names.length > 0 && (
                <div className="flex flex-wrap items-center gap-2 text-xs text-faint">
                  <span>Not in the story bible: {names.join(', ')}</span>
                  {names.map((n) => (
                    <Button key={n} size="sm" variant="ghost" onClick={() => useGuided.getState().openNew('character', { name: n, line: '' })}>
                      <UserPlus size={14} aria-hidden /> Add character {n}
                    </Button>
                  ))}
                </div>
              )}
            </li>
          )
        })}
      </ol>
      <CardNotes id={proposal.id} warnings={proposal.warnings} />
      <div className="flex flex-wrap gap-2">
        <Button variant="primary" disabled={off || items.length === 0} onClick={() => void store.apply(proposal)}>
          {applying && <LoaderCircle size={16} className="animate-spin" aria-hidden />} Accept
        </Button>
        {note?.canForce && (
          <Button disabled={off} onClick={() => void store.apply(proposal, { force: true })}>
            Replace anyway
          </Button>
        )}
        <Button disabled={off} onClick={() => void store.reject(proposal)}>
          Reject
        </Button>
        <Button variant="ghost" disabled={off || busy} onClick={() => void store.tryAgain(proposal)}>
          Try again
        </Button>
      </div>
    </section>
  )
}
