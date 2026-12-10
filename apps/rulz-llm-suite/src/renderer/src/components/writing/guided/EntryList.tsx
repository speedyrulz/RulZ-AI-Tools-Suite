import { LoaderCircle, Plus, Sparkles, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { guidedChecklist, type GuidedTemplateId } from '@shared/guided'
import { GUIDED_TEMPLATES } from '@shared/guidedTemplates'
import { ADD_LABELS, canSuggest } from '../../../lib/guidedForm'
import { useGuided } from '../../../stores/guided'
import { useNovel } from '../../../stores/novel'
import { Button, Select } from '../../ui'
import { KindIcon } from '../common'
import { JobStrip } from './JobStrip'

const LIST_HINTS: Partial<Record<GuidedTemplateId, string>> = {
  character: 'The people in your story. Add at least the main ones.',
  place: 'The places where scenes happen.',
  world: 'Rules of the world, magic, history and anything else the story must keep straight. You can skip this.',
  group: 'Families, guilds, crews and other groups. You can skip this.',
  item: 'Objects that matter to the plot. You can skip this.'
}

function firstLine(text: string): string {
  const line = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l !== '' && !l.startsWith('#'))
  return line ?? ''
}

function Suggestions({ template }: { template: GuidedTemplateId }) {
  const cards = useGuided((s) => s.cards[template])
  const error = useGuided((s) => s.cardsError[template])
  const store = useGuided.getState()
  if (error)
    return (
      <div role="alert" className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
        <p>The reply could not be used: {error.error}</p>
        {error.text && <pre className="max-h-40 overflow-auto rounded-lg bg-panel-2 p-2 font-mono text-xs break-words whitespace-pre-wrap text-body">{error.text}</pre>}
        <div className="flex gap-2">
          <Button size="sm" onClick={() => void store.suggestCards(template)}>
            Retry
          </Button>
          <Button size="sm" variant="ghost" onClick={() => store.dismissCards(template)}>
            Dismiss
          </Button>
        </div>
      </div>
    )
  if (!cards || cards.length === 0) return null
  return (
    <section aria-label="Suggestions" className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[11px] font-semibold tracking-wide text-faint uppercase">Suggestions</h3>
        <Button size="sm" variant="ghost" onClick={() => store.dismissCards(template)}>
          <X size={14} aria-hidden /> Dismiss all
        </Button>
      </div>
      <p className="text-xs text-faint">Nothing is added until you press Use and then Save.</p>
      <ul className="space-y-1.5">
        {cards.map((card) => (
          <li key={card.name} className="flex items-start gap-3 rounded-xl border border-dashed border-border bg-panel px-3 py-2">
            <div className="min-w-0 flex-1">
              <div className="text-[13px] font-medium text-muted">{card.name}</div>
              <div className="text-[13px] text-faint">{card.line}</div>
            </div>
            <Button size="sm" onClick={() => store.openNew(template, card)}>
              Use
            </Button>
          </li>
        ))}
      </ul>
    </section>
  )
}

function OtherRow({ id, name, line }: { id: string; name: string; line: string }) {
  const [template, setTemplate] = useState<GuidedTemplateId>('world')
  return (
    <li className="flex items-center gap-3 rounded-xl border border-border bg-panel px-3 py-2">
      <div className="min-w-0 flex-1">
        <div className="truncate text-[13px] font-medium">{name}</div>
        {line && <div className="truncate text-xs text-faint">{line}</div>}
      </div>
      <Select className="w-44" aria-label={`Wizard for ${name}`} value={template} onChange={(e) => setTemplate(e.target.value as GuidedTemplateId)}>
        {(['world', 'group', 'item'] as const).map((t) => (
          <option key={t} value={t}>
            {t === 'world' ? 'World and rules' : t === 'group' ? 'Groups' : 'Important items'}
          </option>
        ))}
      </Select>
      <Button size="sm" onClick={() => useGuided.getState().openWizard(template, id)}>
        Open
      </Button>
    </li>
  )
}

/** The right-hand side for a checklist item that holds entries: the entries, Add, and Suggest. */
export function EntryList({ template }: { template: GuidedTemplateId | 'other' }) {
  const state = useNovel((s) => s.state)
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const drafts = useGuided((s) => s.drafts)
  const cardsJob = useGuided((s) => s.cardsJob)
  const jobRunning = useGuided((s) => Object.values(s.jobs).some((j) => ['queued', 'waiting', 'writing'].includes(j.status)))
  const checklist = useMemo(() => (state ? guidedChecklist(state, docs, story) : null), [state, docs, story])
  if (!state || !checklist) return null
  const store = useGuided.getState()
  const item = template === 'other' ? null : checklist.items.find((i) => i.template === template)
  const ids = template === 'other' ? checklist.otherEntries : (item?.entryIds ?? [])
  const rows = ids.map((id) => state.bible.find((e) => e.id === id)).filter((e): e is NonNullable<typeof e> => !!e)
  const unsavedNew = Object.values(drafts).filter((d) => d.target.kind === 'new' && d.template === template)
  const title = template === 'other' ? 'Other entries' : (item?.label ?? GUIDED_TEMPLATES[template].label)
  return (
    <div className="mx-auto max-w-2xl space-y-4 px-6 py-6">
      <div>
        <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">{title}</h2>
        <p className="mt-1 text-[13px] text-muted">
          {template === 'other' ? 'Entries in your story bible that no wizard has claimed yet. Choose a wizard to open one in; the first Save files it there.' : LIST_HINTS[template]}
        </p>
      </div>
      {template !== 'other' && (
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={() => store.openNew(template)} disabled={!!state.blocked}>
            <Plus size={16} aria-hidden /> {ADD_LABELS[template] ?? 'Add'}
          </Button>
          {canSuggest(template) && (
            <Button onClick={() => void store.suggestCards(template)} disabled={jobRunning || !!state.blocked}>
              {cardsJob === template ? <LoaderCircle size={16} className="animate-spin" aria-hidden /> : <Sparkles size={16} aria-hidden />} Suggest
              {template === 'character' ? ' characters' : template === 'place' ? ' places' : template === 'group' ? ' groups' : ' items'}
            </Button>
          )}
        </div>
      )}
      <JobStrip />
      {template !== 'other' && <Suggestions template={template} />}
      {unsavedNew.length > 0 && (
        <ul className="space-y-1.5">
          {unsavedNew.map((d) => (
            <li key={d.key}>
              <button type="button" className="flex w-full items-center gap-3 rounded-xl border border-dashed border-border bg-panel px-3 py-2 text-left hover:bg-hover" onClick={() => useGuided.setState({ pane: { kind: 'wizard', key: d.key } })}>
                <span className="min-w-0 flex-1 truncate text-[13px] font-medium">{d.form.name.trim() || 'New entry'}</span>
                <span className="text-xs text-faint">Not saved yet</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {rows.length === 0 && unsavedNew.length === 0 ? (
        <p className="rounded-xl border border-dashed border-border px-4 py-6 text-center text-[13px] text-faint">{template === 'other' ? 'No other entries.' : 'None yet.'}</p>
      ) : template === 'other' ? (
        <ul className="space-y-1.5">
          {rows.map((e) => (
            <OtherRow key={e.id} id={e.id} name={e.name} line={firstLine(e.body)} />
          ))}
        </ul>
      ) : (
        <ul className="space-y-1.5">
          {rows.map((e) => (
            <li key={e.id}>
              <button type="button" className="flex w-full items-center gap-3 rounded-xl border border-border bg-panel px-3 py-2 text-left hover:border-border-strong hover:bg-hover" onClick={() => store.openWizard(template, e.id)}>
                <KindIcon kind={e.kind} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[13px] font-medium">{e.name}</span>
                  {firstLine(e.body) && <span className="block truncate text-xs text-faint">{firstLine(e.body)}</span>}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
