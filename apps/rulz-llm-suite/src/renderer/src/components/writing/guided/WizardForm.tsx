import { ArrowLeft, CircleCheck, FileText, LoaderCircle, MessageCircleQuestion, Save, Sparkles, TriangleAlert, Wand2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { GUIDED_SIZE_KEYS, GUIDED_SIZE_LABELS, GUIDED_SIZE_LIMITS, type GuidedLength, type GuidedPlanning } from '@shared/guided'
import { GUIDED_TEMPLATES, type GuidedEndingChoice, type GuidedField } from '@shared/guidedTemplates'
import {
  ENDING_LABELS,
  LENGTH_LABELS,
  PLANNING_LABELS,
  emptyFieldIds,
  isDirty,
  longSceneNote,
  needsName,
  sceneHints,
  scenesAreOwn,
  scenesProblem,
  shownSize,
  sizeProblem
} from '../../../lib/guidedForm'
import { cn } from '../../../lib/format'
import { activeJobOf, activePlanJobOf, useGuided, type GuidedDraft } from '../../../stores/guided'
import { useNovel } from '../../../stores/novel'
import { Button, Field, Input, Select, Textarea } from '../../ui'
import { JobStrip } from './JobStrip'
import { StorySettings } from './StorySettings'

const LIST_LABEL = { character: 'Characters', place: 'Places', world: 'World and rules', group: 'Groups', item: 'Important items' } as const

/** One field: label, hint, the input, the greyed suggestion under it, and the Options list. */
function FieldBlock({ d, field, busy }: { d: GuidedDraft; field: GuidedField; busy: boolean }) {
  const store = useGuided.getState()
  const id = `${d.key}-${field.id}`
  const value = d.form.values[field.id] ?? ''
  const suggestion = d.aids.suggestions[field.id]
  const options = d.aids.options[field.id]
  const locked = d.readOnly || d.saving
  const isEnding = d.template === 'overview' && field.id === 'ending'
  return (
    <div className="space-y-1.5">
      <div className="flex items-end justify-between gap-2">
        <div className="min-w-0">
          <label htmlFor={id} className="text-[13px] font-medium">
            {field.label}
          </label>
          <div className="text-xs text-faint">{field.hint}</div>
        </div>
        <Button size="sm" variant="ghost" disabled={busy || locked} onClick={() => void store.assist(d.key, 'options', { fieldId: field.id })} aria-label={`Options for ${field.label}`}>
          <Sparkles size={14} aria-hidden /> Options
        </Button>
      </div>
      {isEnding && (
        <Select aria-label="How it ends" value={d.form.endingChoice ?? ''} disabled={locked} onChange={(e) => store.setForm(d.key, { endingChoice: (e.target.value || null) as GuidedEndingChoice | null })}>
          <option value="">Not said</option>
          {(Object.keys(ENDING_LABELS) as GuidedEndingChoice[]).map((c) => (
            <option key={c} value={c}>
              {ENDING_LABELS[c]}
            </option>
          ))}
        </Select>
      )}
      {field.size === 'line' ? (
        <Input id={id} value={value} disabled={locked} onChange={(e) => store.setField(d.key, field.id, e.target.value)} />
      ) : (
        <Textarea id={id} rows={4} value={value} disabled={locked} onChange={(e) => store.setField(d.key, field.id, e.target.value)} />
      )}
      {suggestion !== undefined && (
        <div className="space-y-1.5 rounded-lg border border-dashed border-border bg-panel px-3 py-2" aria-label={`Suggestion for ${field.label}`}>
          <p className="text-[13px] whitespace-pre-wrap text-faint">{suggestion}</p>
          <div className="flex gap-2">
            <Button size="sm" onClick={() => store.useSuggestion(d.key, field.id)} disabled={locked}>
              Use
            </Button>
            <Button size="sm" variant="ghost" onClick={() => store.dismissSuggestion(d.key, field.id)}>
              Dismiss
            </Button>
          </div>
        </div>
      )}
      {options && options.length > 0 && (
        <div className="space-y-1.5" aria-label={`Options for ${field.label}`}>
          {options.map((o, i) => (
            <div key={i} className="flex items-start gap-3 rounded-lg border border-dashed border-border bg-panel px-3 py-2">
              <p className="min-w-0 flex-1 text-[13px] whitespace-pre-wrap text-faint">{o}</p>
              <Button size="sm" onClick={() => store.useOption(d.key, field.id, o)} disabled={locked}>
                Use
              </Button>
            </div>
          ))}
          <Button size="sm" variant="ghost" onClick={() => store.dismissOptions(d.key, field.id)}>
            Dismiss options
          </Button>
        </div>
      )}
    </div>
  )
}

function InterviewPanel({ d, busy }: { d: GuidedDraft; busy: boolean }) {
  const store = useGuided.getState()
  const qs = d.aids.questions
  if (!qs) return null
  return (
    <section className="space-y-3 rounded-xl border border-border bg-panel p-4" aria-label="Interview">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[13px] font-semibold">A few questions</h3>
        <Button size="sm" variant="ghost" onClick={() => store.dismissInterview(d.key)}>
          <X size={14} aria-hidden /> Close
        </Button>
      </div>
      <p className="text-xs text-faint">Answer what you can; leave the rest empty. Then the empty fields are filled from your answers as suggestions.</p>
      {qs.map((q, i) => (
        <div key={i} className="space-y-1.5">
          <label htmlFor={`${d.key}-q${i}`} className="text-[13px]">
            {q.question}
          </label>
          <Textarea id={`${d.key}-q${i}`} rows={2} value={d.aids.answers[i] ?? ''} onChange={(e) => store.setAnswer(d.key, i, e.target.value)} />
          {q.suggestion && (
            <button type="button" className="text-left text-xs text-faint hover:text-text" onClick={() => store.useAnswerSuggestion(d.key, i)}>
              Suggested answer: {q.suggestion} <span className="text-link">Use it</span>
            </button>
          )}
        </div>
      ))}
      <Button disabled={busy} onClick={() => void store.submitInterview(d.key)}>
        <Sparkles size={16} aria-hidden /> Fill from my answers
      </Button>
    </section>
  )
}

function DescribeStyle({ d, busy }: { d: GuidedDraft; busy: boolean }) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')
  const store = useGuided.getState()
  if (!open)
    return (
      <Button disabled={busy || d.readOnly} onClick={() => setOpen(true)}>
        <FileText size={16} aria-hidden /> Describe my style
      </Button>
    )
  return (
    <div className="w-full space-y-2 rounded-xl border border-border bg-panel p-4">
      <label htmlFor={`${d.key}-paste`} className="text-[13px] font-medium">
        Paste some of your own writing
      </label>
      <p className="text-xs text-faint">About 3,000 words at most. The model describes how it reads and offers the result as suggestions for the empty fields.</p>
      <Textarea id={`${d.key}-paste`} rows={6} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="flex gap-2">
        <Button
          disabled={busy || text.trim() === ''}
          onClick={() => {
            void store.assist(d.key, 'describeStyle', { pasted: text })
            setOpen(false)
          }}
        >
          <Sparkles size={16} aria-hidden /> Describe my style
        </Button>
        <Button variant="ghost" onClick={() => setOpen(false)}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

export function WizardForm({ draftKey }: { draftKey: string }) {
  const d = useGuided((s) => s.drafts[draftKey])
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const focusField = useGuided((s) => s.focusField)
  const storyRev = useGuided((s) => s.story?.rev ?? null)
  const scenesWritten = useNovel((s) => (s.state ? Object.values(s.state.words).some((n) => n > 0) : false))
  const blocked = useNovel((s) => s.state?.blocked ?? null)
  const ready = !!d && !d.loading && !d.loadError
  // Fix it and Open name a field: scroll to it and focus it once the form is shown.
  useEffect(() => {
    if (!ready || !focusField || focusField.key !== draftKey) return
    const el = document.getElementById(`${draftKey}-${focusField.fieldId}`)
    if (el) {
      el.scrollIntoView({ block: 'center' })
      el.focus()
    }
    useGuided.getState().clearFocusField()
  }, [ready, focusField, draftKey])
  if (!d) return null
  const store = useGuided.getState()
  const tpl = GUIDED_TEMPLATES[d.template]
  const isOverview = d.template === 'overview'
  const isStyle = d.template === 'style'
  const named = needsName(d.template)
  const dirty = isDirty(d.template, d.form, d.saved)
  const locked = d.readOnly || d.saving || !!blocked
  const empty = emptyFieldIds(d.template, d.form, d.saved)
  const noName = named && d.form.name.trim() === ''
  const back = named ? LIST_LABEL[d.template as keyof typeof LIST_LABEL] : null

  if (d.loading) return <div className="flex h-full items-center justify-center gap-2 text-[13px] text-faint"><LoaderCircle size={16} className="animate-spin" aria-hidden /> Opening…</div>
  if (d.loadError)
    return (
      <div className="mx-auto max-w-2xl space-y-3 px-6 py-8">
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
          <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> <span>This could not be opened: {d.loadError}</span>
        </div>
        <Button onClick={() => void store.reloadDraft(d.key)}>Try again</Button>
      </div>
    )

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-2xl space-y-5 px-6 py-6">
          <div className="space-y-1">
            {back && (
              <button type="button" className="inline-flex items-center gap-1 text-xs text-muted hover:text-text" onClick={() => store.openList(d.template)}>
                <ArrowLeft size={14} aria-hidden /> {back}
              </button>
            )}
            <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">{named ? (d.saved.name || d.form.name || `New ${tpl.label.toLowerCase()}`) : tpl.label}</h2>
          </div>

          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="AI help">
            <Button disabled={busy || locked || empty.length === 0} onClick={() => void store.assist(d.key, 'fill')} title={empty.length === 0 ? 'Every field already has text.' : undefined}>
              <Wand2 size={16} aria-hidden /> Fill empty fields
            </Button>
            <Button disabled={busy || locked || empty.length === 0} onClick={() => void store.assist(d.key, 'interview')}>
              <MessageCircleQuestion size={16} aria-hidden /> Interview me
            </Button>
            {isStyle && (
              <Button disabled={busy || locked} onClick={() => void store.assist(d.key, 'sample')}>
                <FileText size={16} aria-hidden /> Show me a sample
              </Button>
            )}
            {isStyle && <DescribeStyle d={d} busy={busy || locked} />}
            {Object.keys(d.aids.suggestions).length > 0 && (
              <Button variant="outline" disabled={locked} onClick={() => store.useAllSuggestions(d.key)}>
                Use all
              </Button>
            )}
          </div>
          <JobStrip />

          {d.jobError && (
            <div role="alert" className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
              <p>The reply could not be used: {d.jobError.error}</p>
              {d.jobError.text && <pre className="max-h-48 overflow-auto rounded-lg bg-panel-2 p-2 font-mono text-xs break-words whitespace-pre-wrap text-body">{d.jobError.text}</pre>}
              <div className="flex gap-2">
                <Button size="sm" onClick={() => void store.retryAssist(d.key)} disabled={busy}>
                  Retry
                </Button>
                <Button size="sm" variant="ghost" onClick={() => store.dismissJobError(d.key)}>
                  Dismiss
                </Button>
              </div>
            </div>
          )}
          {blocked && (
            <div role="alert" className="flex items-start gap-2 rounded-xl border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
              <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> <span>{blocked} The project is read-only until that file is fixed.</span>
            </div>
          )}
          {d.readOnly && <p className="rounded-xl border border-border bg-panel-2 px-3 py-2 text-[13px] text-body">This file is not valid UTF-8, so it is shown read-only and is never saved.</p>}

          <InterviewPanel d={d} busy={busy} />
          {d.aids.sample !== null && (
            <section className="space-y-2 rounded-xl border border-border bg-panel p-4" aria-label="Sample">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[13px] font-semibold">Sample in this style</h3>
                <Button size="sm" variant="ghost" onClick={() => store.dismissSample(d.key)}>
                  <X size={14} aria-hidden /> Close
                </Button>
              </div>
              <p className="text-[13px] leading-relaxed whitespace-pre-wrap text-body">{d.aids.sample}</p>
              <p className="text-xs text-faint">Not saved anywhere. Change the style fields and ask for another sample.</p>
            </section>
          )}

          {named && (
            <Field label="Name">
              <Input aria-label="Name" value={d.form.name} disabled={locked} placeholder={d.template === 'character' ? 'For example Mara Voss' : undefined} onChange={(e) => store.setForm(d.key, { name: e.target.value })} />
            </Field>
          )}
          {isOverview && (
            <Field label="Title" hint="Also the title of the project">
              <Input aria-label="Title" value={d.form.title} disabled={locked} onChange={(e) => store.setForm(d.key, { title: e.target.value })} />
            </Field>
          )}

          {tpl.fields.map((f) => (
            <FieldBlock key={f.id} d={d} field={f} busy={busy} />
          ))}

          {isOverview && (
            <section className="space-y-4 rounded-xl border border-border bg-panel p-4" aria-label="Story settings">
              <h3 className="text-[11px] font-semibold tracking-wide text-faint uppercase">Story settings</h3>
              <Field label="Point of view and tense" hint="Sent with the style">
                <Input aria-label="Point of view and tense" value={d.form.povTense} disabled={locked} placeholder="Close third, past tense" onChange={(e) => store.setForm(d.key, { povTense: e.target.value })} />
              </Field>
              <Field label="Story length">
                <Select aria-label="Story length" value={d.form.length} disabled={locked} onChange={(e) => store.setLength(d.key, e.target.value as GuidedLength)}>
                  {(Object.keys(LENGTH_LABELS) as GuidedLength[]).map((k) => (
                    <option key={k} value={k}>
                      {LENGTH_LABELS[k]}
                    </option>
                  ))}
                </Select>
              </Field>
              <div className="space-y-1.5" role="group" aria-label="Story size">
                <div className="grid grid-cols-3 gap-3">
                  {GUIDED_SIZE_KEYS.map((key) => {
                    if (key === 'scenesPerChapter') {
                      const problem = scenesProblem(d.form)
                      const hints = sceneHints(d.form.length)
                      const [min, max] = GUIDED_SIZE_LIMITS.scenesPerChapter
                      const own = scenesAreOwn(d.form)
                      const hintId = `${d.key}-size-scenes-hint`
                      return (
                        <div key={key} className="space-y-1" role="group" aria-label={GUIDED_SIZE_LABELS[key]}>
                          <div className="flex items-baseline justify-between gap-2">
                            <span className="text-[13px]">{GUIDED_SIZE_LABELS[key]}</span>
                            {own && (
                              <button type="button" className="text-[11px] text-link hover:underline disabled:opacity-45" disabled={locked} onClick={() => store.resetScenes(d.key)}>
                                Use default
                              </button>
                            )}
                          </div>
                          <div className="flex items-center gap-2">
                            <Input
                              id={`${d.key}-size-scenes-from`}
                              aria-label="Scenes per chapter, from"
                              inputMode="numeric"
                              className="tabular-nums"
                              value={d.form.scenes.from}
                              placeholder={`From ${hints.from}`}
                              disabled={locked}
                              aria-invalid={problem ? true : undefined}
                              aria-describedby={hintId}
                              onChange={(e) => store.setScenes(d.key, 'from', e.target.value)}
                            />
                            <span className="text-[11px] text-faint">to</span>
                            <Input
                              id={`${d.key}-size-scenes-to`}
                              aria-label="Scenes per chapter, to"
                              inputMode="numeric"
                              className="tabular-nums"
                              value={d.form.scenes.to}
                              placeholder={`To ${hints.to}`}
                              disabled={locked}
                              aria-invalid={problem ? true : undefined}
                              aria-describedby={hintId}
                              onChange={(e) => store.setScenes(d.key, 'to', e.target.value)}
                            />
                          </div>
                          <div id={hintId} className={cn('text-[11px]', problem ? 'text-danger-text' : 'text-faint')}>
                            {problem ?? `${min} to ${max}${own ? '. One number is an exact count.' : ', from the length'}`}
                          </div>
                        </div>
                      )
                    }
                    const problem = sizeProblem(d.form, key)
                    const own = d.form.size[key] !== null
                    const [min, max] = GUIDED_SIZE_LIMITS[key]
                    return (
                      <div key={key} className="space-y-1">
                        <div className="flex items-baseline justify-between gap-2">
                          <label htmlFor={`${d.key}-size-${key}`} className="text-[13px]">
                            {GUIDED_SIZE_LABELS[key]}
                          </label>
                          {own && (
                            <button type="button" className="text-[11px] text-link hover:underline disabled:opacity-45" disabled={locked} onClick={() => store.resetSize(d.key, key)}>
                              Use default
                            </button>
                          )}
                        </div>
                        <Input
                          id={`${d.key}-size-${key}`}
                          inputMode="numeric"
                          className="tabular-nums"
                          value={shownSize(d.form, key)}
                          disabled={locked}
                          aria-invalid={problem ? true : undefined}
                          aria-describedby={`${d.key}-size-${key}-hint`}
                          onChange={(e) => store.setSize(d.key, key, e.target.value)}
                        />
                        <div id={`${d.key}-size-${key}-hint`} className={cn('text-[11px]', problem ? 'text-danger-text' : 'text-faint')}>
                          {problem ?? `${min.toLocaleString('en-US')} to ${max.toLocaleString('en-US')}${own ? '' : ', from the length'}`}
                        </div>
                      </div>
                    )
                  })}
                </div>
                {longSceneNote(d.form) && <p className="text-xs text-faint">{longSceneNote(d.form)}</p>}
              </div>
              <Field label="Planning style" hint={scenesWritten ? 'Fixed once a scene has words' : undefined}>
                <Select aria-label="Planning style" value={d.form.planning} disabled={locked || scenesWritten} onChange={(e) => store.setForm(d.key, { planning: e.target.value as GuidedPlanning })}>
                  {(Object.keys(PLANNING_LABELS) as GuidedPlanning[]).map((k) => (
                    <option key={k} value={k}>
                      {PLANNING_LABELS[k]}
                    </option>
                  ))}
                </Select>
              </Field>
              {storyRev !== null && <StorySettings locked={locked} />}
              {d.target.kind === 'new' && storyRev === null && <p className="text-xs text-faint">Story length and planning style are saved with the guided story.</p>}
            </section>
          )}

          {d.extra.length > 0 && (
            <section className="space-y-2 rounded-xl border border-border bg-panel p-4" aria-label="Other sections in this file">
              <h3 className="text-[13px] font-semibold">Other sections in this file</h3>
              <p className="text-xs text-faint">These stay as they are when you save. Change them in the Editor view.</p>
              {d.extra.map((b, i) => (
                <div key={i} className="space-y-0.5">
                  <div className="text-xs font-medium text-muted">{b.heading}</div>
                  <div className="text-[13px] whitespace-pre-wrap text-faint">{b.text || '(empty)'}</div>
                </div>
              ))}
            </section>
          )}
        </div>
      </div>

      <div className="border-t border-border bg-panel">
        {d.conflict && (
          <div role="alert" className="flex flex-wrap items-center gap-2 border-b border-border px-6 py-2 text-[13px] text-warn-text">
            <TriangleAlert size={16} aria-hidden />
            <span className="min-w-0 flex-1">{d.message?.text ?? 'This file was changed somewhere else since you opened it.'}</span>
            <Button size="sm" onClick={() => void store.resolveConflict(d.key, 'reload')}>
              Load the new version
            </Button>
            {(d.target.kind !== 'new' || d.conflict.entryId) && (
              <Button size="sm" onClick={() => void store.resolveConflict(d.key, 'mine')}>
                Keep my changes
              </Button>
            )}
          </div>
        )}
        <div className="mx-auto flex max-w-2xl items-center gap-3 px-6 py-3">
          <div className={cn('min-w-0 flex-1 text-[13px]', d.message && !d.conflict ? (d.message.tone === 'danger' ? 'text-danger-text' : d.message.tone === 'warn' ? 'text-warn-text' : 'text-body') : 'text-faint')} role={d.message?.tone === 'danger' ? 'alert' : 'status'}>
            {d.conflict ? null : d.message ? (
              d.message.text
            ) : noName && dirty ? (
              'Give it a name to save it.'
            ) : dirty ? (
              'Not saved yet.'
            ) : d.savedAt ? (
              <span className="inline-flex items-center gap-1 text-ok">
                <CircleCheck size={14} aria-hidden /> Saved
              </span>
            ) : null}
          </div>
          <Button variant="primary" disabled={!dirty || locked || noName} onClick={() => void store.save(d.key)}>
            {d.saving ? <LoaderCircle size={16} className="animate-spin" aria-hidden /> : <Save size={16} aria-hidden />} Save
          </Button>
        </div>
      </div>
    </div>
  )
}
