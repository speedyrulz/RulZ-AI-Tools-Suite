// Screen 1: set up the workflow. One card for each step, the path across the top, and the ticket with the name and Start.
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Facts, FolderPick } from '@shared/flow/window'
import { useData } from '../data'
import {
  appName, buildWorkflow, fieldProblems, firstStop, GPU_CHOICES, gpusText, mostItCosts, noCaptionVast, noVast, parseStrengths, problemsOf, rentFields, rentingSteps, savedAt, setupSteps, usdUp,
  type Answers, type Lists, type Load, type Problem, type RentAnswers, type RentField, type RentSet, type Saved, type SetupId
} from '../workflow'
import { setupCostText } from '../rent'
import { stepIcon } from '../icons'
import * as I from '../ui/icons'
import { Field, PageHead, StatusLine, SwitchRow, Seg, TintTile, UnitInput, type Tint } from '../ui/parts'
import { StepPath } from '../ui/StepPath'

const TINT: Record<SetupId, Tint> = { collect: 'blue', look: 'neutral', prepare: 'violet', caption: 'amber', check: 'teal', train: 'orange', test: 'pink', finish: 'neutral' }
const ICON: Record<SetupId, Parameters<typeof stepIcon>[0]> = { collect: 'globe', look: 'eye', prepare: 'wand', caption: 'captions', check: 'shield', train: 'dumbbell', test: 'flask', finish: 'flag' }

function Card({ id, n, title, app, children }: { id: SetupId; n: number; title: string; app?: string; children: ReactNode }): React.JSX.Element {
  return (
    <section className="rz-panelcard fl-card" id={`card-${id}`} data-step={id} tabIndex={-1} aria-labelledby={`q-${id}`}>
      <div className="rz-panelcard__top">
        <TintTile tint={TINT[id]}>{stepIcon(ICON[id])}</TintTile>
        <div className="fl-grow">
          <span className="rz-panelcard__step">Step {n} of 8</span>
          <h2 className="rz-panelcard__h" id={`q-${id}`}>{title}</h2>
        </div>
        {app && <span className="fl-hint">{app}</span>}
      </div>
      {children}
    </section>
  )
}

/** The lines that say an app or a list is not ready. */
function Env({ problems, step }: { problems: Problem[]; step: SetupId }): React.JSX.Element | null {
  const mine = problems.filter((p) => p.env && (p.step === step || (step === 'train' && p.step === 'name')))
  if (mine.length === 0) return null
  return <>{mine.map((p) => <StatusLine key={p.text} tone={p.level === 'stop' ? 'error' : 'warn'}>{p.text}</StatusLine>)}</>
}

/** The "Where" switch. With `no`, vast.ai is greyed out and that sentence says why. */
function Where({ id, no, value = 'this-pc', onChange }: { id: string; no: string | null; value?: Answers['trainOn']; onChange?: (v: Answers['trainOn']) => void }): React.JSX.Element {
  return (
    <div className="fl-f">
      <span className="fl-lab" id={`${id}-l`}>Where</span>
      <div>
        <Seg label="Where" value={value} onChange={(v) => onChange?.(v)} options={[{ value: 'this-pc', label: 'This PC' }, { value: 'vast', label: 'vast.ai', disabled: no !== null, note: no === null ? undefined : `${id}-n` }]} />
      </div>
      {no !== null && <small id={`${id}-n`}>{no}</small>}
    </div>
  )
}

/** Screen 9: what may be rented for the training, or for captioning. `set` starts the ids of its boxes. */
function RentBox({ set, r, errors, onChange }: { set: RentSet; r: RentAnswers; errors: Partial<Record<RentField, string>>; onChange: (change: Partial<RentAnswers>) => void }): React.JSX.Element {
  const key = (g: readonly string[]): string => g.join('|')
  // (one of an earlier workflow may have others)
  const choices = GPU_CHOICES.some((g) => key(g) === key(r.gpus)) ? GPU_CHOICES : [r.gpus, ...GPU_CHOICES]
  const box = (id: RentField, label: string, value: string, unit: string, put: (v: string) => Partial<RentAnswers>, hint?: string): React.JSX.Element => (
    <Field id={id} label={label} error={errors[id] ?? null} hint={hint}>
      <UnitInput id={id} value={value} unit={unit} bad={!!errors[id]} hintId={errors[id] || hint ? `${id}-h` : undefined} onChange={(v) => onChange(put(v))} />
    </Field>
  )
  return (
    <div className="fl-rent" role="group" aria-labelledby={`${set}-t`}>
      <h3 className="fl-lab" id={`${set}-t`}>What may be rented</h3>
      <div className="fl-grid fl-grid--3">
        <Field id={`${set}Gpu`} label="GPU">
          <select className="rz-select" id={`${set}Gpu`} value={key(r.gpus)} onChange={(e) => onChange({ gpus: choices.find((g) => key(g) === e.target.value) ?? r.gpus })}>
            {choices.map((g) => <option key={key(g)} value={key(g)}>{gpusText(g)}</option>)}
          </select>
        </Field>
        {box(`${set}Price`, 'Highest price', r.price, '$ per hour', (price) => ({ price }))}
        {box(`${set}Hours`, 'Longest', r.hours, 'hours', (hours) => ({ hours }))}
        {box(`${set}Disk`, 'Disk', r.disk, 'GB', (disk) => ({ disk }))}
        {box(`${set}Data`, 'Most for data', r.data, '$', (data) => ({ data }), 'Some machines charge for every GB sent and fetched.')}
        {box(`${set}Look`, 'Keep looking for', r.look, 'hours', (look) => ({ look }), 'Then it stops and asks you.')}
      </div>
      <p className="fl-hint">The machine is picked when this step starts: a favorite first when it costs at most 15% more, and never one on your ignored list.</p>
    </div>
  )
}

/** `gone`: what is said of a choice that the list no longer has. */
function SavedSelect({ id, label, list, value, onChange, hint, gone = 'no longer saved in the app' }: { id: string; label: string; list: Load<Saved[]>; value: Saved | null; onChange: (v: Saved) => void; hint?: string; gone?: string }): React.JSX.Element {
  const data = list.state === 'ready' ? list.data : []
  const at = savedAt(data, value)
  // (another one has that name now: what was chosen is not what the list would give)
  const said = value && data.some((x) => x.name === value.name) ? 'as it was in that run' : gone
  return (
    <Field id={id} label={label} hint={list.state === 'loading' ? 'Reading the list…' : hint}>
      <select className="rz-select" id={id} value={at >= 0 ? String(at) : ''} disabled={data.length === 0} aria-describedby={`${id}-h`} onChange={(e) => onChange(data[Number(e.target.value)])}>
        {at < 0 && <option value="" disabled>{list.state === 'loading' ? 'Loading…' : value && data.length > 0 ? `${value.name} (${said})` : 'None to choose'}</option>}
        {data.map((x, i) => <option key={`${x.name}-${i}`} value={String(i)}>{x.name}</option>)}
      </select>
    </Field>
  )
}

export interface SetUpProps {
  answers: Answers
  setAnswers: (f: (a: Answers) => Answers) => void
  lists: Lists
  facts: Facts | null
  onStart: () => void
}

export function SetUp({ answers: a, setAnswers, lists, facts, onStart }: SetUpProps): React.JSX.Element {
  const { flow } = useData()
  const set = (change: Partial<Answers>): void => setAnswers((x) => ({ ...x, ...change }))
  const problems = useMemo(() => problemsOf(a, facts, lists), [a, facts, lists])
  const fields = useMemo(() => fieldProblems(a), [a])
  const steps = useMemo(() => setupSteps(a, problems), [a, problems])
  const stop = firstStop(problems)
  const [current, setCurrent] = useState<SetupId>('collect')
  const scroller = useRef<HTMLElement | null>(null)

  // the step in view: the last card whose top is above a line a little under the top of the page
  useEffect(() => {
    const el = document.getElementById('fl-scroll')
    scroller.current = el
    if (!el) return
    let frame = 0
    const read = (): void => {
      frame = 0
      const line = el.getBoundingClientRect().top + 160
      let cur: SetupId = 'collect'
      if (el.scrollTop > 0 && el.scrollTop + el.clientHeight >= el.scrollHeight - 4) cur = 'finish'
      else for (const s of steps) if ((document.getElementById(`card-${s.id}`)?.getBoundingClientRect().top ?? Infinity) <= line) cur = s.id
      setCurrent(cur)
    }
    const later = (): void => {
      if (!frame) frame = requestAnimationFrame(read)
    }
    read()
    el.addEventListener('scroll', later, { passive: true })
    window.addEventListener('resize', later)
    return () => {
      if (frame) cancelAnimationFrame(frame)
      el.removeEventListener('scroll', later)
      window.removeEventListener('resize', later)
    }
  }, [steps])

  const toCard = (id: SetupId): void => {
    const el = document.getElementById(`card-${id}`)
    if (!el) return
    setCurrent(id)
    el.focus({ preventScroll: true })
    el.scrollIntoView({ block: 'start', behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  }

  const pickFolder = async (purpose: 'source' | 'references'): Promise<FolderPick | null> => flow.chooseFolder(purpose)
  const err = (id: keyof typeof fields, text: string, always = false): string | null => (fields[id] && (always || text.trim() !== '') ? (fields[id] as string) : null)
  const gpus = facts?.gpus ?? []
  const most = Number(a.most)
  const mostOk = /^\d+$/.test(a.most.trim()) && most >= 1 && most <= 5000
  const strengths = parseStrengths(a.strengths)
  const vast = a.trainOn === 'vast' || a.captionOn === 'vast'
  const w = useMemo(() => buildWorkflow(a), [a])
  const rentOk = ![...rentFields('captionRent'), ...rentFields('rent')].some((id) => fields[id])
  const cost = rentOk ? mostItCosts(w) : null
  const setRent = (set: RentSet) => (change: Partial<RentAnswers>): void => setAnswers((x) => ({ ...x, [set]: { ...x[set], ...change } }))

  const nodes = steps.map((s) => ({
    id: s.id,
    name: `${s.n} ${s.name}`,
    value: s.value,
    icon: stepIcon(ICON[s.id]),
    tint: TINT[s.id],
    state: s.bad ? ('warn' as const) : undefined,
    current: s.id === current,
    onClick: () => toCard(s.id)
  }))

  return (
    <>
      <PageHead title="Make a LoRA from start to finish" hint="Set up each step once. After you approve it, it runs to the end, even when this window is closed." />
      <StepPath nodes={nodes} label="Steps" />
      <div className="fl-cols">
        <div className="fl-main">
          <Card id="collect" n={1} title="Where do the pictures come from?" app={appName('rulz-image-crawler')}>
            <Env problems={problems} step="collect" />
            <div className="rz-choices" role="radiogroup" aria-label="Where the pictures come from">
              <button type="button" className="rz-choice" role="radio" aria-checked={a.source === 'website'} onClick={() => set({ source: 'website' })}>
                <span className="rz-choice__pic fl-choicepic fl-choicepic--blue">
                  <svg viewBox="0 0 240 84" aria-hidden>
                    <rect x="70" y="12" width="100" height="60" rx="8" fill="var(--chart-1)" />
                    <rect x="78" y="28" width="38" height="36" rx="4" fill="var(--accent-fg)" />
                    <rect x="122" y="28" width="40" height="16" rx="4" fill="var(--accent-fg)" opacity=".7" />
                    <rect x="122" y="48" width="40" height="16" rx="4" fill="var(--accent-fg)" opacity=".7" />
                  </svg>
                </span>
                {a.source === 'website' && <span className="rz-choice__on"><I.Check className="rz-icon" aria-hidden /></span>}
                <span className="rz-choice__body"><span className="rz-choice__t">A website</span><span className="rz-choice__x">Opens the pages and keeps the pictures that fit.</span></span>
              </button>
              <button type="button" className="rz-choice" role="radio" aria-checked={a.source === 'folder'} onClick={() => set({ source: 'folder' })}>
                <span className="rz-choice__pic fl-choicepic fl-choicepic--green">
                  <svg viewBox="0 0 240 84" aria-hidden>
                    <path d="M76 18h30l8 9h50v43H76Z" fill="var(--chart-3)" />
                    <rect x="92" y="38" width="22" height="22" rx="3" fill="var(--accent-fg)" />
                    <rect x="122" y="38" width="22" height="22" rx="3" fill="var(--accent-fg)" opacity=".7" />
                  </svg>
                </span>
                {a.source === 'folder' && <span className="rz-choice__on"><I.Check className="rz-icon" aria-hidden /></span>}
                <span className="rz-choice__body"><span className="rz-choice__t">A folder on this PC</span><span className="rz-choice__x">Pictures you already have. The folder is only read.</span></span>
              </button>
            </div>
            <div className="fl-grid">
              {a.source === 'website' ? (
                <Field id="url" label="Address" error={err('website', a.website)}>
                  <input className="rz-input" id="url" value={a.website} placeholder="https://example.com/gallery" aria-describedby="url-h" aria-invalid={!!err('website', a.website)} onChange={(e) => set({ website: e.target.value })} />
                </Field>
              ) : (
                <div className="fl-f">
                  <span className="fl-lab">Folder</span>
                  <div className="fl-row">
                    <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void pickFolder('source').then((p) => p && set({ folder: p }))}>
                      <I.FolderOpen className="rz-icon" aria-hidden />{a.folder ? 'Choose another folder' : 'Choose a folder'}
                    </button>
                    <span className="fl-path">{a.folder?.label ?? 'No folder chosen yet'}</span>
                  </div>
                </div>
              )}
              <Field id="keep" label="What to keep" hint="In your own words. Empty keeps every picture.">
                <input className="rz-input" id="keep" value={a.keep} placeholder="clear photos of the person, alone" aria-describedby="keep-h" onChange={(e) => set({ keep: e.target.value })} />
              </Field>
              <Field id="max" label="Most pictures" error={err('most', a.most, true)}>
                <UnitInput id="max" value={a.most} unit="pictures" hintId="max-h" onChange={(v) => set({ most: v })} />
              </Field>
            </div>
            {a.source === 'website' && <SwitchRow title="The website needs a sign-in" hint="Turn this on when the pictures are only shown to people who are signed in." checked={a.signIn} onChange={(v) => set({ signIn: v })} />}
            {a.source === 'website' && <p className="fl-hint">Follows the rules a website sets for crawlers (robots.txt). Change this in {appName('rulz-image-crawler')}.</p>}
          </Card>

          <Card id="look" n={2} title="Do you want to look before it goes on?">
            <SwitchRow title="After collecting" hint="Untick the pictures that do not belong. Nothing is deleted." checked={a.lookAfterCollect} onChange={(v) => set({ lookAfterCollect: v })} />
            <SwitchRow title="After captioning" hint="Read and correct the captions before training." checked={a.lookAfterCaption} onChange={(v) => set({ lookAfterCaption: v })} />
          </Card>

          <Card id="prepare" n={3} title="How should the pictures be prepared?" app={appName('image-preparer')}>
            <Env problems={problems} step="prepare" />
            <div className="fl-grid">
              <Field id="crop" label="Crop around" hint="Leave empty to keep the whole picture.">
                <input className="rz-input" id="crop" value={a.cropAround} aria-describedby="crop-h" onChange={(e) => set({ cropAround: e.target.value })} />
              </Field>
              <Field id="none" label="When it is not found">
                <select className="rz-select" id="none" value={a.notFound} onChange={(e) => set({ notFound: e.target.value as Answers['notFound'] })}>
                  <option value="leave-out">Leave the picture out</option>
                  <option value="keep-whole">Keep the whole picture</option>
                </select>
              </Field>
              <Field id="clean" label="Clean-up" hint="Removes JPEG marks and noise.">
                <select className="rz-select" id="clean" value={a.cleanUp} aria-describedby="clean-h" onChange={(e) => set({ cleanUp: e.target.value as Answers['cleanUp'] })}>
                  <option value="none">None</option>
                  <option value="light">Light</option>
                  <option value="strong">Strong</option>
                </select>
              </Field>
            </div>
          </Card>

          <Card id="caption" n={4} title="How should they be captioned?" app={appName('training-captioner')}>
            <Env problems={problems} step="caption" />
            <div className="fl-grid">
              <SavedSelect id="prompt" label="Saved prompt" list={lists.caption} value={a.prompt} onChange={(v) => set({ prompt: v })} />
              <Field id="trig" label="Trigger word" hint="Also used for training and the test." error={err('trigger', a.trigger)}>
                <input className="rz-input" id="trig" value={a.trigger} aria-describedby="trig-h" aria-invalid={!!err('trigger', a.trigger)} onChange={(e) => set({ trigger: e.target.value })} />
              </Field>
              <Where id="where-caption" no={facts ? noCaptionVast(facts, lists) : 'Reading this PC…'} value={a.captionOn} onChange={(captionOn) => set({ captionOn })} />
              {gpus.length > 1 && (
                <Field id="gpu" label="Graphics card" hint={vast ? 'Every step on this PC that needs a card uses this one.' : 'Every step that needs a card uses this one.'}>
                  <select className="rz-select" id="gpu" value={a.gpu ?? ''} aria-describedby="gpu-h" onChange={(e) => set({ gpu: e.target.value })}>
                    {gpus.map((g) => <option key={g.uuid} value={g.uuid}>{`GPU ${g.index}: ${g.name}`}</option>)}
                  </select>
                </Field>
              )}
            </div>
            {/* (a grid of its own: the names say which card and disk a model needs) */}
            {a.captionOn === 'vast' && <div className="fl-grid"><SavedSelect id="model" label="Model" list={lists.model} value={a.captionModel} onChange={(v) => set({ captionModel: v })} hint="The rented machine downloads it. A larger one needs a larger disk." gone="no longer in the app’s list" /></div>}
            {a.captionOn === 'vast' && <RentBox set="captionRent" r={a.captionRent} errors={fields} onChange={setRent('captionRent')} />}
          </Card>

          <Card id="check" n={5} title="What is good enough to train on?" app={appName('rulz-trainer')}>
            <Env problems={problems} step="check" />
            <div className="fl-grid">
              <Field id="few" label="Fewest pictures" hint="With fewer, the workflow stops here." error={err('fewest', a.fewest, true)}>
                <UnitInput id="few" value={a.fewest} unit="pictures" hintId="few-h" onChange={(v) => set({ fewest: v })} />
              </Field>
              <Field id="bad" label="Captions with a problem" hint="With more than this, it asks you to look." error={err('flaggedPercent', a.flaggedPercent, true)}>
                <UnitInput id="bad" value={a.flaggedPercent} unit="%" hintId="bad-h" onChange={(v) => set({ flaggedPercent: v })} />
              </Field>
            </div>
          </Card>

          <Card id="train" n={6} title="How should it train?" app={appName('rulz-trainer')}>
            <Env problems={problems} step="train" />
            <div className="fl-grid">
              <SavedSelect id="cfg" label="Training config" list={lists.train} value={a.config} onChange={(v) => set({ config: v })} hint="One you saved in RulZ AI Trainer. Only the pictures, the name and the trigger word change." />
              <Where id="where-train" no={facts ? noVast(facts) : 'Reading this PC…'} value={a.trainOn} onChange={(trainOn) => set({ trainOn })} />
            </div>
            {a.trainOn === 'vast' && <RentBox set="rent" r={a.rent} errors={fields} onChange={setRent('rent')} />}
          </Card>

          <Card id="test" n={7} title="What should the test show?" app={appName('rulz-trainer')}>
            <Env problems={problems} step="test" />
            <div className="fl-grid">
              <SavedSelect id="tp" label="Test prompts" list={lists.test} value={a.prompts} onChange={(v) => set({ prompts: v })} />
              <Field id="st" label="Strengths" error={err('strengths', a.strengths, true)} hint="Numbers above 0 and up to 2, with commas between.">
                <input className="rz-input" id="st" value={a.strengths} aria-describedby="st-h" aria-invalid={!!err('strengths', a.strengths, true)} onChange={(e) => set({ strengths: e.target.value })} />
              </Field>
              <div className="fl-f">
                <span className="fl-lab" id="ref-l">Reference photos</span>
                <div className="fl-row">
                  <button type="button" className="rz-btn rz-btn--secondary" aria-describedby="ref-h" onClick={() => void pickFolder('references').then((p) => p && set({ references: [...a.references, p] }))}>
                    <I.Plus className="rz-icon" aria-hidden />Add a folder
                  </button>
                </div>
                {a.references.length > 0 && (
                  <ul className="fl-chosen" aria-label="Reference folders">
                    {a.references.map((r) => (
                      <li key={r.token}>
                        <span className="fl-path">{r.label}</span>
                        <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${r.label}`} onClick={() => set({ references: a.references.filter((x) => x.token !== r.token) })}><I.X className="rz-icon" aria-hidden /></button>
                      </li>
                    ))}
                  </ul>
                )}
                <small id="ref-h">Needed for scores. Without them you get the pictures only.</small>
              </div>
            </div>
            <p className="fl-hint">The test runs in the same place as the training.</p>
          </Card>

          <Card id="finish" n={8} title="What happens at the end?">
            <p className="fl-hint fl-hint--body">{vast ? 'You get the LoRA, the test pictures, the scores and the cost on one page. A rented machine is deleted once every file is on this PC. If a file is missing, the machine is stopped instead, and you decide.' : 'You get the LoRA, the test pictures and the scores on one page.'}</p>
          </Card>
        </div>

        <aside className="fl-aside" aria-label="Your workflow">
          <div className="rz-ticket fl-ticket">
            <div className="rz-ticket__scroll">
              <h2 className="rz-ticket__h">Your workflow</h2>
              <Field id="name" label="Name" error={a.name !== '' ? fields.name ?? null : null} hint="Also the name of the LoRA.">
                <input className="rz-input" id="name" value={a.name} aria-describedby="name-h" aria-invalid={a.name !== '' && !!fields.name} autoComplete="off" spellCheck={false} onChange={(e) => set({ name: e.target.value })} />
              </Field>
              <ul className="rz-ticket__parts">
                {steps.filter((s) => s.id !== 'finish').map((s) => (
                  <li key={s.id} className={`rz-ticket__part${s.bad ? ' rz-ticket__part--warn' : ''}`}>
                    <span className={`rz-ticket__m${s.bad ? ' rz-ticket__m--warn' : ''}`}>{s.bad ? <span aria-hidden>!</span> : <I.Check className="rz-icon" aria-hidden />}</span>
                    <span className="rz-ticket__n">{s.name}</span>
                    <span className="rz-ticket__v">{s.ticket}{s.bad && <span className="fl-sr"> (needs attention)</span>}</span>
                  </li>
                ))}
              </ul>
              <div className="fl-tiles">
                <div className="fl-tile"><b>{mostOk ? `Up to ${most.toLocaleString('en-US')}` : '–'}</b>pictures</div>
                {vast ? <div className="fl-tile"><b>{cost !== null ? usdUp(cost) : '–'}</b>the most it can cost</div> : strengths && <div className="fl-tile"><b>{strengths.length}</b>{strengths.length === 1 ? 'strength' : 'strengths'} tested</div>}
              </div>
              <p className="fl-hint">{vast ? (cost !== null ? setupCostText(rentingSteps(w)) : 'What it can cost is not known yet: correct what may be rented.') : 'Everything runs on this PC. How long it takes is not known yet.'}</p>
            </div>
            <div className="rz-ticket__foot">
              {!facts ? <StatusLine tone="wait">Reading this PC…</StatusLine> : stop ? <StatusLine tone="warn">Not ready yet. {stop.text}</StatusLine> : <StatusLine tone="ok">{vast ? 'Ready. You approve the cost next.' : 'Ready. You approve it next.'}</StatusLine>}
              <button type="button" className="rz-btn rz-btn--primary rz-btn--lg" disabled={!facts || !!stop} onClick={onStart}>
                <I.Play className="rz-icon" aria-hidden />Start
              </button>
            </div>
          </div>
        </aside>
      </div>
    </>
  )
}
